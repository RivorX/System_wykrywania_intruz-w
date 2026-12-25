"""Optional, fixed-shape TensorRT Lean execution for trusted local build assets."""
from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path
import sys
import weakref

import numpy as np


def trusted_plan(base: Path, size: int):
    # Serialized engines are executable. Never load a plan chosen via the model picker.
    frozen = getattr(sys, "frozen", False)
    root = Path(sys._MEIPASS) if frozen else Path(__file__).resolve().parents[2]
    small = size in (1, 2, 4)
    allowed = {(root / "models/base").resolve()}
    if frozen and small:
        allowed.add((Path(sys.executable).parent / "models/base").resolve())
    if base.resolve().parent not in allowed:
        return None
    directory = root / ("build/extra-plans" if small else "build/accelerator")
    # Optional FP32 plans stay next to the executable. Their trusted digests
    # must come from the embedded manifest, never from that writable folder.
    manifest = directory / "plans.json"
    if not manifest.is_file():
        return None
    entries = json.loads(manifest.read_text("utf8"))
    for precision in (("fp32",) if small else ("fp16", "bf16", "fp32")):
        name = f"{base.stem}.b{size}.{precision}.plan"
        if name in entries:
            break
    else:
        return None
    if frozen and small:
        directory = Path(sys.executable).parent / "accelerator"
    plan = directory / name
    if not plan.is_file():
        return None
    info = entries[name]
    if not info or hashlib.sha256(base.read_bytes()).hexdigest() != info["model"]:
        return None
    from .pyav_capture import _cuda_driver_available
    if not _cuda_driver_available():
        return None
    data = plan.read_bytes()
    if hashlib.sha256(data).hexdigest() != info["engine"]:
        raise ValueError("Invalid TensorRT plan digest")
    return data, precision


def _check(code):
    if code:
        raise RuntimeError(f"CUDA error {code}")


class _Staging:
    """Page-locked output slots are recycled only once all masks release their views."""
    def __init__(self, cuda, shape):
        self.cuda, self.shape = cuda, shape
        self.free = []
        self.allocated = 0

    def acquire(self):
        count = int(np.prod(self.shape))
        if self.free:
            storage = self.free.pop()
        elif self.allocated < 4:
            address = ctypes.c_void_p()
            if self.cuda.cudaHostAlloc(ctypes.byref(address), ctypes.c_size_t(count * 4), 0):
                return np.empty(self.shape, np.float32)
            storage = (ctypes.c_float * count).from_address(address.value)
            weakref.finalize(storage, self.cuda.cudaFreeHost, address)
            self.allocated += 1
        else:
            return np.empty(self.shape, np.float32)
        result = np.ndarray(self.shape, np.float32, storage)
        weakref.finalize(result, self.free.append, storage)
        return result


class LeanBatch:
    def allocate_input(self, shape):
        """Page-lock a reusable RGB slot. Allocation failure is not a GPU failure."""
        address = ctypes.c_void_p()
        count = int(np.prod(shape))
        if self.cuda.cudaHostAlloc(ctypes.byref(address), ctypes.c_size_t(count), 0):
            return np.empty(shape, np.uint8)
        storage = (ctypes.c_ubyte * count).from_address(address.value)
        weakref.finalize(storage, self.cuda.cudaFreeHost, address)
        return np.ndarray(shape, np.uint8, storage)

    def __init__(self, plan, batch, shapes):
        import tensorrt_lean_bindings as trt
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        if self.engine is None:
            raise RuntimeError("TensorRT plan unavailable on this GPU")
        self.ctx = self.engine.create_execution_context()
        self.cuda = cuda = ctypes.WinDLL("cudart64_12.dll")
        self.stream = ctypes.c_void_p()
        _check(cuda.cudaStreamCreateWithFlags(ctypes.byref(self.stream), 1))
        weakref.finalize(self, cuda.cudaStreamDestroy, self.stream)
        # Sleep the host thread until the last D2H copy finishes. This avoids
        # polling the stream and doesn't change scheduling for other CUDA users.
        self.done = ctypes.c_void_p()
        blocking_sync, disable_timing = 1, 2
        _check(cuda.cudaEventCreateWithFlags(ctypes.byref(self.done), blocking_sync | disable_timing))
        weakref.finalize(self, cuda.cudaEventDestroy, self.done)
        self.buffers = []
        self.graph = None
        self.warmed = False
        self.staging = [_Staging(cuda, tuple(shape)) for shape in shapes]
        self.shapes = [(batch, 640, 640, 3), *map(tuple, shapes)]
        if len(self.shapes) != self.engine.num_io_tensors:
            raise ValueError("Unexpected TensorRT output count")
        for i, shape in enumerate(self.shapes):
            name = self.engine.get_tensor_name(i)
            dtype = trt.DataType.UINT8 if not i else trt.DataType.FLOAT
            if (self.engine.get_tensor_dtype(name) != dtype
                    or tuple(self.engine.get_tensor_shape(name)) != shape
                    or name != ("rgb" if not i else f"output{i-1}")):
                raise ValueError(f"Invalid TensorRT tensor {name}")
            nbytes = int(np.prod(shape)) * (4 if i else 1)
            ptr = ctypes.c_void_p()
            _check(cuda.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes)))
            weakref.finalize(self, cuda.cudaFree, ptr)
            if not self.ctx.set_tensor_address(name, ptr.value):
                raise RuntimeError(f"TensorRT rejected {name}")
            self.buffers.append(ptr)

    def _capture(self):
        # Only the model has fixed addresses. DMA targets belong to the result consumer.
        cuda = self.cuda
        graph = ctypes.c_void_p()
        if cuda.cudaStreamBeginCapture(self.stream, 1):
            return
        try:
            ok = self.ctx.execute_async_v3(self.stream.value)
        finally:
            status = cuda.cudaStreamEndCapture(self.stream, ctypes.byref(graph))
        if status or not graph.value:
            return
        try:
            executable = ctypes.c_void_p()
            if ok and not cuda.cudaGraphInstantiateWithFlags(ctypes.byref(executable), graph, ctypes.c_ulonglong(0)):
                self.graph = executable
                weakref.finalize(self, cuda.cudaGraphExecDestroy, executable)
        finally:
            cuda.cudaGraphDestroy(graph)

    def run(self, tensor):
        return self.run_prefix(tensor, self.shapes[0][0])

    def run_prefix(self, tensor, count):
        """Execute a fixed graph, but only download predictions for live slots."""
        cuda, stream = self.cuda, self.stream
        if tensor.shape != self.shapes[0] or tensor.dtype != np.uint8 or not tensor.flags.c_contiguous:
            raise ValueError("Invalid RGB input")
        if not 1 <= count <= tensor.shape[0]:
            raise ValueError("Invalid number of live inputs")
        outputs = [pool.acquire() for pool in self.staging]
        if count < tensor.shape[0]:
            outputs = [output[:count] for output in outputs]
        if self.warmed and self.graph is None:
            self.graph = False
            self._capture()
        try:
            _check(cuda.cudaMemcpyAsync(self.buffers[0], ctypes.c_void_p(tensor.ctypes.data),
                                        ctypes.c_size_t(tensor.nbytes), 1, stream))
            if self.graph:
                _check(cuda.cudaGraphLaunch(self.graph, stream))
            elif not self.ctx.execute_async_v3(stream.value):
                raise RuntimeError("TensorRT execution failed")
            for ptr, result in zip(self.buffers[1:], outputs):
                _check(cuda.cudaMemcpyAsync(ctypes.c_void_p(result.ctypes.data), ptr,
                                            ctypes.c_size_t(result.nbytes), 2, stream))
            _check(cuda.cudaEventRecord(self.done, stream))
            _check(cuda.cudaEventSynchronize(self.done))
        except BaseException:
            # Keep staging buffers alive even on a partially submitted batch.
            _check(cuda.cudaStreamSynchronize(stream))
            raise
        self.warmed = True
        return outputs
