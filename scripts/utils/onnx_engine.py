"""Small Ultralytics-compatible adapter for fixed-size YOLO26 ONNX exports."""

from __future__ import annotations

import ast
import os
from concurrent.futures import ThreadPoolExecutor
import time
import hashlib
from functools import cached_property
from threading import RLock, local
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort


# Calibration and the live worker own distinct sessions. Serialize native
# dispatches as some DirectML drivers fault even across separate sessions.
dispatch_lock = RLock()
_input_buffers = local()
_PIXEL_SCALE = np.float32(1 / 255)


class PreparedBatch(list):
    """RGB staging belongs to the preparation thread until the GPU call completes."""


class _MaskProjection:
    """Project masks on the ordered result consumer, overlapping the next GPU call."""

    def __init__(self, rows, proto, geometry, shape, compact, imgsz=640):
        self.imgsz = imgsz
        self.rows, self.proto = rows, proto
        self.geometry, self.shape, self.compact = geometry, shape, compact

    @cached_property
    def data(self):
        scale, left, top = self.geometry
        h, w = self.shape
        rh, rw = max(1, round(h * scale)), max(1, round(w * scale))
        mh, mw = (rh, rw) if self.compact else (h, w)
        masks = np.empty((len(self.rows), mh, mw), dtype=bool)
        proto = self.proto
        self.proto = None
        if not len(self.rows):
            return masks
        ph, pw = proto.shape[-2:]
        side = self.imgsz
        x0, y0 = left * pw // side, top * ph // side
        x1, y1 = ((left + rw) * pw + side - 1) // side, ((top + rh) * ph + side - 1) // side
        # A partial prototype cell at a letterbox edge must not stretch the
        # entire mask. Restore the exact input grid before removing padding.
        partial = any((left * pw % side, top * ph % side, rw * pw % side, rh * ph % side))
        crop = proto if partial else proto[:, y0:y1, x0:x1]
        logits_batch = np.einsum("nc,chw->nhw", self.rows[:, 6:], crop, optimize=True)
        for index, logits in enumerate(logits_batch):
            if partial:
                logits = cv2.resize(logits, (side, side), interpolation=cv2.INTER_LINEAR)
                logits = logits[top:top + rh, left:left + rw]
            if logits.shape != (mh, mw):
                logits = cv2.resize(logits, (mw, mh), interpolation=cv2.INTER_LINEAR)
            np.greater(logits, 0.0, out=masks[index])
        return masks


def available_cpus():
    """Respect Windows process affinity (including a restricted desktop session)."""
    if os.name == "nt":
        import ctypes as ct
        process, system = ct.c_size_t(), ct.c_size_t()
        kernel = ct.WinDLL("kernel32")
        if kernel.GetProcessAffinityMask(ct.c_void_p(-1), ct.byref(process), ct.byref(system)) and process.value:
            return process.value.bit_count()
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 2


def cpu_parallelism(logical: int) -> tuple[int, int]:
    """Run independent cameras in parallel without nested ORT thread pools."""
    return max(1, logical), 1


class OnnxModel:
    """ONNX Runtime wrapper with DirectML acceleration and a CPU fallback."""

    imgsz = 640

    def __init__(self, path: str | Path, device: str = "auto", device_id: int = 0):
        if device not in {"auto", "cpu"}:
            raise ValueError("device must be 'auto' or 'cpu'")
        self.cpu_workers, self.cpu_threads = cpu_parallelism(available_cpus())
        self._cpu_capacity = self.cpu_workers
        self._cpu_samples = []
        self._cpu_retry = 0.0
        self._capture_pressure = False
        self._cpu_pool = None
        self._batch_paths = {}
        self._dml_graphs = {}
        self._batch_limit = 1
        self._workload = None
        self._last_workload = None
        self._slow_batches = 0
        self.batch_size = 1
        self.batch_session = None
        self.batch_reason = None
        self.batch_backend = "single"
        self.batch_precision = "fp32"
        self.trt_enabled = True
        self._try_single_plan = False
        self.plan_calls = {}
        self.batch_calls = self.batch_frames = self.batch_slots = 0
        self.prepare_seconds = self.run_seconds = 0.0
        self.path = str(path)
        self.device = device
        self.device_id = int(device_id)
        self.provider = "CPUExecutionProvider"
        self.fallback_reason: str | None = None
        if device == "auto" and "DmlExecutionProvider" in ort.get_available_providers():
            try:
                self.session = self._create_session("DmlExecutionProvider")
                if "DmlExecutionProvider" in self.session.get_providers():
                    self.provider = "DmlExecutionProvider"
                else:
                    self.fallback_reason = "DirectML was requested but the session selected CPU"
            except Exception as exc:
                self.fallback_reason = f"DirectML initialization failed: {exc}"
                self.session = self._create_session("CPUExecutionProvider")
        else:
            self.session = self._create_session("CPUExecutionProvider")
            if device == "auto":
                self.fallback_reason = "DirectMLExecutionProvider is unavailable"
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or inputs[0].type != "tensor(float)" or inputs[0].shape not in ([1, 3, 640, 640], [1, 3, 512, 512]):
            raise ValueError(f"Expected a fixed square 512 or 640 input, got {[i.shape for i in inputs]}")
        self.imgsz = inputs[0].shape[2]
        if (
            not outputs
            or len(outputs[0].shape) != 3
            or outputs[0].shape[0] != 1
            or outputs[0].shape[1] != 300
            or outputs[0].shape[2] < 6
        ):
            raise ValueError(
                f"Unsupported YOLO26 end2end output shape: {outputs[0].shape if outputs else None}"
            )
        self.input_name = inputs[0].name
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.names = self._read_names(metadata.get("names"))
        shapes = [out.shape for out in self.session.get_outputs()]
        self.task = "segment" if len(shapes) > 1 else "detect"
        if self.task == "detect" and shapes[0][2] != 6:
            raise ValueError(f"Expected xyxy, confidence, class: {shapes}")
        if self.task == "segment" and (len(shapes) != 2 or len(shapes[1]) != 4 or shapes[1][1] <= 0):
            raise ValueError(f"Unsupported segmentation prototype shape: {shapes[1:]}")
        if self.task == "segment" and shapes[0][2] != 6 + shapes[1][1]:
            raise ValueError(f"Mask coefficient count does not match prototype channels: {shapes}")

    def configure_batch(self, size=8, precision="fp32"):
        """Use only the static sidecar bound to this exact single-frame model."""
        if size not in (1, 2, 4, 8, 16) or precision != "fp32":
            raise ValueError("Unsupported GPU batch configuration")
        self.batch_precision = precision
        self._batch_paths = {}
        self._last_workload = None
        self.plan_calls = {}
        # Only configured live sessions opt in. Keep plain ONNX probes,
        # calibration and explicit CPU/DirectML runs independent of TensorRT.
        self._try_single_plan = (getattr(self, "trt_enabled", False)
                                 and self.provider == "DmlExecutionProvider"
                                 and self.device_id == 0 and self.imgsz == 640)
        self._single_rgb_path = None
        if self.provider == "DmlExecutionProvider":
            # Optional single-image graph also moves float conversion, channel
            # layout and normalization to DirectML on non-CUDA machines.
            single = Path(self.path).with_suffix(".b1.fp32.onnx")
            if single.is_file():
                self._single_rgb_path = single
            for n in (2, 4, 8, 16):
                path = Path(self.path).with_suffix(f".b{n}.{precision}.onnx")
                if n <= size and path.is_file():
                    self._batch_paths[n] = path
        self._batch_limit = max(self._batch_paths, default=1)
        self._select_batch(self._batch_limit)

    def _select_batch(self, cap):
        self.batch_precision = "fp32"
        self.batch_size = max((n for n in self._batch_paths if n <= cap), default=1)
        self.batch_path = self._batch_paths.get(self.batch_size)
        self.batch_session = None
        self.batch_backend = "single"
        self._slow_batches = 0
        self._tail_plans = {}
        self._partial_calls = 0

    def _reduce_batch(self):
        self._batch_limit = self.batch_size - 1
        self._select_batch(self._batch_limit)

    def _adapt_batch(self):
        count = self._workload
        if count is not None and count != self._last_workload:
            self._last_workload = count
            cap = min(self._batch_limit, count)
            target = max((n for n in self._batch_paths if n <= cap), default=1)
            if self.batch_size != target:
                self._select_batch(target)

    def close_cpu_pool(self):
        if self._cpu_pool is not None:
            self._cpu_pool.shutdown(wait=True)
            self._cpu_pool = None

    def _cpu_forward(self, frame):
        tensor, scale, left, top = self._prepare_input(frame, self.imgsz)
        return frame, (scale, left, top), self._run({self.input_name: tensor}), 0

    def _time_cpu_batch(self, count, elapsed):
        # A full set of simultaneous sessions can saturate memory bandwidth.
        # Reduce concurrency only after repeated long batches. Retry gradually.
        now = time.monotonic()
        if count < min(self.cpu_workers, self._workload or self.cpu_workers):
            return
        self._cpu_samples.append(elapsed)
        if len(self._cpu_samples) < 8:
            return
        median = sorted(self._cpu_samples)[4]
        self._cpu_samples.clear()
        if (median > 0.18 or getattr(self, "_capture_pressure", False)) and count > 1:
            self.cpu_workers = max(1, count - max(1, count // 4))
            self._cpu_retry = now + 15
        elif self.cpu_workers < self._cpu_capacity and now >= self._cpu_retry and not self._capture_pressure:
            self.cpu_workers += 1
            self._cpu_retry = now + 15

    def _open_plan(self, size):
        if not self.trt_enabled or self.device_id != 0:
            return None
        from .trt_batch import LeanBatch, trusted_plan
        candidate = trusted_plan(Path(self.path), size)
        if candidate is None:
            return None
        plan, precision = candidate
        expected = [[size, *o.shape[1:]] for o in self.session.get_outputs()]
        return LeanBatch(plan, size, expected), precision

    def _tail_plan(self, count):
        # A camera may deliver its frame between two other cameras. Avoid both
        # padded GPU work and synchronous single-image DirectML in that case.
        # Never change the existing FP16 path for groups of 4–8.
        if self.batch_backend == "DirectML":
            # One optional half-size graph bounds memory even with many feeds.
            # Ignore isolated short bursts to avoid loading a graph for startup.
            size = self.batch_size // 2
            if not (2 <= count <= size and size in getattr(self, "_batch_paths", {})):
                return None
            if size not in self._tail_plans:
                self._partial_calls += 1
                if self._partial_calls < 4:
                    return None
                self._tail_plans[size] = None
                try:
                    self._tail_plans[size] = self._directml_graph(self._batch_paths[size], size)
                except Exception as exc:
                    self.batch_reason = f"DirectML ×{size}: {exc}"
            session = self._tail_plans[size]
            return (size, session) if session is not None else None
        if self.batch_backend != "TensorRT" or count >= min(self.batch_size, 4):
            return None
        size = 1 if count == 1 else 2 if count == 2 else 4
        if size >= self.batch_size:
            return None
        if size not in self._tail_plans:
            self._tail_plans[size] = None
            try:
                candidate = self._open_plan(size)
                if candidate is not None and candidate[1] == "fp32":
                    self._tail_plans[size] = candidate[0]
            except Exception as exc:
                self.batch_reason = f"TensorRT ×{size}: {exc}"
        session = self._tail_plans[size]
        return (size, session) if session is not None else None

    def _load_batch(self):
        try:
            candidate = self._open_plan(self.batch_size)
            if candidate is not None:
                self.batch_session, self.batch_precision = candidate
                self.batch_backend = "TensorRT"
                return
        except Exception as exc:
            self.batch_reason = f"TensorRT: {exc}"
        if self.batch_size == 1:
            self._try_single_plan = False
            if self._single_rgb_path is None:
                return
            self.batch_path = self._single_rgb_path
        self.batch_precision = "fp32"
        self.batch_session = self._directml_graph(self.batch_path, self.batch_size)
        self.batch_backend = "DirectML"

    def _directml_graph(self, path, size):
        # Releasing one DirectML session between runs of its sibling can
        # crash the driver on the next Run. Keep validated shapes together
        # for this model's lifetime, independent of camera count changes.
        key = (path, size, self.batch_precision)
        if key in self._dml_graphs:
            return self._dml_graphs[key]
        expected = [[size, *o.shape[1:]] for o in self.session.get_outputs()]
        session = self._create_session("DmlExecutionProvider", path)
        meta = session.get_modelmeta().custom_metadata_map
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if ("DmlExecutionProvider" not in session.get_providers()
                or meta.get("base_sha256") != hashlib.sha256(Path(self.path).read_bytes()).hexdigest()
                or meta.get("precision") != self.batch_precision
                or len(inputs) != 1 or inputs[0].name != "rgb" or inputs[0].type != "tensor(uint8)"
                or inputs[0].shape != [size, self.imgsz, self.imgsz, 3]
                or [o.shape for o in outputs] != expected):
            raise ValueError("Incompatible GPU batch model")
        self._dml_graphs[key] = session
        return session

    def _create_session(self, provider: str, path=None):
        options = ort.SessionOptions()
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        options.intra_op_num_threads = 1 if provider == "DmlExecutionProvider" else self.cpu_threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if provider == "DmlExecutionProvider":
            options.enable_mem_pattern = False
            options.log_severity_level = 3
            providers = [(provider, {"device_id": self.device_id})]
        else:
            providers = [provider]
        # Handle fallback here so the UI and health check see the actual provider.
        with dispatch_lock:
            return ort.InferenceSession(
                str(path or self.path), sess_options=options, providers=providers, enable_fallback=False
            )

    def _run(self, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        if self.provider == "CPUExecutionProvider":
            return self.session.run(None, inputs)
        try:
            with dispatch_lock:
                return self.session.run(None, inputs)
        except Exception as exc:
            if self.provider != "DmlExecutionProvider":
                raise
            reason = f"DirectML execution failed: {exc}"
            # Replace the failed accelerator session and retry this inference once.
            cpu_session = self._create_session("CPUExecutionProvider")
            output = cpu_session.run(None, inputs)
            self.batch_session = None
            self._tail_plans = {}
            self.batch_size = 1
            self.batch_backend = "single"
            self.batch_precision = "fp32"
            self.session = cpu_session
            self.provider = "CPUExecutionProvider"
            self._dml_graphs.clear()
            self.fallback_reason = reason
            return output

    @staticmethod
    def _read_names(raw: str | None) -> dict[int, str]:
        if raw:
            try:
                value = ast.literal_eval(raw)
                if isinstance(value, dict):
                    return {int(k): str(v) for k, v in value.items()}
                if isinstance(value, (list, tuple)):
                    return dict(enumerate(map(str, value)))
            except (ValueError, SyntaxError, TypeError):
                pass
        return {i: str(i) for i in range(80)}

    @staticmethod
    def _geometry(frame: np.ndarray, side=640):
        h, w = frame.shape[:2]
        scale = min(side / w, side / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        return scale, (side - nw) // 2, (side - nh) // 2, nw, nh

    @staticmethod
    def _letterbox(frame: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        scale, left, top, nw, nh = OnnxModel._geometry(frame)
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        cv2.resize(
            frame, (nw, nh), dst=canvas[top : top + nh, left : left + nw], interpolation=cv2.INTER_LINEAR
        )
        return canvas, scale, left, top

    @staticmethod
    def _prepare_input(frame: np.ndarray, side=640):
        """Borrow one RGB tensor per calling thread, consumed by synchronous session.run."""
        scale, left, top, nw, nh = OnnxModel._geometry(frame, side)
        buf = _input_buffers
        if not hasattr(buf, "tensor") or buf.tensor.shape[-1] != side:
            buf.tensor = np.empty((1, 3, side, side), np.float32)
            buf.bgr = np.empty((side, side, 3), np.uint8)
            buf.planes = np.empty((3, side, side), np.uint8)
            buf.shape = None
        if buf.shape != (nh, nw):
            buf.tensor.fill(np.float32(114) * _PIXEL_SCALE)
            buf.rgb_planes = buf.planes[:, :nh, :nw]
            buf.bgr_dest = tuple(buf.rgb_planes[::-1])
            buf.shape = (nh, nw)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a uint8 BGR camera frame")
        resized = (
            frame
            if (nh, nw) == frame.shape[:2]
            else cv2.resize(frame, (nw, nh), dst=buf.bgr[:nh, :nw], interpolation=cv2.INTER_LINEAR)
        )
        # Split directly into RGB order so normalization reads contiguous rows.
        cv2.split(resized, buf.bgr_dest)
        np.multiply(
            buf.rgb_planes,
            _PIXEL_SCALE,
            out=buf.tensor[0, :, top : top + nh, left : left + nw],
        )
        return buf.tensor, scale, left, top

    def stage(self, frames, slot):
        # Inference can switch to a smaller graph while this thread prepares input.
        size = self.batch_size
        if size <= 1 or not 2 <= len(frames) <= size:
            return frames
        if len(frames) < size // 2 and not (
                self.batch_backend == "TensorRT" or getattr(self, "_tail_plans", {}).get(size // 2)):
            return frames
        if not hasattr(_input_buffers, "staging"):
            _input_buffers.staging = [SimpleNamespace(), SimpleNamespace()]
        staged = PreparedBatch(frames)
        staged.model = self
        start = time.perf_counter()
        staged.prepared = self._batch_input(frames, _input_buffers.staging[slot], size)
        staged.cost = time.perf_counter() - start
        return staged

    def _batch_input(self, frames, buf=None, size=None):
        size = self.batch_size if size is None else size
        shape = (size, self.imgsz, self.imgsz, 3)
        if buf is None:
            buf = _input_buffers
        # The staging thread and dispatch thread each own their slots. Upgrade
        # them once TensorRT is live, avoiding a pageable copy on every upload.
        allocate = (getattr(self.batch_session, "allocate_input", None)
                    if self.batch_backend == "TensorRT" else None)
        if (getattr(buf, "rgb", None) is None or buf.rgb.shape[1:] != shape[1:]
                or buf.rgb.shape[0] < size or buf.cuda_slot != bool(allocate)):
            buf.rgb = allocate(shape) if allocate else np.empty(shape, np.uint8)
            buf.cuda_slot = bool(allocate)
            buf.rgb.fill(114)
            buf.resize = np.empty(shape[1:], np.uint8)
            buf.sizes = [(self.imgsz, self.imgsz)] * size
        geometry = []
        for i, frame in enumerate(frames):
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("Expected a uint8 BGR camera frame")
            scale, x, y, w, h = self._geometry(frame, self.imgsz)
            if buf.sizes[i] != (h, w):
                buf.rgb[i].fill(114)
                buf.sizes[i] = (h, w)
            resized = frame if (h, w) == frame.shape[:2] else cv2.resize(
                frame, (w, h), dst=buf.resize[:h, :w], interpolation=cv2.INTER_LINEAR)
            cv2.cvtColor(resized, cv2.COLOR_BGR2RGB, dst=buf.rgb[i, y:y+h, x:x+w])
            geometry.append((scale, x, y))
        return buf.rgb[:size], geometry

    def _forward(self, frames):
        if self.provider == "CPUExecutionProvider" and getattr(self, "_workload", None) and len(frames) == 1:
            started = time.perf_counter()
            result = self._cpu_forward(frames[0])
            self._time_cpu_batch(1, time.perf_counter() - started)
            yield result
            return
        if self.provider == "CPUExecutionProvider" and len(frames) > 1 and self.cpu_workers > 1:
            if self._cpu_pool is None:
                self._cpu_pool = ThreadPoolExecutor(self._cpu_capacity, thread_name_prefix="monitor-cpu")
            workers = self.cpu_workers
            for start in range(0, len(frames), workers):
                group = frames[start:start+workers]
                started = time.perf_counter()
                results = list(self._cpu_pool.map(self._cpu_forward, group))
                if self._workload:
                    self._time_cpu_batch(len(group), time.perf_counter() - started)
                yield from results
            return
        if getattr(self, "_batch_paths", None) and self.provider == "DmlExecutionProvider":
            self._adapt_batch()
        index = 0
        while index < len(frames):
            size = self.batch_size
            chunk = frames[index:index + size]
            if (size == 1 and self.provider == "DmlExecutionProvider" and self.batch_session is None
                    and ((getattr(self, "_try_single_plan", False) and self.trt_enabled)
                         or getattr(self, "_single_rgb_path", None))):
                try:
                    self._load_batch()
                except Exception as exc:
                    self.batch_reason = f"DirectML ×1: {exc}"
                    self._single_rgb_path = None
                    self._try_single_plan = False
            tail = self._tail_plan(len(chunk))
            use_batch = (size > 1 or self.batch_backend in ("TensorRT", "DirectML")) and len(chunk) >= size // 2
            if self.provider == "DmlExecutionProvider" and (tail or use_batch):
                actual = tail[0] if tail else size
                if (isinstance(frames, PreparedBatch) and frames.model is self
                        and len(chunk) == len(frames) and frames.prepared[0].shape[0] >= actual):
                    tensor, geometry = frames.prepared
                    tensor = tensor[:actual]
                    prepared = time.perf_counter()
                    start = prepared - frames.cost
                else:
                    start = time.perf_counter()
                    tensor, geometry = self._batch_input(chunk, size=actual)
                    prepared = time.perf_counter()
                try:
                    if self.batch_session is None:
                        self._load_batch()
                        if size != self.batch_size:
                            continue
                    session = tail[1] if tail else self.batch_session
                    if self.batch_backend == "TensorRT":
                        if len(chunk) < actual and hasattr(session, "run_prefix"):
                            outputs = session.run_prefix(tensor, len(chunk))
                        else:
                            outputs = session.run(tensor)
                        self.plan_calls[actual] = self.plan_calls.get(actual, 0) + 1
                    else:
                        with dispatch_lock:
                            outputs = session.run(None, {"rgb": tensor})
                except Exception as exc:
                    self.batch_reason = str(exc)
                    if tail:
                        # Retry the same images via the original path once.
                        self._tail_plans[actual] = None
                        continue
                    self.batch_session = None
                    if self.batch_backend == "TensorRT":
                        self._tail_plans.clear()
                        self.trt_enabled = False
                        self.batch_precision = "fp32"
                    elif size == 1:
                        self._single_rgb_path = None
                        self._try_single_plan = False
                    elif getattr(self, "_batch_paths", None):
                        self._reduce_batch()
                    else:
                        self.batch_size = 1
                    self.batch_backend = "single"
                    continue
                if self.batch_calls:
                    self.prepare_seconds += prepared - start
                    self.run_seconds += time.perf_counter() - prepared
                self.batch_calls += 1
                self.batch_frames += len(chunk)
                self.batch_slots = getattr(self, "batch_slots", 0) + actual
                if not tail and size > 1 and self.batch_backend == "DirectML" and getattr(self, "_batch_paths", None):
                    # Ignore startup and isolated driver spikes. Retire a sluggish
                    # shape for this session without sacrificing FP32 or resolution.
                    # Two in-flight stages should fit the 100 ms camera budget.
                    budget_ms = 50 if size >= 8 else 120
                    self._slow_batches = self._slow_batches + 1 if (time.perf_counter() - prepared) * 1000 > budget_ms else 0
                    if self._slow_batches >= 8:
                        self.batch_reason = f"DirectML ×{size} > {budget_ms} ms"
                        self._reduce_batch()
                for slot, frame in enumerate(chunk):
                    yield frame, geometry[slot], outputs, slot
                index += len(chunk)
            else:
                frame = frames[index]
                tensor, scale, left, top = self._prepare_input(frame, self.imgsz)
                yield frame, (scale, left, top), self._run({self.input_name: tensor}), 0
                index += 1

    def predict(self, source: np.ndarray | list[np.ndarray], **kwargs: Any) -> list[Any]:
        frames = [source] if isinstance(source, np.ndarray) else source
        conf_threshold = float(kwargs.get("conf", 0.25))
        max_det = max(0, int(kwargs.get("max_det", 300)))
        classes = kwargs.get("classes")
        class_ids = None if classes is None else np.asarray(classes, dtype=np.int64).ravel()
        results = []
        for frame, geometry, outputs, slot in self._forward(frames):
            scale, left, top = geometry
            pred = np.asarray(outputs[0])[slot]
            scores = pred[:, 4]
            keep = scores >= conf_threshold
            if class_ids is not None:
                labels = pred[:, 5]
                keep &= labels == class_ids[0] if class_ids.size == 1 else np.isin(labels, class_ids)
            inds = np.flatnonzero(keep)
            if max_det and len(inds) > 1:
                inds = inds[np.argsort(scores[inds])[::-1]]
            inds = inds[:max_det]
            rows = pred[inds]
            # Advanced indexing already copied these rows. All box views can
            # safely share them without retaining the full inference output.
            boxes = rows[:, :4]
            if len(boxes):
                xs, ys = boxes[:, ::2], boxes[:, 1::2]
                xs -= left
                ys -= top
                boxes /= scale
                np.clip(xs, 0, frame.shape[1], out=xs)
                np.clip(ys, 0, frame.shape[0], out=ys)
            box_obj = SimpleNamespace(
                xyxy=boxes, conf=rows[:, 4], cls=rows[:, 5], data=rows[:, :6],
            )
            mask_obj = None
            if self.task == "segment":
                mask_obj = _MaskProjection(rows, outputs[1][slot], geometry, frame.shape[:2],
                                           kwargs.get("compact_masks", False), self.imgsz)
            results.append(
                SimpleNamespace(boxes=box_obj, masks=mask_obj, names=self.names, orig_shape=frame.shape[:2])
            )
        return results
