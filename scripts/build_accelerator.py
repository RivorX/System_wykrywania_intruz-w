"""Compile a pair of trusted TensorRT engines on the destination NVIDIA GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_native():
    folder = ROOT / "scripts/monitor"
    subprocess.run(["g++", "-std=c++17", "-O3", "-ffp-contract=off", "-static", "-shared",
                    str(folder / "uniform_kernel.cpp"), "-o", str(folder / "uniform_kernel.dll")], check=True)


def build_engines(precision="fp16", output=None, *, small_batches=False):
    folder = ROOT / "build/trt"
    sys.path.insert(0, str(folder))
    handles = [os.add_dll_directory(str(folder / d)) for d in ("tensorrt_libs", "nvidia/cuda_runtime/bin")]
    import tensorrt_bindings as trt

    output = output or ROOT / ("build/extra-plans" if small_batches else "build/accelerator")
    output.mkdir(parents=True, exist_ok=True)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    manifest = {}
    variants = [("n", 8)]
    if small_batches:
        precision = "fp32"
        variants = [("n", 1), ("n", 2), ("n", 4), ("s", 1)]
        if (ROOT / "models/base/yolo26m.b1.fp32.onnx").is_file():
            variants.append(("m", 1))
    for stem, batch in ((f"yolo26{size}{suffix}", n) for size, n in variants for suffix in ("-seg", "")):
        base = ROOT / "models/base" / f"{stem}.onnx"
        model = base.with_suffix(f".b{batch}.fp32.onnx")
        print(f"Building {model.name} ({precision})", flush=True)
        net = builder.create_network(0)
        parser = trt.OnnxParser(net, logger)
        if not parser.parse_from_file(str(model)):
            raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
        config = builder.create_builder_config()
        config.builder_optimization_level = 2
        config.set_flag(trt.BuilderFlag.VERSION_COMPATIBLE)
        config.set_flag(trt.BuilderFlag.EXCLUDE_LEAN_RUNTIME)
        config.clear_flag(trt.BuilderFlag.TF32)
        if precision != "fp32":
            # Keep uint8 RGB inputs and FP32 output tensors. TensorRT may keep
            # layers in FP32 where lower precision is unavailable or slower.
            config.set_flag(getattr(trt.BuilderFlag, precision.upper()))
        if precision == "bf16":
            # The prototype upsampler has no BF16 deconvolution tactic in
            # TensorRT 10.16 on this target. Keep that layer in FP32.
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            for index in range(net.num_layers):
                layer = net.get_layer(index)
                if layer.type == trt.LayerType.DECONVOLUTION:
                    layer.precision = trt.float32
                    layer.set_output_type(0, trt.float32)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024**3)
        engine = builder.build_serialized_network(net, config)
        if engine is None:
            raise RuntimeError(f"Failed to build {model}")
        plan = output / f"{stem}.b{batch}.{precision}.plan"
        plan.write_bytes(bytes(engine))
        manifest[plan.name] = {"model": digest(base), "engine": digest(plan)}
    (output / "plans.json").write_text(json.dumps(manifest, indent=2), "utf8")
    for handle in handles:
        handle.close()


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--native-only", action="store_true")
    options.add_argument("--small-batches", action="store_true",
                         help="Build optional FP32 plans for single images and groups of 2/4")
    options.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp16")
    options.add_argument("--output", type=Path)
    args = options.parse_args()
    if not args.small_batches or args.native_only:
        build_native()
    if not args.native_only:
        build_engines(args.precision, args.output, small_batches=args.small_batches)
