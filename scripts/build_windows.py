"""Build and smoke-test the standalone Windows monitor using the current interpreter."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "IntrusionMonitor"


def accelerator_precision(folder: Path) -> str:
    manifest = folder / "plans.json"
    if not manifest.is_file():
        return ""
    entries = json.loads(manifest.read_text("utf8"))
    for precision in ("fp16", "bf16", "fp32"):
        names = {f"yolo26{stem}.b8.{precision}.plan" for stem in ("n", "n-seg")}
        if set(entries) == names and all((folder / name).is_file() for name in names):
            return precision
    raise SystemExit("TensorRT requires a complete matching pair of plans. Rebuild the accelerator.")


def small_plan_files(root: Path) -> list[Path]:
    """Validate the entire optional pack before freezing its manifest."""
    directory = root / "build/extra-plans"
    manifest = directory / "plans.json"
    if not manifest.is_file():
        return []
    entries = json.loads(manifest.read_text("utf8"))
    required = {f"yolo26{size}{suffix}.b{batch}.fp32.plan"
                for size, batch in (("n", 1), ("n", 2), ("n", 4), ("s", 1))
                for suffix in ("", "-seg")}
    optional = {"yolo26m.b1.fp32.plan", "yolo26m-seg.b1.fp32.plan"}
    if set(entries) not in (required, required | optional):
        raise SystemExit("Incomplete FP32 accelerator pack. Rebuild with --small-batches.")
    paths = []
    for name, info in entries.items():
        plan = directory / name
        base = root / "models/base" / (name.split(".")[0] + ".onnx")
        for path, key in ((base, "model"), (plan, "engine")):
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != info[key]:
                raise SystemExit(f"Missing or stale accelerator asset: {path}")
        paths.append(plan)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, default=ROOT / "dist",
                        help="Output directory for the EXE, acceleration plans and optional models")
    parser.add_argument("--require-gpu", action="store_true", help="Require DirectML in the final EXE test")
    parser.add_argument(
        "--model-pack", action="store_true", help="Ship optional S and M pairs beside the compact EXE"
    )
    parser.add_argument("--require-video-gpu", action="store_true", help="Also test the H.264 hardware decoder")
    parser.add_argument("--accelerator", action="store_true", help="Require bundled TensorRT Lean plans")
    parser.add_argument("--share-weights", action="store_true", help="Deduplicate 512/640 weights with the export environment")
    args = parser.parse_args()
    dist = args.dist_dir.resolve()
    name = NAME
    accelerated = accelerator_precision(ROOT / "build/accelerator")
    plans = small_plan_files(ROOT) if accelerated else []
    if args.accelerator and not accelerated:
        raise SystemExit("--accelerator requires build/accelerator/plans.json and both plans.")
    if sys.platform != "win32":
        raise SystemExit("Build on Windows x64.")
    assets = ["config/inference.yaml"] + [
        f"models/base/yolo26{size}{suffix}{variant}.onnx"
        for size, variant in (("n", ""), ("n", "-512"), ("s", ""))
        for suffix in ("", "-seg")
    ]
    extra = (
        [Path("models/base") / f"yolo26{size}{suffix}.onnx" for size in ("s", "m") for suffix in ("", "-seg")]
        if args.model_pack
        else []
    )
    for item in [*assets, *extra]:
        if not (ROOT / item).is_file():
            raise SystemExit(f"Missing {item}. Export the ONNX pairs and run scripts/export_batch.py --compact.")
    if args.share_weights:
        exporter = ROOT / ".venv-train/Scripts/python.exe"
        if not exporter.is_file():
            exporter = ROOT / ".venv/Scripts/python.exe"
        subprocess.run([exporter, "scripts/pack_models.py", "build/shared-models"],
                       cwd=ROOT, check=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--distpath",
            str(dist),
            "--log-level",
            "WARN",
            "scripts/IntrusionMonitor.spec",
        ],
        cwd=ROOT,
        env={**os.environ, "MONITOR_EXE": name, "MONITOR_TRT": accelerated,
             "MONITOR_SHARED": str(int(args.share_weights))},
        check=True,
    )
    exe = dist / f"{name}.exe"
    for plan in plans:
        target = exe.parent / "accelerator" / plan.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(plan, target)
    for item in extra:
        target = exe.parent / item
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / item, target)
        single = (ROOT / item).with_suffix(".b1.fp32.onnx")
        if single.is_file():
            shutil.copyfile(single, target.with_name(single.name))
    with tempfile.TemporaryDirectory() as workdir:
        smoke = [str(exe), "--self-test"]
        if args.require_gpu:
            smoke.append("--require-gpu")
        if accelerated:
            smoke.append("--require-batch")
        if args.require_video_gpu:
            smoke.append("--require-video-gpu")
        if extra:
            smoke.append("--check-model-pack")
        subprocess.run(smoke, cwd=workdir, check=True, timeout=180)
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    exe.with_suffix(".exe.sha256").write_text(f"{digest}  {exe.name}\n", encoding="ascii")
    print(f"Verified {exe} ({exe.stat().st_size / 2**20:.1f} MiB) SHA256 {digest}")


if __name__ == "__main__":
    main()
