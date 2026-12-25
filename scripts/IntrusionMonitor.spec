# PyInstaller runs this file with SPECPATH set to its containing directory.
import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules, collect_delvewheel_libs_directory

root = Path(SPECPATH).parent
assets = ["config/inference.yaml", "models/base/yolo26n.onnx", "models/base/yolo26n-seg.onnx"]
assets += [f"models/base/yolo26s{suffix}.onnx" for suffix in ("", "-seg")]
assets += [f"models/base/yolo26n{suffix}-512.onnx" for suffix in ("", "-seg")]
av_data, av_binaries = collect_delvewheel_libs_directory("av")
accelerated = os.environ.get("MONITOR_TRT", "")
lean = root / "build/trtlean"
if accelerated and not (root / "build/accelerator/plans.json").is_file():
    raise RuntimeError("TensorRT was selected without build/accelerator/plans.json.")
extra_paths = []
native_mask = root / "scripts/monitor/uniform_kernel.dll"
if native_mask.is_file():
    av_binaries.append((str(native_mask), "monitor"))
for stem in ("yolo26n", "yolo26n-seg", "yolo26s", "yolo26s-seg"):
    single = f"models/base/{stem}.b1.fp32.onnx"
    if (root / single).is_file():
        assets.append(single)
for stem in ("yolo26n", "yolo26n-seg", "yolo26n-512", "yolo26n-seg-512"):
    for n in (2, 4, 8):
        if "512" in stem and n == 8:
            continue
        item = f"models/base/{stem}.b{n}.fp32.onnx"
        if (accelerated and n == 8) or (root / item).is_file():
            assets.append(item)
if accelerated:
    extra_paths.append(str(lean))
    av_binaries += [
        (str(lean / "tensorrt_lean_libs/nvinfer_lean_10.dll"), "."),
        (str(lean / "nvidia/cuda_runtime/bin/cudart64_12.dll"), "."),
    ]
    assets.append("build/accelerator/plans.json")
    if (root / "build/extra-plans/plans.json").is_file():
        assets.append("build/extra-plans/plans.json")
    for stem in ("yolo26n", "yolo26n-seg"):
        assets.append(f"build/accelerator/{stem}.b8.{accelerated}.plan")

def asset_source(item):
    if os.environ.get("MONITOR_SHARED") == "1" and item.startswith("models/base/") and "-512" in item:
        return root / "build/shared-models" / Path(item).name
    return root / item

a = Analysis(
    [str(root / "scripts/inference_app.py")],
    pathex=extra_paths,
    hiddenimports=collect_submodules("av") + (["tensorrt_lean_bindings.tensorrt_lean"] if accelerated else []),
    binaries=av_binaries,
    datas=av_data + [(str(asset_source(item)), str(Path(item).parent)) for item in assets],
    excludes=["torch", "torchvision", "ultralytics", "onnx", "matplotlib", "pandas",
              "scipy", "sympy", "IPython", "pytest", "tkinter", "PyQt6.QtNetwork"],
)
# Qt ships older MSVC DLLs. Its runtime hook loads them before ONNX Runtime,
# which must use the current redistributable already collected at bundle root.
# Widgets use raster rendering. No PDF plugin or standalone ORT C API is used.
omit = {
    "pyqt6/qt6/bin/opengl32sw.dll",
    "pyqt6/qt6/bin/qt6pdf.dll",
    "pyqt6/qt6/plugins/imageformats/qpdf.dll",
    "onnxruntime/capi/onnxruntime.dll",
}
names = {name.lower() for name, *_ in a.binaries}
if not any(Path(name).name == "directml.dll" for name in names):
    raise RuntimeError("Install onnxruntime-directml in a clean build environment.")
for dll in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
    if dll not in names:
        raise RuntimeError(f"Missing current x64 VC runtime: {dll}")
    omit.add(f"pyqt6/qt6/bin/{dll}")
a.binaries = [row for row in a.binaries if Path(row[0]).as_posix().lower() not in omit]
# The application ships in Polish. Keep Polish Qt dialog translations and
# the built-in English fallback, avoiding unrelated locale catalogs.
a.datas = [row for row in a.datas if not (
    Path(row[0]).suffix == ".qm" and "PyQt6" in Path(row[0]).parts
    and not Path(row[0]).stem.endswith(("_pl", "_en")))]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name=os.environ.get("MONITOR_EXE", "IntrusionMonitor"), console=False, upx=False)
