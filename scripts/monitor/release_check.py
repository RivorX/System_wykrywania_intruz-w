"""Exercise a packaged application in a disposable profile, without physical cameras."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np

from utils.config_utils import resolve_path


def _video(directory, frame, h264):
    if h264:
        import av

        path = directory / "probe.mp4"
        with av.open(str(path), "w") as video:
            stream = video.add_stream("libx264", rate=10)
            stream.width, stream.height = 320, 240
            stream.pix_fmt = "yuv420p"
            for _ in range(12):
                video.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="bgr24")))
            video.mux(stream.encode())
    else:
        path = directory / "probe.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
        try:
            if not writer.isOpened():
                raise RuntimeError("Missing video encoder")
            for _ in range(12):
                writer.write(frame)
        finally:
            writer.release()
    return path


def _models(window, frame, check_pack, require_batch):
    for mode in ("night", "day"):
        result = window._predict_batch_for_mode([frame], mode)[0]
        if (result.masks is not None) != (mode == "day"):
            raise RuntimeError(f"Incorrect model for {mode}")
        window._extract_mode_detections("probe", None, result, frame, mode)
    if require_batch:
        from monitor.native_uniform import _load

        if _load() is None:
            raise RuntimeError("Missing native mask kernel")
        extra_plans = resolve_path("models").parent / "build/extra-plans/plans.json"
        sizes = (1, 2, 4, 8) if extra_plans.is_file() else (8,)
        for model in (window.model, window.day_seg_model):
            for size in sizes:
                model.configure_batch(size)
                for _ in range(3):
                    predictions = model.predict([frame] * size, classes=[0], compact_masks=True)
                if (len(predictions) != size or model.batch_backend != "TensorRT"
                        or model.batch_size != size or (size < 8 and model.batch_precision != "fp32")):
                    raise RuntimeError(f"GPU batch {size} unavailable: {model.batch_reason}")
    pack_gpu = True
    if check_pack:
        base = Path(sys.executable).parent if getattr(sys, "frozen", False) else resolve_path("models").parent
        for size in ("s", "m"):
            directory = base / "models/base"
            latency, provider = window._measure_model_pair_latency(
                directory / f"yolo26{size}.onnx", directory / f"yolo26{size}-seg.onnx"
            )
            if latency <= 0:
                raise RuntimeError("Missing latency reading")
            pack_gpu &= provider == "DmlExecutionProvider"
    return pack_gpu


def _exercise(app, window, directory, check_pack, video_gpu, require_batch):
    window.show()
    app.processEvents()
    if window.sources or not window.day_seg_model or not window.model:
        raise RuntimeError("Expected an isolated profile and two ONNX models")
    for index, button in enumerate(window.main_navigation_buttons):
        button.click()
        app.processEvents()
        if window.main_tabs.currentIndex() != index or not window.main_tabs.currentWidget().isVisible():
            raise RuntimeError(f"Navigation failed at page {index}")
    window.monitor_jump.click()
    app.processEvents()
    if not window.live_placeholder.isVisible():
        raise RuntimeError("Cannot return to the live view")
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    pack_gpu = _models(window, frame, check_pack, require_batch)
    path = _video(directory, frame, video_gpu)
    window._add_source("video", str(path), "probe")
    window.monitor_button.click()
    deadline = time.monotonic() + 10
    while not window.runtimes["probe"].last_infer_ts:
        if time.monotonic() >= deadline:
            raise RuntimeError("Video pipeline did not deliver a prediction")
        app.processEvents()
        time.sleep(0.01)
    capture = window.runtimes["probe"].capture
    if video_gpu and (window._capture_service is None or not capture.get(cv2.CAP_PROP_HW_ACCELERATION)):
        raise RuntimeError("H.264 hardware capture worker unavailable")
    window.monitor_button.click()
    return pack_gpu and all(
        m.provider == "DmlExecutionProvider" for m in (window.model, window.day_seg_model)
    )


def verify(app, window_type, check_pack, video_gpu, require_batch):
    old_profile = os.environ.get("INTRUSION_DATA_DIR")
    with TemporaryDirectory(prefix="intrusion-check-") as directory:
        os.environ["INTRUSION_DATA_DIR"] = directory
        try:
            window = window_type("config/inference.yaml")
            try:
                gpu = _exercise(app, window, Path(directory), check_pack, video_gpu, require_batch)
            finally:
                window.close()
            if not window.app_config_path.is_file() or not window.sources_settings_path.is_file():
                raise RuntimeError("Settings were not saved")
            if any(name in sys.modules for name in ("torch", "ultralytics")):
                raise RuntimeError("Training dependencies loaded")
            return gpu
        finally:
            if old_profile is None:
                os.environ.pop("INTRUSION_DATA_DIR", None)
            else:
                os.environ["INTRUSION_DATA_DIR"] = old_profile
