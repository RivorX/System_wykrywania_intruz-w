"""Capture polished, isolated screenshots of the real Qt monitor UI.

Run with the project environment and ``QT_QPA_PLATFORM=offscreen``. The
capture profile lives in a temporary directory, never in the user's profile.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
import time
import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_ORT_DLL_DIR = ROOT / ".venv-build" / "Lib" / "site-packages" / "onnxruntime" / "capi"
if os.name == "nt" and _ORT_DLL_DIR.is_dir():
    os.add_dll_directory(str(_ORT_DLL_DIR))

from utils.config_utils import load_yaml, save_yaml  # noqa: E402
from inference_app import InferenceWindow  # noqa: E402
from PyQt6.QtCore import QTimer  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402
from PyQt6.QtGui import QFont, QFontDatabase  # noqa: E402


def capture(output: Path, warmup_seconds: float) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="monitor-screenshot-profile-") as profile:
        os.environ["INTRUSION_DATA_DIR"] = profile
        samples = (ROOT / env / "Lib/site-packages/ultralytics/assets/bus.jpg" for env in (".venv", ".venv-train"))
        image_path = next((p for p in samples if p.is_file()), ROOT / "docs/kamera-z-maska.png")
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read screenshot demo image: {image_path}")
        # A gentle vertical pan turns the clean pedestrian photo into a short
        # 16:9 sample clip without importing pre-baked annotations.
        height, width = image.shape[:2]
        crop_h = max(2, min(height, int(width * 9 / 16)))
        fallback = Path(profile) / "sample-camera.mp4"
        out_size = (1280, 720)
        writer = cv2.VideoWriter(str(fallback), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, out_size)
        if not writer.isOpened():
            raise RuntimeError(f"Could not create temporary demo video: {fallback}")
        base_y = max(0, min(height - crop_h, int(height * 0.34)))
        for frame_no in range(120):
            offset = int(18 * np.sin(frame_no * 2 * np.pi / 120))
            y = max(0, min(height - crop_h, base_y + offset))
            crop = image[y:y + crop_h, :]
            writer.write(cv2.resize(crop, out_size, interpolation=cv2.INTER_AREA))
        writer.release()
        video = fallback
        sources = [
            {"name": "Przystanek", "type": "video", "value": str(video), "enabled": True}
        ]
        save_yaml(Path(profile) / "logs" / "app" / "settings" / "sources.yaml", {"version": 1, "sources": sources})
        config = load_yaml(ROOT / "config" / "inference.yaml")
        config["security"]["mode"] = "day"
        config["uniform"].update(
            enabled=True,
            top_color="#D9C6A7",       # light coat on the left pedestrian
            bottom_color="#263449",    # dark blue trousers
            color_tolerance=55.0,
            min_mask_pixels=50,
        )
        config["model"]["day_segmentation"]["enabled"] = True
        config["inference"]["conf"] = max(float(config["inference"].get("conf", 0.27)), 0.5)
        config["runtime"]["window_title"] = "System monitoringu — prezentacja"
        config["events"].update(min_visible_seconds=1.5, cooldown_seconds=2.0, linger_seconds=1.0)
        config_path = Path(profile) / "capture.yaml"
        save_yaml(config_path, config)
        app = QApplication(["capture_screenshots"])
        app.setStyle("Fusion")
        # Qt's offscreen Windows plugin may discover no system fonts itself.
        font_file = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "segoeui.ttf"
        if font_file.is_file():
            QFontDatabase.addApplicationFont(str(font_file))
        app.setFont(QFont("Segoe UI", 10))
        window = InferenceWindow(str(config_path))
        window.resize(1600, 1000)
        window.show()
        app.processEvents()

        tabs = [
            ("preview", 0),
            ("sources", window.camera_tab_index),
            ("events", window.events_index),
            ("settings", window._settings_tab_index),
        ]
        index = 0

        def save_next() -> None:
            nonlocal index
            if index >= len(tabs):
                window.close()
                app.quit()
                return
            name, tab_index = tabs[index]
            index += 1
            if name == "events":
                # Close the app's active evidence clip so it is committed to
                # the archive before capturing the populated events screen.
                for source_name, runtime in window.runtimes.items():
                    window._finalize_event_clip(source_name, runtime, time.perf_counter())
                window._refresh_events_table()
                if window.events_table.rowCount() > 1:
                    window.events_table.selectRow(1)
            window.main_tabs.setCurrentIndex(tab_index)
            app.processEvents()
            # Render after a short layout settle; use Qt's own widget grab.
            QTimer.singleShot(800, lambda n=name: _save(n))

        def _save(name: str) -> None:
            if name == "sources" and window.source_table.rowCount():
                window.source_table.item(0, 2).setText("sample-camera.mp4")
            pixmap = window.grab()
            if pixmap.isNull() or not pixmap.save(str(output / f"{name}.png"), "PNG"):
                raise RuntimeError(f"Failed to capture {name} view")
            QTimer.singleShot(300, save_next)

        QTimer.singleShot(max(1000, int(warmup_seconds * 1000)), save_next)
        app.exec()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "screenshots")
    parser.add_argument("--warmup-seconds", type=float, default=24.0)
    args = parser.parse_args()
    capture(args.output.resolve(), args.warmup_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
