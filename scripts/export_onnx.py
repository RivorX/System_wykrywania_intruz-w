"""Export local Ultralytics checkpoints as fixed 640x640 YOLO26 ONNX models."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", help="Local .pt checkpoint paths")
    parser.add_argument("--imgsz", type=int, choices=[640], default=640, help="YOLO26 adapter requires 640")
    args = parser.parse_args()
    for model_path in args.models:
        path = Path(model_path)
        if not path.is_file():
            parser.error(f"checkpoint does not exist: {path}")
        YOLO(str(path)).export(
            format="onnx", imgsz=args.imgsz, batch=1, dynamic=False, nms=False, simplify=False
        )


if __name__ == "__main__":
    main()
