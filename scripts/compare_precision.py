"""Compare a TensorRT FP32 baseline plan with a candidate precision plan."""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.onnx_engine import _MaskProjection
from utils.trt_batch import LeanBatch  # noqa: E402


SIDE = 640
BATCH = 8
MAX_DET = 300


def load_frames() -> list[tuple[str, np.ndarray]]:
    samples: list[tuple[str, np.ndarray]] = []
    bus_candidates = [
        ROOT / ".venv/Lib/site-packages/ultralytics/assets/bus.jpg",
        ROOT / ".venv-train/Lib/site-packages/ultralytics/assets/bus.jpg",
        ROOT / ".venv-build/Lib/site-packages/ultralytics/assets/bus.jpg",
    ]
    for path in bus_candidates:
        frame = cv2.imread(str(path))
        if frame is not None:
            samples.append(("bus.jpg", frame))
            break
    for path in (ROOT / "docs/kamera-z-maska.png", ROOT / "build/camera-h264.mp4"):
        if path.suffix.lower() == ".mp4":
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                continue
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            indices = np.linspace(0, max(0, count - 1), min(8, max(1, count)), dtype=int)
            for index in indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = capture.read()
                if ok and frame is not None:
                    samples.append((f"camera-h264[{index}]", frame))
            capture.release()
        else:
            frame = cv2.imread(str(path))
            if frame is not None:
                samples.append((path.name, frame))
    if not samples:
        raise FileNotFoundError("No comparison frames found; expected local bus.jpg, docs image, or camera clip")
    return samples


def prepare(frames: list[np.ndarray]) -> tuple[np.ndarray, list[tuple[float, int, int]]]:
    batch = np.full((BATCH, SIDE, SIDE, 3), 114, dtype=np.uint8)
    geometry = []
    for i, frame in enumerate(frames):
        h, w = frame.shape[:2]
        scale = min(SIDE / w, SIDE / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        left, top = (SIDE - nw) // 2, (SIDE - nh) // 2
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        cv2.cvtColor(resized, cv2.COLOR_BGR2RGB, dst=batch[i, top : top + nh, left : left + nw])
        geometry.append((scale, left, top))
    return batch, geometry


def detections(outputs: list[np.ndarray], slot: int, geometry, frame_shape, detection_only: bool):
    scale, left, top = geometry
    raw = np.asarray(outputs[0])[slot]
    rows = raw[:MAX_DET]
    h, w = frame_shape[:2]
    boxes = rows[:, :4].astype(np.float32, copy=True)
    boxes[:, (0, 2)] = np.clip((boxes[:, (0, 2)] - left) / scale, 0, w)
    boxes[:, (1, 3)] = np.clip((boxes[:, (1, 3)] - top) / scale, 0, h)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]) & (rows[:, 4] >= 0.27) & (rows[:, 5] == 0)
    indices = np.flatnonzero(valid)
    return [(int(i), boxes[i], float(rows[i, 4]), int(rows[i, 5]), rows[i]) for i in indices], (
        None if detection_only else outputs[1][slot]
    )


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def match_detections(reference, candidate):
    pairs = []
    used = set()
    for ref in reference:
        options = [(iou(ref[1], cand[1]), j, cand) for j, cand in enumerate(candidate)
                   if j not in used and cand[3] == ref[3]]
        if options:
            overlap, j, cand = max(options, key=lambda x: x[0])
            if overlap >= 0.5:
                used.add(j)
                pairs.append((ref, cand, overlap))
    return pairs


def mask_on_roi(detection, proto, frame_shape, geometry, roi):
    """Project a detection mask onto a shared clipped source-frame ROI."""
    h, w = frame_shape[:2]
    ix1, iy1, ix2, iy2 = roi
    mask = _MaskProjection(detection[4][None, :], proto, geometry, (h, w), True).data[0]
    resized_roi = cv2.resize(mask.view(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)[iy1:iy2, ix1:ix2]
    box = detection[1]
    yy, xx = np.ogrid[iy1:iy2, ix1:ix2]
    inside = (xx >= box[0]) & (xx < box[2]) & (yy >= box[1]) & (yy < box[3])
    return resized_roi & inside


def run_plan(path: Path, shapes: list[tuple[int, ...]], inputs: list[np.ndarray], warmup: int):
    engine = LeanBatch(path.read_bytes(), BATCH, shapes)
    for _ in range(warmup):
        for tensor in inputs:
            engine.run(tensor)
    outputs = []
    timings = []
    for tensor in inputs * 20:
        start = time.perf_counter()
        out = engine.run(tensor)
        timings.append((time.perf_counter() - start) * 1000)
        if len(outputs) < len(inputs):
            outputs.append(out)
    return outputs, timings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="FP32 TensorRT plan")
    parser.add_argument("candidate", type=Path, help="FP16/BF16 candidate TensorRT plan")
    parser.add_argument("--detection-only", action="store_true", help="Use detection output without mask prototypes")
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    for plan in (args.baseline, args.candidate):
        if not plan.is_file():
            parser.error(f"plan does not exist: {plan}")
    lean = ROOT / "build/trtlean"
    sys.path.insert(0, str(lean))
    dll_dirs = [os.add_dll_directory(str(lean / d)) for d in
                ("tensorrt_lean_libs", "nvidia/cuda_runtime/bin")]
    frames = load_frames()
    batches = []
    for start in range(0, len(frames), BATCH):
        group = [frame for _, frame in frames[start : start + BATCH]]
        if len(group) < BATCH:
            group += [group[-1]] * (BATCH - len(group))
        batches.append(prepare(group))
    output_shapes = [(BATCH, MAX_DET, 6 if args.detection_only else 38)]
    if not args.detection_only:
        output_shapes.append((BATCH, 32, 160, 160))
    tensors = [prepared[0] for prepared in batches]
    baseline_outputs, baseline_ms = run_plan(args.baseline, output_shapes, tensors, args.warmup)
    candidate_outputs, candidate_ms = run_plan(args.candidate, output_shapes, tensors, args.warmup)
    print(f"frames={len(frames)} detection_only={args.detection_only}")
    print(f"latency_ms/batch baseline median={statistics.median(baseline_ms):.3f} "
          f"candidate median={statistics.median(candidate_ms):.3f}")
    for batch_idx, (_, geometry) in enumerate(batches):
        for slot in range(min(BATCH, len(frames) - batch_idx * BATCH)):
            shape = frames[batch_idx * BATCH + slot][1].shape
            ref, _ = detections(baseline_outputs[batch_idx], slot, geometry[slot], shape, args.detection_only)
            cand, _ = detections(candidate_outputs[batch_idx], slot, geometry[slot], shape, args.detection_only)
            pairs = match_detections(ref, cand)
            conf_delta = [abs(a[2] - b[2]) for a, b, _ in pairs]
            overlap = [v for _, _, v in pairs]
            mask_ious = []
            if not args.detection_only:
                base_proto = baseline_outputs[batch_idx][1][slot]
                cand_proto = candidate_outputs[batch_idx][1][slot]
                for a, b, _ in pairs:
                    x1 = max(0, int(np.floor(min(a[1][0], b[1][0]))))
                    y1 = max(0, int(np.floor(min(a[1][1], b[1][1]))))
                    x2 = min(shape[1], int(np.ceil(max(a[1][2], b[1][2]))))
                    y2 = min(shape[0], int(np.ceil(max(a[1][3], b[1][3]))))
                    roi = (x1, y1, x2, y2)
                    if x2 > x1 and y2 > y1:
                        m1 = mask_on_roi(a, base_proto, shape, geometry[slot], roi)
                        m2 = mask_on_roi(b, cand_proto, shape, geometry[slot], roi)
                        mask_ious.append(np.count_nonzero(m1 & m2) / max(1, np.count_nonzero(m1 | m2)))
            name = frames[batch_idx * BATCH + slot][0]
            summary = (f"{name}: detections={len(ref)}/{len(cand)} matched_iou50={len(pairs)} "
                       f"mean_box_iou={statistics.mean(overlap):.4f}" if overlap else
                       f"{name}: detections={len(ref)}/{len(cand)} matched_iou50=0")
            if mask_ious:
                summary += f" mean_mask_roi_iou={statistics.mean(mask_ious):.4f}"
            print(summary)
            if conf_delta:
                print(f"  mean_abs_conf_delta={statistics.mean(conf_delta):.6f}")


if __name__ == "__main__":
    main()
