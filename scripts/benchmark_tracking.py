"""Deterministic microbenchmark for ``monitor.tracking.IoUTracker``.

Run from the repository root with ``python scripts/benchmark_tracking.py``.
Only NumPy and the Python standard library are required.
"""

from __future__ import annotations

import argparse
import importlib.util
from importlib.machinery import SourceFileLoader
import inspect
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from monitor.tracking import IoUTracker


POPULATIONS = (0, 1, 4, 16, 32)


def load_tracker(path: str | None) -> type:
    if path is None:
        return IoUTracker
    source = Path(path).resolve()
    spec = importlib.util.spec_from_loader(
        "tracking_benchmark_candidate", SourceFileLoader("tracking_benchmark_candidate", str(source))
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load tracker module from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    tracker_type = getattr(module, "IoUTracker", None)
    if tracker_type is None:
        raise ValueError(f"{source} does not define IoUTracker")
    return tracker_type


def detections_for_frame(frame: int, people: int) -> tuple[np.ndarray, list[int]]:
    """Make crossing trajectories with periodic full and partial occlusions."""
    rows: list[list[float]] = []
    truth: list[int] = []
    for person in range(people):
        # A bounded sinusoidal path gives the first pair repeated crossings
        # without frame-to-frame wraparound jumps. Remaining people move in
        # bounded lanes with distinct phases and amplitudes.
        if person < 2:
            direction = 1.0 if person == 0 else -1.0
            center_x = 360.0 + direction * 125.0 * np.cos(2.0 * np.pi * frame / 160.0)
            center_y = 160.0
        else:
            lane = person - 2
            center_x = 360.0 + (95.0 + 8.0 * (lane % 4)) * np.sin(
                2.0 * np.pi * frame / (127.0 + lane % 7 * 9.0) + lane * 0.63
            )
            center_y = 285.0 + (lane % 4) * 92.0 + 8.0 * np.sin(frame * 0.07 + lane)

        # Recurring missing detections model missed frames and short occlusions.
        if (frame + person * 7) % (37 + person % 5) in (0, 1, 2):
            continue
        # Staggered longer occlusions exercise track aging and re-association.
        if person % 6 == 3 and 118 + person <= frame < 122 + person:
            continue

        width, height = 40.0, 80.0
        y1, y2 = center_y - height / 2, center_y + height / 2
        # Partial occlusion narrows or vertically truncates the observed box.
        if (frame + person * 3) % 41 in (18, 19, 20):
            width = 25.0
        if (frame + person * 5) % 53 in (26, 27):
            if person % 2:
                y1 += 22.0
            else:
                y2 -= 22.0
        rows.append([center_x - width / 2, y1, center_x + width / 2, y2, 0.9, 0.0])
        truth.append(person)

    # Reverse alternate frames to avoid giving the tracker a stable detection
    # ordering that accidentally substitutes for association.
    if frame % 2:
        rows.reverse()
        truth.reverse()
    arr = np.asarray(rows, dtype=np.float32)
    if not rows:
        arr = np.empty((0, 6), dtype=np.float32)
    return arr, truth


def update_accepts_timestamp(tracker_type: type) -> bool:
    return "timestamp" in inspect.signature(tracker_type.update).parameters


def run_sequence(
    tracker_type: type, data: list[tuple[np.ndarray, list[int]]], people: int
) -> tuple[list[float], dict[str, int]]:
    tracker = tracker_type(iou_threshold=0.25, max_age=8)
    has_timestamp = update_accepts_timestamp(tracker_type)
    last_id: dict[int, int] = {}
    was_visible: dict[int, bool] = {}
    switches = 0
    fragments = 0
    detections = 0
    timings: list[float] = []
    for frame, (rows, truth_ids) in enumerate(data):
        started = time.perf_counter()
        if has_timestamp:
            output = tracker.update(rows, timestamp=frame / 10.0)
        else:
            output = tracker.update(rows)
        timings.append(time.perf_counter() - started)
        assert len(output) == len(rows), f"tracker dropped valid detections at frame {frame}"
        output_ids = [track_id for _, track_id in output]
        assert len(set(output_ids)) == len(output_ids), f"duplicate track IDs at frame {frame}"
        detections += len(output)
        for (_, track_id), person_id in zip(output, truth_ids):
            if person_id in last_id and last_id[person_id] != track_id:
                switches += 1
                if not was_visible.get(person_id, False):
                    fragments += 1
            last_id[person_id] = track_id
            was_visible[person_id] = True
        visible = set(truth_ids)
        for person_id in range(people):
            if person_id not in visible:
                was_visible[person_id] = False
    return timings, {"detections": detections, "id_switches": switches, "fragments": fragments}


def benchmark(tracker_type: type, frames: int, warmup: int, repeats: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for people in POPULATIONS:
        # Pre-generate immutable inputs outside all timed sections.
        data = [detections_for_frame(frame, people) for frame in range(frames)]
        for _ in range(warmup):
            run_sequence(tracker_type, data, people)
        durations: list[float] = []
        per_frame: list[float] = []
        metrics: dict[str, int] | None = None
        for _ in range(repeats):
            timings, metrics = run_sequence(tracker_type, data, people)
            per_frame.extend(timings)
            durations.append(sum(timings))
        assert metrics is not None
        result[str(people)] = {
            **metrics,
            "frames": frames,
            "mean_update_ms": round(statistics.mean(per_frame) * 1000, 4),
            "p50_update_ms": round(statistics.median(per_frame) * 1000, 4),
            "fps": round(frames * repeats / sum(durations), 2),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=300, help="frames per population (default: 300)")
    parser.add_argument("--warmup", type=int, default=1, help="untimed runs per population (default: 1)")
    parser.add_argument("--repeats", type=int, default=3, help="timed repetitions (default: 3)")
    parser.add_argument("--baseline", help="optional path to another tracking.py for comparison")
    args = parser.parse_args()
    if args.frames < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("frames and repeats must be positive; warmup cannot be negative")

    report: dict[str, Any] = {
        "configuration": {"frames": args.frames, "warmup": args.warmup, "repeats": args.repeats,
                          "populations": list(POPULATIONS)},
        "current": benchmark(IoUTracker, args.frames, args.warmup, args.repeats),
    }
    if args.baseline:
        report["baseline"] = benchmark(load_tracker(args.baseline), args.frames, args.warmup, args.repeats)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
