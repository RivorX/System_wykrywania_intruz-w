"""Pure selection policy for measured ONNX model-pair latency."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


MODEL_SIZES = ("n", "s", "m")


def quality_signal(runtimes, delivered, configured_fps):
    """Distinguish compute starvation from a decoder or camera running slowly.

    A source without enough new frames cannot be fixed by reducing inference
    resolution. It should not force all healthy cameras onto the smaller model.
    """
    target = float(configured_fps or 10)
    floor = target * 0.90 if configured_fps else 10.0
    recovery = target * 0.98 if configured_fps else 11.5
    healthy = False
    marginal = False
    for name, rt in runtimes.items():
        if rt.infer_fps <= 0 or not rt.source.get("enabled", True):
            continue
        available = delivered.get(name, rt.source_fps)
        if available and available < floor and rt.infer_fps >= available * 0.85:
            continue
        if rt.source_fps and rt.source_fps < floor:
            continue
        if rt.infer_fps < floor:
            return -1
        if rt.infer_fps < recovery:
            marginal = True
        healthy = True
    return int(healthy and not marginal)


def choose_model_size(
    pair_latency_ms: Mapping[str, float],
    *,
    enabled_source_count: int,
    target_fps_per_source: float,
    available_sizes: Sequence[str] = MODEL_SIZES,
) -> str | None:
    """Choose the largest model fitting the shared per-frame compute budget.

    Latency is the slower of the measured detector and segmenter times. If no pair meets the budget, choose the fastest available pair.
    """
    sizes = [size for size in MODEL_SIZES if size in available_sizes and size in pair_latency_ms]
    if not sizes:
        return None
    source_count = max(1, int(enabled_source_count))
    fps = max(0.1, float(target_fps_per_source))
    # Leave room for image preparation, queueing, and tracking around inference.
    budget_ms = 0.75 * 1000.0 / (source_count * fps)
    valid = [size for size in sizes if 0 < float(pair_latency_ms[size]) <= budget_ms]
    return valid[-1] if valid else min(sizes, key=lambda size: float(pair_latency_ms[size]))
