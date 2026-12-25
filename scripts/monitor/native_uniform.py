"""Checked bridge for the optional Windows clothing classifier."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np
from monitor.uniform_color import _highlight_limits, _hsv_ranges, _noise_limit, summarize_region
from monitor.outlines import silhouette


@lru_cache(maxsize=1)
def _load():
    try:
        lib = ct.CDLL(str(Path(__file__).with_name("uniform_kernel.dll")))
        version = lib.uniform_kernel_abi_version
        version.argtypes = []
        version.restype = ct.c_int
        if version() != 7:
            return None
        fn = lib.analyze
        p, i = ct.c_void_p, ct.c_int
        fn.argtypes = [p, i, i, p, i, i, i, i, i, p, p, i, p, ct.c_double, i, p, p, i, p, p]
        fn.restype = i
        return fn
    except (OSError, AttributeError):
        return None


@lru_cache(maxsize=64)
def _intervals(top, bottom, tolerance):
    ranges = []
    for color in (top, bottom):
        limits = _hsv_ranges(color, tolerance)
        for lower, upper in (limits[0], limits[-1]):
            ranges.extend((*lower, *upper))
        ranges.append(_noise_limit(color, tolerance))
        ranges.extend(_highlight_limits(color, tolerance) or (256, 0, 0))
    return np.array(ranges, dtype=np.int32)


def classify(frame, projection, indices, detections, top, bottom, tolerance, fraction, minimum):
    proto = getattr(projection, "proto", None)
    if (proto is None or not projection.compact or indices is None or not detections
            or len(indices) != len(detections) or not frame.flags.c_contiguous
            or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3
            or proto.ndim != 3 or proto.shape[0] != 32 or proto.shape[1] != proto.shape[2]
            or proto.shape[1] not in (128, 160) or proto.dtype != np.float32
            or not proto.flags.c_contiguous or projection.rows.shape[1:] != (38,)
            or indices.min() < 0 or indices.max() >= len(projection.rows)):
        return None
    scale, left, pad = projection.geometry
    h, w = frame.shape[:2]
    mw, mh = max(1, round(w * scale)), max(1, round(h * scale))
    if (len(detections) > 300 or min(left, pad) < 0
            or max(left + mw, pad + mh) > proto.shape[1] * 4
            or any(v % 4 for v in (left, pad, mw, mh))):
        return None
    fn = _load()
    if fn is None:
        return None
    coeff = np.ascontiguousarray(projection.rows[indices, 6:], dtype=np.float32)
    boxes = np.array([(d.x1, d.y1, d.x2, d.y2) for d in detections], dtype=np.int32)
    ranges = _intervals(top, bottom, tolerance)
    # ABI 7 returns validity, the observed absolute mask span, and two sets
    # of 10 counters. Use 64-bit sums even for very large frames.
    out = np.zeros((len(boxes), 23), np.int64)
    references = np.array([d.uniform_reference or (-1, -1) for d in detections], dtype=np.int32)
    if references.shape != (len(boxes), 2):
        return None
    proto_size = int(proto.shape[1])
    # The kernel writes the same compact crops used for classification, packed
    # consecutively. Allow for floor/ceil at both ends of each crop.
    bounds = [(max(0, d.x1), max(0, d.y1), min(w, d.x2), min(h, d.y2)) for d in detections]
    capacity = sum((max(0, r-x)*mw//w + 2) * (max(0, b-y)*mh//h + 2)
                   for x, y, r, b in bounds)
    pixels = np.empty(capacity, np.uint8)
    shapes = np.zeros((len(boxes), 2), np.int32)
    ok = fn(frame.ctypes.data, w, h, proto.ctypes.data, proto_size, left // 4, pad // 4, mw // 4, mh // 4,
            coeff.ctypes.data, boxes.ctypes.data, len(boxes), ranges.ctypes.data,
            fraction, minimum, out.ctypes.data, pixels.ctypes.data, capacity, shapes.ctypes.data,
            references.ctypes.data)
    if not ok:
        return None
    offset = 0
    results = []
    for detection, box, (height, width), row in zip(detections, bounds, shapes.tolist(), out.tolist()):
        end = offset + height * width
        detection.outline = silhouette(pixels[offset:end].reshape(height, width), box,
                                       frame.shape, proto_size * 4)
        offset = end
        detection.uniform_span = (row[1], row[2]) if row[0] else None
        reference = detection.uniform_reference
        detection.uniform_partial = bool(
            row[0] and reference is not None and 0 <= reference[0] < reference[1] <= h
            and (row[2] - row[1]) * 100 < (reference[1] - reference[0]) * 84
        )
        results.append((
            bool(row[0]),
            summarize_region(row[3:6], row[6:9], row[9:12], minimum, highlights=row[12]),
            summarize_region(row[13:16], row[16:19], row[19:22], minimum, highlights=row[22]),
        ))
    return results
