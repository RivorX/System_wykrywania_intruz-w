"""Color and spatial evidence shared by OpenCV and the native mask kernel."""
from functools import lru_cache
from typing import NamedTuple

import cv2
import numpy as np


class RegionEvidence(NamedTuple):
    match: bool | None = None
    support: float | None = None
    count: int = 0
    mean_bgr: tuple[float, float, float] | None = None


@lru_cache(maxsize=64)
def _hsv_ranges(target_bgr: tuple[int, int, int], tolerance: float):
    """Build inclusive OpenCV intervals once per setting, including red wrap."""
    target = np.asarray(target_bgr, dtype=np.uint8).reshape((1, 1, 3))
    hue, sat, val = map(int, cv2.cvtColor(target, cv2.COLOR_BGR2HSV).reshape(3))
    t = min(100.0, max(0.0, float(tolerance)))
    # Exposure changes scale intensity. An absolute +/-128 allowance used to
    # let dark navy pass as a bright blue shirt and vice versa.
    low = max(0, round(val * max(.32, .76 - .0055 * t)) - 4)
    high = min(255, round(val * (1.24 + .007 * t)) + 9)
    if sat <= 28 or val < 16:
        # Saturation is unstable near black. Limit absolute brightness there,
        # and keep white distinct from middle grey even at high tolerance.
        if val <= 55:
            high = max(high, round(24 + .52 * t))
        elif val >= 180:
            low = max(low, round(val * max(.60, .87 - .0035 * t)))
        else:
            low = max(low, val - round(30 + .55 * t))
        max_sat = min(100, max(35, (0 if val < 16 else sat) + 14) + round(.4 * t))
        neutral = ((0, 0, low), (179, max_sat, high))
        if low < 16:
            # At the noise floor even a one-level channel difference can
            # produce 100% saturation. Never extend this exception to navy.
            return (neutral, ((0, 0, low), (179, 255, 15)))
        return (neutral,)

    radius = min(19, round(4 + .16 * t))
    ds = round(42 + .82 * t)
    # Hue alone is meaningless for nearly black or desaturated pixels.
    low = max(min(18, val), low)
    min_sat = max(min(40, sat), sat - ds)
    max_sat = min(255, sat + ds)
    intervals = [(max(0, hue - radius), min(179, hue + radius))]
    if hue < radius:
        intervals.append((180 + hue - radius, 179))
    elif hue + radius >= 180:
        intervals.append((0, hue + radius - 180))
    return tuple(((lo, min_sat, low), (hi, max_sat, high)) for lo, hi in intervals)


def _noise_limit(target_bgr, tolerance: float) -> int:
    """Maximum correction per channel on dark fabric, in 8-bit levels."""
    return round(8 + .1 * min(100, max(0, tolerance))) if max(target_bgr) <= 80 else 0


@lru_cache(maxsize=64)
def _highlight_limits(target_bgr, tolerance: float):
    """Near-clipped fabric may lose saturation but must keep the same hue."""
    high = _hsv_ranges(target_bgr, tolerance)[0][1][2]
    value = max(target_bgr)
    if value < 60 or high == 255 or tolerance < 30:
        return None
    saturation = round(255 * (value - min(target_bgr)) / value)
    if saturation < 75:
        return None
    return max(235, high + 1), max(40, saturation // 4), min(saturation, 180)


def _denoise_fabric(image: np.ndarray, mask: np.ndarray, limit: int) -> np.ndarray:
    # Match the native 3x3 box mean. Keep original pixels at mask boundaries
    # and sharp color transitions, including print, skin and background.
    if not limit or min(mask.shape) < 3:
        return image
    interior = cv2.erode(mask, None, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    smooth = cv2.blur(image, (3, 3))
    similar = cv2.inRange(cv2.absdiff(image, smooth), (0, 0, 0), (limit,) * 3)
    return cv2.copyTo(smooth, cv2.bitwise_and(interior, similar), image.copy())


def summarize_region(
    counts, hits, sums, minimum: int, min_support: float = .68, highlights: int = 0,
) -> RegionEvidence:
    """Three horizontal strips, matching pixel counts and BGR sums."""
    count = sum(counts)
    if count < minimum or min(counts) * 10 < count or not count:
        return RegionEvidence(count=count)
    good = sum(hits)
    # Give clipped highlights limited credit only if directly matched fabric
    # is already spread over the garment. They never influence its mean color.
    spread = sum(2 * hit >= size for hit, size in zip(hits, counts)) >= 2
    credit = min(highlights, count // 7) if spread and 2 * good >= count else 0
    ratio = (good + credit) / count
    threshold = min(.95, max(.5, float(min_support)))
    match = ratio >= threshold and spread
    mean = tuple(channel / good for channel in sums) if match else None
    return RegionEvidence(match, ratio, count, mean)


def distinct_garments(upper: RegionEvidence, lower: RegionEvidence, top, bottom) -> bool:
    """Check that the observed color change follows the configured direction.

    Use matched fabric only, excluding prints and background. A common color
    cast cancels out in the difference. Similar target colors need no contrast.
    """
    delta = [a - b for a, b in zip(top, bottom)]
    magnitude_sq = sum(d * d for d in delta)
    if magnitude_sq < 40 ** 2:
        return True
    observed = sum((a - b) * d for a, b, d in zip(upper.mean_bgr, lower.mean_bgr, delta))
    return observed >= .22 * magnitude_sq


def region_evidence(
    frame: np.ndarray,
    mask: np.ndarray,
    y_start: int,
    y_end: int,
    target_bgr: tuple[int, int, int],
    tolerance: float,
    *,
    center_band_fraction: float = 0.6,
    min_pixels: int = 180,
    min_support: float = 0.68,
) -> RegionEvidence:
    if (frame.ndim != 3 or frame.shape[2] < 3 or mask.ndim != 2
            or frame.shape[:2] != mask.shape or not mask.shape[1]):
        return RegionEvidence()
    y1 = max(0, min(mask.shape[0], int(y_start)))
    y2 = max(y1, min(mask.shape[0], int(y_end)))
    if y2 <= y1:
        return RegionEvidence()
    local = (mask[y1:y2] > 0).view(np.uint8)
    counts = cv2.reduce(local, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
    total = int(counts.sum())
    minimum = max(1, int(min_pixels))
    if total < minimum:
        return RegionEvidence(count=total)

    fraction = min(1.0, max(0.2, float(center_band_fraction)))
    left, right = 0, local.shape[1]
    if fraction < 0.999:
        cumulative = np.cumsum(counts)
        trim = (1 - fraction) * total * 0.5
        left = int(cumulative.searchsorted(trim))
        right = int(cumulative.searchsorted(total - trim)) + 1
        local = local[:, left:right]
    count = cv2.countNonZero(local)
    if count < minimum:
        return RegionEvidence(count=count)
    image = frame[y1:y2, left:right, :3]
    filtered = _denoise_fabric(image, local, _noise_limit(target_bgr, tolerance))
    hsv = cv2.cvtColor(filtered, cv2.COLOR_BGR2HSV)
    target = tuple(map(int, target_bgr))
    ranges = _hsv_ranges(target, tolerance)
    support = cv2.inRange(hsv, *ranges[0])
    if len(ranges) == 2:
        cv2.bitwise_or(support, cv2.inRange(hsv, *ranges[1]), dst=support)
    cv2.bitwise_and(support, local, dst=support)
    height = y2 - y1
    cuts = (0, height // 3, 2 * height // 3, height)
    bands = [slice(a, b) for a, b in zip(cuts, cuts[1:])]
    sizes = [cv2.countNonZero(local[band]) for band in bands]
    hits = [cv2.countNonZero(support[band]) for band in bands]
    good = sum(hits)
    highlights = 0
    limits = _highlight_limits(target, tolerance)
    if limits and good >= count * .5:
        value, sat_min, sat_max = limits
        for lo, hi in ranges:
            bright = cv2.inRange(hsv, (lo[0], sat_min, value), (hi[0], sat_max, 255))
            highlights += cv2.countNonZero(cv2.bitwise_and(bright, local))
    sums = (0, 0, 0)
    if good >= count * .5:
        sums = tuple(round(v * good) for v in cv2.mean(image, mask=support)[:3])
    return summarize_region(sizes, hits, sums, minimum, min_support, highlights)


def region_color_support(*args, **kwargs) -> tuple[bool | None, float, int]:
    evidence = region_evidence(*args, **kwargs)
    return evidence.match, evidence.support or 0.0, evidence.count
