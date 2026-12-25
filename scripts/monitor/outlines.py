"""Convert one instance mask into small, reusable source-frame paths."""

import cv2
import numpy as np


def silhouette(mask: np.ndarray, bounds: tuple[int, int, int, int],
               frame_shape: tuple[int, ...], model_side: int = 640) -> tuple[np.ndarray, ...]:
    """Map compact ROI endpoints onto the inclusive first and last image pixels."""
    x, y, right, bottom = bounds
    h, w = mask.shape
    if min(h, w, right - x, bottom - y) < 2:
        return ()
    pixels = mask.view(np.uint8) if mask.dtype == np.bool_ else mask
    if pixels.dtype != np.uint8:
        pixels = (pixels > 0).view(np.uint8)
    paths, _ = cv2.findContours(pixels, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not paths:
        return ()
    # Keep separated limbs, but discard isolated specks. Never bridge two people.
    areas = [cv2.contourArea(p) for p in paths]
    minimum = max(2.0, max(areas) * 0.004)
    matrix = np.array([[(right - x - 1) / (w - 1), 0, x],
                       [0, (bottom - y - 1) / (h - 1), y]], dtype=np.float64)
    result = []
    height, width = frame_shape[:2]
    # A truncated detection can stop up to one prototype cell short of the
    # image edge. Extend only the cut ends, never stretch the whole person.
    margin = max(1, round(4 * max(height, width) / model_side))
    for path, area in zip(paths, areas):
        if area < minimum:
            continue
        polygon = cv2.approxPolyDP(path, 0.65, True)
        if len(polygon) >= 3:
            points = cv2.transform(polygon, matrix)
            for axis, start, stop, size in ((0, x, right, width), (1, y, bottom, height)):
                coords = points[:, 0, axis]
                if start <= margin:
                    coords[coords == start] = 0
                if size - stop <= margin:
                    coords[coords == stop - 1] = size - 1
            points.setflags(write=False)
            result.append(points)
    return tuple(result)
