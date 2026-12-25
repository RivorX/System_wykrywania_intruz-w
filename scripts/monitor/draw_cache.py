"""Small caches for repeated live overlay layout work."""

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=4096)
def text_size(text: str, font: int, scale: float, thickness: int) -> tuple[tuple[int, int], int]:
    """Cache OpenCV's deterministic text metrics for recurring overlay labels."""
    return cv2.getTextSize(text, font, scale, thickness)


@lru_cache(maxsize=384)
def person_label(text, scale, thickness, pad_x, pad_y, color):
    """Cache only small, opaque label tiles. No camera pixels are retained."""
    (width, height), baseline = text_size(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    tile = np.empty((height + baseline + 2 * pad_y + 1, width + 2 * pad_x + 1, 3), np.uint8)
    tile[:] = (32, 23, 16)
    tile[:, :max(1, pad_x // 2) + 1] = color
    cv2.putText(tile, text, (pad_x, height + baseline + pad_y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (250, 247, 244), thickness, cv2.LINE_AA)
    tile.setflags(write=False)
    return tile
