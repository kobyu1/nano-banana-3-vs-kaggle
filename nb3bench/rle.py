"""Run-length encoding used by the 2018 Data Science Bowl.

Pixels are numbered from 1, top to bottom, then left to right
(column-major order). An encoding is "start length start length ...".
"""
from __future__ import annotations

import numpy as np


def rle_decode(rle: str, height: int, width: int) -> np.ndarray:
    """Decode one RLE string into a boolean mask of shape (height, width)."""
    flat = np.zeros(height * width, dtype=bool)
    if isinstance(rle, str) and rle.strip():
        nums = np.asarray(rle.split(), dtype=np.int64)
        starts, lengths = nums[0::2] - 1, nums[1::2]
        for s, n in zip(starts, lengths):
            flat[s:s + n] = True
    return flat.reshape((width, height)).T


def rle_encode(mask: np.ndarray) -> str:
    """Encode a boolean mask into a DSB-style RLE string."""
    flat = np.asarray(mask, dtype=bool).T.flatten()
    padded = np.concatenate([[0], flat.astype(np.int8), [0]])
    runs = np.where(padded[1:] != padded[:-1])[0] + 1
    runs[1::2] -= runs[0::2]
    return " ".join(str(x) for x in runs)
