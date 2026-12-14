"""Turn a colour-coded instance map into an integer label map.

Nano Banana 3 returns instance segmentation as a picture: each object is
painted in its own flat colour on a black background. Generated pixels are
not perfectly flat (resampling, edge blending), so we:

  1. resize the map back to the input size with nearest-neighbour sampling,
  2. mark near-black pixels as background,
  3. quantise the remaining colours and merge colours closer than `tol`,
  4. split each colour into connected components, because the model may
     reuse a colour for two objects that do not touch,
  5. drop components smaller than `min_area` pixels (edge speckle).
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def colour_map_to_labels(
    colour_map: Image.Image,
    size: tuple[int, int],
    bg_thresh: int = 40,
    quant: int = 16,
    tol: float = 40.0,
    min_area: int = 12,
) -> np.ndarray:
    """size is (width, height) of the original image."""
    rgb = np.array(colour_map.convert("RGB").resize(size, Image.NEAREST), dtype=np.int16)
    h, w = rgb.shape[:2]
    fg = rgb.max(axis=2) > bg_thresh

    # Quantise, then count colours among foreground pixels.
    q = (rgb // quant).astype(np.int32)
    keys = (q[..., 0] << 16) | (q[..., 1] << 8) | q[..., 2]
    fg_keys, counts = np.unique(keys[fg], return_counts=True)
    order = np.argsort(-counts)
    fg_keys, counts = fg_keys[order], counts[order]

    # Greedy merge: each colour joins the most frequent earlier colour within tol.
    centres: list[np.ndarray] = []
    key_to_cluster: dict[int, int] = {}
    for k in fg_keys:
        c = np.array([(k >> 16) & 255, (k >> 8) & 255, k & 255], dtype=float) * quant + quant / 2
        for idx, cc in enumerate(centres):
            if np.linalg.norm(c - cc) < tol:
                key_to_cluster[int(k)] = idx
                break
        else:
            key_to_cluster[int(k)] = len(centres)
            centres.append(c)

    cluster = np.full((h, w), -1, dtype=np.int32)
    if key_to_cluster:
        lut_keys = np.fromiter(key_to_cluster.keys(), dtype=np.int64)
        lut_vals = np.fromiter(key_to_cluster.values(), dtype=np.int32)
        sorter = np.argsort(lut_keys)
        pos = np.searchsorted(lut_keys[sorter], keys[fg])
        cluster[fg] = lut_vals[sorter][pos]

    labels = np.zeros((h, w), dtype=np.int32)
    next_id = 1
    for cid in range(len(centres)):
        m = (cluster == cid).astype(np.uint8)
        if not m.any():
            continue
        n, comp, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        for j in range(1, n):
            if stats[j, cv2.CC_STAT_AREA] < min_area:
                continue
            labels[comp == j] = next_id
            next_id += 1
    return labels


def labels_to_png(labels: np.ndarray) -> Image.Image:
    """Store a label map losslessly as a 16-bit PNG."""
    return Image.fromarray(labels.astype(np.uint16))


def png_to_labels(img: Image.Image) -> np.ndarray:
    return np.array(img).astype(np.int32)
