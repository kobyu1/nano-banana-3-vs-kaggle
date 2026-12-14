"""Training-free classical baseline: Otsu threshold + distance-transform seed split.

This is the floor every learned model should clear. It needs no weights,
no GPU and no API key, so the whole pipeline can be exercised end to end.
It is in the spirit of the classical reference pipelines discussed in
Caicedo et al. 2019, but it is not their CellProfiler configuration.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def segment(img: Image.Image, min_area: int = 12, peak_ratio: float = 0.5) -> np.ndarray:
    rgb = np.asarray(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), 1.0)
    _, fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Nuclei are the minority class: if "foreground" covers most of the
    # image the polarity is inverted (brightfield / histology).
    if fg.mean() > 127:
        fg = 255 - fg
    n, comp, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    seeds = np.zeros(gray.shape, dtype=np.uint8)
    for j in range(1, n):
        if stats[j, cv2.CC_STAT_AREA] < min_area:
            continue
        m = comp == j
        # Seeds: pixels deeper than a fraction of this blob's own maximum depth.
        seeds[m & (dist >= peak_ratio * dist[m].max())] = 1
    k, seed_lab = cv2.connectedComponents(seeds, connectivity=8)
    if k <= 1:
        return np.zeros(gray.shape, dtype=np.int32)
    # Give every foreground pixel to its nearest seed (a Voronoi split of each blob).
    _, nearest = cv2.distanceTransformWithLabels(1 - seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    seed_of_pixel = np.zeros(int(nearest.max()) + 1, dtype=np.int32)
    seed_of_pixel[nearest[seeds > 0]] = seed_lab[seeds > 0]
    labels = seed_of_pixel[nearest]
    labels[fg == 0] = 0
    # A seed must stay inside its own blob.
    blob_of_seed = np.zeros(k, dtype=np.int32)
    blob_of_seed[seed_lab[seeds > 0]] = comp[seeds > 0]
    labels[blob_of_seed[labels] != comp] = 0
    return labels.astype(np.int32)
