"""The 2018 Data Science Bowl metric.

For each image and each IoU threshold t in 0.50, 0.55, ..., 0.95:

    precision(t) = TP(t) / (TP(t) + FP(t) + FN(t))

A predicted object is a true positive when its IoU with a ground-truth
object is above t. Objects overlap little in this data, so one-to-one
matching by IoU > 0.5 is unique (Caicedo et al., Nature Methods 2019).
The image score is the mean over thresholds; the dataset score is the
mean over images. An image with no objects in both GT and prediction
scores 1; with objects on only one side it scores 0.

Label maps are integer arrays where 0 is background and 1..N are objects.
"""
from __future__ import annotations

import numpy as np

THRESHOLDS = np.arange(0.5, 1.0, 0.05)


def iou_matrix(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """IoU between every GT object (rows) and predicted object (columns)."""
    gt_ids = np.unique(gt)
    pr_ids = np.unique(pred)
    gt_ids = gt_ids[gt_ids != 0]
    pr_ids = pr_ids[pr_ids != 0]
    if len(gt_ids) == 0 or len(pr_ids) == 0:
        return np.zeros((len(gt_ids), len(pr_ids)))
    # Relabel to 0..N so a joint histogram gives all intersections at once.
    g = np.searchsorted(gt_ids, gt.ravel()) + 1
    g[gt.ravel() == 0] = 0
    p = np.searchsorted(pr_ids, pred.ravel()) + 1
    p[pred.ravel() == 0] = 0
    inter = np.histogram2d(g, p, bins=(len(gt_ids) + 1, len(pr_ids) + 1),
                           range=((0, len(gt_ids) + 1), (0, len(pr_ids) + 1)))[0]
    area_g = inter.sum(axis=1, keepdims=True)
    area_p = inter.sum(axis=0, keepdims=True)
    union = area_g + area_p - inter
    iou = inter / np.maximum(union, 1)
    return iou[1:, 1:]


def image_score(gt: np.ndarray, pred: np.ndarray) -> dict:
    """Score one image. Returns the mean and the per-threshold values."""
    if gt.shape != pred.shape:
        raise ValueError(f"shape mismatch: gt {gt.shape} vs pred {pred.shape}")
    iou = iou_matrix(gt, pred)
    n_gt, n_pr = iou.shape
    per_t = []
    for t in THRESHOLDS:
        if n_gt == 0 and n_pr == 0:
            per_t.append(1.0)
            continue
        hits = iou > t
        tp = int(np.sum(hits.any(axis=1)))
        fp = n_pr - int(np.sum(hits.any(axis=0)))
        fn = n_gt - tp
        per_t.append(tp / max(tp + fp + fn, 1))
    return {
        "score": float(np.mean(per_t)),
        "per_threshold": [float(x) for x in per_t],
        "n_gt": n_gt,
        "n_pred": n_pr,
        "matched_at_0.5": int(np.sum((iou > 0.5).any(axis=1))) if n_gt and n_pr else 0,
    }
