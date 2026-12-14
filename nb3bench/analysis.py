"""Per-image diagnostics behind the headline score.

The DSB score alone cannot tell *why* a model loses points. For each image
we also record:

  modality      fluorescence / brightfield / histology, from colour stats
                (the three image families of the 2018 DSB)
  error types   at IoU 0.5: true positives, misses (FN), false alarms (FP),
                merges (one prediction swallowing >= 2 nuclei) and
                splits (one nucleus cut into >= 2 predictions)
  matched IoU   IoU of each matched pair -> boundary quality
  recall by size  recall per GT-object area bin -> small-object failure
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .metric import iou_matrix

SIZE_BINS = [0, 50, 150, 400, 1000, 10**9]
SIZE_LABELS = ["<50", "50-150", "150-400", "400-1000", ">1000"]


def modality(img: Image.Image) -> str:
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    chroma = np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean()
    if chroma > 8:
        return "histology"
    return "fluorescence" if a.mean() < 100 else "brightfield"


def _overlaps(gt: np.ndarray, pred: np.ndarray):
    """Intersection counts plus areas, indexed by sorted unique ids (no background)."""
    gt_ids = np.unique(gt); gt_ids = gt_ids[gt_ids != 0]
    pr_ids = np.unique(pred); pr_ids = pr_ids[pr_ids != 0]
    if len(gt_ids) == 0 or len(pr_ids) == 0:
        return gt_ids, pr_ids, np.zeros((len(gt_ids), len(pr_ids))), None, None
    g = np.searchsorted(gt_ids, gt.ravel()) + 1; g[gt.ravel() == 0] = 0
    p = np.searchsorted(pr_ids, pred.ravel()) + 1; p[pred.ravel() == 0] = 0
    inter = np.histogram2d(g, p, bins=(len(gt_ids) + 1, len(pr_ids) + 1),
                           range=((0, len(gt_ids) + 1), (0, len(pr_ids) + 1)))[0]
    return gt_ids, pr_ids, inter[1:, 1:], inter.sum(1)[1:], inter.sum(0)[1:]


def diagnose(gt: np.ndarray, pred: np.ndarray) -> dict:
    gt_ids, pr_ids, inter, area_g, area_p = _overlaps(gt, pred)
    n_gt, n_pr = len(gt_ids), len(pr_ids)
    out = {"tp": 0, "fn": n_gt, "fp": n_pr, "merges": 0, "splits": 0,
           "matched_iou": [], "gt_areas": [], "gt_hit": []}
    if n_gt:
        areas = np.bincount(gt.ravel())[gt_ids]
        out["gt_areas"] = areas.tolist()
    if n_gt == 0 or n_pr == 0:
        out["gt_hit"] = [False] * n_gt
        return out
    iou = iou_matrix(gt, pred)
    hit = iou > 0.5
    out["tp"] = int(hit.any(1).sum())
    out["fn"] = n_gt - out["tp"]
    out["fp"] = n_pr - int(hit.any(0).sum())
    out["matched_iou"] = iou.max(1)[hit.any(1)].tolist()
    out["gt_hit"] = hit.any(1).tolist()
    cover_gt = inter / np.maximum(area_g[:, None], 1)   # share of each GT inside each pred
    cover_pr = inter / np.maximum(area_p[None, :], 1)   # share of each pred inside each GT
    out["merges"] = int(((cover_gt > 0.5).sum(0) >= 2).sum())
    out["splits"] = int(((cover_pr > 0.5).sum(1) >= 2).sum())
    return out


def bootstrap_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
