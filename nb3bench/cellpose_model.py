"""Cellpose-SAM baseline: a segmentation model trained for cells and nuclei.

This is the specialist reference. Unlike Nano Banana 3 and SAM 3 it was
trained on microscopy instance masks, so it is not zero-shot in the same
sense. Whether its training data includes 2018 Data Science Bowl images
has not been verified yet; see REPORT.md, threats to validity.

Weights (cpsam_v2, about 1.2 GB) download on first use. On 4 CPU
cores one image takes about 10 s.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

_MODEL = None


def _load():
    global _MODEL
    if _MODEL is None:
        from cellpose import models

        _MODEL = models.CellposeModel(gpu=False)
    return _MODEL


def segment(img: Image.Image) -> np.ndarray:
    masks = _load().eval(np.asarray(img.convert("RGB")))[0]
    return np.asarray(masks, dtype=np.int32)
