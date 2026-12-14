"""SAM 3 baseline: text-prompted instance segmentation via transformers.

facebook/sam3 is gated on Hugging Face: request access and run
`huggingface-cli login` first. On 4 CPU cores one image takes about 14 s.
The model returns at most 200 instances per image.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

_MODEL = None
_PROC = None


def _load():
    global _MODEL, _PROC
    if _MODEL is None:
        from transformers import Sam3Model, Sam3Processor

        _MODEL = Sam3Model.from_pretrained("facebook/sam3", device_map="auto")
        _PROC = Sam3Processor.from_pretrained("facebook/sam3")
    return _MODEL, _PROC


def segment(img: Image.Image, text: str = "cell nucleus", threshold: float = 0.4,
            mask_threshold: float = 0.5) -> np.ndarray:
    import torch

    model, proc = _load()
    inputs = proc(images=img, text=text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model(**inputs)
    res = proc.post_process_instance_segmentation(
        outputs, threshold=threshold, mask_threshold=mask_threshold,
        target_sizes=inputs.get("original_sizes").tolist())[0]
    masks = res["masks"].cpu().numpy().astype(bool)
    scores = res["scores"].cpu().numpy()
    labels = np.zeros(img.size[::-1], dtype=np.int32)
    # Paint low scores first so higher-scoring masks win any overlap.
    for i, idx in enumerate(np.argsort(scores), 1):
        labels[masks[idx]] = i
    return labels
