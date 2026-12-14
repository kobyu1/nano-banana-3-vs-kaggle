"""Download and load the 2018 Data Science Bowl data (BBBC038, CC0).

Splits supported:
  stage1_test  65 images, labels in stage1_solution.csv (default, cheap)
  stage2       labels in stage2_solution_final.csv; only rows that are not
               "Ignored" are scored, as on the original private leaderboard
  stage1_train 670 images, one PNG per nucleus under <id>/masks/
"""
from __future__ import annotations

import csv
import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .rle import rle_decode

BASE = "https://data.broadinstitute.org/bbbc/BBBC038/"
FILES = {
    "stage1_test": ("stage1_test.zip", "stage1_solution.csv"),
    "stage2": ("stage2_test_final.zip", "stage2_solution_final.csv"),
    "stage1_train": ("stage1_train.zip", None),
}


@dataclass
class Sample:
    image_id: str
    image_path: Path
    labels: np.ndarray  # int32, 0 = background, 1..N = nuclei


def download(split: str, root: Path) -> Path:
    zip_name, csv_name = FILES[split]
    out = root / split
    out.mkdir(parents=True, exist_ok=True)
    for name in [zip_name, csv_name]:
        if name is None or (out / name).exists():
            continue
        print(f"downloading {BASE + name}")
        urllib.request.urlretrieve(BASE + name, out / name)
    images_dir = out / "images"
    if not images_dir.exists():
        with zipfile.ZipFile(out / zip_name) as z:
            z.extractall(images_dir)
    return out


def _read_solution(csv_path: Path) -> dict[str, dict]:
    """Group RLE rows by image. Skips rows whose Usage says 'Ignored'."""
    by_image: dict[str, dict] = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            usage = (row.get("Usage") or "").lower()
            if "ignored" in usage:
                continue
            entry = by_image.setdefault(row["ImageId"], {
                "h": int(row["Height"]), "w": int(row["Width"]), "rles": []})
            entry["rles"].append(row["EncodedPixels"])
    return by_image


def load(split: str, root: Path, limit: int | None = None) -> list[Sample]:
    out = root / split
    images_dir = out / "images"
    samples: list[Sample] = []
    if split == "stage1_train":
        for d in sorted(p for p in images_dir.iterdir() if p.is_dir()):
            img = d / "images" / f"{d.name}.png"
            masks = sorted((d / "masks").glob("*.png"))
            first = np.array(Image.open(masks[0]))
            lab = np.zeros(first.shape[:2], dtype=np.int32)
            for i, m in enumerate(masks, 1):
                lab[np.array(Image.open(m)) > 0] = i
            samples.append(Sample(d.name, img, lab))
            if limit and len(samples) >= limit:
                break
        return samples

    sol = _read_solution(out / FILES[split][1])
    for image_id in sorted(sol):
        img = images_dir / image_id / "images" / f"{image_id}.png"
        if not img.exists():
            continue
        e = sol[image_id]
        lab = np.zeros((e["h"], e["w"]), dtype=np.int32)
        for i, r in enumerate(e["rles"], 1):
            lab[rle_decode(r, e["h"], e["w"])] = i
        samples.append(Sample(image_id, img, lab))
        if limit and len(samples) >= limit:
            break
    return samples


def read_rgb(path: Path) -> Image.Image:
    """DSB PNGs are RGBA or grayscale; normalise to RGB."""
    return Image.open(path).convert("RGB")
