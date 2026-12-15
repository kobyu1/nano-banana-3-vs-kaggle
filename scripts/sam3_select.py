"""Choose the SAM 3 text prompt and score threshold on training images.

The test splits are never used for this choice. A stratified random sample
of stage1_train (seed 0) keeps the stained-tissue share of the test sets.

  python scripts/sam3_select.py --n 24
writes runs/stage1_train/sam3_select.json and prints the best setting.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

from nb3bench import analysis, data, sam3
from nb3bench.metric import image_score

PROMPTS = ["cell nucleus", "nucleus", "nuclei", "cell"]
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5]


def sample(n: int, seed: int = 0) -> list[data.Sample]:
    root = Path("data/stage1_train/images")
    dirs = sorted(p for p in root.iterdir() if p.is_dir())
    by_mod: dict[str, list[Path]] = {}
    for d in dirs:
        by_mod.setdefault(analysis.modality(data.read_rgb(d / "images" / f"{d.name}.png")), []).append(d)
    rng = random.Random(seed)
    total = sum(len(v) for v in by_mod.values())
    picked = []
    for m, v in sorted(by_mod.items()):
        k = max(1, round(n * len(v) / total))
        picked += rng.sample(v, min(k, len(v)))
    out = []
    for d in picked:
        masks = sorted((d / "masks").glob("*.png"))
        lab = np.zeros(np.array(Image.open(masks[0])).shape[:2], dtype=np.int32)
        for i, m in enumerate(masks, 1):
            lab[np.array(Image.open(m)) > 0] = i
        out.append(data.Sample(d.name, d / "images" / f"{d.name}.png", lab))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()
    samples = sample(a.n)
    print(f"{len(samples)} training images:",
          {m: sum(analysis.modality(data.read_rgb(s.image_path)) == m for s in samples)
           for m in ("fluorescence", "histology", "brightfield")})
    scores = {(p, t): [] for p in PROMPTS for t in THRESHOLDS}
    for i, s in enumerate(samples, 1):
        img = data.read_rgb(s.image_path)
        for p in PROMPTS:
            t0 = time.time()
            out, sizes = sam3.forward(img, p)
            for t in THRESHOLDS:
                scores[(p, t)].append(image_score(s.labels, sam3.to_labels(out, sizes, t))["score"])
            print(f"[{i}/{len(samples)}] {p!r} {time.time() - t0:.0f}s "
                  + " ".join(f"{t}:{scores[(p, t)][-1]:.2f}" for t in THRESHOLDS), flush=True)
    table = [{"prompt": p, "threshold": t, "mean": float(np.mean(v)), "n": len(v)} for (p, t), v in scores.items()]
    best = max(table, key=lambda r: r["mean"])
    Path("runs/stage1_train").mkdir(parents=True, exist_ok=True)
    Path("runs/stage1_train/sam3_select.json").write_text(json.dumps(
        {"images": [s.image_id for s in samples], "table": table, "best": best}, indent=1))
    for r in sorted(table, key=lambda r: -r["mean"])[:8]:
        print(f"{r['mean']:.3f}  {r['prompt']!r} @ {r['threshold']}")
    print("BEST", json.dumps(best))


if __name__ == "__main__":
    main()
