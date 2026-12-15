"""Print the run with the highest mean score on the images all given runs share.

Used on stage1_train, so it loads only the images the runs predicted.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from nb3bench import data
from nb3bench.decode import png_to_labels
from nb3bench.metric import image_score

split, names = sys.argv[1], sys.argv[2:]
runs = {n: {f.stem for f in (Path("runs") / split / n / "labels").glob("*.png")} for n in names}
runs = {n: v for n, v in runs.items() if v}
common = set.intersection(*runs.values())
n_load = len({p for v in runs.values() for p in v}) + 5
samples = {s.image_id: s for s in data.load(split, Path("data"), limit=max(n_load, 10))}
scores = {}
for n in runs:
    v = [image_score(samples[k].labels, png_to_labels(Image.open(Path("runs") / split / n / "labels" / f"{k}.png")))["score"]
         for k in common if k in samples]
    scores[n] = float(np.mean(v))
    print(f"{n}: {scores[n]:.3f} on {len(v)} images", file=sys.stderr)
print(max(scores, key=scores.get))
