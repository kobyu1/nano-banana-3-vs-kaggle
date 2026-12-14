"""Print the run with the highest mean score on the images all given runs share.

Failed calls count as empty predictions, as in the report.
"""
import sys
from pathlib import Path

import numpy as np

from nb3bench import report

split, names = sys.argv[1], sys.argv[2:]
runs = report.by_run(report.collect(split, Path("data"), Path("runs")))
runs = {n: {r["image_id"]: r["score"] for r in runs[n]} for n in names if n in runs}
common = set.intersection(*(set(v) for v in runs.values()))
scores = {n: float(np.mean([v[k] for k in common])) for n, v in runs.items()}
for n, s in scores.items():
    print(f"{n}: {s:.3f} on {len(common)} images", file=sys.stderr)
print(max(scores, key=scores.get))
