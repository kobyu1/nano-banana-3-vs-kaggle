"""Command line entry point.

  python -m nb3bench.cli download --split stage1_test
  python -m nb3bench.cli predict  --model nb3  --split stage1_test --limit 5
  python -m nb3bench.cli predict  --model sam3 --split stage1_test
  python -m nb3bench.cli evaluate --split stage1_test
  python -m nb3bench.cli overlay  --split stage1_test --model nb3 --n 8
  python -m nb3bench.cli predict  --model classical --split stage1_test
  python -m nb3bench.cli report   --split stage1_test --main nb3 --baseline sam3
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import data
from .decode import colour_map_to_labels, labels_to_png, png_to_labels
from .metric import THRESHOLDS, image_score

DATA = Path("data")
RUNS = Path("runs")


def cmd_download(a):
    data.download(a.split, DATA)


def cmd_predict(a):
    samples = data.load(a.split, DATA, a.limit)
    tag = a.tag or a.model
    out = RUNS / a.split / tag
    (out / "labels").mkdir(parents=True, exist_ok=True)
    (out / "raw").mkdir(exist_ok=True)
    log = open(out / "calls.jsonl", "a")
    for i, s in enumerate(samples, 1):
        dst = out / "labels" / f"{s.image_id}.png"
        if dst.exists():
            continue
        img = data.read_rgb(s.image_path)
        t0 = time.time()
        rec = {"image_id": s.image_id, "w": img.width, "h": img.height}
        try:
            if a.model == "nb3":
                from . import nano_banana as nb

                prompt = Path(a.prompt_file).read_text() if a.prompt_file else nb.DEFAULT_PROMPT
                res = nb.segment(nb.upscale_for_model(img, a.upscale), prompt,
                                 image_size=a.image_size, thinking=a.thinking)
                res.image.save(out / "raw" / f"{s.image_id}.png")
                ar_in, ar_out = img.width / img.height, res.image.width / res.image.height
                rec.update(latency_s=res.latency_s, usage=res.usage,
                           out_size=res.image.size, aspect_mismatch=abs(ar_in - ar_out) > 0.02)
                labels = colour_map_to_labels(res.image, img.size, min_area=a.min_area)
            elif a.model == "sam3":
                from . import sam3

                labels = sam3.segment(img, text=a.text, threshold=a.sam3_threshold)
                rec.update(latency_s=time.time() - t0)
            elif a.model == "cellpose":
                from . import cellpose_model

                labels = cellpose_model.segment(img)
                rec.update(latency_s=time.time() - t0)
            else:
                from . import classical

                labels = classical.segment(img, min_area=a.min_area)
                rec.update(latency_s=time.time() - t0)
        except Exception as e:  # noqa: BLE001 - log and continue with the next image
            rec["error"] = str(e)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"[{i}/{len(samples)}] {s.image_id} ERROR {e}")
            continue
        labels_to_png(labels).save(dst)
        rec["n_pred"] = int(labels.max())
        log.write(json.dumps(rec, default=str) + "\n"); log.flush()
        print(f"[{i}/{len(samples)}] {s.image_id} gt={s.labels.max()} pred={labels.max()} "
              f"{rec.get('latency_s', 0):.1f}s")


def cmd_evaluate(a):
    samples = {s.image_id: s for s in data.load(a.split, DATA)}
    split_dir = RUNS / a.split
    rows, summary = [], []
    for run in sorted(p for p in split_dir.iterdir() if (p / "labels").exists()):
        scores = []
        for f in sorted((run / "labels").glob("*.png")):
            s = samples.get(f.stem)
            if s is None:
                continue
            r = image_score(s.labels, png_to_labels(Image.open(f)))
            rows.append({"run": run.name, "image_id": f.stem, **{k: v for k, v in r.items()
                                                                 if k != "per_threshold"},
                         **{f"p@{t:.2f}": v for t, v in zip(THRESHOLDS, r["per_threshold"])}})
            scores.append(r)
        if not scores:
            continue
        mean = float(np.mean([x["score"] for x in scores]))
        per_t = np.mean([x["per_threshold"] for x in scores], axis=0)
        dense = [x["score"] for x in scores if x["n_gt"] >= 50]
        sparse = [x["score"] for x in scores if x["n_gt"] < 50]
        summary.append({"run": run.name, "images": len(scores), "score": mean,
                        "p@0.50": per_t[0], "p@0.75": per_t[5], "p@0.95": per_t[-1],
                        "dense(>=50 nuclei)": np.mean(dense) if dense else float("nan"),
                        "sparse(<50)": np.mean(sparse) if sparse else float("nan")})
    if not rows:
        print("no predictions found under", split_dir)
        return
    with open(split_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    cols = list(summary[0].keys())
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for s in summary:
        md.append("| " + " | ".join(f"{s[c]:.3f}" if isinstance(s[c], float) else str(s[c])
                                    for c in cols) + " |")
    (split_dir / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def cmd_overlay(a):
    import cv2

    samples = data.load(a.split, DATA)
    run = RUNS / a.split / a.model
    out = run / "overlay"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    for s in samples[: a.n]:
        f = run / "labels" / f"{s.image_id}.png"
        if not f.exists():
            continue
        img = np.array(data.read_rgb(s.image_path))
        panels = [img]
        for lab in (s.labels, png_to_labels(Image.open(f))):
            colours = rng.integers(60, 255, size=(lab.max() + 1, 3), dtype=np.uint8)
            colours[0] = 0
            panels.append(cv2.addWeighted(img, 0.4, colours[lab], 0.6, 0))
        Image.fromarray(np.hstack(panels)).save(out / f"{s.image_id}.png")
    print("wrote", out, "(input | ground truth | prediction)")


def cmd_report(a):
    from . import report

    compare = [tuple(c.split(":", 1)) for c in a.compare or []]
    report.build(a.split, DATA, RUNS, a.main, a.baseline, compare,
                 Path(a.out), Path("figures"), Path("references.json"))


def main():
    p = argparse.ArgumentParser(prog="nb3bench")
    sub = p.add_subparsers(required=True)

    d = sub.add_parser("download"); d.set_defaults(fn=cmd_download)
    d.add_argument("--split", default="stage1_test", choices=list(data.FILES))

    r = sub.add_parser("predict"); r.set_defaults(fn=cmd_predict)
    r.add_argument("--model", choices=["nb3", "sam3", "cellpose", "classical"], required=True)
    r.add_argument("--split", default="stage1_test", choices=list(data.FILES))
    r.add_argument("--limit", type=int)
    r.add_argument("--tag", help="run name, to keep several settings side by side")
    r.add_argument("--image-size", default="1K", choices=["1K", "2K", "4K"])
    r.add_argument("--thinking", default="high", choices=["minimal", "low", "medium", "high", "xhigh"])
    r.add_argument("--upscale", type=int, default=1024, help="long side fed to Nano Banana 3")
    r.add_argument("--min-area", type=int, default=12)
    r.add_argument("--prompt-file")
    r.add_argument("--text", default="cell nucleus", help="SAM 3 text prompt")
    r.add_argument("--sam3-threshold", type=float, default=0.4, help="SAM 3 instance score threshold")

    e = sub.add_parser("evaluate"); e.set_defaults(fn=cmd_evaluate)
    e.add_argument("--split", default="stage1_test", choices=list(data.FILES))

    o = sub.add_parser("overlay"); o.set_defaults(fn=cmd_overlay)
    o.add_argument("--split", default="stage1_test", choices=list(data.FILES))
    o.add_argument("--model", required=True, help="run name")
    o.add_argument("--n", type=int, default=8)

    g = sub.add_parser("report"); g.set_defaults(fn=cmd_report)
    g.add_argument("--split", default="stage1_test", choices=list(data.FILES))
    g.add_argument("--main", default="nb3", help="run name the hypotheses are about")
    g.add_argument("--baseline", default="sam3", help="run name to compare against")
    g.add_argument("--compare", action="append", metavar="HIGH:LOW",
                   help="pair of run names for H6, e.g. nb3_2k:nb3_1k (repeatable)")
    g.add_argument("--out", default="REPORT.md")

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
