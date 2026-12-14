import numpy as np
from PIL import Image

from nb3bench.decode import colour_map_to_labels
from nb3bench.metric import image_score
from nb3bench.rle import rle_decode, rle_encode


def _disks(h=128, w=128, centres=((30, 30), (30, 90), (90, 60)), r=12):
    yy, xx = np.mgrid[:h, :w]
    lab = np.zeros((h, w), dtype=np.int32)
    for i, (cy, cx) in enumerate(centres, 1):
        lab[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = i
    return lab


def test_rle_roundtrip():
    m = _disks() == 2
    assert np.array_equal(rle_decode(rle_encode(m), *m.shape), m)


def test_rle_is_column_major_one_indexed():
    m = np.zeros((3, 2), dtype=bool)
    m[1, 0] = True  # second pixel going down the first column
    assert rle_encode(m) == "2 1"


def test_perfect_prediction_scores_one():
    gt = _disks()
    assert image_score(gt, gt)["score"] == 1.0


def test_relabelled_prediction_scores_one():
    gt = _disks()
    pred = np.where(gt > 0, 4 - gt, 0)
    assert image_score(gt, pred)["score"] == 1.0


def test_missing_object_lowers_score():
    gt = _disks()
    pred = gt.copy()
    pred[pred == 3] = 0
    # 2 TP, 0 FP, 1 FN at every threshold -> 2/3
    assert abs(image_score(gt, pred)["score"] - 2 / 3) < 1e-9


def test_empty_both_scores_one():
    z = np.zeros((10, 10), dtype=np.int32)
    assert image_score(z, z)["score"] == 1.0


def test_decode_colour_map_with_noise_and_resize():
    gt = _disks()
    palette = np.array([[0, 0, 0], [230, 40, 40], [40, 200, 60], [60, 80, 230]], np.uint8)
    rgb = palette[gt].astype(np.int16)
    rng = np.random.default_rng(1)
    rgb = np.clip(rgb + rng.integers(-12, 13, rgb.shape), 0, 255).astype(np.uint8)
    big = Image.fromarray(rgb).resize((512, 512), Image.NEAREST)  # model renders larger
    lab = colour_map_to_labels(big, (128, 128))
    assert lab.max() == 3
    assert image_score(gt, lab)["score"] > 0.95


def test_decode_splits_reused_colour():
    gt = _disks()
    rgb = np.where(gt[..., None] > 0, np.array([200, 50, 50], np.uint8), 0).astype(np.uint8)
    lab = colour_map_to_labels(Image.fromarray(rgb), (128, 128))
    assert lab.max() == 3  # one colour, three separate blobs


def test_classical_baseline_finds_bright_disks():
    from nb3bench.classical import segment

    gt = _disks()
    img = Image.fromarray(np.where(gt[..., None] > 0, 200, 10).astype(np.uint8).repeat(3, axis=2))
    assert image_score(gt, segment(img))["score"] > 0.8


def test_diagnose_counts_merge_and_miss():
    from nb3bench.analysis import diagnose

    gt = _disks(centres=((30, 30), (30, 56), (90, 60)))   # first two nearly touch
    pred = np.zeros_like(gt)
    pred[(gt == 1) | (gt == 2)] = 1                        # one blob over two nuclei, third missed
    d = diagnose(gt, pred)
    assert d["merges"] == 1 and d["tp"] == 0 and d["fn"] == 3 and d["fp"] == 1


def test_report_end_to_end(tmp_path):
    """Synthetic split: a perfect run and a run with a failed call."""
    import json

    from nb3bench import report
    from nb3bench.decode import labels_to_png

    root, runs = tmp_path / "data", tmp_path / "runs"
    img_dir = root / "stage1_test" / "images"
    rows = ["ImageId,EncodedPixels,Height,Width,Usage"]
    rng = np.random.default_rng(0)
    ids = [f"img{i:02d}" for i in range(8)]
    for image_id in ids:
        cs = [tuple(c) for c in rng.integers(20, 108, size=(3, 2))]
        gt = _disks(centres=cs, r=8)
        (img_dir / image_id / "images").mkdir(parents=True)
        Image.fromarray(np.where(gt[..., None] > 0, 200, 10).astype(np.uint8).repeat(3, axis=2)).save(
            img_dir / image_id / "images" / f"{image_id}.png")
        for k in range(1, gt.max() + 1):
            if (gt == k).any():
                rows.append(f"{image_id},{rle_encode(gt == k)},128,128,Public")
        for run in ("a", "b"):
            (runs / "stage1_test" / run / "labels").mkdir(parents=True, exist_ok=True)
            if run == "b" and image_id == ids[0]:
                with open(runs / "stage1_test" / run / "calls.jsonl", "a") as f:
                    f.write(json.dumps({"image_id": image_id, "error": "boom"}) + "\n")
                continue
            labels_to_png(gt).save(runs / "stage1_test" / run / "labels" / f"{image_id}.png")
    (root / "stage1_test" / "stage1_solution.csv").write_text("\n".join(rows) + "\n")
    out = tmp_path / "REPORT.md"
    out.write_text(f"# t\n\n{report.BEGIN}\nSTALE_BODY\n{report.END}\n\ntail\n")
    report.build("stage1_test", root, runs, "a", "b", [], out, tmp_path / "figures", tmp_path / "none.json")
    text = out.read_text()
    assert "STALE_BODY" not in text and text.rstrip().endswith("tail")
    assert (tmp_path / "figures" / "stage1_test" / "fig1_score.png").exists()
    summ = {n: report.summarise(rs) for n, rs in report.by_run(report.collect("stage1_test", root, runs)).items()}
    assert summ["a"]["score"] == 1.0
    assert summ["b"]["failed"] == 1 and summ["b"]["images"] == 8 and summ["b"]["score"] < 1.0
