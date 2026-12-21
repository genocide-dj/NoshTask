"""Check the selected dev run without loading any evaluation images."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def check(root):
    lock = json.loads((root / "configs/frozen.json").read_text("utf-8"))
    if lock["trial"] != "T13":
        raise ValueError("Expected T13")
    for name, expected in lock["sha256_lf"].items():
        data = (root / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Changed since development run: {name}")
    with (root / "experiments/phase5-per-image.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with (root / "metadata/splits.csv").open(encoding="utf-8-sig", newline="") as f:
        dev = {r["id"] for r in csv.DictReader(f) if r["split"] == "dev"}
    if len(rows) != 88 or len(dev) != 88 or {r["id"] for r in rows} != dev:
        raise ValueError("Unexpected development IDs")
    scores = []
    for r in rows:
        tp, fp, fn = (int(r[k]) for k in ("tp", "fp", "fn"))
        scores.append(tp / (tp + fp + fn))
    if round(mean(scores), 6) != lock["mean_dev_iou"]:
        raise ValueError("Unexpected T13 score")
    print(f"T13 verified | {len(rows)} dev images | mean IoU {mean(scores):.6f}")


if __name__ == "__main__":
    check(ROOT)
