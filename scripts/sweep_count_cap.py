"""Sweep (max_cells, min_cells) post-processing on a stratified val subset.

Picks the best (K, N) tuple by AP@0.5 and writes it to outputs/eval/<run>/cap_sweep.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import tifffile
import yaml
from cellpose import core, models
from cellpose.metrics import average_precision

# Re-import the count-cap helpers from eval.py so we share code
import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from eval import predict_with_count_constraints  # noqa: E402


def load_split(processed: Path, split: str):
    rows = [r for r in csv.DictReader((processed / "manifest.csv").open())
            if r["split"] == split]
    images, masks = [], []
    for r in rows:
        images.append(tifffile.imread(processed / r["image_path"]))
        m = tifffile.imread(processed / r["mask_path"])
        if m.ndim == 3:
            m = m[0]
        masks.append(m.astype(np.int32))
    return images, masks, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval")
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--pretrained-model", type=str, required=True)
    ap.add_argument("--diameter", type=float, default=500)
    ap.add_argument("--cellprob-threshold", type=float, default=-0.5)
    ap.add_argument("--flow-threshold", type=float, default=0.5)
    ap.add_argument("--max-val-frames", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = args.out / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    val_imgs, val_lbls, val_rows = load_split(args.processed, "val")
    print(f"Val (full): {len(val_imgs)} frames")

    # Stratified subsample (same logic as sweep_eval.py)
    if len(val_imgs) > args.max_val_frames:
        rng = random.Random(args.seed)
        groups: dict = {}
        for i, r in enumerate(val_rows):
            key = (int(r["n_cells"]), r["condition"])
            groups.setdefault(key, []).append(i)
        per_group = max(1, args.max_val_frames // max(1, len(groups)))
        chosen: list[int] = []
        for indices in groups.values():
            chosen.extend(rng.sample(indices, min(per_group, len(indices))))
        chosen.sort()
        val_imgs = [val_imgs[i] for i in chosen]
        val_lbls = [val_lbls[i] for i in chosen]
        print(f"Val (subsample): {len(val_imgs)} frames")

    use_gpu = core.use_gpu()
    model = models.CellposeModel(gpu=use_gpu, pretrained_model=args.pretrained_model)

    # Settings to sweep. Cells in this dataset are biologically 2-4.
    candidates = [
        (None, None),  # baseline (no cap)
        (4, 2),
        (4, None),
        (None, 2),
        (5, 2),
        (3, 2),
    ]
    results = []
    for max_k, min_n in candidates:
        aps = []
        for img, gt in zip(val_imgs, val_lbls):
            pred = predict_with_count_constraints(
                model, img,
                diameter=args.diameter,
                flow_thr=args.flow_threshold,
                cellprob_thr=args.cellprob_threshold,
                max_cells=max_k, min_cells=min_n,
            )
            ap_arr, _, _, _ = average_precision(gt, pred, threshold=[0.5])
            aps.append(float(ap_arr[0]))
        mean_ap = float(np.mean(aps))
        print(f"  (max={max_k}, min={min_n})  AP@0.5={mean_ap:.4f}")
        results.append({"max_cells": max_k, "min_cells": min_n, "AP@0.5": mean_ap})

    best = max(results, key=lambda r: r["AP@0.5"])
    print(f"\nBest cap: {best}")

    out_path = out_dir / "cap_sweep.json"
    out_path.write_text(json.dumps({"results": results, "best": best}, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
