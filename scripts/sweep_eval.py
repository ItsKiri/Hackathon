"""Tune inference settings on the val split, then report best (cellprob, diameter, flow).

Used after training to pick the best post-hoc inference settings before the
final test eval. Sweeps are sequential (not full grid) to keep the budget tight:
    1. cellprob_threshold {-0.5, 0.0, 0.5}  (fastest, biggest AP swing)
    2. diameter {500, 600}                  (with best cellprob fixed)
    3. flow_threshold {0.3, 0.4, 0.5}       (with best of above fixed)

Output: outputs/eval/<run_name>/sweep.json with per-setting AP@0.5 and the
best tuple.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import tifffile
import yaml
from cellpose import core, models
from cellpose.metrics import average_precision
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent


def load_split(processed: Path, split: str):
    """Load images and integer masks. If a mask file is 4-channel (flow-augmented
    train/val format), take channel 0 which is the integer-labeled mask."""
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


def eval_setting(model, images, masks, *, diameter, cellprob, flow):
    aps = []
    for img, gt in zip(images, masks):
        pred, _, _ = model.eval(
            img, diameter=diameter,
            cellprob_threshold=cellprob, flow_threshold=flow,
        )
        ap, _, _, _ = average_precision(gt.astype(np.int32),
                                        pred.astype(np.int32),
                                        threshold=[0.5])
        aps.append(float(ap[0]))
    return float(np.mean(aps))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval")
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--pretrained-model", type=str, required=True)
    ap.add_argument("--max-val-frames", type=int, default=60,
                    help="Subsample val to this many frames (stratified by n_cells "
                    "and condition) to keep sweep wall-clock manageable.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = args.out / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    val_imgs, val_lbls, val_rows = load_split(args.processed, "val")
    print(f"Val (full): {len(val_imgs)} frames")

    # Stratified subsample for speed
    if len(val_imgs) > args.max_val_frames:
        import random
        rng = random.Random(args.seed)
        # group by (n_cells, condition); take proportional sample from each group
        groups: dict = {}
        for i, r in enumerate(val_rows):
            key = (int(r["n_cells"]), r["condition"])
            groups.setdefault(key, []).append(i)
        per_group = max(1, args.max_val_frames // max(1, len(groups)))
        chosen: list[int] = []
        for key, idx_list in groups.items():
            chosen.extend(rng.sample(idx_list, min(per_group, len(idx_list))))
        chosen.sort()
        val_imgs = [val_imgs[i] for i in chosen]
        val_lbls = [val_lbls[i] for i in chosen]
        print(f"Val (subsample): {len(val_imgs)} frames "
              f"across {len(groups)} (n_cells, condition) cells")

    use_gpu = core.use_gpu()
    model = models.CellposeModel(gpu=use_gpu, pretrained_model=args.pretrained_model)

    history = []
    # 1) cellprob sweep at diameter=500, flow=0.4
    print("\n=== Sweep 1: cellprob_threshold (diameter=500, flow=0.4) ===")
    t0 = time.time()
    cp_results = {}
    for cp in [-0.5, 0.0, 0.5]:
        ap = eval_setting(model, val_imgs, val_lbls, diameter=500, cellprob=cp, flow=0.4)
        cp_results[cp] = ap
        print(f"  cellprob={cp:+.2f}  AP@0.5={ap:.4f}")
    best_cp = max(cp_results, key=cp_results.get)
    print(f"  -> best cellprob = {best_cp:+.2f}  ({time.time()-t0:.0f}s)")
    history.append({"sweep": "cellprob", "results": cp_results, "best": best_cp})

    # 2) diameter sweep at best cellprob, flow=0.4
    print(f"\n=== Sweep 2: diameter (cellprob={best_cp}, flow=0.4) ===")
    t0 = time.time()
    d_results = {500: cp_results[best_cp]}  # already have this one
    for d in [600]:
        ap = eval_setting(model, val_imgs, val_lbls, diameter=d, cellprob=best_cp, flow=0.4)
        d_results[d] = ap
        print(f"  diameter={d}  AP@0.5={ap:.4f}")
    best_d = max(d_results, key=d_results.get)
    print(f"  -> best diameter = {best_d}  ({time.time()-t0:.0f}s)")
    history.append({"sweep": "diameter", "results": d_results, "best": best_d})

    # 3) flow sweep at best (cellprob, diameter)
    print(f"\n=== Sweep 3: flow_threshold (cellprob={best_cp}, diameter={best_d}) ===")
    t0 = time.time()
    f_results = {0.4: d_results[best_d]}  # already have this one
    for f in [0.3, 0.5]:
        ap = eval_setting(model, val_imgs, val_lbls, diameter=best_d, cellprob=best_cp, flow=f)
        f_results[f] = ap
        print(f"  flow={f}  AP@0.5={ap:.4f}")
    best_f = max(f_results, key=f_results.get)
    print(f"  -> best flow = {best_f}  ({time.time()-t0:.0f}s)")
    history.append({"sweep": "flow", "results": f_results, "best": best_f})

    best = {
        "cellprob_threshold": best_cp,
        "diameter": best_d,
        "flow_threshold": best_f,
        "val_AP@0.5": f_results[best_f],
    }
    print("\nBest settings:", json.dumps(best, indent=2))

    out_path = out_dir / "sweep.json"
    out_path.write_text(json.dumps({"history": history, "best": best}, indent=2,
                                   default=lambda o: float(o) if isinstance(o, np.floating) else str(o)))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
