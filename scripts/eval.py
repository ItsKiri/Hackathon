"""Evaluate a Cellpose model on a split from the preprocessed manifest.

Default behavior: run pretrained `cpsam` on the test split and report
AP @ [0.5, 0.75, 0.9] overall, per cell-count stage, and per embryo, plus
n-cells accuracy. The same script is reused after fine-tuning by passing
`--pretrained-model <path-to-checkpoint>`.

Outputs land under outputs/eval/<run_name>/:
    per_frame.csv     — per-frame metrics
    summary.txt       — human-readable aggregate

The script never modifies the manifest or processed data.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile
import yaml
from cellpose import core, models
from cellpose.metrics import average_precision
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent


def load_manifest(processed: Path) -> list[dict]:
    return list(csv.DictReader((processed / "manifest.csv").open()))


def n_cells_in_mask(mask: np.ndarray) -> int:
    """Count unique non-zero labels in a mask."""
    labels = np.unique(mask)
    return int((labels > 0).sum())


def cap_top_k_by_area(mask: np.ndarray, k: int) -> np.ndarray:
    """Keep only the K largest connected instances; relabel 1..K, drop the rest."""
    labels = np.unique(mask)
    labels = labels[labels > 0]
    if len(labels) <= k:
        return mask
    areas = [(int(L), int((mask == L).sum())) for L in labels]
    areas.sort(key=lambda x: -x[1])
    keep = {L for L, _ in areas[:k]}
    out = np.zeros_like(mask)
    for new_id, (L, _) in enumerate(sorted(keep, key=lambda L: -dict(areas)[L]), start=1):
        out[mask == L] = new_id
    return out


def predict_with_count_constraints(model, img, *, diameter, flow_thr, cellprob_thr,
                                    max_cells=None, min_cells=None):
    """Run cellpose inference, then enforce optional max/min cell-count constraints."""
    pred, _, _ = model.eval(
        img, diameter=diameter,
        flow_threshold=flow_thr, cellprob_threshold=cellprob_thr,
    )
    pred = pred.astype(np.int32)

    # Enforce minimum: if too few cells, lower cellprob threshold and retry.
    if min_cells is not None:
        retries = 0
        cur_thr = cellprob_thr
        while n_cells_in_mask(pred) < min_cells and retries < 2:
            cur_thr -= 0.5
            pred, _, _ = model.eval(
                img, diameter=diameter,
                flow_threshold=flow_thr, cellprob_threshold=cur_thr,
            )
            pred = pred.astype(np.int32)
            retries += 1

    # Enforce maximum: keep top-K by area.
    if max_cells is not None and n_cells_in_mask(pred) > max_cells:
        pred = cap_top_k_by_area(pred, max_cells)
    return pred


def aggregate(per_frame: list[dict], thresholds: list[float]) -> dict:
    """Aggregate per-frame metrics into overall, per-stage, and per-embryo views."""

    def mean_ap_at(rows, k):
        if not rows:
            return float("nan")
        return float(np.mean([r[f"ap@{thresholds[k]}"] for r in rows]))

    overall = {
        f"AP@{t}": mean_ap_at(per_frame, k) for k, t in enumerate(thresholds)
    }
    overall["n_cells_accuracy"] = float(
        np.mean([r["n_cells_pred"] == r["n_cells_true"] for r in per_frame])
    ) if per_frame else float("nan")
    overall["n_frames"] = len(per_frame)

    by_stage: dict[int, dict] = {}
    by_n: dict[int, list[dict]] = defaultdict(list)
    for r in per_frame:
        by_n[r["n_cells_true"]].append(r)
    for n_true, rows in sorted(by_n.items()):
        by_stage[n_true] = {
            f"AP@{t}": mean_ap_at(rows, k) for k, t in enumerate(thresholds)
        }
        by_stage[n_true]["n_cells_accuracy"] = float(
            np.mean([r["n_cells_pred"] == r["n_cells_true"] for r in rows])
        )
        by_stage[n_true]["n_frames"] = len(rows)

    by_embryo: dict[str, dict] = {}
    by_e: dict[str, list[dict]] = defaultdict(list)
    for r in per_frame:
        by_e[r["embryo_id"]].append(r)
    for emb, rows in sorted(by_e.items()):
        by_embryo[emb] = {
            f"AP@{t}": mean_ap_at(rows, k) for k, t in enumerate(thresholds)
        }
        by_embryo[emb]["n_frames"] = len(rows)

    return {"overall": overall, "by_stage": by_stage, "by_embryo": by_embryo}


def format_summary(agg: dict, thresholds: list[float], header: str) -> str:
    lines = [header, ""]
    o = agg["overall"]
    lines.append(
        f"OVERALL ({o['n_frames']} frames):  "
        + "  ".join(f"AP@{t}={o[f'AP@{t}']:.3f}" for t in thresholds)
        + f"   n_cells_acc={o['n_cells_accuracy']:.3f}"
    )
    lines.append("")
    lines.append("By cell-count stage:")
    for n_true, m in agg["by_stage"].items():
        lines.append(
            f"  {n_true}-cell ({m['n_frames']:>3d} frames):  "
            + "  ".join(f"AP@{t}={m[f'AP@{t}']:.3f}" for t in thresholds)
            + f"   n_cells_acc={m['n_cells_accuracy']:.3f}"
        )
    lines.append("")
    lines.append("By embryo:")
    for emb, m in agg["by_embryo"].items():
        lines.append(
            f"  {emb} ({m['n_frames']:>3d} frames):  "
            + "  ".join(f"AP@{t}={m[f'AP@{t}']:.3f}" for t in thresholds)
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval")
    ap.add_argument("--run-name", type=str, default="baseline_cpsam")
    ap.add_argument(
        "--pretrained-model",
        type=str,
        default="cpsam",
        help="Either a known cellpose model name (e.g. 'cpsam') or a path "
        "to a fine-tuned checkpoint.",
    )
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "train.yaml",
        help="Pulled for: eval.iou_thresholds (otherwise default to [0.5, 0.75, 0.9])",
    )
    ap.add_argument("--diameter", type=float, default=None,
                    help="Force a specific diameter; default lets cellpose infer.")
    ap.add_argument("--flow-threshold", type=float, default=0.4)
    ap.add_argument("--cellprob-threshold", type=float, default=0.0)
    ap.add_argument("--max-cells", type=int, default=None,
                    help="Cap predicted cell count to top-K instances by area "
                    "(post-processing). None = no cap.")
    ap.add_argument("--min-cells", type=int, default=None,
                    help="If predicted cell count < N, retry with cellprob_threshold "
                    "lowered by 0.5, up to 2 retries. None = no floor.")
    ap.add_argument("--no-gpu", action="store_true")
    args = ap.parse_args()

    cfg = {}
    if args.config.exists():
        cfg = yaml.safe_load(args.config.read_text()) or {}
    thresholds = cfg.get("eval", {}).get("iou_thresholds", [0.5, 0.75, 0.9])

    out_dir = args.out / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [r for r in load_manifest(args.processed) if r["split"] == args.split]
    if not rows:
        raise SystemExit(f"No frames in split={args.split} in manifest")
    print(f"Evaluating {len(rows)} frames from split={args.split} "
          f"with model={args.pretrained_model}")

    use_gpu = not args.no_gpu and core.use_gpu()
    print(f"GPU: {use_gpu}")
    model = models.CellposeModel(gpu=use_gpu, pretrained_model=args.pretrained_model)

    per_frame: list[dict] = []
    timings: list[float] = []
    for r in tqdm(rows, desc=f"infer {args.split}"):
        img = tifffile.imread(args.processed / r["image_path"])
        gt = tifffile.imread(args.processed / r["mask_path"])
        # If the mask file is 4-channel (flow-augmented), take the integer-mask channel.
        if gt.ndim == 3:
            gt = gt[0]
        gt = gt.astype(np.int32)

        tic = time.time()
        pred = predict_with_count_constraints(
            model, img,
            diameter=args.diameter,
            flow_thr=args.flow_threshold,
            cellprob_thr=args.cellprob_threshold,
            max_cells=args.max_cells,
            min_cells=args.min_cells,
        )
        timings.append(time.time() - tic)

        ap_arr, tp, fp, fn = average_precision(gt, pred, threshold=thresholds)
        record = {
            "embryo_id": r["embryo_id"],
            "frame_idx": int(r["frame_idx"]),
            "n_cells_true": n_cells_in_mask(gt),
            "n_cells_pred": n_cells_in_mask(pred),
        }
        for k, t in enumerate(thresholds):
            record[f"ap@{t}"] = float(ap_arr[k])
            record[f"tp@{t}"] = int(tp[k])
            record[f"fp@{t}"] = int(fp[k])
            record[f"fn@{t}"] = int(fn[k])
        per_frame.append(record)

    # write per-frame csv
    csv_path = out_dir / "per_frame.csv"
    fieldnames = list(per_frame[0].keys())
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(per_frame)

    # aggregate + summary
    agg = aggregate(per_frame, thresholds)
    header = (
        f"run={args.run_name}  model={args.pretrained_model}  split={args.split}\n"
        f"diameter={args.diameter}  flow_threshold={args.flow_threshold}  "
        f"cellprob_threshold={args.cellprob_threshold}\n"
        f"mean inference time per frame: {np.mean(timings):.2f}s "
        f"(total {np.sum(timings):.1f}s)"
    )
    summary = format_summary(agg, thresholds, header)
    (out_dir / "summary.txt").write_text(summary)
    (out_dir / "summary.json").write_text(json.dumps(agg, indent=2))

    print()
    print(summary)
    print(f"wrote {csv_path.relative_to(ROOT)} and {(out_dir / 'summary.txt').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
