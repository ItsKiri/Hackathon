"""Side-by-side comparison panels: GT vs baseline-cpsam vs fine-tuned predictions.

Each row is one test frame; three columns show the same image with three different
mask overlays (semi-transparent color tint per cell instance):
    1. Ground-truth (manual annotation, merged from 4 lineage binaries)
    2. Pretrained cpsam (no fine-tuning, with --diameter 500)
    3. Fine-tuned model (cellprob=-0.5, diameter=500, flow=0.5)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from cellpose import core, models

ROOT = Path(__file__).resolve().parent.parent

# Distinct, color-blind friendly palette for instance masks (up to ~10 cells)
PALETTE = np.array([
    [0, 0, 0],          # 0 = background
    [255, 80, 80],      # red
    [80, 200, 80],      # green
    [80, 80, 255],      # blue
    [255, 200, 60],     # yellow
    [200, 80, 200],     # magenta
    [80, 200, 200],     # cyan
    [255, 140, 60],     # orange
    [180, 100, 220],    # purple
    [120, 200, 120],    # mint
    [220, 120, 100],    # salmon
], dtype=np.uint8)


def overlay_mask_on_image(img: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Return RGB array with semi-transparent color tint per instance label."""
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    rgb = np.stack([img, img, img], axis=-1)  # grayscale -> RGB
    out = rgb.copy().astype(np.float32)

    # remap mask labels to palette indices (1..N)
    labels = sorted(int(L) for L in np.unique(mask) if L > 0)
    for new_id, L in enumerate(labels, start=1):
        if new_id >= len(PALETTE):
            new_id = (new_id % (len(PALETTE) - 1)) + 1
        m = mask == L
        out[m] = (1 - alpha) * out[m] + alpha * PALETTE[new_id]
    return np.clip(out, 0, 255).astype(np.uint8)


def make_panel(img, gt_mask, baseline_mask, finetune_mask, title: str, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(overlay_mask_on_image(img, gt_mask))
    axes[0].set_title(f"Ground truth ({(np.unique(gt_mask) > 0).sum()} cells)")
    axes[0].axis("off")

    axes[1].imshow(overlay_mask_on_image(img, baseline_mask))
    axes[1].set_title(f"Pretrained cpsam ({(np.unique(baseline_mask) > 0).sum()} predicted)")
    axes[1].axis("off")

    axes[2].imshow(overlay_mask_on_image(img, finetune_mask))
    axes[2].set_title(f"Fine-tuned ({(np.unique(finetune_mask) > 0).sum()} predicted)")
    axes[2].axis("off")

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=80, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "comparison")
    ap.add_argument("--finetuned-model", type=str, required=True)
    ap.add_argument("--frames", nargs="+", default=None,
                    help="Frames to compare in 'embryo:frame' form. Default: a curated set.")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((args.processed / "manifest.csv").open()))
    test_rows = {(r["embryo_id"], int(r["frame_idx"])): r for r in rows if r["split"] == "test"}

    if args.frames:
        wanted = []
        for spec in args.frames:
            emb, fr = spec.rsplit(":", 1)
            wanted.append((emb, int(fr)))
    else:
        # Curated: cover 2/3/4-cell stages, control + RNAi, best & worst embryos.
        wanted = [
            ("3c", 10),    # 2-cell, control, best embryo (3c)
            ("3c", 50),    # 4-cell, control, best embryo
            ("2c", 10),    # 2-cell, control, worst control embryo
            ("2c", 50),    # 4-cell, control, worst control embryo
            ("Z/m56/1d", 30),  # 2-cell, mex56 RNAi
            ("Z/m56/1d", 65),  # 4-cell, mex56 RNAi
            ("Z/po1/2c", 30),  # 2-cell, po1 RNAi
            ("Z/po1/2c", 50),  # 4-cell, po1 RNAi
        ]

    # Filter to ones actually in the manifest
    chosen = []
    for emb, fr in wanted:
        if (emb, fr) in test_rows:
            chosen.append(test_rows[(emb, fr)])
        else:
            # find nearest available frame for that embryo
            cands = sorted(
                [(abs(int(r["frame_idx"]) - fr), r)
                 for (e, _), r in test_rows.items() if e == emb]
            )
            if cands:
                chosen.append(cands[0][1])
                print(f"  note: {emb}:{fr} not in test split, using {emb}:{cands[0][1]['frame_idx']}")

    if not chosen:
        raise SystemExit("No matching test frames found for the requested ids")

    print(f"Loading {len(chosen)} frames to compare...")

    use_gpu = core.use_gpu()
    print("Loading pretrained baseline (cpsam)...")
    baseline_model = models.CellposeModel(gpu=use_gpu, pretrained_model="cpsam")
    print("Loading fine-tuned checkpoint...")
    finetune_model = models.CellposeModel(gpu=use_gpu, pretrained_model=args.finetuned_model)

    for r in chosen:
        emb = r["embryo_id"]
        fr = int(r["frame_idx"])
        n_cells_true = int(r["n_cells"])
        cond = r["condition"]
        img_path = args.processed / r["image_path"]
        msk_path = args.processed / r["mask_path"]

        img = tifffile.imread(img_path)
        gt = tifffile.imread(msk_path)
        if gt.ndim == 3:
            gt = gt[0]
        gt = gt.astype(np.int32)

        # Pretrained baseline: only --diameter 500 (the only thing that made it work at all).
        b_pred, _, _ = baseline_model.eval(img, diameter=500)
        b_pred = b_pred.astype(np.int32)

        # Fine-tuned: best inference settings from val sweep.
        f_pred, _, _ = finetune_model.eval(
            img, diameter=500,
            cellprob_threshold=-0.5,
            flow_threshold=0.5,
        )
        f_pred = f_pred.astype(np.int32)

        title = f"{emb} (frame {fr}, {cond}, {n_cells_true}-cell stage)"
        safe_id = emb.replace("/", "_")
        out_path = args.out / f"{safe_id}_t{fr:03d}.png"
        make_panel(img, gt, b_pred, f_pred, title, out_path)
        print(f"  wrote {out_path.relative_to(ROOT)}  "
              f"GT={n_cells_true}, baseline={(np.unique(b_pred)>0).sum()}, "
              f"finetuned={(np.unique(f_pred)>0).sum()}")


if __name__ == "__main__":
    main()
