"""Render sanity-check overlay PNGs from preprocessed (image, mask) pairs.

Each output PNG is a 3-panel figure: raw image | image with mask outlines | mask alone.
Used both as an automated spot-check during preprocessing and to investigate specific
manifest rows that look anomalous.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from skimage.segmentation import find_boundaries

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED = ROOT / "data" / "processed"
DEFAULT_OUT = ROOT / "outputs" / "sanity"

LABEL_COLORS = np.array([
    [0, 0, 0],          # 0 = background (unused)
    [255, 80, 80],      # 1 = Ant_ABa  -> red
    [80, 200, 80],      # 2 = ABp      -> green
    [80, 80, 255],      # 3 = EMS      -> blue
    [255, 200, 60],     # 4 = Post_P1_2 -> yellow
], dtype=np.uint8)


def render_panel(img: np.ndarray, mask: np.ndarray, title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("image")
    axes[0].axis("off")

    axes[1].imshow(img, cmap="gray", vmin=0, vmax=255)
    boundaries = find_boundaries(mask, mode="thick")
    overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
    for label_id in range(1, 5):
        bnd = boundaries & (mask == label_id)
        overlay[bnd] = [*LABEL_COLORS[label_id], 255]
    axes[1].imshow(overlay)
    axes[1].set_title(f"image + mask boundaries ({title})")
    axes[1].axis("off")

    color_mask = LABEL_COLORS[mask.clip(0, 4)]
    axes[2].imshow(color_mask)
    axes[2].set_title("mask (colored by lineage)")
    axes[2].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=80, bbox_inches="tight")
    plt.close(fig)


def find_pairs(manifest_path: Path) -> list[dict]:
    return list(csv.DictReader(manifest_path.open()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--frames",
        nargs="*",
        default=None,
        help="Specific frames to render, formatted '<embryo>:<frame_idx>' "
        "(e.g. '3b:6 3a:45'). If omitted, samples N random frames per split.",
    )
    ap.add_argument(
        "--n-random", type=int, default=4,
        help="When --frames is not given, render this many random frames per split.",
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = find_pairs(args.processed / "manifest.csv")

    selected: list[dict] = []
    if args.frames:
        wanted = set()
        for spec in args.frames:
            emb, fr = spec.split(":")
            wanted.add((emb, int(fr)))
        for r in rows:
            if (r["embryo_id"], int(r["frame_idx"])) in wanted:
                selected.append(r)
        missing = wanted - {(r["embryo_id"], int(r["frame_idx"])) for r in selected}
        if missing:
            print(f"warning: {len(missing)} requested frames not in manifest: {missing}")
    else:
        rng = random.Random(args.seed)
        by_split: dict[str, list[dict]] = {}
        for r in rows:
            by_split.setdefault(r["split"], []).append(r)
        for split, lst in by_split.items():
            selected.extend(rng.sample(lst, k=min(args.n_random, len(lst))))

    for r in selected:
        img = tifffile.imread(args.processed / r["image_path"])
        mask = tifffile.imread(args.processed / r["mask_path"])
        title = (
            f"{r['embryo_id']} t={int(r['frame_idx']):03d} "
            f"split={r['split']} n_cells={r['n_cells']}"
        )
        out_path = args.out / f"{r['embryo_id']}_t{int(r['frame_idx']):03d}.png"
        render_panel(img, mask, title, out_path)
        print(f"wrote {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
