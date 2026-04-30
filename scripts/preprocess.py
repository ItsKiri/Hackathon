"""Convert raw cell-division dataset (per-embryo MAX TIF + 4 binary lineage masks) into
the flat (image, flow-augmented mask) pair layout Cellpose's training loader expects.

Layout produced under data/processed/:
    <embryo>_t<NNN>.tif         uint8 image
    <embryo>_t<NNN>_masks.tif   float32 (4, H, W) mask + cell-prob + Y-flow + X-flow
                                (precomputed flows so cellpose skips the slow per-image
                                diffusion step at training time — line 250 in dynamics.py)
    manifest.csv                index across all written pairs

Rules baked in (decided in project discussion):
    - uint16 inputs are rescaled to uint8 with a per-video [0.1, 99.9] percentile clip
    - 4 binary lineage stacks (Ant_ABa / ABp / EMS / Post_P1_2) are merged into one
      integer-labeled mask per frame; ~0.3-1% boundary-overlap pixels are resolved
      by argmax of the per-mask interior distance transform
    - frames whose merged mask has fewer than 2 cells are skipped (handles 2c's empty
      tail and the partial-annotation 1-cell cases visually verified earlier)
    - splits and condition labels assigned from configs/splits.yaml
    - filename quirks tolerated: Binary_Mask_/Mask_/Binery_Mask_ prefixes, _2 suffix
    - flows precomputed via dynamics.labels_to_flows on GPU
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import tifffile
import torch
import yaml
from cellpose import dynamics
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

LINEAGES = ["Ant_ABa", "ABp", "EMS", "Post_P1_2"]
RAW_BASE = Path(
    "/home/u5663603/data/CellDivision/"
    "20260419_ZIF1 L4440_2 channels TIFs and MAX"
)


def find_embryo_paths() -> dict[str, dict]:
    """Locate the MAX TIF and mask folder for each known embryo.

    Returns a dict keyed by embryo id (e.g. '2a', 'A/L/1c', 'Z/po1/2c') with
    keys 'max', 'masks', 'condition'.

    Conditions assigned from path:
      - existing 2*/3* (top-level) and Z/L (none in data) -> ZIF1_L4440 (control)
      - A/L/* -> EGD1107_L4440 (control, different strain)
      - A/m56/* -> EGD1107_mex56
      - Z/m56/* -> ZIF1_mex56
      - Z/po1/* -> ZIF1_po1
    """
    embryos: dict[str, dict] = {}

    # 2a: legacy top-level layout
    embryos["2a"] = {
        "max": RAW_BASE / "MAX_20260419_ZIF1 L4440_02a1.tif",
        "masks": RAW_BASE / "MAX masks",
        "condition": "ZIF1_L4440",
    }
    # 2b/2c/3a-3e: each in its own subfolder
    for emb in ["2b", "2c", "3a", "3b", "3c", "3d", "3e"]:
        folder = RAW_BASE / emb
        max_files = list(folder.glob("MAX_*.tif"))
        if len(max_files) != 1:
            raise RuntimeError(
                f"Expected exactly one MAX_*.tif under {folder}, found {len(max_files)}"
            )
        embryos[emb] = {
            "max": max_files[0],
            "masks": folder,
            "condition": "ZIF1_L4440",
        }

    # A/L, A/m56, Z/m56, Z/po1: nested layout
    condition_map = {
        ("A", "L"): "EGD1107_L4440",
        ("A", "m56"): "EGD1107_mex56",
        ("Z", "m56"): "ZIF1_mex56",
        ("Z", "po1"): "ZIF1_po1",
    }
    for (top, mid), cond in condition_map.items():
        parent = RAW_BASE / top / mid
        if not parent.exists():
            continue
        for sub in sorted(parent.iterdir()):
            if not sub.is_dir() or sub.name.startswith("."):
                continue
            max_files = [p for p in sub.glob("MAX_*.tif") if not p.name.startswith("._")]
            if not max_files:
                continue
            if len(max_files) > 1:
                raise RuntimeError(f"Multiple MAX files under {sub}: {max_files}")
            eid = f"{top}/{mid}/{sub.name}"
            embryos[eid] = {
                "max": max_files[0],
                "masks": sub,
                "condition": cond,
            }
    return embryos


# Patterns for each lineage mask file, in priority order. The matcher tolerates
# Binary_Mask_/Mask_/Binery_Mask_ prefixes and an optional _<digit> suffix.
_PREFIX_RE = re.compile(r"^(Binary_Mask_|Mask_|Binery_Mask_)")
_SUFFIX_RE = re.compile(r"_\d+$")  # e.g. _2 in 'Binary_Mask_Ant_ABa_2.tif'


def find_lineage_file(mask_dir: Path, lineage: str) -> Path | None:
    """Find the binary mask file for a given lineage, tolerating known typos.

    Two passes:
    1. Exact match on lineage name with any of the known prefixes
       (catches Post_P1_2, which itself ends in _2 — must not be stripped).
    2. Strip a trailing _<digit> suffix and re-match (catches Ant_ABa_2 etc).
    """
    candidates = []
    for path in mask_dir.iterdir():
        if not path.is_file() or path.name.startswith("."):
            continue
        if not path.name.endswith(".tif"):
            continue
        stem = path.stem
        prefix_match = _PREFIX_RE.match(stem)
        if not prefix_match:
            continue
        rest = stem[prefix_match.end():]
        candidates.append((path, rest))
    # Pass 1: exact match
    for path, rest in candidates:
        if rest == lineage:
            return path
    # Pass 2: strip trailing _<digit>
    for path, rest in candidates:
        if _SUFFIX_RE.sub("", rest) == lineage:
            return path
    return None


def percentile_rescale_to_uint8(
    arr: np.ndarray, lo_pct: float = 0.1, hi_pct: float = 99.9
) -> np.ndarray:
    """Scale a uint16 (or any-dtype) array to uint8 using a robust percentile clip.

    Percentiles are computed once over the entire video to preserve relative
    intensities across frames within an embryo.
    """
    if arr.dtype == np.uint8:
        return arr
    lo, hi = np.percentile(arr, (lo_pct, hi_pct))
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.uint8)
    scaled = (arr.astype(np.float32) - lo) / (hi - lo)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def merge_lineage_masks(binaries: np.ndarray) -> np.ndarray:
    """Merge 4 binary masks into a single integer-labeled mask.

    Args:
        binaries: shape (4, H, W) bool — one binary mask per lineage.

    Returns:
        shape (H, W) int16 with values in {0, 1, 2, 3, 4}; 0=background.
    """
    if binaries.shape[0] != 4:
        raise ValueError(f"expected 4 lineages, got {binaries.shape[0]}")
    if binaries.dtype != bool:
        binaries = binaries > 0

    coverage = binaries.sum(axis=0)
    out = np.zeros(binaries.shape[1:], dtype=np.int16)

    for i in range(4):
        sole = (coverage == 1) & binaries[i]
        out[sole] = i + 1

    overlap = coverage >= 2
    if overlap.any():
        depths = np.stack([distance_transform_edt(b) for b in binaries], axis=0)
        winner = np.argmax(depths, axis=0)
        out[overlap] = (winner[overlap] + 1).astype(np.int16)

    return out


def load_lineage_stack(mask_dir: Path) -> np.ndarray:
    """Load the 4 binary lineage stacks for one embryo as a (4, T, H, W) bool array."""
    stacks = []
    missing = []
    for name in LINEAGES:
        path = find_lineage_file(mask_dir, name)
        if path is None:
            missing.append(name)
            continue
        stacks.append(tifffile.imread(path) > 0)
    if missing:
        raise FileNotFoundError(f"{mask_dir}: missing lineages {missing}")
    # Verify all stacks have matching T/H/W
    shapes = {s.shape for s in stacks}
    if len(shapes) != 1:
        raise ValueError(f"{mask_dir}: lineage stack shapes don't match: {shapes}")
    return np.stack(stacks, axis=0)


def process_embryo(
    embryo_id: str,
    info: dict,
    out_dir: Path,
    split: str,
    device: torch.device,
    save_flows_for_split: set[str],
) -> list[dict]:
    image_stack = tifffile.imread(info["max"])
    if image_stack.ndim != 3:
        raise ValueError(
            f"{embryo_id}: expected (T, H, W) MAX stack, got shape {image_stack.shape}"
        )
    image_stack = percentile_rescale_to_uint8(image_stack)
    lineage_stack = load_lineage_stack(info["masks"])  # (4, T, H, W)
    T = image_stack.shape[0]
    if lineage_stack.shape[1] != T:
        raise ValueError(
            f"{embryo_id}: image T={T} != mask T={lineage_stack.shape[1]}"
        )

    safe_id = embryo_id.replace("/", "_")
    rows: list[dict] = []
    # Collect frames first so we can batch-flow-compute (one labels_to_flows call).
    pending = []
    for t in range(T):
        merged = merge_lineage_masks(lineage_stack[:, t])
        labels = np.unique(merged)
        n_cells = int((labels > 0).sum())
        if n_cells < 2:
            continue
        pending.append((t, merged, n_cells))

    # Precompute flows only for splits that will be used as supervision targets
    # (train + val). Test masks stay as plain integer arrays (cellpose only needs
    # them for AP scoring at inference time).
    compute_flows = split in save_flows_for_split
    if compute_flows and pending:
        masks_list = [p[1] for p in pending]
        flows = dynamics.labels_to_flows(masks_list, device=device)
        # flows[i] has shape (4, H, W): mask, cellprob_binary, Y-flow, X-flow
    else:
        flows = [None] * len(pending)

    for (t, merged, n_cells), flow in zip(pending, flows):
        stem = f"{safe_id}_t{t:03d}"
        img_out = out_dir / f"{stem}.tif"
        msk_out = out_dir / f"{stem}_masks.tif"
        tifffile.imwrite(img_out, image_stack[t], compression="zlib")
        if flow is not None:
            tifffile.imwrite(msk_out, flow.astype(np.float32), compression="zlib")
        else:
            tifffile.imwrite(msk_out, merged, compression="zlib")

        rows.append(
            {
                "embryo_id": embryo_id,
                "frame_idx": t,
                "n_cells": n_cells,
                "split": split,
                "condition": info["condition"],
                "height": image_stack.shape[1],
                "width": image_stack.shape[2],
                "image_path": img_out.name,
                "mask_path": msk_out.name,
                "has_flows": flow is not None,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=Path(__file__).resolve().parent.parent / "data" / "processed",
        type=Path,
    )
    parser.add_argument(
        "--splits",
        default=Path(__file__).resolve().parent.parent / "configs" / "splits.yaml",
        type=Path,
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    splits_cfg = yaml.safe_load(args.splits.read_text())
    embryo_to_split: dict[str, str] = {}
    for split_name, ids in splits_cfg.items():
        for emb in ids:
            embryo_to_split[emb] = split_name

    embryos = find_embryo_paths()
    missing = set(embryo_to_split) - set(embryos)
    if missing:
        raise RuntimeError(
            f"splits.yaml references unknown embryos: {sorted(missing)}\n"
            f"Available: {sorted(embryos)}"
        )

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using device for flow precomputation: {device}")
    save_flows_for_split = {"train", "val"}

    all_rows: list[dict] = []
    for emb in tqdm(sorted(embryos), desc="embryos"):
        if emb not in embryo_to_split:
            tqdm.write(f"  skipping {emb}: not assigned in splits.yaml")
            continue
        rows = process_embryo(
            emb, embryos[emb], args.out, embryo_to_split[emb],
            device=device, save_flows_for_split=save_flows_for_split,
        )
        all_rows.extend(rows)
        tqdm.write(
            f"  {emb} ({embryo_to_split[emb]}, {embryos[emb]['condition']}): "
            f"wrote {len(rows)} frames"
        )

    manifest_path = args.out / "manifest.csv"
    fieldnames = [
        "embryo_id", "frame_idx", "n_cells", "split", "condition",
        "height", "width", "image_path", "mask_path", "has_flows",
    ]
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nWrote {len(all_rows)} (image, mask) pairs and manifest to {args.out}")
    # breakdown by split, then by condition
    print("\nFrames by split / cell count:")
    for split in ("train", "val", "test"):
        rows = [r for r in all_rows if r["split"] == split]
        if not rows:
            continue
        by_n = {}
        for r in rows:
            by_n[r["n_cells"]] = by_n.get(r["n_cells"], 0) + 1
        breakdown = ", ".join(f"{n}-cell={by_n.get(n, 0)}" for n in sorted(by_n))
        print(f"  {split:5s} (n={len(rows):4d}): {breakdown}")
    print("\nFrames by split / condition:")
    for split in ("train", "val", "test"):
        rows = [r for r in all_rows if r["split"] == split]
        if not rows:
            continue
        by_c = {}
        for r in rows:
            by_c[r["condition"]] = by_c.get(r["condition"], 0) + 1
        for c in sorted(by_c):
            print(f"  {split:5s}  {c:18s}: {by_c[c]}")


if __name__ == "__main__":
    main()
