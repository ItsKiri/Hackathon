"""Partial-unfreeze fine-tune of Cellpose-SAM on the cell-division dataset (29 embryos).

Plan (revised after pre-flight; full fine-tune was too slow to fit the 2-hour budget):
    - Unfreeze last 6 ViT blocks + neck + readout (~75M params, ~25%).
    - Stratified sampling that balances both n_cells stages and conditions.
    - nimg_per_epoch=500 to keep epoch wall-clock predictable.
    - Save every 5 epochs; pick best-by-val-loss checkpoint at the end.

Outputs land under outputs/train/<run_name>/:
    models/cpsam_celldiv             final checkpoint
    models/cpsam_celldiv_epoch_NNNN  intermediate snapshots
    train_log.json                   config + losses + best-checkpoint info
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import tifffile
import yaml
from cellpose import core, models, train
from tqdm import tqdm


# Cellpose 4.x bug: when load_files=False and data isn't pre-normalized,
# train_seg calls _get_batch with channel_axis= kwarg, but _get_batch's
# signature doesn't accept it. Monkey-patch to swallow unknown kwargs so
# the file-streaming path works.
_orig_get_batch = train._get_batch
def _patched_get_batch(inds, data=None, labels=None, files=None, labels_files=None,
                       normalize_params={"normalize": False}, **kwargs):
    return _orig_get_batch(inds, data=data, labels=labels, files=files,
                           labels_files=labels_files, normalize_params=normalize_params)
train._get_batch = _patched_get_batch

ROOT = Path(__file__).resolve().parent.parent


def load_split_paths(processed: Path, split: str) -> tuple[list[str], list[str], list[dict]]:
    """Return (image_paths, mask_paths, manifest_rows) for a split.

    File-based instead of in-memory — cellpose's train_seg can take file paths
    via train_files/train_labels_files and reads each batch on demand. With
    4-channel float32 flow-augmented masks averaging ~24 MB each, holding the
    whole training set in RAM would exceed 30 GB system memory.
    """
    rows = [r for r in csv.DictReader((processed / "manifest.csv").open())
            if r["split"] == split]
    image_paths = [str(processed / r["image_path"]) for r in rows]
    mask_paths = [str(processed / r["mask_path"]) for r in rows]
    return image_paths, mask_paths, rows


def build_balanced_probs(rows: list[dict]) -> np.ndarray:
    """Per-frame selection weights that equalize (n_cells, condition) cells.

    Each (stage, condition) cell gets total mass 1/n_cells_total. Within a cell,
    frames share the mass equally. Cells with zero frames are skipped (so an
    impossible (3-cell, mex56) cell doesn't waste mass).
    """
    cells: dict[tuple, list[int]] = {}
    for i, r in enumerate(rows):
        key = (int(r["n_cells"]), r["condition"])
        cells.setdefault(key, []).append(i)
    n_cells = len(cells)
    probs = np.zeros(len(rows), dtype=np.float64)
    for indices in cells.values():
        share = (1.0 / n_cells) / len(indices)
        for i in indices:
            probs[i] = share
    probs /= probs.sum()
    return probs


def best_checkpoint_by_val_loss(
    save_dir: Path, model_name: str, train_losses: np.ndarray, test_losses: np.ndarray
) -> tuple[Path, int]:
    """Return path to best snapshot by val loss and the epoch index it represents.

    Cellpose only records val loss every ~10 epochs; with save_every=5 we have
    snapshots at 0, 5, 10, ..., n_epochs. Match val-loss-non-zero epochs to
    the nearest available snapshot (rounded down to a multiple of save_every).
    """
    nz = [(i, float(test_losses[i])) for i in range(len(test_losses)) if test_losses[i] > 0]
    if not nz:
        # No val losses recorded — fall back to final model.
        return save_dir / model_name, len(test_losses) - 1
    best_epoch, best_loss = min(nz, key=lambda x: x[1])
    # find a saved snapshot at or before this epoch
    candidates = sorted(save_dir.glob(f"{model_name}_epoch_*"))
    snapshot_epochs = []
    for p in candidates:
        try:
            ep = int(p.name.rsplit("_epoch_", 1)[1])
            snapshot_epochs.append((ep, p))
        except (ValueError, IndexError):
            continue
    snapshot_epochs.sort()
    chosen = None
    for ep, p in snapshot_epochs:
        if ep <= best_epoch:
            chosen = (ep, p)
    # If best epoch is the final epoch (n_epochs - 1), use the final model
    final_path = save_dir / model_name
    if final_path.exists() and (chosen is None or best_epoch >= snapshot_epochs[-1][0]):
        return final_path, best_epoch
    if chosen is None:
        return final_path, best_epoch
    return chosen[1], best_epoch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "train")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "train.yaml")
    ap.add_argument("--run-name", type=str, default="full_finetune")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--nimg-per-epoch", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--unfreeze-blocks", type=int, default=6,
                    help="Number of trailing ViT blocks to unfreeze (out of 24).")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text()) or {}
    weight_decay = cfg.get("optim", {}).get("weight_decay", 1e-4)

    train_img_paths, train_lbl_paths, train_rows = load_split_paths(args.processed, "train")
    val_img_paths, val_lbl_paths, val_rows = load_split_paths(args.processed, "val")

    train_probs = build_balanced_probs(train_rows)
    print(f"\nTrain split: {len(train_img_paths)} frames")
    by_stage_cond: dict[tuple, int] = {}
    for r in train_rows:
        by_stage_cond[(int(r["n_cells"]), r["condition"])] = (
            by_stage_cond.get((int(r["n_cells"]), r["condition"]), 0) + 1
        )
    print("Train (n_cells, condition) cells (balanced — each gets equal mass per epoch):")
    for k in sorted(by_stage_cond):
        n_in_cell = by_stage_cond[k]
        print(f"  {k}: {n_in_cell} frames")
    print(f"Val split: {len(val_img_paths)} frames")
    print(f"nimg_per_epoch: {args.nimg_per_epoch}  -> ~{args.nimg_per_epoch/args.batch_size:.0f} batches/epoch")

    use_gpu = core.use_gpu()
    print(f"\nGPU: {use_gpu}")
    model = models.CellposeModel(gpu=use_gpu, pretrained_model="cpsam")

    # Partial unfreeze: freeze everything, then unfreeze last N ViT blocks + neck + readout.
    # First pass: full freeze.
    for p in model.net.parameters():
        p.requires_grad = False
    # Unfreeze last N blocks
    n_unfreeze_blocks = args.unfreeze_blocks
    for blk in model.net.encoder.blocks[-n_unfreeze_blocks:]:
        for p in blk.parameters():
            p.requires_grad = True
    # Unfreeze the neck (the final conv reducer in the encoder)
    for p in model.net.encoder.neck.parameters():
        p.requires_grad = True
    # Unfreeze readout
    for p in model.net.out.parameters():
        p.requires_grad = True

    n_total = sum(p.numel() for p in model.net.parameters())
    n_trainable = sum(p.numel() for p in model.net.parameters() if p.requires_grad)
    print(
        f"Partial fine-tune (last {n_unfreeze_blocks} blocks + neck + readout). "
        f"Trainable params: {n_trainable:,} of {n_total:,} "
        f"({100.0 * n_trainable / n_total:.1f}%)"
    )

    run_dir = args.out / args.run_name
    (run_dir / "models").mkdir(parents=True, exist_ok=True)
    model_name = "cpsam_celldiv"

    log = {
        "run_name": args.run_name,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "weight_decay": weight_decay,
        "nimg_per_epoch": args.nimg_per_epoch,
        "save_every": args.save_every,
        "n_train": len(train_img_paths),
        "n_val": len(val_img_paths),
        "n_total_params": n_total,
        "n_trainable_params": n_trainable,
        "min_train_masks": 2,
        "rescale": True,
    }
    print("\nTraining config:", json.dumps(log, indent=2))

    t0 = time.time()
    saved_path, train_losses, test_losses = train.train_seg(
        model.net,
        train_files=train_img_paths,
        train_labels_files=train_lbl_paths,
        train_probs=train_probs,
        test_files=val_img_paths,
        test_labels_files=val_lbl_paths,
        load_files=False,  # explicit: stream batches from disk; do NOT pre-load
                           # the full dataset into RAM (would be ~58 GB for our
                           # 4-channel float32 flow-augmented masks).
        learning_rate=args.lr,
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        weight_decay=weight_decay,
        nimg_per_epoch=args.nimg_per_epoch,
        rescale=True,
        min_train_masks=2,
        save_path=str(run_dir),
        save_every=args.save_every,
        save_each=True,
        model_name=model_name,
    )
    elapsed = time.time() - t0
    print(f"\nTraining finished in {elapsed/60:.1f} min")
    print(f"Saved final checkpoint: {saved_path}")

    # Pick best-by-val-loss snapshot
    best_path, best_epoch = best_checkpoint_by_val_loss(
        run_dir / "models", model_name, train_losses, test_losses
    )
    # Stage a "best.pt" copy so eval can refer to it stably
    best_link = run_dir / "models" / "best"
    if best_link.exists():
        best_link.unlink()
    shutil.copy(best_path, best_link)

    log["elapsed_seconds"] = elapsed
    log["final_checkpoint"] = str(saved_path)
    log["best_checkpoint_source"] = str(best_path)
    log["best_checkpoint_epoch"] = best_epoch
    log["best_checkpoint_path"] = str(best_link)
    log["train_losses"] = [float(x) for x in train_losses]
    log["test_losses"] = [float(x) for x in test_losses]
    (run_dir / "train_log.json").write_text(json.dumps(log, indent=2))

    print("\nLoss summary (epochs with recorded val loss):")
    for i, l in enumerate(test_losses):
        if l > 0:
            marker = " <-- best" if i == best_epoch else ""
            print(f"  epoch {i:>3d}: train={train_losses[i]:.4f}  val={l:.4f}{marker}")

    print(f"\nBest checkpoint -> {best_link}")
    print(f"For evaluation: scripts/eval.py --pretrained-model {best_link}")


if __name__ == "__main__":
    main()
