"""Pre-flight: 2 epochs of partial-unfreeze fine-tune to verify memory + timing.

Uses file-based loading (load_files=False) so memory stays bounded.
"""
import csv
import os
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
from cellpose import models, train as cp_train

_orig_get_batch = cp_train._get_batch
def _patched_get_batch(inds, data=None, labels=None, files=None, labels_files=None,
                       normalize_params={"normalize": False}, **kwargs):
    return _orig_get_batch(inds, data=data, labels=labels, files=files,
                           labels_files=labels_files, normalize_params=normalize_params)
cp_train._get_batch = _patched_get_batch

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
(ROOT / "outputs" / "preflight" / "models").mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader((ROOT / "data" / "processed" / "manifest.csv").open()))
train_rows = [r for r in rows if r["split"] == "train"][:16]
val_rows = [r for r in rows if r["split"] == "val"][:8]
train_files = [str(ROOT / "data" / "processed" / r["image_path"]) for r in train_rows]
train_lbl_files = [str(ROOT / "data" / "processed" / r["mask_path"]) for r in train_rows]
val_files = [str(ROOT / "data" / "processed" / r["image_path"]) for r in val_rows]
val_lbl_files = [str(ROOT / "data" / "processed" / r["mask_path"]) for r in val_rows]

model = models.CellposeModel(gpu=True, pretrained_model="cpsam")

# Partial freeze
for p in model.net.parameters():
    p.requires_grad = False
for blk in model.net.encoder.blocks[-6:]:
    for p in blk.parameters():
        p.requires_grad = True
for p in model.net.encoder.neck.parameters():
    p.requires_grad = True
for p in model.net.out.parameters():
    p.requires_grad = True

n_train = sum(p.numel() for p in model.net.parameters() if p.requires_grad)
n_total = sum(p.numel() for p in model.net.parameters())
print(f"Trainable params: {n_train:,} / {n_total:,} ({100*n_train/n_total:.1f}%)")
torch.cuda.reset_peak_memory_stats()

t0 = time.time()
cp_train.train_seg(
    model.net,
    train_files=train_files, train_labels_files=train_lbl_files,
    test_files=val_files, test_labels_files=val_lbl_files,
    load_files=False,
    learning_rate=1e-5, n_epochs=2, batch_size=4,
    weight_decay=1e-4, nimg_per_epoch=16, rescale=True,
    min_train_masks=2,
    save_path=str(ROOT / "outputs" / "preflight"),
    model_name="preflight", save_every=100,
)
elapsed = time.time() - t0
peak_gb = torch.cuda.max_memory_allocated() / 1e9
peak_res_gb = torch.cuda.max_memory_reserved() / 1e9
print(f"\nElapsed: {elapsed:.1f}s for 2 epochs of 16 images at batch_size=4 -> {elapsed/8:.2f}s per batch")
print(f"Peak allocated: {peak_gb:.2f} GB / 16.31 GB")
print(f"Peak reserved : {peak_res_gb:.2f} GB")
