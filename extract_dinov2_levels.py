#!/usr/bin/env python
"""Extract 4-level DINOv2-base patch tokens for TriMED.

Why DINOv2-base: `facebook/dinov2-base` is pretrained on ImageNet-22k->1k
only (no medical corpus), so it has **no MIMIC-CXR overlap**.  EVA-X,
RAD-DINO, CXformer and BioViL-T are all pretrained on MIMIC-CXR and are
therefore excluded from the main results.

Pipeline
  image -> resize 256 (bicubic) -> center crop 224 -> ImageNet norm
  -> DINOv2-base, output_hidden_states
  -> layers [3, 6, 9, 12], drop CLS -> 16x16 patch tokens
  -> adaptive avg pool to 8x8 / 4x4 / 2x2 / 1x1
  -> c1 (64 tokens) ... c4 (1 token), each 768-d

Usage
  # 1) extract once for the whole CXR manifest
  python extract_dinov2_levels.py --stage extract

  # 2) join to each task/split's hadm order
  python extract_dinov2_levels.py --stage join

  # smoke test
  python extract_dinov2_levels.py --stage extract --limit 32
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

DATA_ROOT = Path(os.environ.get("TRIMED_DATA_ROOT", "./data"))
FW = DATA_ROOT
SHARED = DATA_ROOT / "shared"
MANIFEST = SHARED / "cxr_manifest_task.csv"
OUT_NPZ = SHARED / "cxr_dinov2_levels.npz"
OUT_META = SHARED / "cxr_dinov2_levels_meta.json"

TASKS = ("AF", "HF", "AHF", "CI")
SPLITS = ("train", "val", "test")
LAYERS = (3, 6, 9, 12)            # hidden_states indices (0 = embeddings)
GRIDS = ((8, 8), (4, 4), (2, 2), (1, 1))
IMG_SIZE = 224


class CXRDataset(Dataset):
    def __init__(self, paths, tfm):
        self.paths = paths
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tfm(img), i


def build_tfm():
    return transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def extract(args):
    from transformers import AutoModel

    m = pd.read_csv(MANIFEST)
    m = m[m["jpg_exists"].astype(bool)].reset_index(drop=True)
    if args.limit:
        m = m.head(args.limit)
    n = len(m)
    paths = m["jpg_path"].tolist()
    print(f"[extract] {n:,} images | layers {LAYERS} | grids {GRIDS}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(
        "facebook/dinov2-base", output_hidden_states=True).to(dev).eval()
    print(f"[extract] params {sum(p.numel() for p in model.parameters())/1e6:.2f} M")

    dl = DataLoader(CXRDataset(paths, build_tfm()), batch_size=args.batch_size,
                    shuffle=False, num_workers=args.workers, pin_memory=True)
    out = [np.zeros((n, g[0] * g[1], 768), dtype=np.float16) for g in GRIDS]
    t0 = time.time()
    done = 0
    for x, idx in dl:
        x = x.to(dev, non_blocking=True)
        hs = model(pixel_values=x, output_hidden_states=True).hidden_states
        idx = idx.numpy()
        for li, layer in enumerate(LAYERS):
            tok = hs[layer][:, 1:, :]                      # drop CLS (B,256,768)
            b, npatch, c = tok.shape
            side = int(round(npatch ** 0.5))
            fmap = tok.transpose(1, 2).reshape(b, c, side, side)
            pooled = F.adaptive_avg_pool2d(fmap, GRIDS[li])  # (B,768,h,w)
            flat = pooled.flatten(2).transpose(1, 2)         # (B,h*w,768)
            out[li][idx] = flat.float().cpu().numpy().astype(np.float16)
        done += len(idx)
        if done % (args.batch_size * 20) < args.batch_size:
            print(f"  {done:,}/{n:,}  ({time.time()-t0:.0f}s)")

    np.savez(OUT_NPZ, hadm_id=m["hadm_id"].to_numpy(np.int64),
             subject_id=m["subject_id"].to_numpy(np.int64),
             c1=out[0], c2=out[1], c3=out[2], c4=out[3],
             grid=np.asarray(GRIDS, dtype=np.int64))
    meta = {
        "encoder": "facebook/dinov2-base",
        "pretrained": "ImageNet-22k -> 1k (LVD-142M); NO medical corpus",
        "params": int(sum(p.numel() for p in model.parameters())),
        "n_images": n, "layers": list(LAYERS),
        "grids": [list(g) for g in GRIDS],
        "input": f"resize 256 -> center crop {IMG_SIZE}, ImageNet norm",
    }
    json.dump(meta, open(OUT_META, "w"), indent=1)
    print(f"[extract] done -> {OUT_NPZ} ({OUT_NPZ.stat().st_size/1e9:.2f} GB)")


def join(_args):
    z = np.load(OUT_NPZ, allow_pickle=False)
    g_hadm = z["hadm_id"].astype("int64")
    key = {int(h): i for i, h in enumerate(g_hadm)}
    # np.load does NOT cache npz members: z[name] re-reads the whole member on
    # every access.  Load each member exactly once (c1 alone is ~2.3 GB).
    g_arr = {name: z[name] for name in ("c1", "c2", "c3", "c4")}
    print(f"[join] global pool {len(key):,} hadm | "
          f"c1 {g_arr['c1'].shape} {g_arr['c1'].nbytes/1e9:.2f} GB")

    for task in TASKS:
        for split in SPLITS:
            # IMPORTANT: aligned_{split}.npz is the row-order reference used by
            # cqf_data.load_split (EHR / labels / ECG); join in that order.
            src = FW / task / f"aligned_{split}.npz"
            if not src.exists():
                print(f"  skip missing {src}")
                continue
            a = np.load(src, allow_pickle=False)
            hadm = a["hadm_id"].astype("int64")
            n = len(hadm)
            idx = np.fromiter((key.get(int(h), -1) for h in hadm),
                              dtype=np.int64, count=n)
            valid = idx >= 0
            dst = FW / task / f"aligned_cxr_dinov2_{split}.npz"
            arrs = {}
            for name, g in zip(("c1", "c2", "c3", "c4"), GRIDS):
                arr = np.zeros((n, g[0] * g[1], 768), dtype=np.float16)
                arr[valid] = g_arr[name][idx[valid]]     # vectorised copy
                arrs[name] = arr
            np.savez(dst, hadm_id=hadm,
                     subject_id=a["subject_id"].astype("int64"),
                     grid=np.asarray(GRIDS, dtype=np.int64), **arrs)
            print(f"  {task}/{split}: {n:,} rows "
                  f"({int((~valid).sum())} missing) -> {dst.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "join"], required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.stage == "extract":
        extract(args)
    else:
        join(args)


if __name__ == "__main__":
    main()
