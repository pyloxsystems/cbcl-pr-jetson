"""Extract ResNet features for a dataset and cache them to disk.

Usage:
    python scripts/extract_features.py --config configs/cifar100_resnet34.yaml \\
        --split train --device cuda --out features/CIFAR_resnet34_train.npz

Output is a single .npz with arrays `features` (N, 512) float32 and `labels`
(N,) int64, plus metadata fields.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.datasets import cifar100, iter_pil
from src.feature_extractor import FeatureExtractor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--split", required=True, choices=["train", "test"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    ds_name = cfg["dataset"]["name"]
    arch = cfg["backbone"]["arch"]
    data_root = REPO / cfg["dataset"]["data_root"]
    download = bool(cfg["dataset"].get("download", False))

    if ds_name == "cifar100":
        ds = cifar100(root=data_root, train=(args.split == "train"), download=download)
    else:
        raise NotImplementedError(f"dataset loader for {ds_name} not implemented yet")

    print(f"[extract_features] dataset={ds_name} split={args.split} arch={arch} N={len(ds)}")

    extractor = FeatureExtractor(arch=arch, device=args.device, batch_size=args.batch_size)
    print(f"[extract_features] backbone loaded on {extractor.device}, dim={extractor.feature_dim}")

    t0 = time.time()
    feats, labels = extractor.extract(iter_pil(ds))
    dt = time.time() - t0
    rate = len(labels) / dt if dt > 0 else 0.0
    print(f"[extract_features] done in {dt:.1f}s ({rate:.0f} img/s), feats={feats.shape} labels={labels.shape}")
    print(f"[extract_features] sanity: feats.mean={feats.mean():.4f} std={feats.std():.4f} unique_labels={len(np.unique(labels))}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        features=feats,
        labels=labels,
        arch=arch,
        dataset=ds_name,
        split=args.split,
        feature_dim=extractor.feature_dim,
    )
    print(f"[extract_features] saved -> {args.out}")


if __name__ == "__main__":
    main()
