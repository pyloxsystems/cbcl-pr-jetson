"""Run the FP32 CBCL-PR baseline using cached features.

Usage:
    python scripts/run_cl_baseline.py \\
        --config configs/cifar100_resnet34.yaml \\
        --train-features features/CIFAR_resnet34_train.npz \\
        --test-features  features/CIFAR_resnet34_test.npz \\
        --out results/cifar100_resnet34_fp32.csv

Runs every seed listed in cfg.eval.seeds and writes one CSV row per
(seed, increment).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.incremental_split import make_incremental_split
from src.cl_loop import run_cl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--train-features", required=True, type=Path)
    ap.add_argument("--test-features", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-increments", type=int, default=None,
                    help="cap number of increments (debug only)")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    full_classes = int(cfg["dataset"]["full_classes"])
    K = int(cfg["dataset"]["classes_per_increment"])
    d_best = float(cfg["clustering"]["d_best"])
    seeds = list(cfg["eval"]["seeds"])
    num_epochs = int(cfg["classifier"]["num_epochs"])
    batch_size = int(cfg["classifier"]["batch_size"])
    lr = float(cfg["classifier"]["optimizer"]["lr"])
    momentum = float(cfg["classifier"]["optimizer"]["momentum"])
    weight_decay = float(cfg["classifier"]["optimizer"]["weight_decay"])
    config_name = args.config.stem

    train_pack = np.load(args.train_features, allow_pickle=False)
    test_pack = np.load(args.test_features, allow_pickle=False)
    train_x = train_pack["features"]
    train_y = train_pack["labels"]
    test_x = test_pack["features"]
    test_y = test_pack["labels"]
    print(
        f"[baseline] features train={train_x.shape} test={test_x.shape} "
        f"unique_labels train={len(np.unique(train_y))} test={len(np.unique(test_y))}"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "config", "seed", "increment", "classes_seen",
            "train_n", "test_n", "accuracy", "train_time_s",
        ])

        for seed in seeds:
            print(f"[baseline] seed={seed}")
            t0 = time.time()
            split = make_incremental_split(
                train_x=train_x, train_y=train_y,
                test_x=test_x, test_y=test_y,
                full_classes=full_classes,
                classes_per_increment=K,
                seed=seed,
            )
            if args.max_increments is not None:
                split.train_features = split.train_features[: args.max_increments]
                split.train_labels = split.train_labels[: args.max_increments]
                split.test_features = split.test_features[: args.max_increments]
                split.test_labels = split.test_labels[: args.max_increments]

            res = run_cl(
                split=split,
                distance_threshold=d_best,
                seed=seed,
                num_epochs=num_epochs,
                batch_size=batch_size,
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                device=args.device,
                config_name=config_name,
                log=True,
            )
            for ir in res.increments:
                w.writerow([
                    config_name, seed, ir.increment, ir.classes_seen,
                    ir.train_n, ir.test_n, f"{ir.accuracy:.6f}", f"{ir.train_time_s:.3f}",
                ])
            f.flush()
            print(f"[baseline] seed={seed} done in {time.time()-t0:.1f}s, "
                  f"final acc={res.increments[-1].accuracy:.4f}")

    print(f"[baseline] all seeds done -> {args.out}")


if __name__ == "__main__":
    main()
