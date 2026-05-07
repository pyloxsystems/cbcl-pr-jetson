# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Pylox Systems (https://pyloxforge.com)
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE or https://polyformproject.org/licenses/noncommercial/1.0.0
# Required Notice: Copyright Pylox Systems (https://pyloxforge.com)

"""Plot per-increment forgetting curves for class-incremental learning.

Each line is one precision (FP32, FP16, INT8). X-axis is increment index
(or classes seen). Y-axis is mean accuracy with std deviation shaded.
Reveals whether quantization changes forgetting DYNAMICS, not just final
accuracy.

Usage:
    python scripts/plot_forgetting_curves.py \\
        --summary results/cifar100_resnet34_ablation_summary.csv \\
        --out results/cifar100_resnet34_forgetting_curves.png
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


_COLORS = {"fp32": "#1f77b4", "fp16": "#2ca02c", "int8": "#d62728"}
_LABELS = {"fp32": "FP32 (Spark)", "fp16": "FP16 (Jetson TRT)", "int8": "INT8 (Jetson TRT)"}


def _load(summary_path: Path) -> dict[str, dict]:
    """Load ablation summary into {label: {classes: np.array, mean: np.array, std: np.array}}."""
    by_label: dict[str, list[tuple[int, int, float, float]]] = defaultdict(list)
    with summary_path.open() as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            label = row["label"].lower()
            inc = int(row["increment"])
            classes = int(row["classes_seen"])
            mean = float(row["mean_acc"])
            std = float(row["std_acc"])
            by_label[label].append((inc, classes, mean, std))

    result = {}
    for label, rows in by_label.items():
        rows.sort(key=lambda r: r[0])
        result[label] = {
            "classes": np.array([r[1] for r in rows]),
            "mean": np.array([r[2] for r in rows]),
            "std": np.array([r[3] for r in rows]),
        }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True, type=Path,
                    help="ablation_summary.csv with label,increment,classes_seen,n_seeds,mean_acc,std_acc")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--title", default="CBCL-PR forgetting curves: accuracy across class-incremental task progression")
    ap.add_argument("--xaxis", choices=["classes", "increment"], default="classes",
                    help="x-axis: classes_seen (default) or increment index")
    args = ap.parse_args()

    data = _load(args.summary)
    if not data:
        print(f"[forgetting] no data in {args.summary}")
        return

    print(f"[forgetting] precisions found: {sorted(data.keys())}")
    for label in ["fp32", "fp16", "int8"]:
        if label in data:
            d = data[label]
            print(f"   {label:>4s}  start={d['mean'][0]:.3f}  final={d['mean'][-1]:.3f}+/-{d['std'][-1]:.4f}  "
                  f"absolute drop={d['mean'][0] - d['mean'][-1]:.3f}  n_increments={len(d['mean'])}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for label in ["fp32", "fp16", "int8"]:
        if label not in data:
            continue
        d = data[label]
        x = d["classes"] if args.xaxis == "classes" else np.arange(len(d["mean"]))
        c = _COLORS[label]
        ax.plot(x, d["mean"], color=c, label=_LABELS[label], linewidth=1.6)
        ax.fill_between(x, d["mean"] - d["std"], d["mean"] + d["std"], color=c, alpha=0.18)

    xlabel = "classes seen" if args.xaxis == "classes" else "increment index"
    ax.set_xlabel(xlabel)
    ax.set_ylabel("accuracy on classes seen so far (mean over 5 seeds, std shaded)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    ax.set_title(args.title)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140)
    print(f"[forgetting] -> {args.out}")


if __name__ == "__main__":
    main()
