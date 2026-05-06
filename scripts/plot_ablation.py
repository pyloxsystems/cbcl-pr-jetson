"""Plot the FP32 / FP16 / INT8 class-incremental accuracy curves on one chart.

Usage:
    python scripts/plot_ablation.py \\
        --runs fp32:results/cifar100_resnet34_fp32.csv \\
               fp16:results/cifar100_resnet34_fp16.csv \\
               int8:results/cifar100_resnet34_int8.csv \\
        --out results/cifar100_resnet34_ablation.png \\
        --summary results/cifar100_resnet34_ablation_summary.csv

Each --runs entry is `label:csv_path`. Writes an overlay plot with mean line
and 1-sigma shaded band per precision, plus a summary CSV.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def _read(csv_path: Path):
    by_inc: dict[int, list[float]] = defaultdict(list)
    classes_by_inc: dict[int, int] = {}
    with csv_path.open() as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            inc = int(row["increment"])
            by_inc[inc].append(float(row["accuracy"]))
            classes_by_inc[inc] = int(row["classes_seen"])
    return by_inc, classes_by_inc


_COLORS = {
    "fp32": "#1f77b4",
    "fp16": "#2ca02c",
    "int8": "#d62728",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="label:csv_path entries, e.g. fp32:results/x.csv")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--summary", required=True, type=Path)
    ap.add_argument("--title", default="CBCL-PR class-incremental accuracy by precision")
    args = ap.parse_args()

    runs = []
    for entry in args.runs:
        if ":" not in entry:
            raise ValueError(f"--runs entry must be label:path, got: {entry}")
        label, path = entry.split(":", 1)
        runs.append((label, Path(path)))

    summary_rows = []
    plot_data = []
    for label, csv_path in runs:
        if not csv_path.exists():
            print(f"[plot] WARNING: {csv_path} not found, skipping {label}")
            continue
        by_inc, classes_by_inc = _read(csv_path)
        incs = sorted(by_inc)
        n_seeds = len(by_inc[incs[0]]) if incs else 0
        means = np.array([np.mean(by_inc[i]) for i in incs])
        stds = np.array([np.std(by_inc[i], ddof=1) if len(by_inc[i]) > 1 else 0.0 for i in incs])
        classes = np.array([classes_by_inc[i] for i in incs])
        plot_data.append((label, classes, means, stds, n_seeds))
        for i, inc in enumerate(incs):
            summary_rows.append({
                "label": label,
                "increment": inc,
                "classes_seen": classes_by_inc[inc],
                "n_seeds": n_seeds,
                "mean_acc": f"{means[i]:.6f}",
                "std_acc": f"{stds[i]:.6f}",
            })

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label", "increment", "classes_seen", "n_seeds", "mean_acc", "std_acc"])
        w.writeheader()
        w.writerows(summary_rows)
    print(f"[plot] summary -> {args.summary}")

    if not plot_data:
        print("[plot] no data to plot")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for label, classes, means, stds, n_seeds in plot_data:
        color = _COLORS.get(label.lower(), None)
        ax.plot(classes, means, marker="o", markersize=2.5, linewidth=1.6,
                color=color, label=f"{label} (n={n_seeds})")
        ax.fill_between(classes, means - stds, means + stds, color=color, alpha=0.15)
    ax.set_xlabel("classes seen")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")
    ax.set_title(args.title)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140)
    print(f"[plot] -> {args.out}")

    print("[plot] final-increment summary:")
    for label, classes, means, stds, n_seeds in plot_data:
        print(f"   {label:>6s}  classes={classes[-1]:3d}  acc={means[-1]:.4f} +/- {stds[-1]:.4f}  (n={n_seeds})")


if __name__ == "__main__":
    main()
