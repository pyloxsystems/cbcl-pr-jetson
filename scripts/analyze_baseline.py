"""Aggregate per-seed CSV into mean/std accuracy curves and a summary table.

Usage:
    python scripts/analyze_baseline.py \\
        --csv results/cifar100_resnet34_fp32.csv \\
        --label-stem cifar100_resnet34_fp32

Writes:
    results/<stem>_summary.csv   per-increment mean / std / min / max / N
    results/<stem>_curve.png     accuracy vs increment with mean +/- std
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--label-stem", required=True)
    ap.add_argument("--results-dir", default=None, type=Path)
    args = ap.parse_args()

    by_inc: dict[int, list[float]] = defaultdict(list)
    classes_by_inc: dict[int, int] = {}
    with args.csv.open() as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            inc = int(row["increment"])
            by_inc[inc].append(float(row["accuracy"]))
            classes_by_inc[inc] = int(row["classes_seen"])

    results_dir = args.results_dir or args.csv.parent
    summary_path = results_dir / f"{args.label_stem}_summary.csv"
    with summary_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["increment", "classes_seen", "n_seeds", "mean_acc", "std_acc", "min_acc", "max_acc"])
        for inc in sorted(by_inc):
            vals = np.asarray(by_inc[inc], dtype=np.float64)
            w.writerow([
                inc,
                classes_by_inc[inc],
                len(vals),
                f"{vals.mean():.6f}",
                f"{vals.std(ddof=1) if len(vals) > 1 else 0.0:.6f}",
                f"{vals.min():.6f}",
                f"{vals.max():.6f}",
            ])
    print(f"[analyze] summary -> {summary_path}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        incs = sorted(by_inc)
        mean = np.array([np.mean(by_inc[i]) for i in incs])
        std = np.array([np.std(by_inc[i], ddof=1) if len(by_inc[i]) > 1 else 0.0 for i in incs])
        classes = np.array([classes_by_inc[i] for i in incs])

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(classes, mean, color="#1f77b4", marker="o", markersize=3, label=f"{args.label_stem} mean")
        ax.fill_between(classes, mean - std, mean + std, color="#1f77b4", alpha=0.2, label="+/- 1 std")
        ax.set_xlabel("classes seen")
        ax.set_ylabel("test accuracy")
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title(f"CBCL-PR class-incremental accuracy: {args.label_stem}")
        plot_path = results_dir / f"{args.label_stem}_curve.png"
        fig.tight_layout()
        fig.savefig(plot_path, dpi=140)
        print(f"[analyze] plot -> {plot_path}")
    except ImportError:
        print("[analyze] matplotlib not installed, skipping plot")

    print(f"[analyze] final-increment mean acc = {mean[-1]:.4f} +/- {std[-1]:.4f} (n={len(by_inc[incs[-1]])})")
    print(f"[analyze] mean across increments  = {mean.mean():.4f}")


if __name__ == "__main__":
    main()
