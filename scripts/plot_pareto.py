"""Plot the latency-vs-accuracy Pareto frontier per precision.

Combines per-precision accuracy (from results/*.csv) with per-precision
backbone p95 latency (from benchmarks/*_latency.csv) to produce a single
figure showing the deployment trade-off.

Usage:
    python scripts/plot_pareto.py \\
        --acc fp32:results/cifar100_resnet34_fp32.csv \\
              fp16:results/cifar100_resnet34_fp16.csv \\
              int8:results/cifar100_resnet34_int8.csv \\
        --lat fp16:benchmarks/resnet34_fp16_latency.csv \\
              int8:benchmarks/resnet34_int8_latency.csv \\
        --batch-size 1 \\
        --out results/cifar100_resnet34_pareto.png

FP32 has no Jetson latency entry by default (PyTorch CUDA is broken on this
JetPack 6.2 stack). We mark FP32 as "FP32 (Spark accuracy ref)" without a
latency point unless --fp32-cpu-latency-ms is passed explicitly.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def _final_acc(csv_path: Path) -> tuple[float, float, int]:
    """Return (mean_final_acc, std_final_acc, n_seeds) using the last increment."""
    by_inc: dict[int, list[float]] = defaultdict(list)
    with csv_path.open() as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            by_inc[int(row["increment"])].append(float(row["accuracy"]))
    if not by_inc:
        return float("nan"), float("nan"), 0
    last = max(by_inc)
    vals = np.asarray(by_inc[last], dtype=np.float64)
    return float(vals.mean()), float(vals.std(ddof=1) if len(vals) > 1 else 0.0), len(vals)


def _mean_acc(csv_path: Path) -> tuple[float, int]:
    """Return mean accuracy averaged over all increments and seeds."""
    accs: list[float] = []
    seeds: set[int] = set()
    with csv_path.open() as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            accs.append(float(row["accuracy"]))
            seeds.add(int(row["seed"]))
    if not accs:
        return float("nan"), 0
    return float(np.mean(accs)), len(seeds)


def _p95_latency_at_batch(csv_path: Path, batch_size: int) -> float:
    with csv_path.open() as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            if int(row["batch_size"]) == batch_size:
                return float(row["p95_ms"])
    raise ValueError(f"batch_size {batch_size} not in {csv_path}")


_COLORS = {"fp32": "#1f77b4", "fp16": "#2ca02c", "int8": "#d62728"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", nargs="+", required=True,
                    help="label:csv_path entries for accuracy CSVs")
    ap.add_argument("--lat", nargs="+", required=True,
                    help="label:csv_path entries for latency CSVs")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="batch size to read latency at (default 1, single-image HRI)")
    ap.add_argument("--fp32-cpu-latency-ms", type=float, default=None,
                    help="optional FP32 latency override if measured separately")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    acc = {}
    for entry in args.acc:
        label, path = entry.split(":", 1)
        acc[label.lower()] = Path(path)
    lat = {}
    for entry in args.lat:
        label, path = entry.split(":", 1)
        lat[label.lower()] = Path(path)

    rows = []
    for label in ["fp32", "fp16", "int8"]:
        if label not in acc or not acc[label].exists():
            continue
        final_mean, final_std, n_seeds = _final_acc(acc[label])
        avg_mean, _ = _mean_acc(acc[label])
        if label in lat and lat[label].exists():
            p95_ms = _p95_latency_at_batch(lat[label], args.batch_size)
        elif label == "fp32" and args.fp32_cpu_latency_ms is not None:
            p95_ms = args.fp32_cpu_latency_ms
        else:
            p95_ms = float("nan")
        rows.append({
            "label": label,
            "final_acc_mean": final_mean,
            "final_acc_std": final_std,
            "avg_acc": avg_mean,
            "p95_ms": p95_ms,
            "n_seeds": n_seeds,
        })

    if not rows:
        print("[pareto] no data available")
        return

    print(f"[pareto] batch size {args.batch_size}:")
    for r in rows:
        lat_str = f"{r['p95_ms']:.3f}ms" if not np.isnan(r["p95_ms"]) else "n/a"
        print(f"   {r['label']:>4s}  final acc={r['final_acc_mean']:.4f}+/-{r['final_acc_std']:.4f}  "
              f"avg acc={r['avg_acc']:.4f}  p95={lat_str:>10s}  n_seeds={r['n_seeds']}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 5))
    plotted_any_point = False
    for r in rows:
        if np.isnan(r["p95_ms"]):
            continue
        c = _COLORS[r["label"]]
        ax.errorbar(
            r["p95_ms"], r["final_acc_mean"],
            yerr=r["final_acc_std"], fmt="o", color=c, markersize=10,
            capsize=4, label=f"{r['label']}  acc={r['final_acc_mean']:.3f}  p95={r['p95_ms']:.2f}ms",
        )
        plotted_any_point = True

    # FP32 accuracy reference line if FP32 has accuracy data but no Jetson latency.
    fp32_row = next((r for r in rows if r["label"] == "fp32"), None)
    if fp32_row and np.isnan(fp32_row["p95_ms"]) and plotted_any_point:
        c = _COLORS["fp32"]
        ax.axhline(
            fp32_row["final_acc_mean"], color=c, linestyle="--", linewidth=1.2, alpha=0.7,
            label=f"fp32 (Spark ref)  acc={fp32_row['final_acc_mean']:.3f}  Jetson lat: pending",
        )
        # Shaded band for FP32 std
        ax.axhspan(
            fp32_row["final_acc_mean"] - fp32_row["final_acc_std"],
            fp32_row["final_acc_mean"] + fp32_row["final_acc_std"],
            color=c, alpha=0.08,
        )

    ax.set_xlabel(f"backbone p95 latency at B={args.batch_size} (ms)")
    ax.set_ylabel("final-increment accuracy (mean over seeds)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title(args.title or f"CBCL-PR Pareto: latency vs accuracy (B={args.batch_size})")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140)
    print(f"[pareto] -> {args.out}")


if __name__ == "__main__":
    main()
