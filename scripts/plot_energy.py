# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Pylox Systems (https://pyloxforge.com)
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See LICENSE or https://polyformproject.org/licenses/noncommercial/1.0.0
# Required Notice: Copyright Pylox Systems (https://pyloxforge.com)

"""Plot energy per inference vs batch size, one line per precision.

Reads benchmarks/*_power.csv and produces a chart showing energy efficiency
of each precision. Energy per image (mJ) is the deployment-relevant metric:
it directly converts to battery life on the Jetson Orin Nano edge platform.

Usage:
    python scripts/plot_energy.py \\
        --power fp32:benchmarks/resnet34_fp32_power.csv \\
                fp16:benchmarks/resnet34_fp16_power.csv \\
                int8:benchmarks/resnet34_int8_power.csv \\
        --out results/cifar100_resnet34_energy.png
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


_COLORS = {"fp32": "#1f77b4", "fp16": "#2ca02c", "int8": "#d62728"}
_LABELS = {"fp32": "FP32 (Jetson TRT)", "fp16": "FP16 (Jetson TRT)", "int8": "INT8 (Jetson TRT)"}


def _load(csv_path: Path):
    rows = []
    with csv_path.open() as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            rows.append({
                "batch_size": int(row["batch_size"]),
                "throughput": float(row["throughput_img_per_s"]),
                "mean_power_mW": float(row["mean_power_mW"]),
                "energy_per_img_mJ": float(row["energy_per_img_mJ"]),
            })
    rows.sort(key=lambda r: r["batch_size"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--power", nargs="+", required=True,
                    help="label:csv_path entries for power CSVs")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    data = {}
    for entry in args.power:
        label, path = entry.split(":", 1)
        data[label.lower()] = _load(Path(path))

    print("[energy] per-precision summary:")
    for label in ["fp32", "fp16", "int8"]:
        if label not in data:
            continue
        for r in data[label]:
            print(f"   {label:>4s} B={r['batch_size']:3d}  thr={r['throughput']:7.1f}img/s  "
                  f"power={r['mean_power_mW']:7.1f}mW  E/img={r['energy_per_img_mJ']:6.2f}mJ")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_e, ax_t) = plt.subplots(1, 2, figsize=(13, 5))

    for label in ["fp32", "fp16", "int8"]:
        if label not in data or not data[label]:
            continue
        c = _COLORS[label]
        bs = [r["batch_size"] for r in data[label]]
        e = [r["energy_per_img_mJ"] for r in data[label]]
        t = [r["throughput"] for r in data[label]]
        ax_e.plot(bs, e, "o-", color=c, label=_LABELS[label], linewidth=1.8, markersize=8)
        ax_t.plot(bs, t, "o-", color=c, label=_LABELS[label], linewidth=1.8, markersize=8)

    ax_e.set_xlabel("batch size")
    ax_e.set_ylabel("energy per inference (mJ / image)")
    ax_e.set_xscale("log")
    ax_e.set_yscale("log")
    ax_e.grid(True, alpha=0.3, which="both")
    ax_e.legend(loc="upper right", fontsize=10)
    ax_e.set_title("Energy efficiency: lower is better")

    ax_t.set_xlabel("batch size")
    ax_t.set_ylabel("throughput (images / second)")
    ax_t.set_xscale("log")
    ax_t.grid(True, alpha=0.3, which="both")
    ax_t.legend(loc="lower right", fontsize=10)
    ax_t.set_title("Throughput: higher is better")

    fig.suptitle("CBCL-PR on Jetson Orin Nano Super: precision sweep (MAXN_SUPER, all rails)",
                 fontsize=12)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140)
    print(f"[energy] -> {args.out}")


if __name__ == "__main__":
    main()
