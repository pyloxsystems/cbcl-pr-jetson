# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Pylox Systems (https://pyloxforge.com)

"""Measure inference power per batch size for a TensorRT engine on Jetson.

Runs sustained inference for a fixed wall-clock duration per batch size while
sampling tegrastats VDD_IN at 200 ms cadence. Reports mean/p95 board power
and energy per inference (mJ).

Idle baseline is sampled before the run and reported alongside so the dynamic
inference power is interpretable.

Usage:
    sudo tegrastats --stop  # ensure no stale daemon
    python3 scripts/benchmark_power.py \\
        --engine engines/resnet34_fp16.engine \\
        --batch-sizes 1 32 64 \\
        --duration 15 \\
        --out benchmarks/resnet34_fp16_power.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


VDD_IN_RE = re.compile(r"VDD_IN\s+(\d+)mW/(\d+)mW")


def _parse_tegrastats(log_path: Path) -> np.ndarray:
    powers = []
    with log_path.open() as f:
        for line in f:
            m = VDD_IN_RE.search(line)
            if m:
                powers.append(int(m.group(1)))
    return np.asarray(powers, dtype=np.float64)


def _start_tegrastats(log_path: Path, interval_ms: int = 200) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()
    subprocess.run(["tegrastats", "--stop"], check=False, capture_output=True)
    subprocess.run(
        ["tegrastats", "--start", "--logfile", str(log_path),
         "--interval", str(interval_ms)],
        check=True,
    )


def _stop_tegrastats() -> None:
    subprocess.run(["tegrastats", "--stop"], check=False, capture_output=True)


def _measure_idle(log_dir: Path, seconds: int) -> tuple[float, float]:
    """Return (mean_mw, p95_mw) for idle baseline."""
    idle_log = log_dir / "tegra_idle.log"
    _start_tegrastats(idle_log)
    time.sleep(seconds)
    _stop_tegrastats()
    time.sleep(0.3)
    arr = _parse_tegrastats(idle_log)
    if len(arr) == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(np.percentile(arr, 95))


def _sustained_inference(engine_path: Path, batch_size: int, duration_s: float, log_dir: Path):
    import tensorrt as trt
    from cuda.bindings import runtime as cudart

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(engine_path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()

    input_name, output_name = None, None
    for i in range(engine.num_io_tensors):
        n = engine.get_tensor_name(i)
        if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
            input_name = n
        else:
            output_name = n

    err, stream = cudart.cudaStreamCreate()
    assert err == cudart.cudaError_t.cudaSuccess

    context.set_input_shape(input_name, (batch_size, 3, 224, 224))
    out_shape = context.get_tensor_shape(output_name)
    feature_dim = int(out_shape[-1])

    in_nbytes = batch_size * 3 * 224 * 224 * 4
    out_nbytes = batch_size * feature_dim * 4
    err, d_in = cudart.cudaMalloc(in_nbytes); assert err == cudart.cudaError_t.cudaSuccess
    err, d_out = cudart.cudaMalloc(out_nbytes); assert err == cudart.cudaError_t.cudaSuccess

    context.set_tensor_address(input_name, int(d_in))
    context.set_tensor_address(output_name, int(d_out))

    host_in = np.random.standard_normal((batch_size, 3, 224, 224)).astype(np.float32)
    err, = cudart.cudaMemcpy(d_in, host_in.ctypes.data, in_nbytes,
                             cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)
    assert err == cudart.cudaError_t.cudaSuccess

    # Warmup 100 iters before tegrastats starts so frequency / cache is stable.
    for _ in range(100):
        context.execute_async_v3(stream)
    cudart.cudaStreamSynchronize(stream)

    # Start tegrastats and run sustained inference, counting actual iters.
    inf_log = log_dir / f"tegra_{engine_path.stem}_b{batch_size}.log"
    _start_tegrastats(inf_log)
    # Drop first 1 second of tegrastats samples to let logging stabilize.
    time.sleep(0.6)

    iters = 0
    t_start = time.monotonic()
    deadline = t_start + duration_s
    while time.monotonic() < deadline:
        # Burst of 50 to keep python overhead low.
        for _ in range(50):
            context.execute_async_v3(stream)
        cudart.cudaStreamSynchronize(stream)
        iters += 50

    elapsed = time.monotonic() - t_start
    _stop_tegrastats()
    time.sleep(0.3)

    cudart.cudaFree(d_in)
    cudart.cudaFree(d_out)
    cudart.cudaStreamDestroy(stream)

    arr = _parse_tegrastats(inf_log)
    # Drop first 3 samples and last 1 to exclude ramp at edges.
    if len(arr) > 6:
        arr = arr[3:-1]

    return arr, iters, elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, type=Path)
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32, 64])
    ap.add_argument("--duration", type=float, default=15.0,
                    help="sustained inference duration per batch size, seconds")
    ap.add_argument("--idle-duration", type=float, default=8.0)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--log-dir", type=Path, default=Path("/tmp/cbcl_pr_power_logs"))
    args = ap.parse_args()

    args.log_dir.mkdir(parents=True, exist_ok=True)

    print(f"[power] sampling idle baseline for {args.idle_duration}s ...")
    idle_mean, idle_p95 = _measure_idle(args.log_dir, int(args.idle_duration))
    print(f"[power] idle  VDD_IN mean={idle_mean:7.1f}mW  p95={idle_p95:7.1f}mW")

    out_rows = []
    for B in args.batch_sizes:
        print(f"[power] {args.engine.name} B={B}  duration={args.duration}s ...")
        arr, iters, elapsed = _sustained_inference(args.engine, B, args.duration, args.log_dir)
        if len(arr) == 0:
            print(f"[power]   WARN no tegrastats samples for B={B}")
            continue
        mean_mw = float(arr.mean())
        p95_mw = float(np.percentile(arr, 95))
        peak_mw = float(arr.max())
        # energy per inference batch = mean power * elapsed / iters
        # energy per single image = energy per batch / B
        energy_per_img_mJ = (mean_mw / 1000.0) * 1000.0 * elapsed / (iters * B)
        # mean_mw / 1000 = W; * 1000 = mW->W cancels. Better:
        # energy_per_img_J = (mean_mw / 1000) [W] * elapsed [s] / (iters * B)
        # convert to mJ: * 1000 -> mean_mw * elapsed / (iters * B)
        energy_per_img_mJ = mean_mw * elapsed / (iters * B)
        # dynamic power above idle
        dynamic_mw = mean_mw - idle_mean
        throughput = (iters * B) / elapsed
        row = {
            "engine": args.engine.name,
            "batch_size": B,
            "duration_s": f"{elapsed:.3f}",
            "iters": iters,
            "throughput_img_per_s": f"{throughput:.1f}",
            "mean_power_mW": f"{mean_mw:.1f}",
            "p95_power_mW": f"{p95_mw:.1f}",
            "peak_power_mW": f"{peak_mw:.1f}",
            "idle_power_mW": f"{idle_mean:.1f}",
            "dynamic_power_mW": f"{dynamic_mw:.1f}",
            "energy_per_img_mJ": f"{energy_per_img_mJ:.3f}",
            "n_samples": len(arr),
        }
        out_rows.append(row)
        print(f"[power]   mean={mean_mw:7.1f}mW  p95={p95_mw:7.1f}mW  "
              f"peak={peak_mw:7.1f}mW  dyn={dynamic_mw:+7.1f}mW  "
              f"E/img={energy_per_img_mJ:6.2f}mJ  thr={throughput:7.1f}img/s")

    if not out_rows:
        print("[power] no rows collected, aborting CSV write")
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"[power] -> {args.out}")


if __name__ == "__main__":
    main()
