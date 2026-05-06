"""Measure per-batch inference latency for a TensorRT engine on Jetson.

Warm-up + N timed iterations using cuda events for accurate device-side
timing. Reports mean, p50, p95, p99 per batch size.

Run on the Jetson, ideally with Frigate + pylox-vision suspended so the GPU
is dedicated:
    python3 scripts/benchmark_latency.py \\
        --engine engines/resnet34_fp16.engine \\
        --batch-sizes 1 4 8 16 32 64 \\
        --warmup 50 --iters 500 \\
        --out benchmarks/resnet34_fp16_latency.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _percentile(values: np.ndarray, p: float) -> float:
    return float(np.percentile(values, p))


def benchmark(engine_path: Path, batch_sizes: list[int], warmup: int, iters: int) -> list[dict]:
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

    err, ev_start = cudart.cudaEventCreate()
    assert err == cudart.cudaError_t.cudaSuccess
    err, ev_end = cudart.cudaEventCreate()
    assert err == cudart.cudaError_t.cudaSuccess

    out_rows = []

    for B in batch_sizes:
        context.set_input_shape(input_name, (B, 3, 224, 224))
        out_shape = context.get_tensor_shape(output_name)
        feature_dim = int(out_shape[-1])

        in_nbytes = B * 3 * 224 * 224 * 4
        out_nbytes = B * feature_dim * 4
        err, d_in = cudart.cudaMalloc(in_nbytes); assert err == cudart.cudaError_t.cudaSuccess
        err, d_out = cudart.cudaMalloc(out_nbytes); assert err == cudart.cudaError_t.cudaSuccess

        context.set_tensor_address(input_name, int(d_in))
        context.set_tensor_address(output_name, int(d_out))

        host_in = np.random.standard_normal((B, 3, 224, 224)).astype(np.float32)
        err, = cudart.cudaMemcpy(d_in, host_in.ctypes.data, in_nbytes,
                                 cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)
        assert err == cudart.cudaError_t.cudaSuccess

        # warmup
        for _ in range(warmup):
            context.execute_async_v3(stream)
        cudart.cudaStreamSynchronize(stream)

        timings_ms: list[float] = []
        for _ in range(iters):
            cudart.cudaEventRecord(ev_start, stream)
            context.execute_async_v3(stream)
            cudart.cudaEventRecord(ev_end, stream)
            cudart.cudaEventSynchronize(ev_end)
            err, ms = cudart.cudaEventElapsedTime(ev_start, ev_end)
            assert err == cudart.cudaError_t.cudaSuccess
            timings_ms.append(float(ms))

        arr = np.asarray(timings_ms, dtype=np.float64)
        row = {
            "engine": engine_path.name,
            "batch_size": B,
            "iters": iters,
            "mean_ms": f"{arr.mean():.4f}",
            "std_ms": f"{arr.std(ddof=1):.4f}",
            "p50_ms": f"{_percentile(arr, 50):.4f}",
            "p95_ms": f"{_percentile(arr, 95):.4f}",
            "p99_ms": f"{_percentile(arr, 99):.4f}",
            "throughput_img_per_s": f"{B * 1000.0 / arr.mean():.1f}",
        }
        out_rows.append(row)
        print(
            f"[lat] {engine_path.name} B={B:3d}  mean={arr.mean():7.3f}ms  "
            f"p50={_percentile(arr, 50):7.3f}  p95={_percentile(arr, 95):7.3f}  "
            f"p99={_percentile(arr, 99):7.3f}  thr={B * 1000.0 / arr.mean():7.1f} img/s"
        )

        cudart.cudaFree(d_in)
        cudart.cudaFree(d_out)

    cudart.cudaEventDestroy(ev_start)
    cudart.cudaEventDestroy(ev_end)
    cudart.cudaStreamDestroy(stream)
    return out_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, type=Path)
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 8, 16, 32, 64])
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    print(f"[lat] engine={args.engine.name} warmup={args.warmup} iters={args.iters}")
    rows = benchmark(args.engine, args.batch_sizes, args.warmup, args.iters)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[lat] -> {args.out}")


if __name__ == "__main__":
    main()
