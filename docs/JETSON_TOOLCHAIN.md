# Jetson toolchain state (snapshot 2026-05-06)

Inventory of the deployment target captured during Phase 1.

## Device

- Jetson Orin Nano Super 8 GB
- Hostname: `***REDACTED***`
- Tailscale: `***REDACTED***`
- SSH: `***REDACTED***`
- Disk: 302 GB free of 915 GB
- RAM: 7.4 GiB total. At idle with the Pylox V2 + Frigate stack running: 1.9 GiB used, 4.1 GiB available. Phase 3 benchmarks suspend that stack to free 100% of RAM (user-authorized).

## OS / JetPack

- L4T R36.4.7 (JetPack 6.2)
- Kernel: 5.15.148-tegra
- Arch: aarch64

## CUDA / TensorRT

- CUDA toolkit: 12.6.11
- TensorRT: 10.3.0.30 (`libnvinfer*`, `libnvinfer-bin` providing `trtexec`)

## Python

- Python 3.10 (system)
- `tensorrt` 10.3.0 (Python bindings)
- `onnx` 1.21.0
- `polygraphy` 0.49.26

## PyTorch caveat

A pip-installed `torch 2.11.0+cu130` exists in `~/.local/lib/python3.10/site-packages` but was built against CUDA 13.0, so it cannot see the JetPack 6.2 CUDA 12.6 driver. `torch.cuda.is_available()` returns `False` on this device.

This is **not a blocker**: nothing in our Jetson runtime path needs PyTorch. ONNX is exported on the Spark, the engine is compiled with `trtexec` or the TensorRT Python bindings, and inference at benchmark time uses the TensorRT runtime directly (`tensorrt.Runtime` / `IExecutionContext`). Numerical-equivalence checks against the PyTorch reference happen on the Spark side.

If a future phase needs PyTorch on the Jetson (e.g. to run the linear classifier head as a Python `nn.Linear` against the TRT-emitted feature vector), we will install the NVIDIA-built JetPack 6.2 PyTorch wheel from `developer.download.nvidia.com/compute/redist/jp/v62/`. Documented here so the fix is one apt search away.

## What runs on the Jetson during Phase 3 onward

- `trtexec --onnx=resnet18.onnx --fp16 --saveEngine=resnet18_fp16.engine`
- `trtexec --onnx=resnet18.onnx --int8 --calib=... --saveEngine=resnet18_int8.engine`
- `python3 benchmarks/run_latency.py --engine resnet18_fp16.engine --calib-images ...`

None of which require functional PyTorch CUDA on-device.
