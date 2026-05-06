"""Build a TensorRT INT8 entropy calibration cache for the ResNet backbone.

Sample 500 class-balanced images from CIFAR-100 train (held out from the rows
used in feature extraction is not strictly required since the backbone weights
are frozen ImageNet, but we still hold them out for cleanliness), preprocess
them with the same Resize 256 -> CenterCrop 224 -> ImageNet normalize used at
inference time, pack them as raw float32 tensors, and run the calibration with
TensorRT's IInt8EntropyCalibrator2.

Run on the Jetson (TRT 10.3.0):
    python scripts/build_int8_calibration.py \\
        --onnx exports/resnet34.onnx \\
        --num-samples 500 \\
        --out calibration/resnet34_int8.cache

Idempotent: if the cache file already exists, TensorRT will reuse it.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _load_cifar100_calibration(num_samples: int, seed: int = 0) -> np.ndarray:
    """Returns (N, 3, 224, 224) float32 ImageNet-normalized."""
    import torchvision
    from PIL import Image
    import torchvision.transforms as T

    ds = torchvision.datasets.CIFAR100(
        root=str(REPO / "data"), train=True, download=True, transform=None
    )
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[int]] = {}
    for idx, (_, lbl) in enumerate(ds):
        by_class.setdefault(int(lbl), []).append(idx)

    per_class = max(1, num_samples // len(by_class))
    selected: list[int] = []
    for c in sorted(by_class):
        ids = by_class[c]
        rng.shuffle(ids)
        selected.extend(ids[:per_class])
    rng.shuffle(selected)
    selected = selected[:num_samples]

    transform = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    out = np.empty((len(selected), 3, 224, 224), dtype=np.float32)
    for i, idx in enumerate(selected):
        img, _ = ds[idx]
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        out[i] = transform(img).numpy()
    return out


class _Int8EntropyCalibrator:
    """Wrap TRT's IInt8EntropyCalibrator2 in a Python class.

    Loaded only when invoked so this script can also be imported on machines
    without TensorRT (e.g. Spark).
    """
    def __init__(self, data: np.ndarray, batch_size: int, cache_path: Path):
        import tensorrt as trt
        try:
            import pycuda.driver as cuda
            import pycuda.autoinit  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "pycuda is required for INT8 calibration. apt install python3-pycuda."
            ) from e
        self._trt = trt
        self._cuda = cuda
        self.data = data
        self.batch_size = batch_size
        self.cache_path = Path(cache_path)
        self.idx = 0
        self.device_input = cuda.mem_alloc(int(np.prod(data.shape[1:])) * batch_size * 4)

        class _Cal(trt.IInt8EntropyCalibrator2):
            def __init__(self_inner):
                trt.IInt8EntropyCalibrator2.__init__(self_inner)

            def get_batch_size(self_inner):
                return batch_size

            def get_batch(self_inner, names):
                if self.idx + batch_size > len(self.data):
                    return None
                batch = np.ascontiguousarray(self.data[self.idx : self.idx + batch_size])
                cuda.memcpy_htod(self.device_input, batch)
                self.idx += batch_size
                return [int(self.device_input)]

            def read_calibration_cache(self_inner):
                if self.cache_path.exists():
                    return self.cache_path.read_bytes()
                return None

            def write_calibration_cache(self_inner, cache):
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_bytes(bytes(cache))

        self.calibrator = _Cal()


def _build_cache(onnx_path: Path, calibrator, workspace_mib: int = 4096):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise RuntimeError("ONNX parse failed")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib * 1024 * 1024)
    cfg.set_flag(trt.BuilderFlag.INT8)
    cfg.int8_calibrator = calibrator.calibrator
    profile = builder.create_optimization_profile()
    inp = network.get_input(0)
    profile.set_shape(inp.name, (1, 3, 224, 224), (1, 3, 224, 224), (64, 3, 224, 224))
    cfg.add_optimization_profile(profile)
    cfg.set_calibration_profile(profile)
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError("INT8 calibration build returned None")
    print(f"[calib] cache written to {calibrator.cache_path} ({calibrator.cache_path.stat().st_size} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, type=Path)
    ap.add_argument("--num-samples", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", required=True, type=Path,
                    help="path to write the calibration cache")
    args = ap.parse_args()

    print(f"[calib] preparing {args.num_samples} CIFAR-100 calibration images")
    data = _load_cifar100_calibration(args.num_samples)
    print(f"[calib] data shape={data.shape} dtype={data.dtype}")

    calibrator = _Int8EntropyCalibrator(data=data, batch_size=args.batch_size, cache_path=args.out)
    _build_cache(args.onnx, calibrator)
    print("[calib] done")


if __name__ == "__main__":
    main()
