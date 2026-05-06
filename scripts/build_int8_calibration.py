"""Build a TensorRT INT8 entropy calibration cache for the ResNet backbone.

Uses polygraphy's high-level Calibrator (no pycuda required), which is the
JetPack-friendly path. Loads CIFAR-100 directly from python pickles in
`data/cifar-100-python/` (no torchvision dep).

Run on the Jetson (TRT 10.3.0 + polygraphy 0.49.x):
    python3 scripts/build_int8_calibration.py \\
        --onnx exports/resnet34.onnx \\
        --num-samples 500 \\
        --cache calibration/resnet34_int8.cache \\
        --engine engines/resnet34_int8.engine
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import sys

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _load_cifar100_calibration(num_samples: int, seed: int = 0) -> np.ndarray:
    """Returns (N, 3, 224, 224) float32 ImageNet-normalized via PIL."""
    from PIL import Image

    pickle_path = REPO / "data" / "cifar-100-python" / "train"
    with pickle_path.open("rb") as f:
        batch = pickle.load(f, encoding="latin1")
    images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.asarray(batch["fine_labels"])

    rng = np.random.default_rng(seed)
    by_class: dict[int, list[int]] = {}
    for idx, lbl in enumerate(labels):
        by_class.setdefault(int(lbl), []).append(idx)

    per_class = max(1, num_samples // len(by_class))
    selected: list[int] = []
    for c in sorted(by_class):
        ids = by_class[c]
        rng.shuffle(ids)
        selected.extend(ids[:per_class])
    rng.shuffle(selected)
    selected = selected[:num_samples]

    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    out = np.empty((len(selected), 3, 224, 224), dtype=np.float32)
    for i, idx in enumerate(selected):
        img = Image.fromarray(images[idx]).resize((256, 256), Image.BILINEAR)
        left, top = (256 - 224) // 2, (256 - 224) // 2
        img = img.crop((left, top, left + 224, top + 224))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - mean) / std
        out[i] = arr.transpose(2, 0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, type=Path)
    ap.add_argument("--num-samples", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--cache", required=True, type=Path,
                    help="path to write the calibration cache")
    ap.add_argument("--engine", required=True, type=Path,
                    help="path to write the resulting INT8 engine")
    args = ap.parse_args()

    print(f"[calib] preparing {args.num_samples} CIFAR-100 calibration images")
    data = _load_cifar100_calibration(args.num_samples)
    print(f"[calib] data shape={data.shape} dtype={data.dtype} mean={data.mean():.4f} std={data.std():.4f}")

    args.cache.parent.mkdir(parents=True, exist_ok=True)
    args.engine.parent.mkdir(parents=True, exist_ok=True)

    from polygraphy.backend.trt import (
        Calibrator,
        CreateConfig,
        EngineFromNetwork,
        NetworkFromOnnxPath,
        Profile,
        SaveEngine,
    )

    def data_loader():
        for i in range(0, len(data) - args.batch_size + 1, args.batch_size):
            yield {"input": np.ascontiguousarray(data[i : i + args.batch_size])}

    profile = Profile().add(
        "input",
        min=(1, 3, 224, 224),
        opt=(args.batch_size, 3, 224, 224),
        max=(64, 3, 224, 224),
    )
    calibrator = Calibrator(data_loader=data_loader(), cache=str(args.cache))
    config = CreateConfig(int8=True, calibrator=calibrator, profiles=[profile])
    build = SaveEngine(
        EngineFromNetwork(NetworkFromOnnxPath(str(args.onnx)), config=config),
        path=str(args.engine),
    )
    engine = build()
    print(f"[calib] cache  -> {args.cache} ({args.cache.stat().st_size} bytes)")
    print(f"[calib] engine -> {args.engine} ({args.engine.stat().st_size} bytes)")
    print("[calib] done")


if __name__ == "__main__":
    main()
