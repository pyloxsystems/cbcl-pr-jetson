"""Extract CBCL-PR features through a TensorRT engine on Jetson.

Loads a serialized TRT engine, batches CIFAR-100 (or a generic image dataset)
through it, and writes (N, 512) features + (N,) labels as .npz, the same
format as scripts/extract_features.py on Spark.

Run on the Jetson (TRT 10.3.0 + cuda-python):
    python3 scripts/extract_features_trt.py \\
        --engine engines/resnet34_fp16.engine \\
        --split test \\
        --batch-size 32 \\
        --out features/CIFAR_resnet34_fp16_test.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _load_cifar100_split(split: str) -> tuple[np.ndarray, np.ndarray]:
    name = "train" if split == "train" else "test"
    pickle_path = REPO / "data" / "cifar-100-python" / name
    with pickle_path.open("rb") as f:
        batch = pickle.load(f, encoding="latin1")
    images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.uint8)
    labels = np.asarray(batch["fine_labels"], dtype=np.int64)
    return images, labels


def _preprocess(images_uint8: np.ndarray) -> np.ndarray:
    """uint8 (N, 32, 32, 3) -> float32 (N, 3, 224, 224) ImageNet-normalized.

    Matches Spark-side `src.feature_extractor._build_transform` exactly:
    Resize 256 (bilinear) -> CenterCrop 224 -> ToTensor -> ImageNet normalize.
    """
    from PIL import Image

    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    out = np.empty((len(images_uint8), 3, 224, 224), dtype=np.float32)
    for i in range(len(images_uint8)):
        img = Image.fromarray(images_uint8[i]).resize((256, 256), Image.BILINEAR)
        left, top = (256 - 224) // 2, (256 - 224) // 2
        img = img.crop((left, top, left + 224, top + 224))
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - mean) / std
        out[i] = arr.transpose(2, 0, 1)
    return out


class TRTRunner:
    def __init__(self, engine_path: str | Path, batch_size: int):
        import tensorrt as trt
        from cuda.bindings import runtime as cudart
        self._trt = trt
        self._cudart = cudart

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.batch_size = batch_size

        # Resolve I/O tensor names (TRT 10.x uses tensor name API)
        self.input_name = None
        self.output_name = None
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_name = name

        self.context.set_input_shape(self.input_name, (batch_size, 3, 224, 224))
        out_shape = self.context.get_tensor_shape(self.output_name)
        self.feature_dim = int(out_shape[-1])

        in_nbytes = batch_size * 3 * 224 * 224 * 4   # float32
        out_nbytes = batch_size * self.feature_dim * 4
        err, self.d_in = cudart.cudaMalloc(in_nbytes)
        assert err == cudart.cudaError_t.cudaSuccess, err
        err, self.d_out = cudart.cudaMalloc(out_nbytes)
        assert err == cudart.cudaError_t.cudaSuccess, err

        self.context.set_tensor_address(self.input_name, int(self.d_in))
        self.context.set_tensor_address(self.output_name, int(self.d_out))

        err, self.stream = cudart.cudaStreamCreate()
        assert err == cudart.cudaError_t.cudaSuccess, err

        self._h_out = np.empty((batch_size, self.feature_dim), dtype=np.float32)

    def infer_batch(self, host_in: np.ndarray) -> np.ndarray:
        cudart = self._cudart
        host_in = np.ascontiguousarray(host_in, dtype=np.float32)
        in_nbytes = host_in.nbytes
        out_nbytes = self._h_out.nbytes

        err, = cudart.cudaMemcpyAsync(
            self.d_in, host_in.ctypes.data, in_nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream,
        )
        assert err == cudart.cudaError_t.cudaSuccess, err

        ok = self.context.execute_async_v3(self.stream)
        assert ok, "execute_async_v3 returned False"

        err, = cudart.cudaMemcpyAsync(
            self._h_out.ctypes.data, self.d_out, out_nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream,
        )
        assert err == cudart.cudaError_t.cudaSuccess, err

        err, = cudart.cudaStreamSynchronize(self.stream)
        assert err == cudart.cudaError_t.cudaSuccess, err

        return self._h_out.copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, type=Path)
    ap.add_argument("--split", required=True, choices=["train", "test"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    images, labels = _load_cifar100_split(args.split)
    print(f"[trt-extract] dataset=cifar100 split={args.split} N={len(labels)} engine={args.engine.name}")

    runner = TRTRunner(args.engine, args.batch_size)
    print(f"[trt-extract] feature_dim={runner.feature_dim}")

    feats: list[np.ndarray] = []
    t0 = time.time()
    n = len(images)
    pad_to = ((n + args.batch_size - 1) // args.batch_size) * args.batch_size
    for start in range(0, pad_to, args.batch_size):
        end = min(start + args.batch_size, n)
        batch_uint8 = images[start:end]
        if len(batch_uint8) < args.batch_size:
            pad = np.zeros((args.batch_size - len(batch_uint8), 32, 32, 3), dtype=np.uint8)
            batch_uint8 = np.concatenate([batch_uint8, pad], axis=0)
        batch = _preprocess(batch_uint8)
        out = runner.infer_batch(batch)
        feats.append(out[: end - start])
        if (start // args.batch_size) % 50 == 0:
            print(f"[trt-extract] {end}/{n}", flush=True)

    feats_arr = np.concatenate(feats, axis=0)[:n].astype(np.float32)
    dt = time.time() - t0
    rate = n / dt if dt > 0 else 0.0
    print(f"[trt-extract] done in {dt:.1f}s ({rate:.0f} img/s), feats={feats_arr.shape}")
    print(f"[trt-extract] sanity: mean={feats_arr.mean():.4f} std={feats_arr.std():.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        features=feats_arr,
        labels=labels,
        engine=args.engine.name,
        split=args.split,
        feature_dim=runner.feature_dim,
    )
    print(f"[trt-extract] saved -> {args.out}")


if __name__ == "__main__":
    main()
