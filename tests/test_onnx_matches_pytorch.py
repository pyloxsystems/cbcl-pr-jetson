"""Verify the exported ONNX backbone matches the PyTorch reference output.

Loads the saved ONNX file via onnxruntime, runs random ImageNet-normalized
batches, and asserts the (N, 512) feature output matches torchvision's
reference forward pass to within FP32 rounding noise. Skips if the engines
have not been exported yet.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.feature_extractor import _build_backbone


@pytest.mark.parametrize("arch", ["resnet18", "resnet34"])
def test_onnx_matches_pytorch(arch: str):
    onnx_path = REPO / "exports" / f"{arch}.onnx"
    if not onnx_path.exists():
        pytest.skip(f"{onnx_path} not exported yet")
    try:
        import onnxruntime as ort
    except ImportError:
        pytest.skip("onnxruntime not installed")

    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 3, 224, 224)).astype(np.float32)

    pt_model, _ = _build_backbone(arch)
    pt_model = pt_model.eval()
    with torch.inference_mode():
        pt_out = pt_model(torch.from_numpy(x)).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {"input": x})[0]

    assert pt_out.shape == onnx_out.shape, f"shape mismatch {pt_out.shape} vs {onnx_out.shape}"
    np.testing.assert_allclose(pt_out, onnx_out, rtol=1e-4, atol=1e-5)
