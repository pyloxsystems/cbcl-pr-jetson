"""Export the frozen ResNet feature backbone to ONNX.

Produces an ONNX file whose input is (N, 3, 224, 224) float32 already
ImageNet-normalized, and whose output is the (N, 512) post-avgpool feature
vector. The final FC layer is removed (Identity) to match what CBCL-PR uses.

Run on Spark (NVIDIA GPU not required for export):
    python scripts/export_onnx.py --arch resnet34 --out exports/resnet34.onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.feature_extractor import _build_backbone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["resnet18", "resnet34"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--batch-size", type=int, default=1,
                    help="static batch dim (set to 1; runtime can override via dynamic_axes)")
    args = ap.parse_args()

    model, dim = _build_backbone(args.arch)
    model = model.cpu().eval()

    dummy = torch.zeros(args.batch_size, 3, 224, 224, dtype=torch.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(args.out),
        input_names=["input"],
        output_names=["features"],
        dynamic_axes={"input": {0: "batch"}, "features": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
        external_data=False,
        dynamo=True,
    )
    print(f"[export_onnx] arch={args.arch} dim={dim} -> {args.out} ({args.out.stat().st_size/1e6:.1f} MB)")

    try:
        import onnx
        m = onnx.load(str(args.out))
        onnx.checker.check_model(m)
        print(f"[export_onnx] onnx.checker.check_model: OK, ir_version={m.ir_version}, opset={m.opset_import[0].version}")
    except Exception as e:
        print(f"[export_onnx] ONNX validation failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
