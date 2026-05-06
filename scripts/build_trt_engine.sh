#!/usr/bin/env bash
# Build TensorRT engines on Jetson for the CBCL-PR feature backbone.
#
# Run on the Jetson (TRT 10.3.0 + JetPack 6.2):
#   bash scripts/build_trt_engine.sh exports/resnet34.onnx engines/ resnet34
#
# Produces: engines/<name>_fp16.engine and engines/<name>_int8.engine
# INT8 calibration consumes a packed binary calibration cache produced by
# scripts/build_int8_calibration.py.

set -euo pipefail

ONNX_PATH="${1:?onnx path}"
OUT_DIR="${2:?output dir}"
NAME="${3:?engine name stem}"
CALIB_CACHE="${4:-calibration/${NAME}_int8.cache}"

mkdir -p "$OUT_DIR"

# trtexec is shipped at /usr/src/tensorrt/bin/trtexec on JetPack, not in PATH
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
if ! [ -x "$TRTEXEC" ]; then
    if command -v trtexec >/dev/null 2>&1; then
        TRTEXEC="$(command -v trtexec)"
    else
        echo "trtexec not found"; exit 1
    fi
fi

WORKSPACE_MIB=4096   # 4 GiB workspace fits Orin Nano 8GB comfortably with V2/Frigate stopped

echo "[trt] ${NAME} FP16 build"
"$TRTEXEC" \
    --onnx="$ONNX_PATH" \
    --fp16 \
    --memPoolSize=workspace:${WORKSPACE_MIB}M \
    --minShapes=input:1x3x224x224 \
    --optShapes=input:1x3x224x224 \
    --maxShapes=input:64x3x224x224 \
    --saveEngine="$OUT_DIR/${NAME}_fp16.engine" \
    --skipInference

if [ -f "$CALIB_CACHE" ]; then
    echo "[trt] ${NAME} INT8 build (using cache $CALIB_CACHE)"
    "$TRTEXEC" \
        --onnx="$ONNX_PATH" \
        --int8 \
        --calib="$CALIB_CACHE" \
        --memPoolSize=workspace:${WORKSPACE_MIB}M \
        --minShapes=input:1x3x224x224 \
        --optShapes=input:1x3x224x224 \
        --maxShapes=input:64x3x224x224 \
        --saveEngine="$OUT_DIR/${NAME}_int8.engine" \
        --skipInference
else
    echo "[trt] WARNING: $CALIB_CACHE not found, skipping INT8"
    echo "      Run scripts/build_int8_calibration.py first."
fi

echo "[trt] done"
ls -lh "$OUT_DIR"
