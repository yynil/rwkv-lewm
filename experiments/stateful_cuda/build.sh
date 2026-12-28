#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build logs results
export CUDA_HOME="${CUDA_HOME:-$HOME/software/cuda-13.0}"
nvcc="$CUDA_HOME/bin/nvcc"
"$nvcc" --version
time nice -n 15 "$nvcc" -arch="sm_${CUDA_SM:-86}" -std=c++17 --shared -O3 -Xcompiler=-fPIC -Xptxas=-v -lineinfo scan.cu -o build/x070.tmp.so
mv build/x070.tmp.so build/x070.so
sha256sum scan.cu build/x070.so >build/manifest
