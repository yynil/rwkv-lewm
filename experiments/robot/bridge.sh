#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/../.."
source experiments/length/env.sh
cd ../robot
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
exec nice -n 12 python -B -u "$@"
