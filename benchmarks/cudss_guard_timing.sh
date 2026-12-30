#!/usr/bin/env bash
#SBATCH --job-name=kg-residual
#SBATCH --account=cmtc-phys
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --gres=gpu:h100:1
#SBATCH --output=run-%j.log
set -euo pipefail
sha256sum --check --quiet manifest
source "${KG_ENV:-../env.sh}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$D/cenv/lib"
export KWANTGPU_BACKEND=cuda PYTHONDONTWRITEBYTECODE=1
export CUPY_CACHE_DIR=$PWD/.cupy CUDA_CACHE_PATH=$PWD/.cuda TMPDIR=$PWD/.tmp
mkdir -p "$CUPY_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"
unset KWANTGPU_LEGACY KWANTGPU_CHAIN_ORDER
nvidia-smi --query-gpu=name,memory.total,uuid --format=csv,noheader
unset KWANTGPU_CUDSS_IR_STEPS KWANTGPU_CUDSS_PIVOT_EPSILON
PYTHONPATH="$PWD:$PYTHONPATH" "$PY" -P -u -m benchmarks.cudss_guard_timing | tee timings.jsonl
