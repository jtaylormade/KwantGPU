#!/usr/bin/env bash
# Shared entry point. Run in a clean checkout or a verified git archive.
set -euo pipefail
gpu=$1
commit=${2:?Pass the full reviewed Git commit}
[[ "$commit" =~ ^[0-9a-f]{40}$ ]]
if [[ -e .git ]]; then
    test "$(git rev-parse HEAD)" = "$commit"
    git diff --exit-code "$commit" -- '*.py' benchmarks _kwantgpu
else
    # paper_v2_stage.py writes the revision and per-module SHA-256 manifest.
    test "$(cat .archive-commit)" = "$commit"
fi
source "${KG_ENV:-../env.sh}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$D/cenv/lib"
export PYTHONPATH="$PWD:$PYTHONPATH" KWANTGPU_BACKEND=cuda
export CUPY_CACHE_DIR=$PWD/.cupy-$gpu CUDA_CACHE_PATH=$PWD/.cuda-$gpu TMPDIR=$PWD/.tmp-$gpu
mkdir -p "$CUPY_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"
unset KWANTGPU_LEGACY KWANTGPU_CHAIN_ORDER
"$PY" -u -m benchmarks.paper_v2 "$gpu" "$commit"
