#!/usr/bin/env bash
# Limit the overrides to this process. cuBLASXt 12.9.2.10 crashed on the
# high-fill control. Load a matching 12.6 pair before CUDA dependencies.
set -eu
cd "$(dirname "$0")"
blas="$PWD/cublas126/nvidia/cublas/lib"
for lib in libcublas.so.12 libcublasLt.so.12; do
    test -r "$blas/$lib" || { echo "Missing $blas/$lib" >&2; exit 1; }
done
export LD_PRELOAD="$blas/libcublasLt.so.12:$blas/libcublas.so.12"
nvidia="$PWD/env/lib/python3.11/site-packages/nvidia"
export LD_LIBRARY_PATH="$nvidia/cuda_nvrtc/lib:$nvidia/cuda_runtime/lib:$nvidia/cusolver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
exec env/bin/python "$@"
