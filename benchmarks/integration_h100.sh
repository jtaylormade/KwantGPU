#!/usr/bin/env bash
#SBATCH --job-name=kg-int1223
#SBATCH --account=cmtc-phys
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:55:00
#SBATCH --gres=gpu:h100:1
#SBATCH --output=run-%j.log
set -euo pipefail
source "${KG_ENV:-../env.sh}"
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$D/cenv/lib"
export PYTHONPATH="$PWD:$PYTHONPATH" PYTHONUTF8=1 KWANT_GPU_TESTS=1
export CUPY_CACHE_DIR=${KG_CACHE:-$PWD}/.cupy CUDA_CACHE_PATH=${KG_CACHE:-$PWD}/.cuda TMPDIR=$PWD/.tmp
mkdir -p "$CUPY_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"
echo "$PWD $SLURM_JOB_ID $(hostname)"
nvidia-smi --query-gpu=name,memory.total,uuid --format=csv,noheader
"$PY" -c 'import _kwantgpu, cupy, kwant; print(_kwantgpu.__file__,cupy.__version__,kwant.__version__)'
if [[ $1 == sweeps ]]; then
    "$PY" -u -m benchmarks.integration_sweeps
    exit
fi
if [[ $1 == full-tests ]]; then
    # Compile the optional bridge on the compute node against the local ABI.
    gcc -fPIC -O2 -shared -I"$D/cenv/include" mumps_bridge.c -L"$D/cenv/lib" -lzmumps_seq -o libtransport.so
    "$PY" -u -m pytest -q --continue-on-collection-errors test_*.py
    "$PY" -u -m benchmarks.integration_check --names wire100 film_wide
    exit
fi
if [[ $1 == contact ]]; then
    "$PY" -u -m benchmarks.integration_contact
    exit
fi
if [[ $1 == paired ]]; then
    "$PY" -u -m pytest -q test_integration.py test_oneway.py test_recursive_cuda.py
    "$PY" -u -m benchmarks.integration compare --endpoints --only old8 new8 --out paired.jsonl
    exit
fi
if [[ $1 == supplement ]]; then
    export KWANTGPU_BACKEND=cuda
    "$PY" -u -m benchmarks.integration compare --endpoints --names strip30 strip100 cube12 cube16 cube20 --only new --out compare.jsonl
    "$PY" -u -m benchmarks.integration_check --names strip10 strip30 strip100 cube12 cube16 cube20
    exit
fi
if [[ $1 == verify ]]; then
    status=0
    "$PY" -u -m pytest -q --continue-on-collection-errors test_*.py || status=$?
    export KWANTGPU_BACKEND=cuda
    "$PY" -u -m benchmarks.integration_check --names graphene rashba_spin hall6 qpc rtd
    "$PY" -u -m benchmarks.integration_widths --index 4 5 6 7 8 9
    "$PY" -u -m benchmarks.integration_profile --names strip10 hall6
    "$PY" -u -m benchmarks.integration compare --endpoints --names strip10 hall6 graphene --only new old --out compare.jsonl
    exit "$status"
fi
if [[ $1 == compare-all ]]; then
    export KWANTGPU_BACKEND=cuda
    "$PY" -u -m benchmarks.integration_widths
    "$PY" -u -m benchmarks.integration_profile
    "$PY" -u -m benchmarks.integration compare --endpoints --only old new matched matched10 prepared --out compare.jsonl
    exit
fi
if [[ $1 == audit ]]; then
    "$PY" -u -m pytest -q test_integration.py || echo tests-failed
    "$PY" -u -m benchmarks.integration_check --out check.jsonl
    exit
fi
if [[ $1 == pilot ]]; then
    "$PY" -u -m pytest -q test_integration.py test_recursive_cuda.py test_oneway.py || echo tests-failed
    export KWANTGPU_BACKEND=cuda
    "$PY" -u -m benchmarks.integration_blocks --out h100-blocks.jsonl
    exit
fi
if [[ $1 == tests ]]; then
    "$PY" -u -m pytest -q --continue-on-collection-errors test_*.py
elif [[ $1 == blocks ]]; then
    export KWANTGPU_BACKEND=cuda
    shift
    "$PY" -u -m benchmarks.integration_blocks "$@"
else
    export KWANTGPU_BACKEND=cuda
    "$PY" -u -m benchmarks.integration "$@"
fi
