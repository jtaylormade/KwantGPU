#!/usr/bin/env bash
#SBATCH --job-name=kg-interior
#SBATCH --account=cmtc-phys
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:59:00
#SBATCH --gres=gpu:h100:1
#SBATCH --output=interior-%j.log
set -euo pipefail
D=/scratch/zt1/project/cmtc/user/jrtaylo/jacob/kwantgpu-h100
source "$D/env.sh"
cd "$D/interior-20261224"
export PYTHONPATH="$PWD:$PYTHONPATH" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$D/cenv/lib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export CUPY_CACHE_DIR=$PWD/.cupy CUDA_CACHE_PATH=$PWD/.cuda TMPDIR=$PWD/.tmp
export XDG_CACHE_HOME=$PWD/.cache MPLCONFIGDIR=$PWD/.mpl KWANT_GPU_TESTS=1
mkdir -p "$CUPY_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"
echo "job=$SLURM_JOB_ID node=$(hostname) path=$PWD time=$(date -u)"
nvidia-smi --query-gpu=name,memory.total,uuid --format=csv
"$PY" -c 'import _kwantgpu,cupy,kwant; print(_kwantgpu.__file__,cupy.__version__,kwant.__version__)'
case "${1:-measure}" in
    screen)
        "$PY" -m pytest -q -rs --tb=short test_observables.py
        "$PY" -u -m benchmarks.observables --screen --out screen.jsonl \
            --names wire8 wire16 wire32 wire48 wire64 hall6 strip10 cube12 \
            --modes single batch
        "$PY" -u -m benchmarks.observables --screen --out screen.jsonl \
            --names wire16 wire48 hall6 strip10 cube12 --modes sweep
        ;;
    tests)
        gcc -fPIC -O2 -shared -I"$D/cenv/include" mumps_bridge.c -L"$D/cenv/lib" -lzmumps_seq -o libtransport.so
        "$PY" -m pytest -q -rs --tb=short test_*.py
        ;;
    verify|measure)
        if [[ "${1:-measure}" == verify ]]; then
            "$PY" -m pytest -q -rs --tb=short test_observables.py
        fi
        shift || true
        "$PY" -u -m benchmarks.observables --out "${OBS_OUT:-measurements.jsonl}" "$@"
        ;;
esac
nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv
echo "DONE $(date -u)"
