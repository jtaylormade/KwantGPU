#!/usr/bin/env bash
#SBATCH --job-name=kgpu-v100-paperf
#SBATCH --account=cmtc-phys
#SBATCH --partition=gpu-v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --gres=gpu:v100:1
#SBATCH --output=/scratch/zt1/project/cmtc/user/jrtaylo/jacob/kwantgpu-h100/out_v100/slurm_v100-%j.out
set -euo pipefail
D=/scratch/zt1/project/cmtc/user/jrtaylo/jacob/kwantgpu-h100
source "$D/env.sh"
export PYTHONUTF8=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export KWANTGPU_COMMIT=bd4d39c2a40080fa4fd8b7f8ae249f68c88acb5a
cd "$D/KwantGPU"

O=$D/out_v100
mkdir -p "$O/batch_large" "$O/majorana"
T0=$(date +%s)
echo "START $(date -u +%FT%TZ) host=$(hostname) t0_epoch=$T0 commit=$KWANTGPU_COMMIT"

echo "=== 0. Hardware ==="
{
  echo '$ nvidia-smi'
  nvidia-smi
  echo '$ nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,compute_cap --format=csv,noheader'
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,compute_cap --format=csv,noheader
  echo
  echo '$ lscpu'
  lscpu
} > "$O/hardware.txt" 2>&1
nvidia-smi --query-gpu=name,driver_version,memory.total,uuid --format=csv,noheader

echo "=== A. 9-device large batched (benchmarks.batch_large) ==="
set +e
"$PY" -u -m benchmarks.batch_large --out "$O/batch_large" 2>&1 | tee "$O/batch_large.log"
BATCH_RC=${PIPESTATUS[0]}
set -e
echo "BATCH_LARGE_RC=$BATCH_RC elapsed=$(( $(date +%s) - T0 ))s"
find "$O" -name "*.npz" -delete 2>/dev/null || true

echo "=== B. Peak B=8,192 majorana_1d + 524,288-eval ML demo ==="
set +e
"$PY" -u "$D/kv100_majorana_peak.py" --out "$O/majorana" 2>&1 | tee "$O/majorana.log"
MAJORANA_RC=${PIPESTATUS[0]}
set -e
echo "MAJORANA_RC=$MAJORANA_RC elapsed=$(( $(date +%s) - T0 ))s"
find "$O" -name "*.npz" -delete 2>/dev/null || true

echo "=== C. Quick 2D quadtree (10k,30k,65k,100k; FP64 sweep64 + batch B=32) ==="
set +e
"$PY" -u benchmark_quadtree.py --sizes 10k,30k,65k,100k --out "$O/quadtree_v100.json" 2>&1 | tee "$O/quadtree_v100.log"
QUADTREE_RC=${PIPESTATUS[0]}
set -e
echo "QUADTREE_RC=$QUADTREE_RC elapsed=$(( $(date +%s) - T0 ))s"
find "$O" -name "*.npz" -delete 2>/dev/null || true

echo "ALL_DONE $(date -u +%FT%TZ) elapsed=$(( $(date +%s) - T0 ))s batch_rc=$BATCH_RC maj_rc=$MAJORANA_RC quad_rc=$QUADTREE_RC"
