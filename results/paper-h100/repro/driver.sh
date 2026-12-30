D=/scratch/zt1/project/cmtc/user/jrtaylo/jacob/kwantgpu-h100
. $D/env.sh
cd $D/KwantGPU
R=results/paper-h100
mkdir -p $R
echo "START paper $(date)" > $R/driver_status.txt
$PY -u $D/bounded_paper.py --backend cuda --mode full --cpu-workers 8 --run-upstream-kwant --out $R > $R/run_paper_h100.log 2>&1
echo "paper rc=$? $(date)" >> $R/driver_status.txt
$PY -u -m benchmarks.batch_medium --out $R/batch_medium > $R/batch_medium.log 2>&1
echo "batch_medium rc=$? $(date)" >> $R/driver_status.txt
mkdir -p $R/standard_fp32_vs_fp64
$PY -u benchmark_fp32_vs_fp64.py --out-dir $R/standard_fp32_vs_fp64 --repeats 5 --n-check 32 > $R/standard_fp32_vs_fp64/run.log 2>&1
echo "fp32 rc=$? $(date)" >> $R/driver_status.txt
echo ALL_DONE >> $R/driver_status.txt
