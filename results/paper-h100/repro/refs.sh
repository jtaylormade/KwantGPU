D=/scratch/zt1/project/cmtc/user/jrtaylo/jacob/kwantgpu-h100
. $D/env.sh
cd $D/KwantGPU
mkdir -p results/standard-v2 results/hall-v1 results/wide-leads-v2 refs_logs
{
for c in cavity energy etched qpc graphene; do echo "$PY benchmark_standard.py $c stock --points 96 --dest results/standard-v2"; done
echo "$PY benchmark_standard.py qpc stock --points 3072 --dest results/standard-v2"
echo "$PY benchmark_standard.py etched stock --points 3072 --dest results/standard-v2"
echo "$PY benchmark_standard.py hall stock --points 96 --dest results/hall-v1"
echo "$PY benchmark_widths.py stock --widths 16 --length 129 --points 192 --dest results/standard-v2"
} > refs_cmds.txt
cat refs_cmds.txt | xargs -P 5 -I{} bash -c '{} >> refs_logs/refs.log 2>&1; echo "done: {} rc=$?" >> refs_logs/refs.log'
echo REFS_DONE >> refs_logs/refs.log
