#!/usr/bin/env bash
# Run inside the benchmark environment, with no other compute jobs on GPU 0.
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4
idle() {
    local pids load
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    load=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
    if [[ -n "$pids" || "$load" != 0 ]]; then echo "GPU busy ($load%, $pids)" >&2; exit 13; fi
}
measure() {
    local out=$1
    shift
    if [[ -s $out ]]; then return; fi
    idle
    ./run.sh benchmark_public.py "$@" > "$out.tmp"
    mv "$out.tmp" "$out"
    echo "$out"
    grep -E 'total_s|max_error_s' "$out"
    sleep 3
}
case "${1:-all}" in
    wire|all)
        for i in 1 2 3; do
            for method in affine grid alias batch; do
                measure "paper-$method-$i.json" "$method" --reference pipeline-reference.npz
            done
            measure "paper-cartesian-$i.json" grid --bonds-per-gate 6 --reference grid-reference.npz
        done ;;
esac
case "${1:-all}" in
    standard|all)
        for i in 1 2 3; do
            for case in hall rashba etched; do
                for w in 24 48; do
                    base=paper-$case-$w
                    for method in stock alias batch; do
                        measure "$base-$method-$i.json" "$method" --case "$case" --width "$w" --points 6 --reference "$base.npz"
                    done
                done
            done
        done ;;
esac
