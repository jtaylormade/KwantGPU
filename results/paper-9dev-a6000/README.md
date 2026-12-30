# 9-device paper benchmark — RTX A6000 (medium preset, FP64 + FP32)

- Host `m2connect:~/KwantGPU-test` via `./run.sh` (cuBLAS 12.6 preload, `OMP_NUM_THREADS=1`), NVIDIA RTX A6000, idle (0 %, 102 MiB) before the run. Shared 128-thread Threadripper PRO 5995WX (64 physical cores); other users were logged in, so the CPU baselines are not quiet-machine numbers.
- Command: `./run.sh -m benchmarks.runner --devices all --size medium --precision fp64 fp32 --backend cuda --cpu-workers 64 --out results/paper-9dev-a6000`
- Reference: stock single-core Kwant (`kwant.smatrix` per point); multicore Kwant = `ProcessPoolExecutor` with 64 workers (includes pool start-up). GPU time = median warm cached `Scan.transmissions` call.
- All 9 devices run through `Scan(compile=True).transmissions(...)` directly (no SMatrix fallback). Error = |ΔT| vs stock Kwant over all sectors/points.
- Logs: `bench.log` (this run), `pytest_cuda.log` (`KWANT_GPU_TESTS=1 ./run.sh -m pytest -q test_*.py`: 705 passed). Raw data: `results.json`, `results.csv`, `summary.md`.

## Timing and speedups

| Device | Orbs | Pts | Kwant 1-core (s) | Kwant 64-core (s) | GPU FP64 cached (ms) | GPU FP32 cached (ms) | FP64 vs 1c / vs 64c | FP32 vs 1c / vs 64c | Reduction | Lead FB (FP64/FP32) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|---|---|
| qpc | 2048 | 24 | 1.142 | 0.268 | 9.91 | 4.86 | 115x / 27x | 235x / 55x | chain | 0/0 |
| rtd | 320 | 48 | 0.633 | 0.664 | 176.52 | 177.64 | 4x / 4x | 4x / 4x | local | 0/0 |
| ab_ring | 420 | 32 | 0.430 | 0.496 | 5.54 | 5.89 | 78x / 90x | 73x / 84x | chain | 0/0 |
| graphene | 610 | 32 | 0.680 | 0.555 | 2.88 | 4.49 | 236x / 193x | 151x / 124x | chain | 2/2 |
| hall6 | 1440 | 24 | 1.185 | 0.476 | 31.96 | 31.68 | 37x / 15x | 37x / 15x | chain | 0/0 |
| rashba_spin | 768 | 32 | 1.084 | 0.652 | 5.79 | 4.50 | 187x / 113x | 241x / 145x | chain | 0/0 |
| majorana_1d | 480 | 48 | 1.114 | 0.912 | 7.81 | 10.60 | 143x / 117x | 105x / 86x | chain | 0/0 |
| planar_jj | 1056 | 24 | 1.270 | 0.543 | 15.72 | 8.63 | 81x / 35x | 147x / 63x | chain | 0/0 |
| majorana_3d | 720 | 16 | 0.620 | 0.372 | 10.42 | 7.69 | 60x / 36x | 81x / 48x | chain | 0/0 |

## Error vs stock Kwant (|ΔT|)

| Device | Prec | median | p95 | p99 | max | n_nonfinite |
|---|---|--:|--:|--:|--:|--:|
| qpc | fp64 | 2.34e-14 | 1.27e-13 | 1.50e-13 | 1.51e-13 | 0 |
| qpc | fp32 | 9.59e-07 | 4.52e-06 | 1.39e-04 | 1.44e-04 | 0 |
| rtd | fp64 | 7.77e-16 | 1.15e-14 | 2.36e-14 | 1.42e-13 | 0 |
| rtd | fp32 | 6.52e-08 | 7.59e-07 | 8.99e-07 | 1.45e-06 | 0 |
| ab_ring | fp64 | 2.57e-15 | 2.25e-14 | 2.72e-14 | 4.47e-14 | 0 |
| ab_ring | fp32 | 5.18e-07 | 2.55e-06 | 4.70e-06 | 5.11e-06 | 0 |
| graphene | fp64 | 1.62e-14 | 1.01e-13 | 4.31e-13 | 4.39e-13 | 0 |
| graphene | fp32 | 1.85e-06 | 8.14e-05 | 9.58e-05 | 1.10e-04 | 0 |
| hall6 | fp64 | 3.88e-15 | 9.42e-11 | 6.35e-10 | 6.96e-10 | 0 |
| hall6 | fp32 | 3.03e-07 | 3.35e-05 | 1.03e-04 | 4.54e-04 | 0 |
| rashba_spin | fp64 | 1.17e-14 | 8.03e-14 | 2.87e-13 | 5.30e-13 | 0 |
| rashba_spin | fp32 | 1.67e-06 | 5.25e-05 | 1.53e-04 | 2.48e-04 | 0 |
| majorana_1d | fp64 | 8.88e-16 | 5.08e-14 | 3.57e-13 | 1.73e-12 | 0 |
| majorana_1d | fp32 | 9.15e-07 | 9.11e-05 | 4.08e-04 | 8.62e-04 | 0 |
| planar_jj | fp64 | 8.03e-11 | 7.20e-10 | 1.31e-09 | 1.84e-09 | 0 |
| planar_jj | fp32 | 1.81e-06 | 6.04e-05 | 4.96e-04 | 7.79e-04 | 0 |
| majorana_3d | fp64 | 3.33e-16 | 1.13e-14 | 5.71e-12 | 5.72e-12 | 0 |
| majorana_3d | fp32 | 7.31e-08 | 1.56e-06 | 3.86e-06 | 4.01e-06 | 0 |


`lead_fallbacks`: graphene = 2 because its 44×11 rectangular leads are projected once by Kwant per unique lead (per sweep); all other devices are 0.
