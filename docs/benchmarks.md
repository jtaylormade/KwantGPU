# Benchmarks and validation

[KwantGPU](../README.md) · [Installation](installation.md) · [User guide](usage.md) · [GPU options](performance.md) · [Benchmarks](benchmarks.md)

Check the baseline before quoting a speedup. Comparisons against stock
Kwant measure the full change of solver. Comparisons against default
KwantGPU isolate the effect of optional settings. Setup, transfers and
batch sizes differ between studies.

| Study | What it measures |
|---|---|
| [A100 prepared trees](../results/tree-a100-20261227/README.md) | Fixed-energy disorder batches, GPU-resident inputs and outputs, cuDSS and stock checks |
| [A100 and H100 solver options](../results/chain-zaratan-20261227/README.md) | Chain kernels, contact sums and early tree selection |
| [Wave functions and LDOS](../results/observables/speed.md) | Host results compared with serial Kwant |
| [Earlier A100 and RTX A6000 studies](#verified-results) | Cached sweeps, precision and width dependence |

See [reproduction commands](#reproducing-the-tests-and-benchmarks) for the
benchmark harnesses. The [early benchmark archive](../paper/README.md)
documents the original pipeline experiments.

## Verified results

The two studies in this section use
[results/paper-a100/PAPER_REPORT.md](../results/paper-a100/PAPER_REPORT.md)
(A100-SXM4-40GB, Kwant 1.5.0) and
[results/mixed-fp64-a6000/README.md](../results/mixed-fp64-a6000/README.md)
(RTX A6000). No other hardware is implied.

### A100 nine-device benchmark (medium size, FP64)

Warm-cache time per point (lead modes and reductions reused across points)
against a fresh stock Kwant (MUMPS) call per point:

| Device | Pts | Warm cached | Stock | Speedup | max \|ΔT\| vs stock |
|---|---:|---:|---:|---:|---:|
| qpc | 24 | 6.51 ms | 1.193 s | 183.3× | 4.79e-13 |
| rtd | 48 | 3.64 ms | 0.844 s | 231.6× | 3.33e-14 |
| ab_ring | 32 | 5.47 ms | 0.533 s | 97.5× | 5.05e-14 |
| graphene | 32 | 3.67 ms | 0.819 s | 223.1× | 4.45e-13 |
| hall6 | 24 | 42.87 ms | 1.638 s | 38.2× | 6.96e-10 |
| rashba_spin | 32 | 5.38 ms | 1.467 s | 272.7× | 1.97e-12 |
| majorana_1d | 48 | 12.33 ms | 1.436 s | 116.4× | 1.59e-12 |
| planar_jj | 24 | 14.91 ms | 1.631 s | 109.3× | 1.84e-09 |
| majorana_3d | 16 | 13.01 ms | 0.755 s | 58.0× | 5.74e-12 |

Validation on the same run: 10,000 randomized points across the nine
devices, **0 FP64 failures** above 1e-8 (no non-finite values); FP32 had 24
points above 1e-3. Upstream Kwant solver tests: stock 112/112 passed,
activated 112/112 passed, and the GPU-fixture subset passed 12/13 (the one
failure, `test_arg_passing[mumps()]`, is the deprecated-`args` exact-equality
test; see Limitations). A 524,288-point Majorana dataset (32 disorder × 16 μ
× 32 field × 32 bias) took 6.063 s in FP64 (86,478 evals/s) versus an
extrapolated 15,486 s for single-core stock Kwant. Full tables, scaling
curves, and per-device FP32 numbers are in the
[paper report](../results/paper-a100/PAPER_REPORT.md).

### RTX A6000 mixed FP64 and the w ≤ 160 chain (warm medians)

| Case | Stock | FP64 | mixed | FP32 | max \|ΔT\| FP64 / mixed / FP32 |
|---|---:|---:|---:|---:|---|
| majorana_3d large, w=100 (24 pts) | 3,608 ms | 170.9 ms | 111.8 ms | 20.0 ms | 1.3e-11 / 1.9e-11 / 1.9e-5 |
| rashba, w=96, cached leads | 21,572 ms | 166.1 ms | 136.2 ms | 21.8 ms | 8e-12 / 9.5e-12 / 2e-4 |
| rashba_map (768 pts) | 173,838 ms | 1,402 ms | 1,157 ms | 225.8 ms | 2.4e-11 / 7.3e-10 / 3.5e-2 |
| batch_devices rashba24, B=128 | — | 221.1 ms | 186.8 ms | 27.3 ms | 2.5e-11 / 4e-12 / 1.6e-3 |
| batch_devices planar_jj, B=512 | — | 155.8 ms | 139.2 ms | 18.5 ms | 3.5e-10 / 3.5e-10 / 1.2e-3 |

Raising the chain cap from width 96 to 160 puts `majorana_3d` large on the
chain reduction (0 lead fallbacks, error 1.3e-11). At w=128 the Ozaki GEMM
kernel measured 4.03× the native FP64 GEMM (err 1.1e-15) and the mixed solve
1.58× (err 2.6e-15). The full local suite passed 755/755 tests in that run.
Raw data and gating values (`OZAKI_GEMM_MIN_W = 33`, `MIXED_SOLVE_MIN_W = 48`)
are documented in
[results/mixed-fp64-a6000/README.md](../results/mixed-fp64-a6000/README.md).

## Reproducing the tests and benchmarks

```bash
# CUDA tests with the pinned Linux environment
KWANT_GPU_TESTS=1 ./run.sh -m pytest -q test_*.py

# Host-returning FP64 observables, stock Kwant on one core as reference
./run.sh -m benchmarks.observables --out measurements.jsonl

# CPU smoke check of the paper harness, and the DLPack example
OMP_NUM_THREADS=1 python -m benchmarks.run_paper_a100 --backend cpu --mode smoke --out /tmp/paper-smoke
python examples/pytorch_dlpack_training.py --cpu --batch 16

# Upstream solver tests with stock Kwant, activation and GPU fixtures
mkdir -p /tmp/kwantgpu-upstream
./run.sh run_kwant_tests.py --mode stock        --output /tmp/kwantgpu-upstream/stock.json        -- -k solvers
./run.sh run_kwant_tests.py --mode activated    --output /tmp/kwantgpu-upstream/activated.json    -- -k solvers
./run.sh run_kwant_tests.py --mode cuda-fixture --output /tmp/kwantgpu-upstream/cuda-fixture.json

# Paper benchmarks (A100 report; large, needs an idle GPU)
./run.sh -m benchmarks.run_paper_a100 --backend cuda --mode full --cpu-workers 8 \
    --run-upstream-kwant --out /tmp/kwantgpu-paper-a100

# Mixed-FP64 end-to-end table (RTX A6000)
./run.sh benchmark_mixed_fp64.py --tag after --precisions float64 mixed float32
```

Further measured studies (standard transport, spin-mixing leads, width
scaling, nonlinear compiler) are under
[results/standard](../results/standard/README.md),
[results/wide-leads](../results/wide-leads/README.md),
[results/widths](../results/widths/README.md), and
[results/nonlinear](../results/nonlinear/README.md).
