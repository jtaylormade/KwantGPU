# Spin-orbit sweeps with wide leads

The two-terminal [Rashba device](../../standard_models.py) has two spatial orbitals and two spin components per site. It is a normal conductor. The [Majorana nanowire](../nonlinear/README.md) is a different model with superconducting self-energy and electron and hole sectors.

In the Rashba model, changing the spin-orbit coefficient `alpha` changes both leads and the device. The gate `vg` changes only the device. Each width uses 96 values of `alpha` from 0.2 to 0.9. The line scan has `vg=2`. The map adds eight gate values from 0.5 through 4.0 at each alpha. The widths of 12 and 24 sites correspond to 48 and 96 orbitals in each slice. The scattering energies are −2.6399 and −2.639905 in the model units.

## Use the same finalized Kwant system

```python
import kwantgpu as kwant
import numpy as np
from standard_models import rashba_system

system = rashba_system(12)
scan = kwant.Scan(system, compile=True)
alphas = np.linspace(.2, .9, 96)

def sweep(vg):
    points = [dict(alpha=a, vg=vg) for a in alphas]
    return scan.transmissions(-2.6399, params=points)[:, 1, 0]

a = sweep(1.75)
b = sweep(2.)  # same contacts, new device at every point
print(scan.stats)

# Put the entire map in one batch if the gate values are known in advance.
gates = np.linspace(.5, 4., 8)
points = [dict(alpha=a, vg=v) for a in alphas for v in gates]
T = scan.transmissions(-2.6399, params=points)[:, 1, 0].reshape(96, 8)
```

The first index of the map is spin-orbit coupling and the second is gate voltage. The map above can reuse the leads from the two line scans. The timings below measure a standalone map that recomputes all 96 pairs of contacts. For complex amplitudes, use `matrices = scan(-2.6399, params=points)`. The usual `kwant.smatrix` remains available for single calls. A Python loop calling it once per point cannot expose the same batch.

## Transmission from lead 0 to lead 1

Times are seconds. Each speedup divides a complete serial Kwant 1.5/MUMPS sweep by the corresponding KwantGPU sweep. Here both the first and warm calls evaluate all 192 individual lead self-energies. Warm calls reuse the compiled program and CUDA context. The historical [width-12](../standard/rashba12-96-compile-1.json) and [width-24](../standard/rashba-96-compile-1.json) warm sweeps took 3.065 and 17.535 s. The earlier width-24 solver also computed full scattering matrices.

| Width | Points | Stock | First | Speedup | Warm, fresh leads | Speedup | Max abs ΔT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12 | 96 | 6.082 | 0.947 | 6.42× | 0.2135 | 28.5× | 4.38e-12 |
| 24 | 96 | 21.585 | 2.609 | 8.27× | 1.297 | 16.6× | 2.04e-12 |
| 12 | 768 | 47.827 | 1.156 | 41.4× | 0.4128 | 115.9× | 6.22e-12 |
| 24 | 768 | 173.853 | 4.902 | 35.5× | 3.571 | 48.7× | 7.55e-12 |

The reference uses one ordinary `kwant.smatrix` call per point and extracts the same transmission. It does not precalculate lead modes. Thus the speedups include algorithmic changes, reduced output, compilation and lead sharing. They do not measure GPU hardware alone. None of these four first calls reached 100×.

## New gate with the same lead inputs

A separate run first solved the entire line at `vg=1.75`, then timed the original `vg=2` line. All 96 device calculations changed. The lead energies and alpha values were identical. Each new-gate entry is the median of three calls in one process after preparation. The preparation column is the initial solve at 1.75 with the model already constructed. The speedup excludes that solve and compares with serial Kwant at 2. The full-matrix comparison covers shapes and every complex amplitude.

| Width | Output | Preparation (s) | New gate (s) | Speedup | Maximum absolute difference |
|---|---|---:|---:|---:|---:|
| 12 | [Transmission](rashba12-96-compile-newgate-1.json) | 0.987 | 0.03090 | 196.9× | 4.38e-12 |
| 24 | [Transmission](rashba-96-compile-newgate-1.json) | 2.647 | 0.3413 | 63.2× | 2.04e-12 |
| 12 | [Full S](rashba12-96-compile-full-newgate-1.json) | 3.655 | 0.09286 | 65.5× | 6.50e-12 |
| 24 | [Full S](rashba-96-compile-full-newgate-1.json) | 12.027 | 0.5232 | 41.3× | 3.31e-12 |

The compiled transmission path keeps the last set of wide contact self-energies for at most 4096 groups and 64 MiB. The cache key includes energy and all lead parameters. A reorder or subset can reuse the set. A new key triggers a fresh batch. The full S path uses Kwant's lead modes, including phases, with a separate 128 MiB budget for contact and mode arrays and at most 1024 entries. The [earlier width-24 mode cache](rashba-96-compile-full-1.json) evicted every group before reuse. The first call at gate 2 took 11.57 s there, compared with [3.94 s at width 12](rashba12-96-compile-full-1.json).

Only reuse a scan with pure callbacks, fixed disorder, geometry and external state. Pass all physical changes as explicit scalar parameters. Use `scan.clear_leads()` to drop contacts and modes while retaining the device program. Use `scan.clear()` to discard all preparation. Build a new scan if the system changes. The cache holds no device solutions or conductance results.

## What still takes time

The [profiler](../../profile_standard.py) synchronizes CUDA around the lead calculation and its wide self-energy step. Each entry is a median over three separate warm profiling runs with fresh leads. The lead time includes the self-energy step. The remaining time includes the device reduction, contact solve, transmission calculation and transfers.

| Width | Points | Wide self-energies (s) | All lead work (s) | Remaining work (s) | Lead fraction |
|---|---:|---:|---:|---:|---:|
| 12 | [96](rashba12-96-profile.json) | 0.149 | 0.177 | 0.031 | 85% |
| 24 | [96](rashba-96-profile.json) | 0.858 | 0.950 | 0.342 | 73% |
| 12 | [768](rashba12_map-768-profile.json) | 0.150 | 0.193 | 0.225 | 46% |
| 24 | [768](rashba_map-768-profile.json) | 0.860 | 1.008 | 2.634 | 28% |

The [lead compiler](../../_kwantgpu/expressions.py) traces supported cell and hopping expressions from the finalized Builder and evaluates coefficients in batches on the host. Unsupported leads keep their original callbacks. For square nonuniform 5–96 orbital blocks on CUDA, the [lead solver](../../_kwantgpu/wide_surface.py) uses CuPy complex128 pivoted solves and matrix products to eliminate alternating lead cells. An adjacent reversed lead with identical shifted cell and conjugate-transposed hopping shares the decimation. The algorithm extrapolates from three upper-half-plane energies, checks the remaining coupling, extrapolation order and real-axis Dyson residual, and retries sensitive blocks with five probes and damped Dyson steps. A failed check uses Kwant self-energies. No lead fell back on the four transmission benchmarks. This path does not require PyTorch or a model-specific formula.

The [final GPU-host test log](final-suite.log) records 555 passing tests and 13 conditioning warnings near narrow resonances. [Lead tests](../../test_wide_surface.py) compare both orientations with Kwant for dense, rank-deficient, closed and near-threshold channels. [End-to-end tests](../../test_lead_program.py) change lead and device parameters independently, check cache invalidation and compare all terminal pairs.

## Reproduction

Use the [configured environment](../../docs/installation.md#nvidia-gpus-on-linux) on an idle GPU. Timings used an RTX A6000 and Threadripper PRO 5995WX, one BLAS and OpenMP thread, and populated CUDA disk caches. First times include device construction, compilation, CUDA initialization, transfers and extraction. Imports, file I/O and validation are excluded. Transmission results use medians of three fresh processes for first calls and six pooled warm calls. The 96-point stock timings are the prior [width-12](../standard/rashba12-96-stock-2.json) and [width-24](../standard/rashba-96-stock-2.json) runs. The [narrow](rashba12_map-768-stock-1.json) and [wide](rashba_map-768-stock-1.json) stock maps each ran once. The wide stock map overlapped some regression tests on the shared host. All comparisons use absolute tolerance 1e-8 and zero relative tolerance.

The fresh-lead measurements preceded the cross-call cache. Use `--fresh-leads` to reproduce that condition now. The [example](../../examples/standard_scan.py) checks three points. The [benchmark](../../benchmark_standard.py) checks every point.

```bash
export OMP_NUM_THREADS=1
dest=results/wide-reproduction
for model in rashba12 rashba rashba12_map rashba_map; do
    n=96
    case "$model" in *_map) n=768;; esac
    ./run.sh benchmark_standard.py "$model" stock --points "$n" --dest "$dest"
    for trial in 1 2 3; do
        ./run.sh benchmark_standard.py "$model" compile --points "$n" --dest "$dest" --trial "$trial" --fresh-leads
    done
    ./run.sh profile_standard.py "$model" --compile --points "$n" --dest "$dest"
    if [ "$n" = 96 ]; then
        for method in compile compile-full; do
            ./run.sh benchmark_standard.py "$model" "$method" --dest "$dest" --prime-gate
        done
    fi
done
KWANT_GPU_TESTS=1 ./run.sh -m pytest -q test_*.py
```
