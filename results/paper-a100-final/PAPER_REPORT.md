# KwantGPU Paper Evaluation Report

- **Generated (UTC):** 2026-12-20T16:10:25Z
- **Mode:** `full` | **Backend:** `cuda`
- **Git:** `unknown` (dirty=False)
- **Host:** `gpu-b9-7.zaratan.umd.edu` (Linux-4.18.0-553.197.1.el8_10.x86_64-x86_64-with-glibc2.28)
- **CPU:** AMD EPYC 7763 64-Core Processor (128 logical cores)
- **GPU (`nvidia-smi`):** `NVIDIA A100-SXM4-40GB, 620.70.10, 40960 MiB, 8.0`
- **Software:** Python `3.12.16`, NumPy `1.26.4`, SciPy `1.17.1`, Kwant `1.5.0`, CuPy `13.6.0`, CUDA runtime `12090`, Matplotlib `3.11.2`

## Stage Wall Times

| Stage | Wall Time (s) |
|---|---:|
| `metadata` | 22.73 |
| `runner` | 216.98 |
| `validation` | 99.92 |
| `scaling` | 1147.66 |
| `majorana` | 18.76 |
| `figures` | 24.63 |
| **Total** | **1530.68** |

## 1. Nine-Device Benchmark Suite (`medium` / primary)

| Device | Size | Sites | Orbs | Pts | Precision | Backend | Reduction | Lead FB | Cold (s) | Warm Cached (ms) | Warm Fresh (ms) | Stock (s) | Speedup (cached) | Max |ΔT| | Unitarity | Nonfinite |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qpc | medium | 2048 | 2048 | 24 | fp64 | cuda | chain | 0 | 45.040 | 6.05 | 10.08 | 1.276 | 211.1x | 2.28e-13 | 5.33e-15 | 0 |
| qpc | medium | 2048 | 2048 | 24 | fp32 | cuda | chain | 0 | 3.806 | 4.60 | 8.12 | 1.276 | 277.7x | 1.37e-04 | 1.31e-04 | 0 |
| rtd | medium | 320 | 320 | 48 | fp64 | cuda | chain | 0 | 4.404 | 3.38 | 5.94 | 0.778 | 230.1x | 2.93e-14 | 4.19e-15 | 0 |
| rtd | medium | 320 | 320 | 48 | fp32 | cuda | chain | 0 | 1.218 | 2.89 | 5.98 | 0.778 | 268.9x | 3.00e-06 | 2.15e-06 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp64 | cuda | chain | 0 | 1.225 | 3.44 | 6.28 | 0.534 | 155.0x | 3.33e-14 | 1.11e-15 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp32 | cuda | chain | 0 | 1.129 | 3.27 | 5.71 | 0.534 | 163.4x | 1.71e-05 | 5.72e-06 | 0 |
| graphene | medium | 610 | 610 | 32 | fp64 | cuda | chain | 2 | 0.663 | 3.05 | 14.89 | 0.782 | 256.7x | 4.39e-13 | 5.33e-15 | 0 |
| graphene | medium | 610 | 610 | 32 | fp32 | cuda | chain | 2 | 0.541 | 3.02 | 14.79 | 0.782 | 259.2x | 8.65e-05 | 2.44e-05 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp64 | cuda | chain | 0 | 27.225 | 21.26 | 62.55 | 1.502 | 70.6x | 5.02e-12 | 8.40e-13 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp32 | cuda | chain | 0 | 7.102 | 170.30 | 211.62 | 1.502 | 8.8x | 1.55e-04 | 1.55e-04 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp64 | cuda | chain | 0 | 5.169 | 6.40 | 9.95 | 1.329 | 207.8x | 4.57e-13 | 7.82e-14 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp32 | cuda | chain | 0 | 1.707 | 5.73 | 9.30 | 1.329 | 232.1x | 1.72e-04 | 2.99e-04 | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp64 | cuda | chain | 0 | 7.093 | 3.36 | 8.15 | 1.364 | 406.4x | 1.32e-12 | — | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp32 | cuda | chain | 0 | 0.815 | 3.50 | 8.27 | 1.364 | 390.3x | 8.62e-04 | — | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp64 | cuda | chain | 0 | 1.586 | 15.71 | 29.64 | 1.467 | 93.4x | 1.29e-11 | 8.88e-15 | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp32 | cuda | chain | 0 | 0.563 | 11.22 | 25.14 | 1.467 | 130.8x | 1.81e-04 | 2.19e-04 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp64 | cuda | chain | 0 | 6.309 | 13.34 | 32.90 | 0.675 | 50.6x | 5.72e-12 | 1.11e-15 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp32 | cuda | chain | 0 | 0.682 | 8.54 | 28.00 | 0.675 | 79.1x | 3.18e-06 | 1.27e-06 | 0 |

## 1b. Nine-Device Benchmark Suite (`large`)

| Device | Size | Sites | Orbs | Pts | Precision | Backend | Reduction | Lead FB | Cold (s) | Warm Cached (ms) | Warm Fresh (ms) | Stock (s) | Speedup (cached) | Max |ΔT| | Unitarity | Nonfinite |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qpc | large | 8192 | 8192 | 48 | fp64 | cuda | chain | 0 | 0.647 | 31.51 | 38.51 | 8.359 | 265.2x | 4.96e-12 | 2.49e-14 | 0 |
| qpc | large | 8192 | 8192 | 48 | fp32 | cuda | chain | 0 | 1.036 | 15.15 | 21.41 | 8.359 | 551.7x | 2.10e-03 | 5.72e-06 | 0 |
| rtd | large | 1280 | 1280 | 96 | fp64 | cuda | chain | 0 | 0.514 | 4.68 | 8.89 | 2.948 | 630.4x | 4.35e-13 | 9.77e-15 | 0 |
| rtd | large | 1280 | 1280 | 96 | fp32 | cuda | chain | 0 | 0.493 | 4.30 | 8.27 | 2.948 | 685.2x | 9.85e-05 | 1.06e-05 | 0 |
| ab_ring | large | 956 | 956 | 64 | fp64 | cuda | chain | 0 | 1.089 | 5.00 | 7.56 | 1.537 | 307.2x | 8.57e-14 | 4.35e-14 | 0 |
| ab_ring | large | 956 | 956 | 64 | fp32 | cuda | chain | 0 | 1.214 | 46.79 | 49.46 | 1.537 | 32.9x | 1.35e-05 | 1.03e-05 | 0 |
| graphene | large | 1502 | 1502 | 64 | fp64 | cuda | chain | 2 | 0.132 | 6.27 | 21.66 | 2.650 | 422.9x | 5.74e-13 | 6.88e-15 | 0 |
| graphene | large | 1502 | 1502 | 64 | fp32 | cuda | chain | 2 | 1.357 | 8.40 | 24.44 | 2.650 | 315.5x | 3.51e-04 | 1.38e-04 | 0 |
| hall6 | large | 5760 | 5760 | 48 | fp64 | cuda | chain | 0 | 6.781 | 45.26 | 107.87 | 8.319 | 183.8x | 1.59e-11 | 3.21e-11 | 0 |
| hall6 | large | 5760 | 5760 | 48 | fp32 | cuda | chain | 0 | 1.250 | 275.36 | 338.80 | 8.319 | 30.2x | 2.85e-04 | 5.12e-04 | 0 |
| rashba_spin | large | 1536 | 3072 | 64 | fp64 | cuda | chain | 0 | 0.658 | 24.03 | 28.35 | 7.012 | 291.8x | 1.89e-09 | 6.39e-14 | 0 |
| rashba_spin | large | 1536 | 3072 | 64 | fp32 | cuda | chain | 0 | 0.850 | 45.07 | 45.69 | 7.012 | 155.6x | 7.16e-04 | 4.90e-04 | 0 |
| majorana_1d | large | 300 | 1200 | 101 | fp64 | cuda | chain | 0 | 5.211 | 3.72 | 9.27 | 3.817 | 1026.7x | 6.11e-13 | — | 0 |
| majorana_1d | large | 300 | 1200 | 101 | fp32 | cuda | chain | 0 | 0.229 | 3.74 | 9.22 | 3.817 | 1020.7x | 8.60e-04 | — | 0 |
| planar_jj | large | 680 | 2720 | 48 | fp64 | cuda | chain | 0 | 0.438 | 24.75 | 39.96 | 6.006 | 242.6x | 7.75e-12 | 1.07e-14 | 0 |
| planar_jj | large | 680 | 2720 | 48 | fp32 | cuda | chain | 0 | 0.394 | 18.42 | 33.46 | 6.006 | 326.0x | 8.91e-04 | 4.72e-06 | 0 |
| majorana_3d | large | 1000 | 4000 | 24 | fp64 | cuda | chain | 0 | 0.989 | 23.90 | 51.13 | 5.017 | 209.9x | 1.34e-11 | 5.33e-15 | 0 |
| majorana_3d | large | 1000 | 4000 | 24 | fp32 | cuda | chain | 0 | 0.531 | 15.89 | 42.16 | 5.017 | 315.8x | 1.45e-05 | 5.97e-06 | 0 |


## 2. Validation & API Compatibility

- Total randomized points: **10000**
- Backend: `cuda` | Device preset: `small` | Seed: `20261219`
- FP64 overall failures (`>1e-08`): **0** (non-finite: 0)
- FP32 overall failures (`>1e-03`): **0** (non-finite: 0)

### Randomized Transmission Validation (per device)

| Device | Precision | Count | Fails | Nonfinite | Median |ΔT| | p95 |ΔT| | p99 |ΔT| | Max |ΔT| | Cons. Res. | Reduction |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qpc | fp64 | 1112 | 0 | 0 | 1.76e-14 | 1.27e-13 | 2.75e-13 | 3.93e-12 | 5.33e-15 | chain |
| qpc | fp32 | 1112 | 0 | 0 | 6.41e-07 | 8.48e-06 | 5.39e-05 | 7.30e-04 | 2.70e-04 | chain |
| rtd | fp64 | 1111 | 0 | 0 | 2.22e-16 | 3.55e-15 | 1.49e-14 | 1.53e-12 | 1.39e-15 | chain |
| rtd | fp32 | 1111 | 0 | 0 | 6.60e-08 | 1.25e-06 | 6.03e-06 | 5.81e-05 | 9.57e-07 | chain |
| ab_ring | fp64 | 1111 | 0 | 0 | 1.16e-15 | 1.67e-14 | 5.59e-14 | 2.52e-12 | 3.11e-15 | chain |
| ab_ring | fp32 | 1111 | 0 | 0 | 3.93e-07 | 7.28e-06 | 2.23e-05 | 1.49e-04 | 8.59e-05 | chain |
| graphene | fp64 | 1111 | 0 | 0 | 7.11e-15 | 1.13e-13 | 5.83e-13 | 8.93e-11 | 1.29e-14 | chain |
| graphene | fp32 | 1111 | 0 | 0 | 1.54e-06 | 2.99e-05 | 1.30e-04 | 9.56e-04 | 2.84e-04 | chain |
| hall6 | fp64 | 1111 | 0 | 0 | 8.24e-16 | 4.28e-14 | 3.21e-13 | 1.77e-11 | 4.25e-12 | chain |
| hall6 | fp32 | 1111 | 0 | 0 | 1.28e-07 | 6.72e-06 | 3.11e-05 | 3.36e-04 | 4.87e-04 | chain |
| rashba_spin | fp64 | 1111 | 0 | 0 | 3.44e-15 | 2.73e-14 | 9.77e-14 | 1.04e-11 | 7.51e-14 | chain |
| rashba_spin | fp32 | 1111 | 0 | 0 | 3.13e-07 | 5.11e-06 | 2.49e-05 | 4.56e-04 | 2.39e-04 | chain |
| majorana_1d | fp64 | 1111 | 0 | 0 | 1.63e-16 | 7.99e-15 | 2.62e-14 | 3.44e-13 | — | chain |
| majorana_1d | fp32 | 1111 | 0 | 0 | 1.81e-07 | 1.31e-05 | 4.71e-05 | 3.21e-04 | — | chain |
| planar_jj | fp64 | 1111 | 0 | 0 | 1.29e-14 | 7.11e-13 | 4.07e-12 | 8.38e-10 | 2.53e-13 | chain |
| planar_jj | fp32 | 1111 | 0 | 0 | 4.26e-07 | 6.41e-06 | 2.83e-05 | 4.13e-04 | 4.32e-04 | chain |
| majorana_3d | fp64 | 1111 | 0 | 0 | 0.00e+00 | 3.77e-15 | 1.98e-14 | 2.11e-12 | 1.78e-15 | chain |
| majorana_3d | fp32 | 1111 | 0 | 0 | 0.00e+00 | 4.24e-07 | 3.78e-06 | 3.10e-05 | 3.61e-05 | chain |

### Phase-Invariant / Degenerate-Subspace S-Matrix Audit (FP64 subset)

| Device | Subset | Raw |ΔS| | Sector |ΔT| | ||S_g S_g^H - S_c S_c^H|| | Aligned SV max | ||S_g^H S_g - I|| |
|---|---:|---:|---:|---:|---:|---:|
| qpc | 10 | 1.89e-12 | 9.29e-13 | 4.53e-13 | 1.57e-12 | 1.11e-13 |
| rtd | 10 | 2.39e-15 | 1.33e-15 | 1.55e-15 | 7.69e-16 | 1.33e-15 |
| ab_ring | 10 | 5.98e-14 | 5.14e-14 | 1.18e-14 | 4.73e-14 | 1.11e-15 |
| graphene | 10 | 1.67e-13 | 1.35e-14 | 3.29e-14 | 4.84e-14 | 1.05e-13 |
| hall6 | 10 | 6.87e-13 | 5.22e-13 | 1.05e-12 | 1.52e-12 | 9.54e-13 |
| rashba_spin | 10 | 2.69e-14 | 2.15e-14 | 2.77e-14 | 6.98e-14 | 6.97e-15 |
| majorana_1d | 10 | 5.82e-14 | 3.15e-14 | 1.37e-15 | 8.38e-14 | — |
| planar_jj | 10 | 1.38e-12 | 1.03e-12 | 1.39e-12 | 3.51e-12 | 3.34e-14 |
| majorana_3d | 10 | 7.55e-15 | 9.99e-15 | 7.77e-15 | 6.94e-15 | 2.01e-14 |

### Non-`smatrix` API Parity Audit

| API | Exposed | Acceleration | Module | Max |Δ| | Status |
|---|---|---|---|---:|---|
| `smatrix` | True | `gpu_wrapper` | `kwantgpu` | 0.00e+00 | pass |
| `greens_function` | True | `cpu_delegated` | `kwant.solvers.common` | 0.00e+00 | pass |
| `wave_function` | True | `cpu_delegated` | `kwant.solvers.common` | 0.00e+00 | pass |
| `ldos` | True | `cpu_delegated` | `kwant.solvers.common` | 0.00e+00 | pass |

### Edge-Case Compatibility Audit

| Case | Status | Trans. Max Err | SMatrix Max Err | Reduction / Note |
|---|---|---:|---:|---|
| `singular_intercell_hopping` | pass | 9.99e-16 | 8.88e-16 | local |
| `degenerate_modes` | pass | 8.88e-16 | 0.00e+00 | local |
| `band_edge` | pass | 8.88e-16 | 8.88e-16 | local |
| `zero_propagating_modes` | pass | 1.23e-33 | 0.00e+00 | local |
| `narrow_resonance` | pass | 5.55e-16 | 6.66e-16 | local |
| `strong_disorder` | pass | 1.67e-14 | 9.77e-15 | local |
| `disconnected_region` | pass | 8.88e-16 | 1.33e-15 | local |
| `different_lead_widths` | pass | 9.33e-15 | 7.11e-15 | local |
| `conservation_law_spin` | pass | 8.44e-15 | 7.77e-15 | chain |
| `conservation_law_bdg` | pass | 1.55e-15 | 1.33e-15 | chain |


## 3. System-Size & Batch-Size Scaling

- Backend: `cuda` | Points/size: `8`

### System-Size Scaling (1D / 2D / 3D)

| Dim | Device | Sites | Orbs | Width | Method | CPU 1c (s) | FP64 Warm (ms) | FP32 Warm (ms) | RSS (MB) | VRAM (MB) | Status |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| 1D | majorana_1d | 100 | 400 | 1 | chain | 0.220 | 3.17 | 3.38 | 1733.8 | 644.1 | ok |
| 1D | majorana_1d | 300 | 1200 | 1 | chain | 0.304 | 3.25 | 3.41 | 1733.8 | 652.1 | ok |
| 1D | majorana_1d | 1000 | 4000 | 1 | chain | 0.599 | 3.28 | 3.43 | 1733.8 | 664.1 | ok |
| 1D | majorana_1d | 3000 | 12000 | 1 | chain | 1.466 | 3.32 | 3.36 | 1733.8 | 708.1 | ok |
| 1D | majorana_1d | 10000 | 40000 | 1 | chain | 4.614 | 4.06 | 3.88 | 1733.8 | 862.1 | ok |
| 1D | majorana_1d | 30000 | 120000 | 1 | chain | skip | 8.67 | 6.92 | 2454.9 | 1120.1 | ok |
| 1D | majorana_1d | 100000 | 400000 | 1 | general | skip | 830.46 | 805.65 | 3273.9 | 2986.1 | ok |
| 2D | qpc | 98 | 98 | 7 | chain | 0.108 | 2.65 | 2.58 | 3359.5 | 692.1 | ok |
| 2D | qpc | 300 | 300 | 12 | chain | 0.143 | 2.75 | 2.65 | 3359.5 | 694.1 | ok |
| 2D | qpc | 990 | 990 | 22 | chain | 0.240 | 4.38 | 4.59 | 3359.5 | 710.1 | ok |
| 2D | qpc | 3003 | 3003 | 39 | chain | 0.562 | 9.37 | 5.05 | 3359.5 | 820.1 | ok |
| 2D | qpc | 10011 | 10011 | 71 | chain | skip | 17.65 | 14.08 | 3359.5 | 1414.1 | ok |
| 2D | qpc | 30012 | 30012 | 122 | quadtree | skip | 49.76 | 87.60 | 3359.5 | 1296.1 | ok |
| 2D | qpc | 99904 | 99904 | 224 | quadtree | skip | 145.96 | 257.58 | 3386.5 | 3768.1 | ok |
| 3D | majorana_3d | 99 | 396 | 9 | chain | 0.348 | 11.63 | 7.92 | 3460.3 | 714.1 | ok |
| 3D | majorana_3d | 304 | 1216 | 16 | chain | 0.668 | 13.29 | 10.80 | 3460.3 | 770.1 | ok |
| 3D | majorana_3d | 1008 | 4032 | 36 | chain | 2.589 | 36.59 | 29.75 | 3460.3 | 1260.1 | ok |
| 3D | majorana_3d | 2997 | 11988 | 81 | general | 14.302 | 216.28 | 183.85 | 3460.3 | 1694.1 | ok |
| 3D | — | 10000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by A100 driver wrapper for sites > 3000) |
| 3D | — | 30000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by A100 driver wrapper for sites > 3000) |
| 3D | — | 100000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by A100 driver wrapper for sites > 3000) |

### Batch-Size Scaling (`Scan.batch_devices`)

| Target | Sites | Precision | Batch | Out | Latency (ms) | Dev/s | Speedup vs 1c | VRAM (MB) | Status |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| majorana_1d | 100 | float64 | 1 | cupy | 3.74 | 267.3 | 10.2x | 696.1 | ok |
| majorana_1d | 100 | float64 | 1 | numpy | 3.84 | 260.6 | 9.9x | 696.1 | ok |
| majorana_1d | 100 | float64 | 8 | cupy | 3.84 | 2082.2 | 79.3x | 698.1 | ok |
| majorana_1d | 100 | float64 | 8 | numpy | 3.92 | 2043.3 | 77.8x | 698.1 | ok |
| majorana_1d | 100 | float64 | 32 | cupy | 3.85 | 8321.8 | 317.0x | 704.1 | ok |
| majorana_1d | 100 | float64 | 32 | numpy | 3.92 | 8152.9 | 310.6x | 704.1 | ok |
| majorana_1d | 100 | float64 | 128 | cupy | 3.87 | 33093.6 | 1260.7x | 722.1 | ok |
| majorana_1d | 100 | float64 | 128 | numpy | 3.96 | 32322.7 | 1231.4x | 722.1 | ok |
| majorana_1d | 100 | float64 | 512 | cupy | 4.27 | 119887.7 | 4567.2x | 790.1 | ok |
| majorana_1d | 100 | float64 | 512 | numpy | 4.62 | 110928.8 | 4225.9x | 790.1 | ok |
| majorana_1d | 100 | float64 | 2048 | cupy | 5.49 | 372946.9 | 14207.7x | 1048.1 | ok |
| majorana_1d | 100 | float64 | 2048 | numpy | 5.70 | 359195.2 | 13683.8x | 1048.1 | ok |
| majorana_1d | 100 | float64 | 8192 | cupy | 11.20 | 731217.6 | 27856.2x | 2138.1 | ok |
| majorana_1d | 100 | float64 | 8192 | numpy | 12.76 | 642007.7 | 24457.7x | 2138.1 | ok |
| majorana_1d | 100 | float32 | 1 | cupy | 3.98 | 251.5 | 9.6x | 696.1 | ok |
| majorana_1d | 100 | float32 | 1 | numpy | 4.10 | 244.0 | 9.3x | 696.1 | ok |
| majorana_1d | 100 | float32 | 8 | cupy | 4.07 | 1967.4 | 74.9x | 696.1 | ok |
| majorana_1d | 100 | float32 | 8 | numpy | 4.46 | 1792.9 | 68.3x | 696.1 | ok |
| majorana_1d | 100 | float32 | 32 | cupy | 4.54 | 7055.6 | 268.8x | 698.1 | ok |
| majorana_1d | 100 | float32 | 32 | numpy | 4.16 | 7686.0 | 292.8x | 698.1 | ok |
| majorana_1d | 100 | float32 | 128 | cupy | 4.13 | 31025.9 | 1182.0x | 712.1 | ok |
| majorana_1d | 100 | float32 | 128 | numpy | 4.21 | 30430.6 | 1159.3x | 712.1 | ok |
| majorana_1d | 100 | float32 | 512 | cupy | 4.16 | 122932.3 | 4683.2x | 746.1 | ok |
| majorana_1d | 100 | float32 | 512 | numpy | 4.23 | 121008.2 | 4609.9x | 744.1 | ok |
| majorana_1d | 100 | float32 | 2048 | cupy | 5.23 | 391647.4 | 14920.1x | 880.1 | ok |
| majorana_1d | 100 | float32 | 2048 | numpy | 5.38 | 380607.0 | 14499.5x | 880.1 | ok |
| majorana_1d | 100 | float32 | 8192 | cupy | 9.74 | 840855.0 | 32032.9x | 1404.1 | ok |
| majorana_1d | 100 | float32 | 8192 | numpy | 10.57 | 775306.1 | 29535.8x | 1404.1 | ok |
| strip_16x64 | 1024 | float64 | 1 | cupy | 6.77 | 147.7 | 6.2x | 698.1 | ok |
| strip_16x64 | 1024 | float64 | 1 | numpy | 6.83 | 146.4 | 6.1x | 698.1 | ok |
| strip_16x64 | 1024 | float64 | 8 | cupy | 7.17 | 1115.3 | 46.8x | 708.1 | ok |
| strip_16x64 | 1024 | float64 | 8 | numpy | 7.28 | 1098.3 | 46.1x | 708.1 | ok |
| strip_16x64 | 1024 | float64 | 32 | cupy | 7.25 | 4411.7 | 185.1x | 734.1 | ok |
| strip_16x64 | 1024 | float64 | 32 | numpy | 7.69 | 4163.5 | 174.7x | 734.1 | ok |
| strip_16x64 | 1024 | float64 | 128 | cupy | 7.68 | 16675.8 | 699.6x | 848.1 | ok |
| strip_16x64 | 1024 | float64 | 128 | numpy | 7.81 | 16383.6 | 687.3x | 848.1 | ok |
| strip_16x64 | 1024 | float64 | 512 | cupy | 9.56 | 53557.4 | 2246.9x | 1294.1 | ok |
| strip_16x64 | 1024 | float64 | 512 | numpy | 9.91 | 51653.8 | 2167.1x | 1294.1 | ok |
| strip_16x64 | 1024 | float64 | 2048 | cupy | 17.10 | 119783.2 | 5025.3x | 3128.1 | ok |
| strip_16x64 | 1024 | float64 | 2048 | numpy | 18.16 | 112780.0 | 4731.5x | 3128.1 | ok |
| strip_16x64 | 1024 | float64 | 8192 | cupy | 60.31 | 135829.2 | 5698.5x | 3432.1 | ok |
| strip_16x64 | 1024 | float64 | 8192 | numpy | 67.23 | 121849.9 | 5112.0x | 3440.1 | ok |
| strip_16x64 | 1024 | float32 | 1 | cupy | 7.46 | 134.1 | 5.6x | 696.1 | ok |
| strip_16x64 | 1024 | float32 | 1 | numpy | 7.70 | 129.8 | 5.4x | 698.1 | ok |
| strip_16x64 | 1024 | float32 | 8 | cupy | 16.30 | 490.8 | 20.6x | 702.1 | ok |
| strip_16x64 | 1024 | float32 | 8 | numpy | 15.61 | 512.5 | 21.5x | 702.1 | ok |
| strip_16x64 | 1024 | float32 | 32 | cupy | 7.66 | 4177.4 | 175.3x | 716.1 | ok |
| strip_16x64 | 1024 | float32 | 32 | numpy | 7.74 | 4132.8 | 173.4x | 716.1 | ok |
| strip_16x64 | 1024 | float32 | 128 | cupy | 16.40 | 7802.8 | 327.4x | 772.1 | ok |
| strip_16x64 | 1024 | float32 | 128 | numpy | 16.73 | 7648.9 | 320.9x | 772.1 | ok |
| strip_16x64 | 1024 | float32 | 512 | cupy | 17.58 | 29123.7 | 1221.8x | 1000.1 | ok |
| strip_16x64 | 1024 | float32 | 512 | numpy | 17.90 | 28606.2 | 1200.1x | 1000.1 | ok |
| strip_16x64 | 1024 | float32 | 2048 | cupy | 30.38 | 67401.8 | 2827.7x | 1912.1 | ok |
| strip_16x64 | 1024 | float32 | 2048 | numpy | 32.18 | 63649.7 | 2670.3x | 1906.1 | ok |
| strip_16x64 | 1024 | float32 | 8192 | cupy | 57.05 | 143598.2 | 6024.5x | 3488.1 | ok |
| strip_16x64 | 1024 | float32 | 8192 | numpy | 64.32 | 127353.8 | 5343.0x | 3488.1 | ok |
| rashba12 | 144 | float64 | 1 | cupy | 5.97 | 167.4 | 13.1x | 702.1 | ok |
| rashba12 | 144 | float64 | 1 | numpy | 6.02 | 166.0 | 13.0x | 700.1 | ok |
| rashba12 | 144 | float64 | 8 | cupy | 6.30 | 1270.2 | 99.4x | 730.1 | ok |
| rashba12 | 144 | float64 | 8 | numpy | 6.37 | 1255.5 | 98.2x | 730.1 | ok |
| rashba12 | 144 | float64 | 32 | cupy | 6.33 | 5054.4 | 395.4x | 810.1 | ok |
| rashba12 | 144 | float64 | 32 | numpy | 6.32 | 5067.3 | 396.4x | 810.1 | ok |
| rashba12 | 144 | float64 | 128 | cupy | 7.58 | 16892.0 | 1321.3x | 1112.1 | ok |
| rashba12 | 144 | float64 | 128 | numpy | 7.62 | 16807.7 | 1314.7x | 1112.1 | ok |
| rashba12 | 144 | float64 | 512 | cupy | 15.94 | 32122.6 | 2512.7x | 2344.1 | ok |
| rashba12 | 144 | float64 | 512 | numpy | 16.62 | 30801.1 | 2409.3x | 2330.1 | ok |
| rashba12 | 144 | float64 | 2048 | cupy | 57.61 | 35551.2 | 2780.8x | 4288.1 | ok |
| rashba12 | 144 | float64 | 2048 | numpy | 57.83 | 35415.7 | 2770.2x | 4238.1 | ok |
| rashba12 | 144 | float64 | 8192 | cupy | 228.49 | 35852.3 | 2804.4x | 4820.1 | ok |
| rashba12 | 144 | float64 | 8192 | numpy | 229.54 | 35688.2 | 2791.6x | 4246.1 | ok |
| rashba12 | 144 | float32 | 1 | cupy | 5.71 | 175.0 | 13.7x | 700.1 | ok |
| rashba12 | 144 | float32 | 1 | numpy | 5.79 | 172.6 | 13.5x | 698.1 | ok |
| rashba12 | 144 | float32 | 8 | cupy | 6.17 | 1296.9 | 101.4x | 708.1 | ok |
| rashba12 | 144 | float32 | 8 | numpy | 6.58 | 1215.3 | 95.1x | 708.1 | ok |
| rashba12 | 144 | float32 | 32 | cupy | 6.15 | 5202.0 | 406.9x | 746.1 | ok |
| rashba12 | 144 | float32 | 32 | numpy | 6.24 | 5127.8 | 401.1x | 746.1 | ok |
| rashba12 | 144 | float32 | 128 | cupy | 61.00 | 2098.4 | 164.1x | 868.1 | ok |
| rashba12 | 144 | float32 | 128 | numpy | 61.01 | 2098.0 | 164.1x | 868.1 | ok |
| rashba12 | 144 | float32 | 512 | cupy | 65.74 | 7788.8 | 609.2x | 1344.1 | ok |
| rashba12 | 144 | float32 | 512 | numpy | 66.01 | 7756.8 | 606.7x | 1344.1 | ok |
| rashba12 | 144 | float32 | 2048 | cupy | 87.29 | 23461.6 | 1835.2x | 3296.1 | ok |
| rashba12 | 144 | float32 | 2048 | numpy | 87.92 | 23292.7 | 1822.0x | 3296.1 | ok |
| rashba12 | 144 | float32 | 8192 | cupy | 186.08 | 44023.8 | 3443.6x | 3666.1 | ok |
| rashba12 | 144 | float32 | 8192 | numpy | 186.57 | 43907.9 | 3434.5x | 3666.1 | ok |
| hall24 | 1152 | float64 | 1 | cupy | 15.70 | 63.7 | 3.4x | 704.1 | ok |
| hall24 | 1152 | float64 | 1 | numpy | 15.80 | 63.3 | 3.4x | 704.1 | ok |
| hall24 | 1152 | float64 | 8 | cupy | 14.62 | 547.3 | 29.4x | 726.1 | ok |
| hall24 | 1152 | float64 | 8 | numpy | 14.53 | 550.7 | 29.6x | 726.1 | ok |
| hall24 | 1152 | float64 | 32 | cupy | 14.80 | 2162.7 | 116.2x | 784.1 | ok |
| hall24 | 1152 | float64 | 32 | numpy | 14.84 | 2156.0 | 115.8x | 782.1 | ok |
| hall24 | 1152 | float64 | 128 | cupy | 15.19 | 8426.1 | 452.7x | 1004.1 | ok |
| hall24 | 1152 | float64 | 128 | numpy | 15.34 | 8342.5 | 448.2x | 1000.1 | ok |
| hall24 | 1152 | float64 | 512 | cupy | 18.63 | 27476.2 | 1476.3x | 1850.1 | ok |
| hall24 | 1152 | float64 | 512 | numpy | 19.33 | 26486.7 | 1423.1x | 1842.1 | ok |
| hall24 | 1152 | float64 | 2048 | cupy | 50.79 | 40321.1 | 2166.4x | 3488.1 | ok |
| hall24 | 1152 | float64 | 2048 | numpy | 52.97 | 38661.6 | 2077.3x | 3752.1 | ok |
| hall24 | 1152 | float64 | 8192 | cupy | 194.27 | 42168.7 | 2265.7x | 4248.1 | ok |
| hall24 | 1152 | float64 | 8192 | numpy | 201.73 | 40609.7 | 2181.9x | 4266.1 | ok |
| hall24 | 1152 | float32 | 1 | cupy | 16.06 | 62.3 | 3.3x | 700.1 | ok |
| hall24 | 1152 | float32 | 1 | numpy | 16.18 | 61.8 | 3.3x | 700.1 | ok |
| hall24 | 1152 | float32 | 8 | cupy | 15.13 | 528.6 | 28.4x | 712.1 | ok |
| hall24 | 1152 | float32 | 8 | numpy | 15.17 | 527.2 | 28.3x | 710.1 | ok |
| hall24 | 1152 | float32 | 32 | cupy | 97.80 | 327.2 | 17.6x | 746.1 | ok |
| hall24 | 1152 | float32 | 32 | numpy | 96.82 | 330.5 | 17.8x | 746.1 | ok |
| hall24 | 1152 | float32 | 128 | cupy | 97.17 | 1317.2 | 70.8x | 874.1 | ok |
| hall24 | 1152 | float32 | 128 | numpy | 98.62 | 1297.9 | 69.7x | 860.1 | ok |
| hall24 | 1152 | float32 | 512 | cupy | 102.54 | 4993.1 | 268.3x | 1286.1 | ok |
| hall24 | 1152 | float32 | 512 | numpy | 102.04 | 5017.5 | 269.6x | 1286.1 | ok |
| hall24 | 1152 | float32 | 2048 | cupy | 117.64 | 17408.9 | 935.4x | 3002.1 | ok |
| hall24 | 1152 | float32 | 2048 | numpy | 115.13 | 17788.3 | 955.8x | 3002.1 | ok |
| hall24 | 1152 | float32 | 8192 | cupy | 199.55 | 41052.2 | 2205.7x | 3836.1 | ok |
| hall24 | 1152 | float32 | 8192 | numpy | 207.81 | 39421.4 | 2118.1x | 4100.1 | ok |


## 4. Large-Scale 1D Majorana Dataset

- Grid: `32 disorder × 16 mu × 32 V_Z × 32 V_bias = 524,288` evaluations
- Wire: `L=100` sites (`400` BdG orbitals), disorder=`1.0` meV, L_c=`30.0` nm
- Backend: `cuda`

### Time-to-Dataset Comparison

| Method | Wall Time (s) | Evals/s | Speedup vs 1c CPU |
|---|---:|---:|---:|
| Stock Kwant 1-core (extrap.) | 15,023.3 | 34.9 | 1.0x |
| Stock Kwant 8-core (extrap.) | 1,877.9 | 279.2 | 8.0x |
| KwantGPU FP64 | 4.801 | 109,194 | 3128.9x |
| KwantGPU FP32 | 10.355 | 50,632 | 1450.8x |

### Validation vs Stock `kwant.smatrix`

- Random subset: **64** points
- FP64: median=1.86e-15, p95=7.46e-14, max=1.28e-12, fails(>1e-8)=0
- FP32: median=7.87e-07, p95=6.81e-05, max=1.87e-04, fails(>1e-3)=0



## 5. Publication Figures

- `figures/fig1_nine_devices_speedup.pdf`
- `figures/fig2_accuracy_distributions.pdf`
- `figures/fig3_size_and_batch_scaling.pdf`
- `figures/fig4_majorana_phase_diagram.pdf`

## 6. Limitations & CPU Fallbacks

- `greens_function`, `wave_function`, and `ldos` pass through directly to `kwant.solvers.common` (CPU-delegated; exact parity verified in `validation/validation.json`).
- `majorana_1d` is non-Hermitian (retarded self-energy); scattering-matrix unitarity is therefore omitted for `majorana_1d` while accuracy vs. stock `kwant.smatrix` is measured directly.
- On CPU-only environments, GPU VRAM fields are `null` and `out='cupy'` is replaced by `out='numpy'`.
- System-size and batch-size sweeps gracefully halt per dimension/target on OOM and record the exact boundary.

## 7. Reproduction Commands

```bash
# Local CPU smoke check
OMP_NUM_THREADS=1 python -m benchmarks.run_paper_a100 --backend cpu --mode smoke --out /tmp/paper-smoke

# Full Colab A100 / RTX A6000 run
python -m benchmarks.run_paper_a100 --backend cuda --mode full --cpu-workers 8 --run-upstream-kwant --out results/paper-a100
```
