# KwantGPU Paper Evaluation Report

- **Generated (UTC):** 2026-12-20T08:40:30Z
- **Mode:** `full` | **Backend:** `cuda`
- **Git:** `unknown` (dirty=False)
- **Host:** `gpu-a6-4.zaratan.umd.edu` (Linux-4.18.0-553.197.1.el8_10.x86_64-x86_64-with-glibc2.28)
- **CPU:** Intel(R) Xeon(R) Platinum 8468 (96 logical cores)
- **GPU (`nvidia-smi`):** `NVIDIA H100 80GB HBM3, 620.70.10, 81559 MiB, 9.0`
- **Software:** Python `3.12.16`, NumPy `1.26.4`, SciPy `1.17.1`, Kwant `1.5.0`, CuPy `13.6.0`, CUDA runtime `12090`, Matplotlib `3.11.2`

## Stage Wall Times

| Stage | Wall Time (s) |
|---|---:|
| `metadata` | 33.47 |
| `runner` | 77.92 |
| `validation` | 64.75 |
| `scaling` | 652.08 |
| `majorana` | 19.33 |
| `figures` | 42.42 |
| **Total** | **889.96** |

## 1. Nine-Device Benchmark Suite (`medium` / primary)

| Device | Size | Sites | Orbs | Pts | Precision | Backend | Reduction | Lead FB | Cold (s) | Warm Cached (ms) | Warm Fresh (ms) | Stock (s) | Speedup (cached) | Max |ΔT| | Unitarity | Nonfinite |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qpc | medium | 2048 | 2048 | 24 | fp64 | cuda | chain | 0 | 13.047 | 3.46 | 5.60 | 0.883 | 255.6x | 2.82e-13 | 4.44e-15 | 0 |
| qpc | medium | 2048 | 2048 | 24 | fp32 | cuda | chain | 0 | 0.543 | 2.81 | 4.89 | 0.883 | 313.9x | 1.37e-04 | 1.31e-04 | 0 |
| rtd | medium | 320 | 320 | 48 | fp64 | cuda | chain | 0 | 0.084 | 1.87 | 3.81 | 0.567 | 303.6x | 6.97e-14 | 5.97e-15 | 0 |
| rtd | medium | 320 | 320 | 48 | fp32 | cuda | chain | 0 | 0.030 | 1.94 | 3.83 | 0.567 | 293.1x | 3.95e-06 | 2.16e-06 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp64 | cuda | chain | 0 | 0.165 | 2.21 | 3.79 | 0.377 | 170.2x | 6.23e-14 | 1.11e-15 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp32 | cuda | chain | 0 | 0.470 | 2.12 | 3.72 | 0.377 | 177.9x | 1.71e-05 | 5.72e-06 | 0 |
| graphene | medium | 610 | 610 | 32 | fp64 | cuda | chain | 2 | 0.129 | 1.99 | 10.34 | 0.568 | 285.2x | 4.38e-13 | 4.22e-15 | 0 |
| graphene | medium | 610 | 610 | 32 | fp32 | cuda | chain | 2 | 0.053 | 1.96 | 10.61 | 0.568 | 289.3x | 8.65e-05 | 2.44e-05 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp64 | cuda | chain | 0 | 0.834 | 11.22 | 38.05 | 1.036 | 92.3x | 5.05e-12 | 2.05e-12 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp32 | cuda | chain | 0 | 0.829 | 94.79 | 122.32 | 1.036 | 10.9x | 1.55e-04 | 1.55e-04 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp64 | cuda | chain | 0 | 0.103 | 3.59 | 5.79 | 0.884 | 246.3x | 4.67e-13 | 7.82e-14 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp32 | cuda | chain | 0 | 0.117 | 3.28 | 6.98 | 0.884 | 269.8x | 1.72e-04 | 2.99e-04 | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp64 | cuda | chain | 0 | 0.125 | 2.00 | 5.00 | 0.914 | 457.5x | 1.68e-12 | — | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp32 | cuda | chain | 0 | 0.072 | 2.07 | 5.08 | 0.914 | 441.5x | 8.62e-04 | — | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp64 | cuda | chain | 0 | 0.137 | 8.67 | 17.18 | 1.046 | 120.8x | 1.82e-11 | 1.24e-14 | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp32 | cuda | chain | 0 | 0.119 | 6.41 | 15.02 | 1.046 | 163.2x | 1.81e-04 | 2.19e-04 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp64 | cuda | chain | 0 | 0.094 | 7.34 | 20.20 | 0.473 | 64.5x | 5.73e-12 | 8.88e-16 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp32 | cuda | chain | 0 | 0.084 | 4.88 | 17.28 | 0.473 | 97.1x | 3.18e-06 | 1.27e-06 | 0 |

## 1b. Nine-Device Benchmark Suite (`large`)

| Device | Size | Sites | Orbs | Pts | Precision | Backend | Reduction | Lead FB | Cold (s) | Warm Cached (ms) | Warm Fresh (ms) | Stock (s) | Speedup (cached) | Max |ΔT| | Unitarity | Nonfinite |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qpc | large | 8192 | 8192 | 48 | fp64 | cuda | chain | 0 | 0.412 | 15.54 | 19.72 | 6.464 | 415.9x | 1.14e-11 | 2.75e-14 | 0 |
| qpc | large | 8192 | 8192 | 48 | fp32 | cuda | chain | 0 | 0.454 | 9.21 | 13.37 | 6.464 | 701.7x | 2.10e-03 | 5.72e-06 | 0 |
| rtd | large | 1280 | 1280 | 96 | fp64 | cuda | chain | 0 | 0.043 | 2.88 | 6.12 | 2.142 | 744.3x | 5.90e-13 | 6.22e-15 | 0 |
| rtd | large | 1280 | 1280 | 96 | fp32 | cuda | chain | 0 | 0.040 | 2.64 | 5.19 | 2.142 | 812.6x | 9.85e-05 | 1.06e-05 | 0 |
| ab_ring | large | 956 | 956 | 64 | fp64 | cuda | chain | 0 | 0.561 | 2.99 | 4.61 | 1.096 | 366.3x | 1.04e-13 | 4.35e-14 | 0 |
| ab_ring | large | 956 | 956 | 64 | fp32 | cuda | chain | 0 | 0.578 | 39.86 | 41.99 | 1.096 | 27.5x | 1.35e-05 | 1.03e-05 | 0 |
| graphene | large | 1502 | 1502 | 64 | fp64 | cuda | chain | 2 | 0.087 | 3.36 | 15.52 | 1.967 | 585.5x | 8.27e-13 | 1.24e-14 | 0 |
| graphene | large | 1502 | 1502 | 64 | fp32 | cuda | chain | 2 | 0.088 | 4.86 | 16.32 | 1.967 | 404.3x | 3.46e-04 | 1.38e-04 | 0 |
| hall6 | large | 5760 | 5760 | 48 | fp64 | cuda | chain | 0 | 0.702 | 23.99 | 70.04 | 6.142 | 256.0x | 1.02e-11 | 1.61e-11 | 0 |
| hall6 | large | 5760 | 5760 | 48 | fp32 | cuda | chain | 0 | 0.779 | 166.54 | 203.81 | 6.142 | 36.9x | 5.66e-04 | 7.51e-04 | 0 |
| rashba_spin | large | 1536 | 3072 | 64 | fp64 | cuda | chain | 0 | 0.380 | 12.96 | 15.51 | 5.000 | 385.8x | 1.70e-09 | 3.73e-14 | 0 |
| rashba_spin | large | 1536 | 3072 | 64 | fp32 | cuda | chain | 0 | 0.404 | 24.83 | 27.42 | 5.000 | 201.4x | 8.30e-04 | 6.62e-04 | 0 |
| majorana_1d | large | 300 | 1200 | 101 | fp64 | cuda | chain | 0 | 0.146 | 2.20 | 5.73 | 2.635 | 1198.0x | 8.82e-13 | — | 0 |
| majorana_1d | large | 300 | 1200 | 101 | fp32 | cuda | chain | 0 | 0.133 | 2.23 | 5.74 | 2.635 | 1182.3x | 8.61e-04 | — | 0 |
| planar_jj | large | 680 | 2720 | 48 | fp64 | cuda | chain | 0 | 0.267 | 13.38 | 22.40 | 4.498 | 336.2x | 6.99e-12 | 1.07e-14 | 0 |
| planar_jj | large | 680 | 2720 | 48 | fp32 | cuda | chain | 0 | 0.255 | 11.20 | 20.33 | 4.498 | 401.5x | 3.35e-04 | 1.19e-05 | 0 |
| majorana_3d | large | 1000 | 4000 | 24 | fp64 | cuda | chain | 0 | 0.562 | 13.77 | 31.57 | 3.610 | 262.1x | 1.18e-11 | 5.33e-15 | 0 |
| majorana_3d | large | 1000 | 4000 | 24 | fp32 | cuda | chain | 0 | 0.398 | 9.92 | 28.01 | 3.610 | 363.8x | 1.52e-05 | 4.96e-06 | 0 |


## 2. Validation & API Compatibility

- Total randomized points: **10000**
- Backend: `cuda` | Device preset: `small` | Seed: `20261219`
- FP64 overall failures (`>1e-08`): **0** (non-finite: 0)
- FP32 overall failures (`>1e-03`): **0** (non-finite: 0)

### Randomized Transmission Validation (per device)

| Device | Precision | Count | Fails | Nonfinite | Median |ΔT| | p95 |ΔT| | p99 |ΔT| | Max |ΔT| | Cons. Res. | Reduction |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qpc | fp64 | 1112 | 0 | 0 | 1.87e-14 | 1.44e-13 | 2.96e-13 | 1.30e-12 | 7.11e-15 | chain |
| qpc | fp32 | 1112 | 0 | 0 | 6.41e-07 | 8.48e-06 | 5.39e-05 | 7.30e-04 | 2.70e-04 | chain |
| rtd | fp64 | 1111 | 0 | 0 | 2.22e-16 | 3.55e-15 | 1.49e-14 | 1.53e-12 | 1.39e-15 | chain |
| rtd | fp32 | 1111 | 0 | 0 | 6.59e-08 | 1.25e-06 | 6.03e-06 | 5.81e-05 | 9.57e-07 | chain |
| ab_ring | fp64 | 1111 | 0 | 0 | 1.11e-15 | 1.62e-14 | 5.74e-14 | 2.25e-12 | 3.11e-15 | chain |
| ab_ring | fp32 | 1111 | 0 | 0 | 3.93e-07 | 7.28e-06 | 2.23e-05 | 1.49e-04 | 8.59e-05 | chain |
| graphene | fp64 | 1111 | 0 | 0 | 7.44e-15 | 1.12e-13 | 7.37e-13 | 5.02e-11 | 1.69e-14 | chain |
| graphene | fp32 | 1111 | 0 | 0 | 1.53e-06 | 3.00e-05 | 1.30e-04 | 9.56e-04 | 2.86e-04 | chain |
| hall6 | fp64 | 1111 | 0 | 0 | 7.77e-16 | 4.09e-14 | 3.86e-13 | 2.58e-11 | 1.11e-11 | chain |
| hall6 | fp32 | 1111 | 0 | 0 | 1.25e-07 | 6.64e-06 | 2.91e-05 | 2.61e-04 | 3.15e-04 | chain |
| rashba_spin | fp64 | 1111 | 0 | 0 | 3.33e-15 | 2.54e-14 | 9.33e-14 | 1.04e-11 | 7.51e-14 | chain |
| rashba_spin | fp32 | 1111 | 0 | 0 | 3.13e-07 | 5.11e-06 | 2.49e-05 | 4.56e-04 | 2.39e-04 | chain |
| majorana_1d | fp64 | 1111 | 0 | 0 | 1.65e-16 | 8.60e-15 | 2.94e-14 | 7.74e-13 | — | chain |
| majorana_1d | fp32 | 1111 | 0 | 0 | 1.81e-07 | 1.31e-05 | 4.72e-05 | 3.22e-04 | — | chain |
| planar_jj | fp64 | 1111 | 0 | 0 | 1.28e-14 | 7.15e-13 | 4.04e-12 | 3.17e-10 | 3.03e-13 | chain |
| planar_jj | fp32 | 1111 | 0 | 0 | 4.26e-07 | 6.42e-06 | 2.83e-05 | 4.13e-04 | 4.32e-04 | chain |
| majorana_3d | fp64 | 1111 | 0 | 0 | 0.00e+00 | 3.41e-15 | 2.00e-14 | 7.32e-12 | 2.89e-15 | chain |
| majorana_3d | fp32 | 1111 | 0 | 0 | 0.00e+00 | 4.22e-07 | 3.81e-06 | 3.09e-05 | 3.60e-05 | chain |

### Phase-Invariant / Degenerate-Subspace S-Matrix Audit (FP64 subset)

| Device | Subset | Raw |ΔS| | Sector |ΔT| | ||S_g S_g^H - S_c S_c^H|| | Aligned SV max | ||S_g^H S_g - I|| |
|---|---:|---:|---:|---:|---:|---:|
| qpc | 10 | 4.43e-13 | 6.15e-13 | 3.73e-13 | 5.16e-13 | 1.11e-13 |
| rtd | 10 | 2.34e-15 | 1.33e-15 | 1.33e-15 | 7.25e-16 | 1.11e-15 |
| ab_ring | 10 | 5.61e-14 | 4.06e-14 | 2.14e-14 | 3.84e-14 | 8.88e-16 |
| graphene | 10 | 1.92e-13 | 2.66e-14 | 2.95e-14 | 4.45e-14 | 1.48e-13 |
| hall6 | 10 | 4.86e-13 | 3.98e-13 | 4.66e-13 | 7.69e-13 | 4.90e-13 |
| rashba_spin | 10 | 2.35e-14 | 3.29e-14 | 2.68e-14 | 4.71e-14 | 6.62e-15 |
| majorana_1d | 10 | 5.45e-14 | 2.93e-14 | 2.78e-15 | 7.83e-14 | — |
| planar_jj | 10 | 1.52e-12 | 2.08e-12 | 1.68e-12 | 3.71e-12 | 3.31e-14 |
| majorana_3d | 10 | 9.26e-15 | 8.22e-15 | 2.89e-15 | 6.98e-15 | 1.70e-14 |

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
| `singular_intercell_hopping` | pass | 7.77e-16 | 1.11e-15 | local |
| `degenerate_modes` | pass | 8.88e-15 | 8.88e-15 | local |
| `band_edge` | pass | 6.66e-16 | 1.55e-15 | local |
| `zero_propagating_modes` | pass | 1.43e-33 | 0.00e+00 | local |
| `narrow_resonance` | pass | 5.55e-16 | 6.66e-16 | local |
| `strong_disorder` | pass | 1.71e-14 | 1.07e-14 | local |
| `disconnected_region` | pass | 6.66e-16 | 8.88e-16 | local |
| `different_lead_widths` | pass | 1.09e-14 | 3.11e-15 | local |
| `conservation_law_spin` | pass | 6.11e-15 | 4.66e-15 | chain |
| `conservation_law_bdg` | pass | 1.11e-15 | 1.11e-15 | chain |


## 3. System-Size & Batch-Size Scaling

- Backend: `cuda` | Points/size: `8`

### System-Size Scaling (1D / 2D / 3D)

| Dim | Device | Sites | Orbs | Width | Method | CPU 1c (s) | FP64 Warm (ms) | FP32 Warm (ms) | RSS (MB) | VRAM (MB) | Status |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| 1D | majorana_1d | 100 | 400 | 1 | chain | 0.149 | 1.86 | 1.98 | 1681.1 | 1096.1 | ok |
| 1D | majorana_1d | 300 | 1200 | 1 | chain | 0.202 | 1.90 | 1.99 | 1681.1 | 1104.1 | ok |
| 1D | majorana_1d | 1000 | 4000 | 1 | chain | 0.406 | 1.90 | 2.01 | 1681.1 | 1116.1 | ok |
| 1D | majorana_1d | 3000 | 12000 | 1 | chain | 0.997 | 1.95 | 2.06 | 1681.1 | 1160.1 | ok |
| 1D | majorana_1d | 10000 | 40000 | 1 | chain | 3.201 | 2.28 | 2.16 | 1681.1 | 1314.1 | ok |
| 1D | majorana_1d | 30000 | 120000 | 1 | chain | skip | 4.21 | 3.46 | 2508.6 | 1572.1 | ok |
| 1D | majorana_1d | 100000 | 400000 | 1 | general | skip | 685.74 | 680.53 | 3328.8 | 3446.1 | ok |
| 2D | qpc | 98 | 98 | 7 | chain | 0.075 | 1.86 | 1.76 | 3413.9 | 1094.1 | ok |
| 2D | qpc | 300 | 300 | 12 | chain | 0.099 | 1.90 | 1.81 | 3413.9 | 1096.1 | ok |
| 2D | qpc | 990 | 990 | 22 | chain | 0.172 | 2.74 | 2.53 | 3413.9 | 1112.1 | ok |
| 2D | qpc | 3003 | 3003 | 39 | chain | 0.421 | 5.15 | 3.12 | 3413.9 | 1222.1 | ok |
| 2D | qpc | 10011 | 10011 | 71 | chain | skip | 9.67 | 7.72 | 3413.9 | 1818.1 | ok |
| 2D | qpc | 30012 | 30012 | 122 | quadtree | skip | 25.56 | 45.86 | 3413.9 | 1700.1 | ok |
| 2D | qpc | 99904 | 99904 | 224 | quadtree | skip | 86.33 | 155.00 | 3413.9 | 4172.1 | ok |
| 3D | majorana_3d | 99 | 396 | 9 | chain | 0.204 | 6.62 | 4.65 | 3512.9 | 1118.1 | ok |
| 3D | majorana_3d | 304 | 1216 | 16 | chain | 0.429 | 7.35 | 6.15 | 3512.9 | 1174.1 | ok |
| 3D | majorana_3d | 1008 | 4032 | 36 | chain | 1.870 | 20.83 | 17.03 | 3512.9 | 1664.1 | ok |
| 3D | majorana_3d | 2997 | 11988 | 81 | general | 10.413 | 160.83 | 139.20 | 3512.9 | 2210.1 | ok |
| 3D | — | 10000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by H100 driver wrapper for sites > 3000) |
| 3D | — | 30000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by H100 driver wrapper for sites > 3000) |
| 3D | — | 100000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by H100 driver wrapper for sites > 3000) |

### Batch-Size Scaling (`Scan.batch_devices`)

| Target | Sites | Precision | Batch | Out | Latency (ms) | Dev/s | Speedup vs 1c | VRAM (MB) | Status |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| majorana_1d | 100 | float64 | 1 | cupy | 2.23 | 448.6 | 8.7x | 1100.1 | ok |
| majorana_1d | 100 | float64 | 1 | numpy | 2.27 | 440.2 | 8.6x | 1100.1 | ok |
| majorana_1d | 100 | float64 | 8 | cupy | 2.28 | 3505.8 | 68.3x | 1102.1 | ok |
| majorana_1d | 100 | float64 | 8 | numpy | 2.33 | 3431.8 | 66.9x | 1102.1 | ok |
| majorana_1d | 100 | float64 | 32 | cupy | 2.28 | 14063.9 | 274.2x | 1108.1 | ok |
| majorana_1d | 100 | float64 | 32 | numpy | 2.34 | 13671.2 | 266.5x | 1108.1 | ok |
| majorana_1d | 100 | float64 | 128 | cupy | 2.30 | 55657.3 | 1085.0x | 1126.1 | ok |
| majorana_1d | 100 | float64 | 128 | numpy | 2.36 | 54252.4 | 1057.7x | 1126.1 | ok |
| majorana_1d | 100 | float64 | 512 | cupy | 2.33 | 220179.5 | 4292.4x | 1194.1 | ok |
| majorana_1d | 100 | float64 | 512 | numpy | 2.45 | 209306.9 | 4080.5x | 1194.1 | ok |
| majorana_1d | 100 | float64 | 2048 | cupy | 2.96 | 690781.1 | 13466.9x | 1452.1 | ok |
| majorana_1d | 100 | float64 | 2048 | numpy | 3.26 | 628118.0 | 12245.3x | 1452.1 | ok |
| majorana_1d | 100 | float64 | 8192 | cupy | 5.54 | 1479248.8 | 28838.2x | 2542.1 | ok |
| majorana_1d | 100 | float64 | 8192 | numpy | 6.22 | 1316786.3 | 25671.0x | 2542.1 | ok |
| majorana_1d | 100 | float32 | 1 | cupy | 2.37 | 422.4 | 8.2x | 1100.1 | ok |
| majorana_1d | 100 | float32 | 1 | numpy | 2.41 | 414.2 | 8.1x | 1100.1 | ok |
| majorana_1d | 100 | float32 | 8 | cupy | 2.39 | 3350.4 | 65.3x | 1100.1 | ok |
| majorana_1d | 100 | float32 | 8 | numpy | 2.44 | 3275.7 | 63.9x | 1100.1 | ok |
| majorana_1d | 100 | float32 | 32 | cupy | 2.37 | 13486.9 | 262.9x | 1102.1 | ok |
| majorana_1d | 100 | float32 | 32 | numpy | 2.45 | 13037.0 | 254.2x | 1102.1 | ok |
| majorana_1d | 100 | float32 | 128 | cupy | 2.39 | 53666.0 | 1046.2x | 1116.1 | ok |
| majorana_1d | 100 | float32 | 128 | numpy | 2.49 | 51494.5 | 1003.9x | 1116.1 | ok |
| majorana_1d | 100 | float32 | 512 | cupy | 2.39 | 213895.8 | 4169.9x | 1150.1 | ok |
| majorana_1d | 100 | float32 | 512 | numpy | 2.54 | 201244.3 | 3923.3x | 1148.1 | ok |
| majorana_1d | 100 | float32 | 2048 | cupy | 2.83 | 722851.2 | 14092.1x | 1284.1 | ok |
| majorana_1d | 100 | float32 | 2048 | numpy | 3.10 | 660877.3 | 12883.9x | 1284.1 | ok |
| majorana_1d | 100 | float32 | 8192 | cupy | 4.78 | 1712915.6 | 33393.6x | 1808.1 | ok |
| majorana_1d | 100 | float32 | 8192 | numpy | 5.37 | 1526538.1 | 29760.1x | 1808.1 | ok |
| strip_16x64 | 1024 | float64 | 1 | cupy | 4.11 | 243.3 | 5.4x | 1102.1 | ok |
| strip_16x64 | 1024 | float64 | 1 | numpy | 4.18 | 239.2 | 5.3x | 1102.1 | ok |
| strip_16x64 | 1024 | float64 | 8 | cupy | 4.46 | 1793.8 | 40.0x | 1112.1 | ok |
| strip_16x64 | 1024 | float64 | 8 | numpy | 4.51 | 1772.8 | 39.5x | 1112.1 | ok |
| strip_16x64 | 1024 | float64 | 32 | cupy | 4.45 | 7184.8 | 160.1x | 1138.1 | ok |
| strip_16x64 | 1024 | float64 | 32 | numpy | 4.58 | 6981.7 | 155.5x | 1138.1 | ok |
| strip_16x64 | 1024 | float64 | 128 | cupy | 4.64 | 27563.2 | 614.1x | 1252.1 | ok |
| strip_16x64 | 1024 | float64 | 128 | numpy | 4.86 | 26364.3 | 587.4x | 1252.1 | ok |
| strip_16x64 | 1024 | float64 | 512 | cupy | 5.37 | 95299.3 | 2123.2x | 1698.1 | ok |
| strip_16x64 | 1024 | float64 | 512 | numpy | 5.74 | 89122.7 | 1985.6x | 1698.1 | ok |
| strip_16x64 | 1024 | float64 | 2048 | cupy | 8.68 | 235879.5 | 5255.2x | 3532.1 | ok |
| strip_16x64 | 1024 | float64 | 2048 | numpy | 10.07 | 203305.9 | 4529.5x | 3532.1 | ok |
| strip_16x64 | 1024 | float64 | 8192 | cupy | 32.15 | 254835.7 | 5677.5x | 3836.1 | ok |
| strip_16x64 | 1024 | float64 | 8192 | numpy | 38.08 | 215107.2 | 4792.4x | 3844.1 | ok |
| strip_16x64 | 1024 | float32 | 1 | cupy | 4.47 | 223.6 | 5.0x | 1100.1 | ok |
| strip_16x64 | 1024 | float32 | 1 | numpy | 4.52 | 221.1 | 4.9x | 1102.1 | ok |
| strip_16x64 | 1024 | float32 | 8 | cupy | 9.72 | 823.2 | 18.3x | 1106.1 | ok |
| strip_16x64 | 1024 | float32 | 8 | numpy | 9.77 | 819.1 | 18.2x | 1106.1 | ok |
| strip_16x64 | 1024 | float32 | 32 | cupy | 4.69 | 6827.9 | 152.1x | 1120.1 | ok |
| strip_16x64 | 1024 | float32 | 32 | numpy | 4.81 | 6651.5 | 148.2x | 1120.1 | ok |
| strip_16x64 | 1024 | float32 | 128 | cupy | 10.16 | 12595.5 | 280.6x | 1176.1 | ok |
| strip_16x64 | 1024 | float32 | 128 | numpy | 10.34 | 12374.6 | 275.7x | 1176.1 | ok |
| strip_16x64 | 1024 | float32 | 512 | cupy | 10.76 | 47577.3 | 1060.0x | 1404.1 | ok |
| strip_16x64 | 1024 | float32 | 512 | numpy | 11.21 | 45670.2 | 1017.5x | 1404.1 | ok |
| strip_16x64 | 1024 | float32 | 2048 | cupy | 17.81 | 115020.2 | 2562.5x | 2316.1 | ok |
| strip_16x64 | 1024 | float32 | 2048 | numpy | 19.14 | 106992.1 | 2383.7x | 2310.1 | ok |
| strip_16x64 | 1024 | float32 | 8192 | cupy | 34.90 | 234749.9 | 5230.0x | 3892.1 | ok |
| strip_16x64 | 1024 | float32 | 8192 | numpy | 40.64 | 201583.3 | 4491.1x | 3892.1 | ok |
| rashba12 | 144 | float64 | 1 | cupy | 3.73 | 267.8 | 13.5x | 1106.1 | ok |
| rashba12 | 144 | float64 | 1 | numpy | 3.79 | 264.1 | 13.3x | 1104.1 | ok |
| rashba12 | 144 | float64 | 8 | cupy | 3.90 | 2049.4 | 103.0x | 1134.1 | ok |
| rashba12 | 144 | float64 | 8 | numpy | 3.93 | 2035.1 | 102.3x | 1134.1 | ok |
| rashba12 | 144 | float64 | 32 | cupy | 3.89 | 8228.5 | 413.4x | 1214.1 | ok |
| rashba12 | 144 | float64 | 32 | numpy | 3.98 | 8030.8 | 403.5x | 1214.1 | ok |
| rashba12 | 144 | float64 | 128 | cupy | 4.66 | 27492.5 | 1381.3x | 1516.1 | ok |
| rashba12 | 144 | float64 | 128 | numpy | 4.70 | 27224.5 | 1367.9x | 1516.1 | ok |
| rashba12 | 144 | float64 | 512 | cupy | 9.05 | 56578.1 | 2842.7x | 2748.1 | ok |
| rashba12 | 144 | float64 | 512 | numpy | 9.18 | 55790.8 | 2803.2x | 2734.1 | ok |
| rashba12 | 144 | float64 | 2048 | cupy | 30.97 | 66130.6 | 3322.7x | 4692.1 | ok |
| rashba12 | 144 | float64 | 2048 | numpy | 31.28 | 65473.7 | 3289.7x | 4642.1 | ok |
| rashba12 | 144 | float64 | 8192 | cupy | 121.95 | 67176.0 | 3375.2x | 5224.1 | ok |
| rashba12 | 144 | float64 | 8192 | numpy | 122.81 | 66704.3 | 3351.5x | 4648.1 | ok |
| rashba12 | 144 | float32 | 1 | cupy | 3.69 | 271.1 | 13.6x | 1102.1 | ok |
| rashba12 | 144 | float32 | 1 | numpy | 3.73 | 267.8 | 13.5x | 1102.1 | ok |
| rashba12 | 144 | float32 | 8 | cupy | 3.91 | 2045.4 | 102.8x | 1112.1 | ok |
| rashba12 | 144 | float32 | 8 | numpy | 3.97 | 2017.3 | 101.4x | 1112.1 | ok |
| rashba12 | 144 | float32 | 32 | cupy | 3.98 | 8037.1 | 403.8x | 1150.1 | ok |
| rashba12 | 144 | float32 | 32 | numpy | 4.04 | 7914.9 | 397.7x | 1150.1 | ok |
| rashba12 | 144 | float32 | 128 | cupy | 35.10 | 3646.8 | 183.2x | 1272.1 | ok |
| rashba12 | 144 | float32 | 128 | numpy | 35.10 | 3646.7 | 183.2x | 1272.1 | ok |
| rashba12 | 144 | float32 | 512 | cupy | 37.44 | 13676.0 | 687.1x | 1748.1 | ok |
| rashba12 | 144 | float32 | 512 | numpy | 37.56 | 13631.1 | 684.9x | 1748.1 | ok |
| rashba12 | 144 | float32 | 2048 | cupy | 49.79 | 41132.0 | 2066.7x | 3700.1 | ok |
| rashba12 | 144 | float32 | 2048 | numpy | 50.05 | 40919.2 | 2056.0x | 3700.1 | ok |
| rashba12 | 144 | float32 | 8192 | cupy | 104.65 | 78280.6 | 3933.2x | 4070.1 | ok |
| rashba12 | 144 | float32 | 8192 | numpy | 107.21 | 76412.0 | 3839.3x | 4070.1 | ok |
| hall24 | 1152 | float64 | 1 | cupy | 8.91 | 112.2 | 4.0x | 1108.1 | ok |
| hall24 | 1152 | float64 | 1 | numpy | 8.95 | 111.8 | 4.0x | 1108.1 | ok |
| hall24 | 1152 | float64 | 8 | cupy | 8.13 | 984.2 | 35.2x | 1130.1 | ok |
| hall24 | 1152 | float64 | 8 | numpy | 8.19 | 976.7 | 35.0x | 1130.1 | ok |
| hall24 | 1152 | float64 | 32 | cupy | 8.15 | 3928.0 | 140.6x | 1188.1 | ok |
| hall24 | 1152 | float64 | 32 | numpy | 8.26 | 3872.3 | 138.6x | 1188.1 | ok |
| hall24 | 1152 | float64 | 128 | cupy | 8.31 | 15404.0 | 551.3x | 1408.1 | ok |
| hall24 | 1152 | float64 | 128 | numpy | 8.52 | 15022.7 | 537.7x | 1406.1 | ok |
| hall24 | 1152 | float64 | 512 | cupy | 10.07 | 50834.4 | 1819.4x | 2254.1 | ok |
| hall24 | 1152 | float64 | 512 | numpy | 10.48 | 48855.9 | 1748.6x | 2246.1 | ok |
| hall24 | 1152 | float64 | 2048 | cupy | 27.98 | 73186.0 | 2619.4x | 3892.1 | ok |
| hall24 | 1152 | float64 | 2048 | numpy | 29.48 | 69459.3 | 2486.0x | 4156.1 | ok |
| hall24 | 1152 | float64 | 8192 | cupy | 107.29 | 76354.6 | 2732.8x | 4652.1 | ok |
| hall24 | 1152 | float64 | 8192 | numpy | 111.96 | 73166.6 | 2618.7x | 4670.1 | ok |
| hall24 | 1152 | float32 | 1 | cupy | 8.95 | 111.8 | 4.0x | 1104.1 | ok |
| hall24 | 1152 | float32 | 1 | numpy | 9.06 | 110.4 | 4.0x | 1104.1 | ok |
| hall24 | 1152 | float32 | 8 | cupy | 8.18 | 978.3 | 35.0x | 1116.1 | ok |
| hall24 | 1152 | float32 | 8 | numpy | 8.27 | 966.8 | 34.6x | 1114.1 | ok |
| hall24 | 1152 | float32 | 32 | cupy | 55.91 | 572.4 | 20.5x | 1148.1 | ok |
| hall24 | 1152 | float32 | 32 | numpy | 55.90 | 572.4 | 20.5x | 1150.1 | ok |
| hall24 | 1152 | float32 | 128 | cupy | 56.03 | 2284.6 | 81.8x | 1278.1 | ok |
| hall24 | 1152 | float32 | 128 | numpy | 56.39 | 2270.1 | 81.2x | 1278.1 | ok |
| hall24 | 1152 | float32 | 512 | cupy | 57.03 | 8977.5 | 321.3x | 1690.1 | ok |
| hall24 | 1152 | float32 | 512 | numpy | 57.53 | 8899.0 | 318.5x | 1690.1 | ok |
| hall24 | 1152 | float32 | 2048 | cupy | 64.15 | 31922.8 | 1142.5x | 3406.1 | ok |
| hall24 | 1152 | float32 | 2048 | numpy | 66.67 | 30720.5 | 1099.5x | 3406.1 | ok |
| hall24 | 1152 | float32 | 8192 | cupy | 113.52 | 72165.1 | 2582.8x | 4680.1 | ok |
| hall24 | 1152 | float32 | 8192 | numpy | 120.54 | 67962.9 | 2432.4x | 4684.1 | ok |


## 4. Large-Scale 1D Majorana Dataset

- Grid: `32 disorder × 16 mu × 32 V_Z × 32 V_bias = 524,288` evaluations
- Wire: `L=100` sites (`400` BdG orbitals), disorder=`1.0` meV, L_c=`30.0` nm
- Backend: `cuda`

### Time-to-Dataset Comparison

| Method | Wall Time (s) | Evals/s | Speedup vs 1c CPU |
|---|---:|---:|---:|
| Stock Kwant 1-core (extrap.) | 9,777.2 | 53.6 | 1.0x |
| Stock Kwant 8-core (extrap.) | 1,222.2 | 429.0 | 8.0x |
| KwantGPU FP64 | 2.994 | 175,090 | 3265.2x |
| KwantGPU FP32 | 14.070 | 37,263 | 694.9x |

### Validation vs Stock `kwant.smatrix`

- Random subset: **64** points
- FP64: median=1.55e-15, p95=1.02e-13, max=4.49e-13, fails(>1e-8)=0
- FP32: median=7.65e-07, p95=6.79e-05, max=1.87e-04, fails(>1e-3)=0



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
