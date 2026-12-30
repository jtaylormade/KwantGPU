# KwantGPU Paper Evaluation Report

- **Generated (UTC):** 2026-12-19T17:43:31Z
- **Mode:** `full` | **Backend:** `cuda`
- **Git:** `unknown` (dirty=False)
- **Host:** `gpu-a6-2.zaratan.umd.edu` (Linux-4.18.0-553.197.1.el8_10.x86_64-x86_64-with-glibc2.28)
- **CPU:** Intel(R) Xeon(R) Platinum 8468 (96 logical cores)
- **GPU (`nvidia-smi`):** `NVIDIA H100 80GB HBM3, 620.70.10, 81559 MiB, 9.0`
- **Software:** Python `3.12.16`, NumPy `1.26.4`, SciPy `1.17.1`, Kwant `1.5.0`, CuPy `13.6.0`, CUDA runtime `12090`, Matplotlib `3.11.2`

## Stage Wall Times

| Stage | Wall Time (s) |
|---|---:|
| `metadata` | 19.64 |
| `runner` | 66.30 |
| `validation` | 126.92 |
| `scaling` | 1012.82 |
| `majorana` | 8.88 |
| `figures` | 20.59 |
| **Total** | **1255.14** |

## 1. Nine-Device Benchmark Suite (`medium` / primary)

| Device | Size | Sites | Orbs | Pts | Precision | Backend | Reduction | Lead FB | Cold (s) | Warm Cached (ms) | Warm Fresh (ms) | Stock (s) | Speedup (cached) | Max |ΔT| | Unitarity | Nonfinite |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qpc | medium | 2048 | 2048 | 24 | fp64 | cuda | chain | 0 | 3.853 | 3.59 | 5.78 | 0.996 | 277.1x | 2.82e-13 | 4.44e-15 | 0 |
| qpc | medium | 2048 | 2048 | 24 | fp32 | cuda | chain | 0 | 0.166 | 2.84 | 5.01 | 0.996 | 350.2x | 1.37e-04 | 1.31e-04 | 0 |
| rtd | medium | 320 | 320 | 48 | fp64 | cuda | chain | 0 | 0.041 | 2.02 | 4.09 | 0.595 | 294.4x | 6.97e-14 | 5.97e-15 | 0 |
| rtd | medium | 320 | 320 | 48 | fp32 | cuda | chain | 0 | 0.025 | 1.98 | 4.06 | 0.595 | 300.3x | 3.95e-06 | 2.16e-06 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp64 | cuda | chain | 0 | 0.127 | 3.06 | 4.68 | 0.376 | 123.1x | 6.23e-14 | 1.11e-15 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp32 | cuda | chain | 0 | 0.492 | 2.89 | 4.47 | 0.376 | 130.3x | 1.71e-05 | 5.72e-06 | 0 |
| graphene | medium | 610 | 610 | 32 | fp64 | cuda | chain | 2 | 0.050 | 2.10 | 9.92 | 0.569 | 270.5x | 4.38e-13 | 4.22e-15 | 0 |
| graphene | medium | 610 | 610 | 32 | fp32 | cuda | chain | 2 | 0.045 | 2.04 | 9.86 | 0.569 | 279.1x | 8.65e-05 | 2.44e-05 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp64 | cuda | chain | 0 | 0.629 | 20.58 | 66.00 | 1.060 | 51.5x | 6.96e-10 | 1.11e-12 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp32 | cuda | chain | 0 | 0.262 | 20.86 | 66.35 | 1.060 | 50.8x | 3.54e-04 | 8.37e-04 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp64 | cuda | chain | 0 | 0.096 | 2.82 | 5.08 | 0.931 | 330.6x | 5.37e-13 | 2.75e-13 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp32 | cuda | chain | 0 | 0.101 | 2.64 | 4.90 | 0.931 | 353.2x | 4.83e-04 | 7.31e-04 | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp64 | cuda | chain | 0 | 0.105 | 5.67 | 5.71 | 0.928 | 163.5x | 1.68e-12 | — | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp32 | cuda | chain | 0 | 0.069 | 5.76 | 5.75 | 0.928 | 161.0x | 8.62e-04 | — | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp64 | cuda | chain | 0 | 0.129 | 7.20 | 18.94 | 1.067 | 148.2x | 1.84e-09 | 1.24e-14 | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp32 | cuda | chain | 0 | 0.119 | 5.70 | 17.53 | 1.067 | 187.3x | 9.18e-04 | 7.86e-04 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp64 | cuda | chain | 0 | 0.160 | 6.36 | 18.80 | 0.498 | 78.4x | 5.73e-12 | 6.66e-16 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp32 | cuda | chain | 0 | 0.079 | 4.39 | 16.93 | 0.498 | 113.5x | 3.30e-06 | 1.29e-06 | 0 |

## 1b. Nine-Device Benchmark Suite (`large`)

| Device | Size | Sites | Orbs | Pts | Precision | Backend | Reduction | Lead FB | Cold (s) | Warm Cached (ms) | Warm Fresh (ms) | Stock (s) | Speedup (cached) | Max |ΔT| | Unitarity | Nonfinite |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qpc | large | 8192 | 8192 | 48 | fp64 | cuda | chain | 0 | 0.546 | 15.58 | 19.75 | 6.519 | 418.6x | 1.14e-11 | 2.75e-14 | 0 |
| qpc | large | 8192 | 8192 | 48 | fp32 | cuda | chain | 0 | 0.393 | 9.12 | 13.34 | 6.519 | 714.9x | 2.10e-03 | 5.72e-06 | 0 |
| rtd | large | 1280 | 1280 | 96 | fp64 | cuda | chain | 0 | 0.041 | 2.98 | 6.01 | 2.169 | 728.5x | 5.90e-13 | 6.22e-15 | 0 |
| rtd | large | 1280 | 1280 | 96 | fp32 | cuda | chain | 0 | 0.030 | 2.72 | 5.76 | 2.169 | 797.4x | 9.85e-05 | 1.06e-05 | 0 |
| ab_ring | large | 956 | 956 | 64 | fp64 | cuda | chain | 0 | 0.674 | 4.22 | 5.82 | 1.117 | 265.0x | 1.04e-13 | 4.35e-14 | 0 |
| ab_ring | large | 956 | 956 | 64 | fp32 | cuda | chain | 0 | 0.392 | 3.87 | 5.52 | 1.117 | 289.0x | 2.09e-04 | 1.66e-04 | 0 |
| graphene | large | 1502 | 1502 | 64 | fp64 | cuda | chain | 2 | 0.084 | 3.48 | 14.43 | 2.030 | 583.9x | 8.27e-13 | 1.24e-14 | 0 |
| graphene | large | 1502 | 1502 | 64 | fp32 | cuda | chain | 2 | 0.087 | 4.86 | 15.73 | 2.030 | 417.4x | 3.46e-04 | 1.38e-04 | 0 |
| hall6 | large | 5760 | 5760 | 48 | fp64 | cuda | chain | 0 | 0.688 | 40.60 | 87.56 | 6.212 | 153.0x | 2.09e-11 | 2.29e-11 | 0 |
| hall6 | large | 5760 | 5760 | 48 | fp32 | cuda | chain | 0 | 0.669 | 37.78 | 85.28 | 6.212 | 164.4x | 1.50e-02 | 2.02e-02 | 0 |
| rashba_spin | large | 1536 | 3072 | 64 | fp64 | cuda | chain | 0 | 0.403 | 11.60 | 14.27 | 5.099 | 439.5x | 7.14e-12 | 5.68e-14 | 0 |
| rashba_spin | large | 1536 | 3072 | 64 | fp32 | cuda | chain | 0 | 0.357 | 9.04 | 11.71 | 5.099 | 564.1x | 5.06e-04 | 4.14e-04 | 0 |
| majorana_1d | large | 300 | 1200 | 101 | fp64 | cuda | chain | 0 | 0.171 | 6.53 | 6.51 | 2.619 | 401.2x | 1.12e-12 | — | 0 |
| majorana_1d | large | 300 | 1200 | 101 | fp32 | cuda | chain | 0 | 0.135 | 6.56 | 6.56 | 2.619 | 399.0x | 8.61e-04 | — | 0 |
| planar_jj | large | 680 | 2720 | 48 | fp64 | cuda | chain | 0 | 0.269 | 13.40 | 25.30 | 4.559 | 340.3x | 1.45e-09 | 1.42e-14 | 0 |
| planar_jj | large | 680 | 2720 | 48 | fp32 | cuda | chain | 0 | 0.256 | 10.73 | 22.57 | 4.559 | 424.8x | 3.80e-04 | 1.04e-05 | 0 |
| majorana_3d | large | 1000 | 4000 | 24 | fp64 | cuda | chain | 0 | 0.423 | 17.82 | 33.60 | 3.680 | 206.5x | 1.18e-11 | 5.33e-15 | 0 |
| majorana_3d | large | 1000 | 4000 | 24 | fp32 | cuda | chain | 0 | 0.376 | 11.50 | 28.00 | 3.680 | 319.9x | 1.45e-05 | 4.32e-06 | 0 |


## 2. Validation & API Compatibility

- Total randomized points: **10000**
- Backend: `cuda` | Device preset: `small` | Seed: `20261219`
- FP64 overall failures (`>1e-08`): **0** (non-finite: 0)
- FP32 overall failures (`>1e-03`): **22** (non-finite: 0)

### Randomized Transmission Validation (per device)

| Device | Precision | Count | Fails | Nonfinite | Median |ΔT| | p95 |ΔT| | p99 |ΔT| | Max |ΔT| | Cons. Res. | Reduction |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qpc | fp64 | 1112 | 0 | 0 | 1.87e-14 | 1.44e-13 | 2.96e-13 | 1.30e-12 | 7.11e-15 | chain |
| qpc | fp32 | 1112 | 1 | 0 | 6.51e-07 | 9.15e-06 | 7.06e-05 | 5.46e-03 | 5.22e-03 | chain |
| rtd | fp64 | 1111 | 0 | 0 | 2.22e-16 | 3.55e-15 | 1.49e-14 | 1.53e-12 | 1.39e-15 | chain |
| rtd | fp32 | 1111 | 0 | 0 | 6.59e-08 | 1.25e-06 | 6.03e-06 | 5.81e-05 | 9.57e-07 | chain |
| ab_ring | fp64 | 1111 | 0 | 0 | 1.11e-15 | 1.70e-14 | 5.56e-14 | 2.25e-12 | 1.78e-15 | chain |
| ab_ring | fp32 | 1111 | 0 | 0 | 3.97e-07 | 7.62e-06 | 2.60e-05 | 3.85e-04 | 3.13e-04 | chain |
| graphene | fp64 | 1111 | 0 | 0 | 7.44e-15 | 1.12e-13 | 7.37e-13 | 5.02e-11 | 1.69e-14 | chain |
| graphene | fp32 | 1111 | 6 | 0 | 1.62e-06 | 3.97e-05 | 2.72e-04 | 1.06e-01 | 3.37e-02 | chain |
| hall6 | fp64 | 1111 | 0 | 0 | 8.98e-16 | 6.11e-14 | 5.10e-13 | 2.57e-11 | 3.15e-11 | chain |
| hall6 | fp32 | 1111 | 13 | 0 | 2.06e-07 | 1.57e-05 | 1.06e-04 | 1.07e-02 | 1.43e-02 | chain |
| rashba_spin | fp64 | 1111 | 0 | 0 | 3.33e-15 | 2.54e-14 | 9.33e-14 | 1.04e-11 | 7.51e-14 | chain |
| rashba_spin | fp32 | 1111 | 1 | 0 | 3.18e-07 | 5.58e-06 | 3.41e-05 | 7.71e-03 | 5.35e-03 | chain |
| majorana_1d | fp64 | 1111 | 0 | 0 | 1.63e-16 | 8.44e-15 | 3.03e-14 | 7.73e-13 | — | chain |
| majorana_1d | fp32 | 1111 | 0 | 0 | 1.81e-07 | 1.31e-05 | 4.72e-05 | 3.22e-04 | — | chain |
| planar_jj | fp64 | 1111 | 0 | 0 | 1.26e-14 | 7.15e-13 | 3.97e-12 | 3.17e-10 | 3.32e-13 | chain |
| planar_jj | fp32 | 1111 | 1 | 0 | 4.48e-07 | 8.18e-06 | 4.77e-05 | 1.14e-02 | 1.55e-02 | chain |
| majorana_3d | fp64 | 1111 | 0 | 0 | 2.16e-27 | 4.10e-12 | 2.42e-10 | 2.79e-09 | 5.77e-10 | chain |
| majorana_3d | fp32 | 1111 | 0 | 0 | 5.08e-24 | 3.77e-07 | 3.74e-06 | 1.01e-05 | 8.23e-06 | chain |

### Phase-Invariant / Degenerate-Subspace S-Matrix Audit (FP64 subset)

| Device | Subset | Raw |ΔS| | Sector |ΔT| | ||S_g S_g^H - S_c S_c^H|| | Aligned SV max | ||S_g^H S_g - I|| |
|---|---:|---:|---:|---:|---:|---:|
| qpc | 10 | 4.43e-13 | 6.15e-13 | 3.73e-13 | 5.16e-13 | 1.11e-13 |
| rtd | 10 | 2.34e-15 | 1.33e-15 | 1.33e-15 | 7.25e-16 | 1.11e-15 |
| ab_ring | 10 | 5.61e-14 | 4.06e-14 | 2.14e-14 | 3.84e-14 | 8.88e-16 |
| graphene | 10 | 1.92e-13 | 2.66e-14 | 2.95e-14 | 4.45e-14 | 1.48e-13 |
| hall6 | 10 | 3.42e-13 | 3.48e-13 | 4.68e-13 | 6.29e-13 | 4.55e-13 |
| rashba_spin | 10 | 2.35e-14 | 3.29e-14 | 2.68e-14 | 4.71e-14 | 6.62e-15 |
| majorana_1d | 10 | 5.45e-14 | 2.93e-14 | 2.78e-15 | 7.83e-14 | — |
| planar_jj | 10 | 1.52e-12 | 2.08e-12 | 1.68e-12 | 3.71e-12 | 3.34e-14 |
| majorana_3d | 10 | 6.99e-15 | 6.33e-15 | 3.11e-15 | 5.16e-15 | 1.73e-14 |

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

### Upstream Kwant Solver Tests

- Tests directory: `/scratch/zt1/project/cmtc/user/jrtaylo/jacob/kwantgpu-h100/cenv/lib/python3.12/site-packages/kwant/solvers/tests`
- Files found: `['__init__.py', 'test_solvers.py']`
- `stock`: exit=0, tests=112, summary={'passed': 112}, gpu_calls=0
- `activated`: exit=0, tests=112, summary={'passed': 112}, gpu_calls=0
- `cuda-fixture`: exit=0, tests=13, summary={'passed': 13}, gpu_calls=30


## 3. System-Size & Batch-Size Scaling

- Backend: `cuda` | Points/size: `8`

### System-Size Scaling (1D / 2D / 3D)

| Dim | Device | Sites | Orbs | Width | Method | CPU 1c (s) | FP64 Warm (ms) | FP32 Warm (ms) | RSS (MB) | VRAM (MB) | Status |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| 1D | majorana_1d | 100 | 400 | 1 | chain | 0.146 | 30.30 | 31.38 | 1574.0 | 924.1 | ok |
| 1D | majorana_1d | 300 | 1200 | 1 | chain | 0.206 | 30.95 | 35.59 | 1574.0 | 906.1 | ok |
| 1D | majorana_1d | 1000 | 4000 | 1 | chain | 0.410 | 31.03 | 32.69 | 1574.0 | 918.1 | ok |
| 1D | majorana_1d | 3000 | 12000 | 1 | general | 1.032 | 1610.75 | 1603.67 | 1574.0 | 960.1 | ok |
| 1D | majorana_1d | 10000 | 40000 | 1 | general | 3.220 | 4431.65 | 4435.44 | 1574.0 | 1066.1 | ok |
| 1D | majorana_1d | 30000 | 120000 | 1 | general | skip | 12666.32 | 12720.28 | 1574.0 | 1256.1 | ok |
| 1D | majorana_1d | 100000 | 400000 | 1 | general | skip | 42058.76 | 42009.57 | 2252.2 | 2024.1 | ok |
| 2D | qpc | 98 | 98 | 7 | chain | 0.084 | 10.89 | 10.86 | 2435.4 | 1236.1 | ok |
| 2D | qpc | 300 | 300 | 12 | chain | 0.096 | 11.07 | 10.99 | 2435.4 | 1238.1 | ok |
| 2D | qpc | 990 | 990 | 22 | chain | 0.170 | 18.45 | 17.96 | 2435.4 | 1254.1 | ok |
| 2D | qpc | 3003 | 3003 | 39 | chain | 0.448 | 39.09 | 18.18 | 2435.4 | 1364.1 | ok |
| 2D | qpc | 10011 | 10011 | 71 | chain | skip | 45.71 | 40.51 | 2435.4 | 1958.1 | ok |
| 2D | qpc | 30012 | 30012 | 122 | general | skip | 3003.03 | 3000.07 | 2435.4 | 1544.1 | ok |
| 2D | qpc | 99904 | 99904 | 224 | general | skip | 9935.69 | 9978.20 | 2435.4 | 2996.1 | ok |
| 3D | majorana_3d | 99 | 396 | 9 | chain | 0.206 | 53.86 | 38.32 | 2435.4 | 1282.1 | ok |
| 3D | majorana_3d | 304 | 1216 | 16 | chain | 0.444 | 58.76 | 52.64 | 2435.4 | 1408.1 | ok |
| 3D | majorana_3d | 1008 | 4032 | 36 | chain | 1.868 | 71.34 | 59.86 | 2435.4 | 2550.1 | ok |
| 3D | majorana_3d | 2997 | 11988 | 81 | general | 10.580 | 6311.44 | 6303.75 | 2435.4 | 2388.1 | ok |
| 3D | — | 10000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by H100 driver wrapper for sites > 3000) |
| 3D | — | 30000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by H100 driver wrapper for sites > 3000) |
| 3D | — | 100000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by H100 driver wrapper for sites > 3000) |

### Batch-Size Scaling (`Scan.batch_devices`)

| Target | Sites | Precision | Batch | Out | Latency (ms) | Dev/s | Speedup vs 1c | VRAM (MB) | Status |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| majorana_1d | 100 | float64 | 1 | cupy | 5.41 | 185.0 | 3.5x | 1288.1 | ok |
| majorana_1d | 100 | float64 | 1 | numpy | 5.48 | 182.6 | 3.4x | 1286.1 | ok |
| majorana_1d | 100 | float64 | 8 | cupy | 5.45 | 1467.9 | 27.5x | 1288.1 | ok |
| majorana_1d | 100 | float64 | 8 | numpy | 5.49 | 1457.2 | 27.3x | 1288.1 | ok |
| majorana_1d | 100 | float64 | 32 | cupy | 5.50 | 5818.9 | 109.0x | 1294.1 | ok |
| majorana_1d | 100 | float64 | 32 | numpy | 5.62 | 5697.3 | 106.7x | 1294.1 | ok |
| majorana_1d | 100 | float64 | 128 | cupy | 5.50 | 23274.3 | 435.9x | 1312.1 | ok |
| majorana_1d | 100 | float64 | 128 | numpy | 5.58 | 22944.7 | 429.7x | 1312.1 | ok |
| majorana_1d | 100 | float64 | 512 | cupy | 5.50 | 93094.7 | 1743.4x | 1380.1 | ok |
| majorana_1d | 100 | float64 | 512 | numpy | 5.67 | 90350.2 | 1692.0x | 1380.1 | ok |
| majorana_1d | 100 | float64 | 2048 | cupy | 6.19 | 330674.1 | 6192.7x | 1638.1 | ok |
| majorana_1d | 100 | float64 | 2048 | numpy | 6.49 | 315557.5 | 5909.6x | 1638.1 | ok |
| majorana_1d | 100 | float64 | 8192 | cupy | 8.78 | 932553.1 | 17464.4x | 2728.1 | ok |
| majorana_1d | 100 | float64 | 8192 | numpy | 9.46 | 865590.5 | 16210.4x | 2728.1 | ok |
| majorana_1d | 100 | float32 | 1 | cupy | 5.59 | 178.9 | 3.4x | 1286.1 | ok |
| majorana_1d | 100 | float32 | 1 | numpy | 5.64 | 177.2 | 3.3x | 1286.1 | ok |
| majorana_1d | 100 | float32 | 8 | cupy | 5.54 | 1443.1 | 27.0x | 1286.1 | ok |
| majorana_1d | 100 | float32 | 8 | numpy | 5.64 | 1417.5 | 26.5x | 1286.1 | ok |
| majorana_1d | 100 | float32 | 32 | cupy | 5.58 | 5739.9 | 107.5x | 1290.1 | ok |
| majorana_1d | 100 | float32 | 32 | numpy | 5.67 | 5639.2 | 105.6x | 1290.1 | ok |
| majorana_1d | 100 | float32 | 128 | cupy | 5.59 | 22890.6 | 428.7x | 1300.1 | ok |
| majorana_1d | 100 | float32 | 128 | numpy | 5.71 | 22427.8 | 420.0x | 1300.1 | ok |
| majorana_1d | 100 | float32 | 512 | cupy | 7.29 | 70204.7 | 1314.8x | 1334.1 | ok |
| majorana_1d | 100 | float32 | 512 | numpy | 5.77 | 88758.7 | 1662.2x | 1334.1 | ok |
| majorana_1d | 100 | float32 | 2048 | cupy | 6.11 | 335087.9 | 6275.4x | 1470.1 | ok |
| majorana_1d | 100 | float32 | 2048 | numpy | 6.41 | 319583.3 | 5985.0x | 1466.1 | ok |
| majorana_1d | 100 | float32 | 8192 | cupy | 8.41 | 974271.2 | 18245.7x | 2008.1 | ok |
| majorana_1d | 100 | float32 | 8192 | numpy | 9.07 | 903077.9 | 16912.4x | 2008.1 | ok |
| strip_16x64 | 1024 | float64 | 1 | cupy | 4.17 | 240.0 | 5.3x | 1288.1 | ok |
| strip_16x64 | 1024 | float64 | 1 | numpy | 4.21 | 237.4 | 5.2x | 1288.1 | ok |
| strip_16x64 | 1024 | float64 | 8 | cupy | 4.53 | 1767.4 | 38.8x | 1298.1 | ok |
| strip_16x64 | 1024 | float64 | 8 | numpy | 4.59 | 1742.8 | 38.2x | 1298.1 | ok |
| strip_16x64 | 1024 | float64 | 32 | cupy | 4.57 | 7001.3 | 153.5x | 1326.1 | ok |
| strip_16x64 | 1024 | float64 | 32 | numpy | 4.62 | 6924.9 | 151.8x | 1326.1 | ok |
| strip_16x64 | 1024 | float64 | 128 | cupy | 4.69 | 27272.8 | 598.0x | 1438.1 | ok |
| strip_16x64 | 1024 | float64 | 128 | numpy | 4.87 | 26307.9 | 576.8x | 1436.1 | ok |
| strip_16x64 | 1024 | float64 | 512 | cupy | 5.42 | 94386.3 | 2069.6x | 1894.1 | ok |
| strip_16x64 | 1024 | float64 | 512 | numpy | 5.91 | 86700.0 | 1901.0x | 1884.1 | ok |
| strip_16x64 | 1024 | float64 | 2048 | cupy | 8.73 | 234677.5 | 5145.7x | 3718.1 | ok |
| strip_16x64 | 1024 | float64 | 2048 | numpy | 10.15 | 201729.9 | 4423.2x | 3672.1 | ok |
| strip_16x64 | 1024 | float64 | 8192 | cupy | 32.54 | 251734.6 | 5519.7x | 3946.1 | ok |
| strip_16x64 | 1024 | float64 | 8192 | numpy | 38.57 | 212403.6 | 4657.3x | 3946.1 | ok |
| strip_16x64 | 1024 | float32 | 1 | cupy | 4.17 | 239.6 | 5.3x | 1286.1 | ok |
| strip_16x64 | 1024 | float32 | 1 | numpy | 4.21 | 237.4 | 5.2x | 1286.1 | ok |
| strip_16x64 | 1024 | float32 | 8 | cupy | 4.42 | 1810.5 | 39.7x | 1292.1 | ok |
| strip_16x64 | 1024 | float32 | 8 | numpy | 4.50 | 1777.8 | 39.0x | 1292.1 | ok |
| strip_16x64 | 1024 | float32 | 32 | cupy | 4.47 | 7163.5 | 157.1x | 1306.1 | ok |
| strip_16x64 | 1024 | float32 | 32 | numpy | 5.33 | 6001.5 | 131.6x | 1306.1 | ok |
| strip_16x64 | 1024 | float32 | 128 | cupy | 4.54 | 28180.9 | 617.9x | 1362.1 | ok |
| strip_16x64 | 1024 | float32 | 128 | numpy | 4.78 | 26801.4 | 587.7x | 1362.1 | ok |
| strip_16x64 | 1024 | float32 | 512 | cupy | 5.20 | 98482.6 | 2159.4x | 1590.1 | ok |
| strip_16x64 | 1024 | float32 | 512 | numpy | 5.58 | 91726.3 | 2011.2x | 1590.1 | ok |
| strip_16x64 | 1024 | float32 | 2048 | cupy | 12.05 | 169992.2 | 3727.3x | 2502.1 | ok |
| strip_16x64 | 1024 | float32 | 2048 | numpy | 13.42 | 152607.9 | 3346.2x | 2496.1 | ok |
| strip_16x64 | 1024 | float32 | 8192 | cupy | 27.33 | 299796.0 | 6573.5x | 4078.1 | ok |
| strip_16x64 | 1024 | float32 | 8192 | numpy | 33.29 | 246048.0 | 5395.0x | 4054.1 | ok |
| rashba12 | 144 | float64 | 1 | cupy | 3.92 | 255.2 | 12.7x | 1292.1 | ok |
| rashba12 | 144 | float64 | 1 | numpy | 3.94 | 254.0 | 12.6x | 1290.1 | ok |
| rashba12 | 144 | float64 | 8 | cupy | 4.04 | 1981.6 | 98.7x | 1320.1 | ok |
| rashba12 | 144 | float64 | 8 | numpy | 4.09 | 1954.4 | 97.3x | 1320.1 | ok |
| rashba12 | 144 | float64 | 32 | cupy | 4.06 | 7872.6 | 392.0x | 1400.1 | ok |
| rashba12 | 144 | float64 | 32 | numpy | 4.12 | 7759.8 | 386.4x | 1400.1 | ok |
| rashba12 | 144 | float64 | 128 | cupy | 4.77 | 26816.2 | 1335.2x | 1702.1 | ok |
| rashba12 | 144 | float64 | 128 | numpy | 4.88 | 26248.0 | 1306.9x | 1702.1 | ok |
| rashba12 | 144 | float64 | 512 | cupy | 9.21 | 55595.8 | 2768.2x | 2934.1 | ok |
| rashba12 | 144 | float64 | 512 | numpy | 9.38 | 54612.7 | 2719.3x | 2920.1 | ok |
| rashba12 | 144 | float64 | 2048 | cupy | 30.99 | 66078.2 | 3290.2x | 4878.1 | ok |
| rashba12 | 144 | float64 | 2048 | numpy | 31.74 | 64526.2 | 3212.9x | 4828.1 | ok |
| rashba12 | 144 | float64 | 8192 | cupy | 121.52 | 67410.7 | 3356.5x | 4942.1 | ok |
| rashba12 | 144 | float64 | 8192 | numpy | 122.36 | 66948.5 | 3333.5x | 4942.1 | ok |
| rashba12 | 144 | float32 | 1 | cupy | 3.55 | 281.9 | 14.0x | 1288.1 | ok |
| rashba12 | 144 | float32 | 1 | numpy | 3.58 | 279.6 | 13.9x | 1288.1 | ok |
| rashba12 | 144 | float32 | 8 | cupy | 3.79 | 2108.5 | 105.0x | 1298.1 | ok |
| rashba12 | 144 | float32 | 8 | numpy | 3.85 | 2078.9 | 103.5x | 1298.1 | ok |
| rashba12 | 144 | float32 | 32 | cupy | 3.84 | 8325.5 | 414.5x | 1336.1 | ok |
| rashba12 | 144 | float32 | 32 | numpy | 3.90 | 8208.5 | 408.7x | 1336.1 | ok |
| rashba12 | 144 | float32 | 128 | cupy | 4.09 | 31261.8 | 1556.6x | 1458.1 | ok |
| rashba12 | 144 | float32 | 128 | numpy | 4.16 | 30788.7 | 1533.0x | 1458.1 | ok |
| rashba12 | 144 | float32 | 512 | cupy | 8.82 | 58046.9 | 2890.3x | 1934.1 | ok |
| rashba12 | 144 | float32 | 512 | numpy | 6.61 | 77470.3 | 3857.4x | 1934.1 | ok |
| rashba12 | 144 | float32 | 2048 | cupy | 17.82 | 114936.3 | 5722.9x | 3886.1 | ok |
| rashba12 | 144 | float32 | 2048 | numpy | 18.15 | 112854.9 | 5619.3x | 3886.1 | ok |
| rashba12 | 144 | float32 | 8192 | cupy | 68.89 | 118922.0 | 5921.3x | 4256.1 | ok |
| rashba12 | 144 | float32 | 8192 | numpy | 69.70 | 117539.6 | 5852.5x | 4256.1 | ok |
| hall24 | 1152 | float64 | 1 | cupy | 9.90 | 101.0 | 3.6x | 1294.1 | ok |
| hall24 | 1152 | float64 | 1 | numpy | 10.01 | 99.9 | 3.6x | 1294.1 | ok |
| hall24 | 1152 | float64 | 8 | cupy | 9.25 | 864.4 | 31.0x | 1314.1 | ok |
| hall24 | 1152 | float64 | 8 | numpy | 9.39 | 852.3 | 30.5x | 1316.1 | ok |
| hall24 | 1152 | float64 | 32 | cupy | 9.30 | 3441.0 | 123.2x | 1366.1 | ok |
| hall24 | 1152 | float64 | 32 | numpy | 9.42 | 3397.1 | 121.7x | 1364.1 | ok |
| hall24 | 1152 | float64 | 128 | cupy | 9.53 | 13429.4 | 481.0x | 1566.1 | ok |
| hall24 | 1152 | float64 | 128 | numpy | 9.77 | 13106.2 | 469.4x | 1562.1 | ok |
| hall24 | 1152 | float64 | 512 | cupy | 11.36 | 45063.8 | 1614.0x | 2332.1 | ok |
| hall24 | 1152 | float64 | 512 | numpy | 11.77 | 43496.4 | 1557.9x | 2324.1 | ok |
| hall24 | 1152 | float64 | 2048 | cupy | 28.72 | 71320.0 | 2554.4x | 3814.1 | ok |
| hall24 | 1152 | float64 | 2048 | numpy | 30.42 | 67330.8 | 2411.5x | 4254.1 | ok |
| hall24 | 1152 | float64 | 8192 | cupy | 105.82 | 77414.3 | 2772.7x | 4660.1 | ok |
| hall24 | 1152 | float64 | 8192 | numpy | 113.61 | 72107.7 | 2582.6x | 4768.1 | ok |
| hall24 | 1152 | float32 | 1 | cupy | 9.79 | 102.2 | 3.7x | 1290.1 | ok |
| hall24 | 1152 | float32 | 1 | numpy | 9.83 | 101.7 | 3.6x | 1290.1 | ok |
| hall24 | 1152 | float32 | 8 | cupy | 9.08 | 881.0 | 31.6x | 1300.1 | ok |
| hall24 | 1152 | float32 | 8 | numpy | 9.15 | 874.2 | 31.3x | 1300.1 | ok |
| hall24 | 1152 | float32 | 32 | cupy | 9.15 | 3497.3 | 125.3x | 1326.1 | ok |
| hall24 | 1152 | float32 | 32 | numpy | 9.27 | 3452.9 | 123.7x | 1326.1 | ok |
| hall24 | 1152 | float32 | 128 | cupy | 9.34 | 13700.2 | 490.7x | 1436.1 | ok |
| hall24 | 1152 | float32 | 128 | numpy | 9.58 | 13359.6 | 478.5x | 1434.1 | ok |
| hall24 | 1152 | float32 | 512 | cupy | 10.32 | 49628.3 | 1777.5x | 1822.1 | ok |
| hall24 | 1152 | float32 | 512 | numpy | 10.80 | 47413.5 | 1698.2x | 1822.1 | ok |
| hall24 | 1152 | float32 | 2048 | cupy | 17.01 | 120392.6 | 4312.0x | 3376.1 | ok |
| hall24 | 1152 | float32 | 2048 | numpy | 18.64 | 109847.3 | 3934.3x | 3376.1 | ok |
| hall24 | 1152 | float32 | 8192 | cupy | 64.58 | 126857.0 | 4543.5x | 4688.1 | ok |
| hall24 | 1152 | float32 | 8192 | numpy | 72.13 | 113575.0 | 4067.8x | 4296.1 | ok |


## 4. Large-Scale 1D Majorana Dataset

- Grid: `32 disorder × 16 mu × 32 V_Z × 32 V_bias = 524,288` evaluations
- Wire: `L=100` sites (`400` BdG orbitals), disorder=`1.0` meV, L_c=`30.0` nm
- Backend: `cuda`

### Time-to-Dataset Comparison

| Method | Wall Time (s) | Evals/s | Speedup vs 1c CPU |
|---|---:|---:|---:|
| Stock Kwant 1-core (extrap.) | 9,680.9 | 54.2 | 1.0x |
| Stock Kwant 8-core (extrap.) | 1,210.1 | 433.3 | 8.0x |
| KwantGPU FP64 | 3.330 | 157,426 | 2906.8x |
| KwantGPU FP32 | 3.242 | 161,727 | 2986.2x |

### Validation vs Stock `kwant.smatrix`

- Random subset: **64** points
- FP64: median=1.55e-15, p95=2.84e-14, max=4.49e-13, fails(>1e-8)=0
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
