# KwantGPU Paper Evaluation Report

- **Generated (UTC):** 2026-12-19T11:51:58Z
- **Mode:** `full` | **Backend:** `cuda`
- **Git:** `unknown` (dirty=False)
- **Host:** `213918ac38c6` (Linux-6.6.159+-x86_64-with-glibc2.39)
- **CPU:** Intel(R) Xeon(R) CPU @ 2.20GHz (12 logical cores)
- **GPU (`nvidia-smi`):** `NVIDIA A100-SXM4-40GB, 580.82.07, 40960 MiB, 8.0`
- **Software:** Python `3.13.18`, NumPy `2.4.6`, SciPy `1.16.3`, Kwant `1.5.0`, CuPy `14.0.1`, CUDA runtime `13000`, Matplotlib `3.10.0`

## Stage Wall Times

| Stage | Wall Time (s) |
|---|---:|
| `note_see_logs` | 0.00 |
| **Total** | **0.00** |

## 1. Nine-Device Benchmark Suite (`medium` / primary)

| Device | Size | Sites | Orbs | Pts | Precision | Backend | Reduction | Lead FB | Cold (s) | Warm Cached (ms) | Warm Fresh (ms) | Stock (s) | Speedup (cached) | Max |ΔT| | Unitarity | Nonfinite |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qpc | medium | 2048 | 2048 | 24 | fp64 | cuda | chain | 0 | 0.447 | 6.51 | 10.41 | 1.193 | 183.3x | 4.79e-13 | 7.99e-15 | 0 |
| qpc | medium | 2048 | 2048 | 24 | fp32 | cuda | chain | 0 | 0.227 | 7.87 | 11.78 | 1.193 | 151.6x | 1.44e-04 | 1.43e-04 | 0 |
| rtd | medium | 320 | 320 | 48 | fp64 | cuda | chain | 0 | 0.047 | 3.64 | 7.41 | 0.844 | 231.6x | 3.33e-14 | 4.19e-15 | 0 |
| rtd | medium | 320 | 320 | 48 | fp32 | cuda | chain | 0 | 0.031 | 6.87 | 10.73 | 0.844 | 122.8x | 3.93e-06 | 3.95e-06 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp64 | cuda | chain | 0 | 0.212 | 5.47 | 8.34 | 0.533 | 97.5x | 5.05e-14 | 1.11e-15 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp32 | cuda | chain | 0 | 0.175 | 9.08 | 11.89 | 0.533 | 58.7x | 5.11e-06 | 3.58e-06 | 0 |
| graphene | medium | 610 | 610 | 32 | fp64 | cuda | chain | 2 | 0.094 | 3.67 | 18.00 | 0.819 | 223.1x | 4.45e-13 | 4.00e-15 | 0 |
| graphene | medium | 610 | 610 | 32 | fp32 | cuda | chain | 2 | 0.076 | 7.51 | 22.24 | 0.819 | 109.0x | 1.10e-04 | 3.30e-05 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp64 | cuda | chain | 0 | 0.557 | 42.87 | 128.46 | 1.638 | 38.2x | 6.96e-10 | 1.42e-12 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp32 | cuda | chain | 0 | 0.482 | 44.88 | 130.99 | 1.638 | 36.5x | 4.54e-04 | 5.27e-04 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp64 | cuda | chain | 0 | 0.201 | 5.38 | 9.55 | 1.467 | 272.7x | 1.97e-12 | 2.75e-13 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp32 | cuda | chain | 0 | 0.200 | 7.23 | 11.64 | 1.467 | 203.0x | 2.48e-04 | 4.53e-04 | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp64 | cuda | chain | 0 | 0.172 | 12.33 | 12.47 | 1.436 | 116.4x | 1.59e-12 | — | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp32 | cuda | chain | 0 | 0.141 | 10.46 | 10.45 | 1.436 | 137.3x | 8.62e-04 | — | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp64 | cuda | chain | 0 | 0.243 | 14.91 | 38.04 | 1.631 | 109.3x | 1.84e-09 | 7.11e-15 | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp32 | cuda | chain | 0 | 0.222 | 13.61 | 36.41 | 1.631 | 119.8x | 7.79e-04 | 1.20e-03 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp64 | cuda | chain | 0 | 0.164 | 13.01 | 37.16 | 0.755 | 58.0x | 5.74e-12 | 6.66e-16 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp32 | cuda | chain | 0 | 0.138 | 11.40 | 35.36 | 0.755 | 66.2x | 4.01e-06 | 9.81e-07 | 0 |

## 1b. Nine-Device Benchmark Suite (`large`)

| Device | Size | Sites | Orbs | Pts | Precision | Backend | Reduction | Lead FB | Cold (s) | Warm Cached (ms) | Warm Fresh (ms) | Stock (s) | Speedup (cached) | Max |ΔT| | Unitarity | Nonfinite |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qpc | large | 8192 | 8192 | 48 | fp64 | cuda | chain | 0 | 0.809 | 32.74 | 40.56 | 7.825 | 239.0x | 1.32e-11 | 1.24e-14 | 0 |
| qpc | large | 8192 | 8192 | 48 | fp32 | cuda | chain | 0 | 0.786 | 19.40 | 26.60 | 7.825 | 403.3x | 2.10e-03 | 5.72e-06 | 0 |
| rtd | large | 1280 | 1280 | 96 | fp64 | cuda | chain | 0 | 0.074 | 5.55 | 11.11 | 3.014 | 542.8x | 5.11e-13 | 9.77e-15 | 0 |
| rtd | large | 1280 | 1280 | 96 | fp32 | cuda | chain | 0 | 0.049 | 8.64 | 14.24 | 3.014 | 349.1x | 1.09e-04 | 1.26e-05 | 0 |
| ab_ring | large | 956 | 956 | 64 | fp64 | cuda | chain | 0 | 0.832 | 8.68 | 11.11 | 1.510 | 174.0x | 3.66e-13 | 4.35e-14 | 0 |
| ab_ring | large | 956 | 956 | 64 | fp32 | cuda | chain | 0 | 0.778 | 10.78 | 13.71 | 1.510 | 140.1x | 2.82e-04 | 2.74e-04 | 0 |
| graphene | large | 1502 | 1502 | 64 | fp64 | cuda | chain | 2 | 0.162 | 6.61 | 26.76 | 2.668 | 403.4x | 1.30e-12 | 7.55e-15 | 0 |
| graphene | large | 1502 | 1502 | 64 | fp32 | cuda | chain | 2 | 0.159 | 9.54 | 30.81 | 2.668 | 279.8x | 3.61e-04 | 1.64e-04 | 0 |
| hall6 | large | 5760 | 5760 | 48 | fp64 | cuda | chain | 0 | 1.278 | 82.50 | 170.28 | 8.282 | 100.4x | 1.90e-11 | 3.49e-11 | 0 |
| hall6 | large | 5760 | 5760 | 48 | fp32 | cuda | chain | 0 | 1.228 | 80.42 | 164.91 | 8.282 | 103.0x | 1.42e-02 | 2.90e-02 | 0 |
| rashba_spin | large | 1536 | 3072 | 64 | fp64 | cuda | chain | 0 | 0.744 | 24.21 | 30.59 | 6.753 | 278.9x | 2.32e-12 | 1.60e-14 | 0 |
| rashba_spin | large | 1536 | 3072 | 64 | fp32 | cuda | chain | 0 | 0.729 | 19.26 | 24.82 | 6.753 | 350.7x | 8.02e-04 | 7.78e-04 | 0 |
| majorana_1d | large | 300 | 1200 | 101 | fp64 | cuda | chain | 0 | 0.295 | 11.83 | 11.82 | 3.763 | 318.1x | 3.55e-13 | — | 0 |
| majorana_1d | large | 300 | 1200 | 101 | fp32 | cuda | chain | 0 | 0.334 | 12.13 | 11.98 | 3.763 | 310.2x | 8.60e-04 | — | 0 |
| planar_jj | large | 680 | 2720 | 48 | fp64 | cuda | chain | 0 | 0.538 | 27.39 | 46.51 | 6.506 | 237.5x | 1.45e-09 | 1.42e-14 | 0 |
| planar_jj | large | 680 | 2720 | 48 | fp32 | cuda | chain | 0 | 0.508 | 20.36 | 42.90 | 6.506 | 319.5x | 1.01e-03 | 5.83e-06 | 0 |
| majorana_3d | large | 1000 | 4000 | 24 | fp64 | cuda | general | — | 4.035 | 3369.30 | 3377.42 | 5.544 | 1.6x | 7.15e-13 | 5.80e-13 | 0 |
| majorana_3d | large | 1000 | 4000 | 24 | fp32 | cuda | general | — | 3.745 | 3353.60 | 3343.93 | 5.544 | 1.7x | 7.16e-13 | 5.80e-13 | 0 |


## 2. Validation & API Compatibility

- Total randomized points: **10000**
- Backend: `cuda` | Device preset: `small` | Seed: `20261219`
- FP64 overall failures (`>1e-08`): **0** (non-finite: 0)
- FP32 overall failures (`>1e-03`): **24** (non-finite: 0)

### Randomized Transmission Validation (per device)

| Device | Precision | Count | Fails | Nonfinite | Median |ΔT| | p95 |ΔT| | p99 |ΔT| | Max |ΔT| | Cons. Res. | Reduction |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qpc | fp64 | 1112 | 0 | 0 | 7.11e-15 | 5.86e-14 | 2.24e-13 | 2.20e-12 | 7.11e-15 | chain |
| qpc | fp32 | 1112 | 1 | 0 | 7.01e-07 | 1.11e-05 | 8.78e-05 | 1.58e-03 | 8.74e-04 | chain |
| rtd | fp64 | 1111 | 0 | 0 | 2.78e-16 | 3.44e-15 | 1.37e-14 | 1.53e-12 | 1.39e-15 | chain |
| rtd | fp32 | 1111 | 0 | 0 | 6.60e-08 | 1.25e-06 | 6.03e-06 | 5.81e-05 | 9.57e-07 | chain |
| ab_ring | fp64 | 1111 | 0 | 0 | 1.33e-15 | 1.91e-14 | 6.32e-14 | 2.10e-12 | 1.78e-15 | chain |
| ab_ring | fp32 | 1111 | 0 | 0 | 3.88e-07 | 7.49e-06 | 3.04e-05 | 3.85e-04 | 3.18e-04 | chain |
| graphene | fp64 | 1111 | 0 | 0 | 6.00e-15 | 1.08e-13 | 6.38e-13 | 1.02e-10 | 1.15e-14 | chain |
| graphene | fp32 | 1111 | 4 | 0 | 1.53e-06 | 4.77e-05 | 1.80e-04 | 7.29e-02 | 1.43e-01 | chain |
| hall6 | fp64 | 1111 | 0 | 0 | 8.95e-16 | 5.95e-14 | 4.62e-13 | 3.07e-11 | 6.11e-11 | chain |
| hall6 | fp32 | 1111 | 15 | 0 | 2.20e-07 | 1.65e-05 | 1.13e-04 | 1.10e-02 | 1.09e-02 | chain |
| rashba_spin | fp64 | 1111 | 0 | 0 | 2.22e-15 | 1.71e-14 | 7.51e-14 | 1.04e-11 | 7.51e-14 | chain |
| rashba_spin | fp32 | 1111 | 1 | 0 | 3.39e-07 | 5.71e-06 | 3.22e-05 | 8.56e-03 | 2.11e-03 | chain |
| majorana_1d | fp64 | 1111 | 0 | 0 | 1.60e-16 | 7.33e-15 | 2.62e-14 | 7.59e-13 | — | chain |
| majorana_1d | fp32 | 1111 | 0 | 0 | 1.81e-07 | 1.31e-05 | 4.71e-05 | 3.21e-04 | — | chain |
| planar_jj | fp64 | 1111 | 0 | 0 | 8.66e-15 | 4.75e-13 | 3.50e-12 | 8.38e-10 | 2.96e-13 | chain |
| planar_jj | fp32 | 1111 | 3 | 0 | 5.01e-07 | 8.53e-06 | 5.13e-05 | 7.75e-03 | 1.17e-02 | chain |
| majorana_3d | fp64 | 1111 | 0 | 0 | 2.17e-27 | 4.10e-12 | 2.42e-10 | 2.79e-09 | 5.77e-10 | chain |
| majorana_3d | fp32 | 1111 | 0 | 0 | 5.41e-24 | 3.54e-07 | 3.51e-06 | 1.01e-05 | 4.89e-06 | chain |

### Phase-Invariant / Degenerate-Subspace S-Matrix Audit (FP64 subset)

| Device | Subset | Raw |ΔS| | Sector |ΔT| | ||S_g S_g^H - S_c S_c^H|| | Aligned SV max | ||S_g^H S_g - I|| |
|---|---:|---:|---:|---:|---:|---:|
| qpc | 10 | 7.52e-13 | 4.05e-13 | 1.19e-13 | 7.05e-13 | 1.26e-13 |
| rtd | 10 | 2.54e-15 | 2.00e-15 | 1.89e-15 | 1.01e-15 | 9.99e-16 |
| ab_ring | 10 | 7.41e-14 | 4.72e-14 | 4.17e-14 | 5.08e-14 | 9.99e-16 |
| graphene | 10 | 1.74e-13 | 6.17e-14 | 9.95e-14 | 1.01e-13 | 4.86e-14 |
| hall6 | 10 | 6.08e-13 | 6.57e-13 | 4.33e-13 | 1.10e-12 | 5.96e-13 |
| rashba_spin | 10 | 1.97e-14 | 1.71e-14 | 8.80e-15 | 3.84e-14 | 5.43e-15 |
| majorana_1d | 10 | 5.95e-14 | 3.24e-14 | 1.89e-15 | 8.53e-14 | — |
| planar_jj | 10 | 2.47e-14 | 5.33e-14 | 3.15e-14 | 6.75e-14 | 2.34e-14 |
| majorana_3d | 10 | 3.89e-15 | 4.00e-15 | 1.67e-15 | 3.63e-15 | 5.01e-15 |

### Non-`smatrix` API Parity Audit

| API | Exposed | Acceleration | Module | Max |Δ| | Status |
|---|---|---|---|---:|---|
| `smatrix` | True | `gpu_wrapper` | `kwantgpu` | 3.96e-14 | pass |
| `greens_function` | True | `cpu_delegated` | `kwant.solvers.common` | 9.87e-16 | pass |
| `wave_function` | True | `cpu_delegated` | `kwant.solvers.common` | 5.55e-15 | pass |
| `ldos` | True | `cpu_delegated` | `kwant.solvers.common` | 4.91e-14 | pass |

### Edge-Case Compatibility Audit

| Case | Status | Trans. Max Err | SMatrix Max Err | Reduction / Note |
|---|---|---:|---:|---|
| `singular_intercell_hopping` | pass | 8.88e-16 | 8.88e-16 | local |
| `degenerate_modes` | pass | 1.78e-15 | 8.88e-16 | local |
| `band_edge` | pass | 1.11e-15 | 8.88e-16 | local |
| `zero_propagating_modes` | pass | 1.23e-33 | 0.00e+00 | local |
| `narrow_resonance` | pass | 3.33e-16 | 8.88e-16 | local |
| `strong_disorder` | pass | 1.13e-14 | 1.35e-14 | local |
| `disconnected_region` | pass | 8.88e-16 | 2.22e-16 | local |
| `different_lead_widths` | pass | 1.24e-14 | 1.29e-14 | local |
| `conservation_law_spin` | pass | 2.00e-15 | 2.00e-15 | chain |
| `conservation_law_bdg` | pass | 1.78e-15 | 1.33e-15 | chain |

### Upstream Kwant Solver Tests

- Tests directory: `/usr/local/lib/python3.13/dist-packages/kwant/solvers/tests`
- Files found: `['__init__.py', 'test_solvers.py']`
- `stock`: exit=0, tests=112, summary={'passed': 112}, gpu_calls=0
- `activated`: exit=0, tests=112, summary={'passed': 112}, gpu_calls=0
- `cuda-fixture`: exit=1, tests=13, summary={'passed': 12, 'failed': 1}, gpu_calls=30


## 3. System-Size & Batch-Size Scaling

- Backend: `cuda` | Points/size: `8`

### System-Size Scaling (1D / 2D / 3D)

| Dim | Device | Sites | Orbs | Width | Method | CPU 1c (s) | FP64 Warm (ms) | FP32 Warm (ms) | RSS (MB) | VRAM (MB) | Status |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| 1D | majorana_1d | 100 | 400 | 1 | chain | 0.235 | 60.02 | 58.81 | 680.1 | 441.9 | ok |
| 1D | majorana_1d | 300 | 1200 | 1 | chain | 0.302 | 59.50 | 57.02 | 707.9 | 449.9 | ok |
| 1D | majorana_1d | 1000 | 4000 | 1 | chain | 0.511 | 58.36 | 57.66 | 750.7 | 461.9 | ok |
| 1D | majorana_1d | 3000 | 12000 | 1 | general | 1.101 | 3360.49 | 3314.55 | 987.7 | 551.9 | ok |
| 1D | majorana_1d | 10000 | 40000 | 1 | general | 3.281 | 9306.71 | 9332.45 | 1130.9 | 655.9 | ok |
| 1D | majorana_1d | 30000 | 120000 | 1 | general | skip | 26431.26 | 26606.74 | 1332.2 | 871.9 | ok |
| 1D | majorana_1d | 100000 | 400000 | 1 | general | skip | 86611.75 | 86676.93 | 2065.3 | 1571.9 | ok |
| 2D | qpc | 98 | 98 | 7 | chain | 0.113 | 19.60 | 33.43 | 2485.6 | 793.9 | ok |
| 2D | qpc | 300 | 300 | 12 | chain | 0.158 | 19.26 | 39.38 | 2485.6 | 795.9 | ok |
| 2D | qpc | 990 | 990 | 22 | chain | 0.254 | 31.49 | 54.89 | 2485.6 | 813.9 | ok |
| 2D | qpc | 3003 | 3003 | 39 | chain | 0.556 | 69.57 | 59.31 | 2485.6 | 921.9 | ok |
| 2D | qpc | 10011 | 10011 | 71 | chain | skip | 81.46 | 79.15 | 2485.6 | 1515.9 | ok |
| 2D | qpc | 30012 | 30012 | 122 | general | skip | 7948.91 | 7887.45 | 2485.6 | 1101.9 | ok |
| 2D | qpc | 99904 | 99904 | 224 | general | skip | 24989.60 | 24990.33 | 2485.6 | 2545.9 | ok |
| 3D | majorana_3d | 99 | 396 | 9 | chain | 0.329 | 97.37 | 92.21 | 2485.6 | 835.9 | ok |
| 3D | majorana_3d | 304 | 1216 | 16 | chain | 0.807 | 103.85 | 104.98 | 2485.6 | 961.9 | ok |
| 3D | majorana_3d | 1008 | 4032 | 36 | general | 4.129 | 5369.58 | 5416.13 | 2485.6 | 1015.9 | ok |
| 3D | majorana_3d | 2997 | 11988 | 81 | general | 16.839 | 15549.83 | 15494.11 | 2485.6 | 1931.9 | ok |
| 3D | — | 10000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section)) |
| 3D | — | 30000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section)) |
| 3D | — | 100000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section)) |

### Batch-Size Scaling (`Scan.batch_devices`)

| Target | Sites | Precision | Batch | Out | Latency (ms) | Dev/s | Speedup vs 1c | VRAM (MB) | Status |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| majorana_1d | 100 | float64 | 1 | cupy | 9.91 | 100.9 | 3.1x | 813.9 | ok |
| majorana_1d | 100 | float64 | 1 | numpy | 9.93 | 100.7 | 3.1x | 811.9 | ok |
| majorana_1d | 100 | float64 | 8 | cupy | 10.30 | 776.3 | 23.8x | 813.9 | ok |
| majorana_1d | 100 | float64 | 8 | numpy | 10.17 | 787.0 | 24.1x | 813.9 | ok |
| majorana_1d | 100 | float64 | 32 | cupy | 10.19 | 3141.5 | 96.1x | 819.9 | ok |
| majorana_1d | 100 | float64 | 32 | numpy | 10.16 | 3150.6 | 96.4x | 819.9 | ok |
| majorana_1d | 100 | float64 | 128 | cupy | 10.13 | 12638.8 | 386.7x | 837.9 | ok |
| majorana_1d | 100 | float64 | 128 | numpy | 10.09 | 12681.9 | 388.0x | 837.9 | ok |
| majorana_1d | 100 | float64 | 512 | cupy | 10.13 | 50566.4 | 1547.1x | 905.9 | ok |
| majorana_1d | 100 | float64 | 512 | numpy | 10.51 | 48692.8 | 1489.8x | 905.9 | ok |
| majorana_1d | 100 | float64 | 2048 | cupy | 11.83 | 173055.3 | 5294.6x | 1163.9 | ok |
| majorana_1d | 100 | float64 | 2048 | numpy | 12.06 | 169863.2 | 5197.0x | 1163.9 | ok |
| majorana_1d | 100 | float64 | 8192 | cupy | 18.03 | 454433.1 | 13903.4x | 2253.9 | ok |
| majorana_1d | 100 | float64 | 8192 | numpy | 20.18 | 406019.8 | 12422.2x | 2253.9 | ok |
| majorana_1d | 100 | float32 | 1 | cupy | 10.63 | 94.1 | 2.9x | 811.9 | ok |
| majorana_1d | 100 | float32 | 1 | numpy | 10.30 | 97.1 | 3.0x | 811.9 | ok |
| majorana_1d | 100 | float32 | 8 | cupy | 10.15 | 788.3 | 24.1x | 811.9 | ok |
| majorana_1d | 100 | float32 | 8 | numpy | 10.17 | 786.3 | 24.1x | 811.9 | ok |
| majorana_1d | 100 | float32 | 32 | cupy | 9.98 | 3206.6 | 98.1x | 815.9 | ok |
| majorana_1d | 100 | float32 | 32 | numpy | 10.37 | 3087.1 | 94.4x | 815.9 | ok |
| majorana_1d | 100 | float32 | 128 | cupy | 10.23 | 12513.9 | 382.9x | 825.9 | ok |
| majorana_1d | 100 | float32 | 128 | numpy | 10.12 | 12642.3 | 386.8x | 825.9 | ok |
| majorana_1d | 100 | float32 | 512 | cupy | 10.27 | 49840.7 | 1524.9x | 859.9 | ok |
| majorana_1d | 100 | float32 | 512 | numpy | 10.63 | 48157.6 | 1473.4x | 859.9 | ok |
| majorana_1d | 100 | float32 | 2048 | cupy | 11.14 | 183873.6 | 5625.6x | 995.9 | ok |
| majorana_1d | 100 | float32 | 2048 | numpy | 11.43 | 179221.3 | 5483.3x | 991.9 | ok |
| majorana_1d | 100 | float32 | 8192 | cupy | 15.75 | 520290.3 | 15918.2x | 1533.9 | ok |
| majorana_1d | 100 | float32 | 8192 | numpy | 17.37 | 471535.3 | 14426.6x | 1533.9 | ok |
| strip_16x64 | 1024 | float64 | 1 | cupy | 7.76 | 128.8 | 4.0x | 813.9 | ok |
| strip_16x64 | 1024 | float64 | 1 | numpy | 7.77 | 128.7 | 4.0x | 813.9 | ok |
| strip_16x64 | 1024 | float64 | 8 | cupy | 8.30 | 963.4 | 29.9x | 823.9 | ok |
| strip_16x64 | 1024 | float64 | 8 | numpy | 8.20 | 975.5 | 30.3x | 823.9 | ok |
| strip_16x64 | 1024 | float64 | 32 | cupy | 8.38 | 3817.8 | 118.6x | 849.9 | ok |
| strip_16x64 | 1024 | float64 | 32 | numpy | 8.43 | 3795.7 | 117.9x | 849.9 | ok |
| strip_16x64 | 1024 | float64 | 128 | cupy | 8.89 | 14395.3 | 447.3x | 963.9 | ok |
| strip_16x64 | 1024 | float64 | 128 | numpy | 9.09 | 14074.7 | 437.3x | 961.9 | ok |
| strip_16x64 | 1024 | float64 | 512 | cupy | 11.22 | 45632.7 | 1417.9x | 1419.9 | ok |
| strip_16x64 | 1024 | float64 | 512 | numpy | 12.01 | 42624.5 | 1324.4x | 1407.9 | ok |
| strip_16x64 | 1024 | float64 | 2048 | cupy | 20.23 | 101229.3 | 3145.3x | 3243.9 | ok |
| strip_16x64 | 1024 | float64 | 2048 | numpy | 24.60 | 83268.0 | 2587.2x | 3197.9 | ok |
| strip_16x64 | 1024 | float64 | 8192 | cupy | 70.13 | 116813.7 | 3629.5x | 3471.9 | ok |
| strip_16x64 | 1024 | float64 | 8192 | numpy | 89.05 | 91989.4 | 2858.2x | 3471.9 | ok |
| strip_16x64 | 1024 | float32 | 1 | cupy | 10.82 | 92.5 | 2.9x | 811.9 | ok |
| strip_16x64 | 1024 | float32 | 1 | numpy | 11.10 | 90.1 | 2.8x | 811.9 | ok |
| strip_16x64 | 1024 | float32 | 8 | cupy | 11.41 | 701.2 | 21.8x | 819.9 | ok |
| strip_16x64 | 1024 | float32 | 8 | numpy | 11.51 | 695.2 | 21.6x | 819.9 | ok |
| strip_16x64 | 1024 | float32 | 32 | cupy | 12.47 | 2565.3 | 79.7x | 845.9 | ok |
| strip_16x64 | 1024 | float32 | 32 | numpy | 11.41 | 2804.4 | 87.1x | 843.9 | ok |
| strip_16x64 | 1024 | float32 | 128 | cupy | 11.47 | 11158.9 | 346.7x | 935.9 | ok |
| strip_16x64 | 1024 | float32 | 128 | numpy | 11.67 | 10966.9 | 340.8x | 935.9 | ok |
| strip_16x64 | 1024 | float32 | 512 | cupy | 11.89 | 43052.1 | 1337.7x | 1305.9 | ok |
| strip_16x64 | 1024 | float32 | 512 | numpy | 13.01 | 39355.7 | 1222.8x | 1305.9 | ok |
| strip_16x64 | 1024 | float32 | 2048 | cupy | 21.80 | 93963.2 | 2919.5x | 2791.9 | ok |
| strip_16x64 | 1024 | float32 | 2048 | numpy | 26.35 | 77724.9 | 2415.0x | 2789.9 | ok |
| strip_16x64 | 1024 | float32 | 8192 | cupy | 71.67 | 114300.0 | 3551.4x | 4899.9 | ok |
| strip_16x64 | 1024 | float32 | 8192 | numpy | 90.61 | 90413.1 | 2809.2x | 4899.9 | ok |
| rashba12 | 144 | float64 | 1 | cupy | 7.15 | 139.8 | 14.2x | 815.9 | ok |
| rashba12 | 144 | float64 | 1 | numpy | 7.07 | 141.5 | 14.4x | 815.9 | ok |
| rashba12 | 144 | float64 | 8 | cupy | 7.52 | 1064.3 | 108.5x | 843.9 | ok |
| rashba12 | 144 | float64 | 8 | numpy | 7.59 | 1053.8 | 107.4x | 843.9 | ok |
| rashba12 | 144 | float64 | 32 | cupy | 7.74 | 4133.4 | 421.3x | 925.9 | ok |
| rashba12 | 144 | float64 | 32 | numpy | 7.61 | 4207.4 | 428.8x | 925.9 | ok |
| rashba12 | 144 | float64 | 128 | cupy | 8.61 | 14858.6 | 1514.5x | 1227.9 | ok |
| rashba12 | 144 | float64 | 128 | numpy | 8.79 | 14555.5 | 1483.6x | 1227.9 | ok |
| rashba12 | 144 | float64 | 512 | cupy | 16.60 | 30834.6 | 3142.9x | 2459.9 | ok |
| rashba12 | 144 | float64 | 512 | numpy | 17.67 | 28980.0 | 2953.9x | 2445.9 | ok |
| rashba12 | 144 | float64 | 2048 | cupy | 58.63 | 34929.7 | 3560.3x | 4403.9 | ok |
| rashba12 | 144 | float64 | 2048 | numpy | 59.34 | 34515.1 | 3518.1x | 4353.9 | ok |
| rashba12 | 144 | float64 | 8192 | cupy | 230.43 | 35551.1 | 3623.7x | 4467.9 | ok |
| rashba12 | 144 | float64 | 8192 | numpy | 233.19 | 35130.7 | 3580.8x | 4467.9 | ok |
| rashba12 | 144 | float32 | 1 | cupy | 7.08 | 141.3 | 14.4x | 813.9 | ok |
| rashba12 | 144 | float32 | 1 | numpy | 7.13 | 140.2 | 14.3x | 813.9 | ok |
| rashba12 | 144 | float32 | 8 | cupy | 8.00 | 1000.2 | 102.0x | 827.9 | ok |
| rashba12 | 144 | float32 | 8 | numpy | 7.64 | 1047.0 | 106.7x | 827.9 | ok |
| rashba12 | 144 | float32 | 32 | cupy | 7.44 | 4301.8 | 438.5x | 873.9 | ok |
| rashba12 | 144 | float32 | 32 | numpy | 7.57 | 4225.7 | 430.7x | 873.9 | ok |
| rashba12 | 144 | float32 | 128 | cupy | 7.69 | 16634.3 | 1695.5x | 1027.9 | ok |
| rashba12 | 144 | float32 | 128 | numpy | 7.79 | 16424.7 | 1674.1x | 1027.9 | ok |
| rashba12 | 144 | float32 | 512 | cupy | 12.30 | 41634.8 | 4243.8x | 1633.9 | ok |
| rashba12 | 144 | float32 | 512 | numpy | 12.48 | 41021.7 | 4181.3x | 1633.9 | ok |
| rashba12 | 144 | float32 | 2048 | cupy | 35.90 | 57048.8 | 5814.9x | 4105.9 | ok |
| rashba12 | 144 | float32 | 2048 | numpy | 37.02 | 55321.0 | 5638.8x | 4105.9 | ok |
| rashba12 | 144 | float32 | 8192 | cupy | 139.55 | 58703.1 | 5983.5x | 4377.9 | ok |
| rashba12 | 144 | float32 | 8192 | numpy | 142.30 | 57567.2 | 5867.7x | 4377.9 | ok |
| hall24 | 1152 | float64 | 1 | cupy | 20.26 | 49.3 | 2.7x | 819.9 | ok |
| hall24 | 1152 | float64 | 1 | numpy | 19.61 | 51.0 | 2.8x | 817.9 | ok |
| hall24 | 1152 | float64 | 8 | cupy | 18.66 | 428.7 | 23.2x | 837.9 | ok |
| hall24 | 1152 | float64 | 8 | numpy | 18.73 | 427.0 | 23.2x | 841.9 | ok |
| hall24 | 1152 | float64 | 32 | cupy | 18.73 | 1708.5 | 92.6x | 891.9 | ok |
| hall24 | 1152 | float64 | 32 | numpy | 19.03 | 1681.8 | 91.2x | 891.9 | ok |
| hall24 | 1152 | float64 | 128 | cupy | 19.32 | 6623.7 | 359.2x | 1091.9 | ok |
| hall24 | 1152 | float64 | 128 | numpy | 19.70 | 6498.7 | 352.4x | 1089.9 | ok |
| hall24 | 1152 | float64 | 512 | cupy | 23.07 | 22191.0 | 1203.2x | 1857.9 | ok |
| hall24 | 1152 | float64 | 512 | numpy | 24.41 | 20973.9 | 1137.2x | 1849.9 | ok |
| hall24 | 1152 | float64 | 2048 | cupy | 56.45 | 36279.0 | 1967.1x | 3339.9 | ok |
| hall24 | 1152 | float64 | 2048 | numpy | 61.77 | 33153.7 | 1797.7x | 3779.9 | ok |
| hall24 | 1152 | float64 | 8192 | cupy | 208.75 | 39243.7 | 2127.9x | 4185.9 | ok |
| hall24 | 1152 | float64 | 8192 | numpy | 230.89 | 35480.0 | 1923.8x | 4293.9 | ok |
| hall24 | 1152 | float32 | 1 | cupy | 22.34 | 44.8 | 2.4x | 815.9 | ok |
| hall24 | 1152 | float32 | 1 | numpy | 22.18 | 45.1 | 2.4x | 815.9 | ok |
| hall24 | 1152 | float32 | 8 | cupy | 20.85 | 383.8 | 20.8x | 829.9 | ok |
| hall24 | 1152 | float32 | 8 | numpy | 21.20 | 377.4 | 20.5x | 827.9 | ok |
| hall24 | 1152 | float32 | 32 | cupy | 21.26 | 1505.5 | 81.6x | 877.9 | ok |
| hall24 | 1152 | float32 | 32 | numpy | 21.49 | 1489.3 | 80.8x | 877.9 | ok |
| hall24 | 1152 | float32 | 128 | cupy | 21.40 | 5981.2 | 324.3x | 1029.9 | ok |
| hall24 | 1152 | float32 | 128 | numpy | 21.44 | 5971.0 | 323.8x | 1029.9 | ok |
| hall24 | 1152 | float32 | 512 | cupy | 21.91 | 23369.7 | 1267.2x | 1597.9 | ok |
| hall24 | 1152 | float32 | 512 | numpy | 23.20 | 22071.3 | 1196.8x | 1597.9 | ok |
| hall24 | 1152 | float32 | 2048 | cupy | 37.43 | 54708.4 | 2966.4x | 3905.9 | ok |
| hall24 | 1152 | float32 | 2048 | numpy | 42.95 | 47678.2 | 2585.2x | 3909.9 | ok |
| hall24 | 1152 | float32 | 8192 | cupy | 146.38 | 55962.3 | 3034.4x | 5015.9 | ok |
| hall24 | 1152 | float32 | 8192 | numpy | 167.73 | 48839.7 | 2648.2x | 4957.9 | ok |


## 4. Large-Scale 1D Majorana Dataset

- Grid: `32 disorder × 16 mu × 32 V_Z × 32 V_bias = 524,288` evaluations
- Wire: `L=100` sites (`400` BdG orbitals), disorder=`1.0` meV, L_c=`30.0` nm
- Backend: `cuda`

### Time-to-Dataset Comparison

| Method | Wall Time (s) | Evals/s | Speedup vs 1c CPU |
|---|---:|---:|---:|
| Stock Kwant 1-core (extrap.) | 15,486.1 | 33.9 | 1.0x |
| Stock Kwant 12-core (extrap.) | 1,290.5 | 406.3 | 12.0x |
| KwantGPU FP64 | 6.063 | 86,478 | 2554.3x |
| KwantGPU FP32 | 5.777 | 90,762 | 2680.9x |

### Validation vs Stock `kwant.smatrix`

- Random subset: **64** points
- FP64: median=2.01e-15, p95=2.73e-13, max=8.07e-13, fails(>1e-8)=0
- FP32: median=7.30e-07, p95=1.46e-04, max=2.60e-04, fails(>1e-3)=0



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
