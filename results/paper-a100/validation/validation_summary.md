# KwantGPU Validation & API Compatibility Summary

- Total randomized points: **10000**
- Backend: `cuda` | Device preset: `small` | Seed: `20261219`
- FP64 overall failures (`>1e-08`): **0** (non-finite: 0)
- FP32 overall failures (`>1e-03`): **24** (non-finite: 0)

## Randomized Transmission Validation (per device)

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

## Phase-Invariant / Degenerate-Subspace S-Matrix Audit (FP64 subset)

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

## Non-`smatrix` API Parity Audit

| API | Exposed | Acceleration | Module | Max |Δ| | Status |
|---|---|---|---|---:|---|
| `smatrix` | True | `gpu_wrapper` | `kwantgpu` | 3.96e-14 | pass |
| `greens_function` | True | `cpu_delegated` | `kwant.solvers.common` | 9.87e-16 | pass |
| `wave_function` | True | `cpu_delegated` | `kwant.solvers.common` | 5.55e-15 | pass |
| `ldos` | True | `cpu_delegated` | `kwant.solvers.common` | 4.91e-14 | pass |

## Edge-Case Compatibility Audit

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

## Upstream Kwant Solver Tests

- Tests directory: `/usr/local/lib/python3.13/dist-packages/kwant/solvers/tests`
- Files found: `['__init__.py', 'test_solvers.py']`
- `stock`: exit=0, tests=112, summary={'passed': 112}, gpu_calls=0
- `activated`: exit=0, tests=112, summary={'passed': 112}, gpu_calls=0
- `cuda-fixture`: exit=1, tests=13, summary={'passed': 12, 'failed': 1}, gpu_calls=30
