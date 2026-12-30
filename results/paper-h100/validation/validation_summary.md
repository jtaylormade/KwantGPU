# KwantGPU Validation & API Compatibility Summary

- Total randomized points: **10000**
- Backend: `cuda` | Device preset: `small` | Seed: `20261219`
- FP64 overall failures (`>1e-08`): **0** (non-finite: 0)
- FP32 overall failures (`>1e-03`): **22** (non-finite: 0)

## Randomized Transmission Validation (per device)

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

## Phase-Invariant / Degenerate-Subspace S-Matrix Audit (FP64 subset)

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

## Non-`smatrix` API Parity Audit

| API | Exposed | Acceleration | Module | Max |Δ| | Status |
|---|---|---|---|---:|---|
| `smatrix` | True | `gpu_wrapper` | `kwantgpu` | 0.00e+00 | pass |
| `greens_function` | True | `cpu_delegated` | `kwant.solvers.common` | 0.00e+00 | pass |
| `wave_function` | True | `cpu_delegated` | `kwant.solvers.common` | 0.00e+00 | pass |
| `ldos` | True | `cpu_delegated` | `kwant.solvers.common` | 0.00e+00 | pass |

## Edge-Case Compatibility Audit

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

## Upstream Kwant Solver Tests

- Tests directory: `/scratch/zt1/project/cmtc/user/jrtaylo/jacob/kwantgpu-h100/cenv/lib/python3.12/site-packages/kwant/solvers/tests`
- Files found: `['__init__.py', 'test_solvers.py']`
- `stock`: exit=0, tests=112, summary={'passed': 112}, gpu_calls=0
- `activated`: exit=0, tests=112, summary={'passed': 112}, gpu_calls=0
- `cuda-fixture`: exit=0, tests=13, summary={'passed': 13}, gpu_calls=30
