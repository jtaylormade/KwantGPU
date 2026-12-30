# KwantGPU Validation & API Compatibility Summary

- Total randomized points: **10000**
- Backend: `cuda` | Device preset: `small` | Seed: `20261219`
- FP64 overall failures (`>1e-08`): **0** (non-finite: 0)
- FP32 overall failures (`>1e-03`): **0** (non-finite: 0)

## Randomized Transmission Validation (per device)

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

## Phase-Invariant / Degenerate-Subspace S-Matrix Audit (FP64 subset)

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
