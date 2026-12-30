# KwantGPU Validation & API Compatibility Summary

- Total randomized points: **10000**
- Backend: `cuda` | Device preset: `small` | Seed: `20261219`
- FP64 overall failures (`>1e-08`): **0** (non-finite: 0)
- FP32 overall failures (`>1e-03`): **0** (non-finite: 0)

## Randomized Transmission Validation (per device)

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

## Phase-Invariant / Degenerate-Subspace S-Matrix Audit (FP64 subset)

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
