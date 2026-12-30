# `Scan.batch_devices` Benchmark — 9 `medium`-Preset Devices (RTX A6000)

- **GPU**: NVIDIA RTX A6000 (47.39 GiB VRAM, CC 8.6)
- **Host**: PHYSLDREN0033091 | CPU: x86_64 (128 cores)
- **Stack**: Python 3.11.18, NumPy 1.26.4, SciPy 1.17.1, CuPy 13.6.0, Kwant 1.5.0
- **Timestamp (UTC)**: 2026-12-19T14:11:53Z
- **Setup**: midpoint `(energy, params)`, `lead_groups == 1`, Gaussian onsite disorder `(B, N_sites)` (`matrix_term=TAU_Z` for BdG 4-orbital devices `majorana_1d`, `planar_jj`, `majorana_3d`). Warm median of `repeats` runs after 2 warmups. `out="cupy"` uses GPU-resident inputs & outputs; `out="numpy"` includes host↔device transfer. Accuracy checked against freshly built stock Kwant 1.5 systems on `n_check` disordered devices.

| Device | Sites/Orbs | `B` | Layout | Stock Kwant (ms/dev) | Stock Full Batch (s) | FP64 `cupy` (ms) | FP64 dev/s | FP64 Speedup | FP64 max \|ΔT\| | FP32 `cupy` (ms) | FP32 dev/s | FP32 Speedup | FP32/64 | FP32 max \|ΔT\| |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qpc` | 2048/2048 | 512 | `diag_1d(3)` | 32.00 | 16.38 | 109.04 | 4,696 | 150× | 2.20e-13 | 19.99 | 25,613 | 820× | 5.45× | 5.05e-05 |
| `rtd` | 320/320 | 1024 | `diag_1d(3)` | 9.89 | 10.13 | 6.98 | 146,637 | 1,450× | 6.86e-14 | 4.22 | 242,502 | 2,398× | 1.65× | 1.81e-06 |
| `ab_ring` | 420/420 | 1024 | `dense(60)` | 10.20 | 10.44 | 23.52 | 43,535 | 444× | 1.19e-14 | 12.74 | 80,376 | 820× | 1.85× | 1.00e-06 |
| `graphene` | 610/610 | 1024 | `dense(3)` | 14.93 | 15.29 | 19.24 | 53,213 | 794× | 2.67e-13 | 10.29 | 99,532 | 1,486× | 1.87× | 9.82e-05 |
| `hall6` | 1440/1440 | 256 | `btri_side` | 40.96 | 10.49 | 80.38 | 3,185 | 130× | 1.93e-12 | 25.06 | 10,217 | 418× | 3.21× | 6.02e-04 |
| `rashba_spin` | 384/768 | 512 | `diag_packed(2)` | 24.99 | 12.80 | 42.03 | 12,182 | 304× | 7.15e-13 | 9.59 | 53,409 | 1,335× | 4.38× | 6.05e-04 |
| `majorana_1d` | 120/480 | 1024 | `dense(8)` | 16.58 | 16.97 | 8.71 | 117,596 | 1,949× | 1.86e-13 | 7.49 | 136,730 | 2,266× | 1.16× | 2.13e-04 |
| `planar_jj` | 264/1056 | 512 | `diag_packed(2)` | 38.41 | 19.67 | 151.63 | 3,377 | 130× | 4.31e-10 | 25.35 | 20,199 | 776× | 5.98× | 1.12e-04 |
| `majorana_3d` | 180/720 | 512 | `dense(3)` | 24.38 | 12.48 | 130.89 | 3,912 | 95× | 7.99e-15 | 19.53 | 26,222 | 639× | 6.70× | 3.60e-07 |

## `out="numpy"` (Host↔GPU Round-Trip) & Detailed Accuracy

| Device | `B` | FP64 `numpy` (ms) | FP64 `numpy` dev/s | FP64 `numpy` Speedup | FP64 mean \|ΔT\| | FP64 nonfin | FP32 `numpy` (ms) | FP32 `numpy` dev/s | FP32 `numpy` Speedup | FP32 mean \|ΔT\| | FP32 nonfin | Chunk (64/32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qpc` | 512 | 108.92 | 4,701 | 150× | 4.37e-14 | 0 | 20.58 | 24,875 | 796× | 3.60e-06 | 0 | 520/1040 |
| `rtd` | 1024 | 7.18 | 142,695 | 1,411× | 3.91e-15 | 0 | 4.30 | 237,997 | 2,354× | 2.42e-07 | 0 | 13443/26886 |
| `ab_ring` | 1024 | 23.80 | 43,016 | 439× | 1.47e-15 | 0 | 12.90 | 79,384 | 810× | 2.71e-07 | 0 | 3566/7133 |
| `graphene` | 1024 | 19.62 | 52,202 | 779× | 4.36e-14 | 0 | 10.56 | 96,950 | 1,447× | 2.33e-05 | 0 | 4236/8473 |
| `hall6` | 256 | 76.80 | 3,334 | 137× | 2.57e-13 | 0 | 25.20 | 10,160 | 416× | 1.25e-05 | 0 | 1092/2184 |
| `rashba_spin` | 512 | 40.89 | 12,522 | 313× | 3.96e-14 | 0 | 9.83 | 52,098 | 1,302× | 1.96e-05 | 0 | 1527/3054 |
| `majorana_1d` | 1024 | 8.84 | 115,853 | 1,920× | 1.12e-14 | 0 | 7.55 | 135,628 | 2,248× | 1.52e-05 | 0 | 17623/35246 |
| `planar_jj` | 512 | 151.61 | 3,377 | 130× | 7.63e-11 | 0 | 25.40 | 20,158 | 774× | 4.82e-06 | 0 | 651/1303 |
| `majorana_3d` | 512 | 130.62 | 3,920 | 96× | 2.11e-15 | 0 | 19.90 | 25,731 | 627× | 5.87e-08 | 0 | 1362/2725 |
