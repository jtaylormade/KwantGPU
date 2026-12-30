# `Scan.batch_devices` Benchmark — 9 `medium`-Preset Devices (RTX A6000)

- **GPU**: NVIDIA H100 80GB HBM3 (79.19 GiB VRAM, CC 9.0)
- **Host**: gpu-a6-2.zaratan.umd.edu | CPU: x86_64 (96 cores)
- **Stack**: Python 3.12.16, NumPy 1.26.4, SciPy 1.17.1, CuPy 13.6.0, Kwant 1.5.0
- **Timestamp (UTC)**: 2026-12-19T18:10:03Z
- **Setup**: midpoint `(energy, params)`, `lead_groups == 1`, Gaussian onsite disorder `(B, N_sites)` (`matrix_term=TAU_Z` for BdG 4-orbital devices `majorana_1d`, `planar_jj`, `majorana_3d`). Warm median of `repeats` runs after 2 warmups. `out="cupy"` uses GPU-resident inputs & outputs; `out="numpy"` includes host↔device transfer. Accuracy checked against freshly built stock Kwant 1.5 systems on `n_check` disordered devices.

| Device | Sites/Orbs | `B` | Layout | Stock Kwant (ms/dev) | Stock Full Batch (s) | FP64 `cupy` (ms) | FP64 dev/s | FP64 Speedup | FP64 max \|ΔT\| | FP32 `cupy` (ms) | FP32 dev/s | FP32 Speedup | FP32/64 | FP32 max \|ΔT\| |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qpc` | 2048/2048 | 512 | `diag_1d(3)` | 36.15 | 18.51 | 11.48 | 44,583 | 1,612× | 1.92e-13 | 6.90 | 74,213 | 2,683× | 1.66× | 4.43e-05 |
| `rtd` | 320/320 | 1024 | `diag_1d(3)` | 11.74 | 12.02 | 2.39 | 427,817 | 5,022× | 7.79e-14 | 2.38 | 431,063 | 5,060× | 1.01× | 4.89e-06 |
| `ab_ring` | 420/420 | 1024 | `dense(60)` | 11.95 | 12.24 | 4.68 | 218,791 | 2,615× | 9.55e-15 | 4.38 | 233,578 | 2,791× | 1.07× | 8.24e-07 |
| `graphene` | 610/610 | 1024 | `dense(3)` | 16.99 | 17.39 | 3.40 | 301,394 | 5,119× | 2.72e-13 | 6.87 | 149,007 | 2,531× | 0.49× | 1.30e-04 |
| `hall6` | 1440/1440 | 256 | `btri_side` | 44.07 | 11.28 | 20.89 | 12,254 | 540× | 1.92e-12 | 20.97 | 12,209 | 538× | 1.00× | 6.10e-04 |
| `rashba_spin` | 384/768 | 512 | `diag_packed(2)` | 26.82 | 13.73 | 5.70 | 89,881 | 2,411× | 6.99e-13 | 5.46 | 93,842 | 2,517× | 1.04× | 3.60e-04 |
| `majorana_1d` | 120/480 | 1024 | `dense(8)` | 18.19 | 18.63 | 5.67 | 180,547 | 3,284× | 1.51e-13 | 5.63 | 181,988 | 3,311× | 1.01× | 2.13e-04 |
| `planar_jj` | 264/1056 | 512 | `diag_packed(2)` | 42.37 | 21.69 | 16.78 | 30,511 | 1,293× | 4.31e-10 | 10.59 | 48,361 | 2,049× | 1.59× | 3.39e-04 |
| `majorana_3d` | 180/720 | 512 | `dense(3)` | 27.29 | 13.97 | 13.45 | 38,077 | 1,039× | 8.77e-15 | 8.44 | 60,643 | 1,655× | 1.59× | 2.99e-07 |

## `out="numpy"` (Host↔GPU Round-Trip) & Detailed Accuracy

| Device | `B` | FP64 `numpy` (ms) | FP64 `numpy` dev/s | FP64 `numpy` Speedup | FP64 mean \|ΔT\| | FP64 nonfin | FP32 `numpy` (ms) | FP32 `numpy` dev/s | FP32 `numpy` Speedup | FP32 mean \|ΔT\| | FP32 nonfin | Chunk (64/32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qpc` | 512 | 12.18 | 42,029 | 1,519× | 4.66e-14 | 0 | 7.30 | 70,154 | 2,536× | 3.48e-06 | 0 | 520/1040 |
| `rtd` | 1024 | 2.69 | 381,066 | 4,473× | 3.90e-15 | 0 | 2.60 | 393,358 | 4,618× | 3.20e-07 | 0 | 13443/26886 |
| `ab_ring` | 1024 | 5.02 | 203,954 | 2,437× | 1.15e-15 | 0 | 4.61 | 221,916 | 2,652× | 2.35e-07 | 0 | 3566/7133 |
| `graphene` | 1024 | 3.84 | 266,397 | 4,525× | 4.21e-14 | 0 | 7.16 | 142,999 | 2,429× | 2.30e-05 | 0 | 4236/8473 |
| `hall6` | 256 | 21.14 | 12,110 | 534× | 2.58e-13 | 0 | 21.17 | 12,093 | 533× | 1.13e-05 | 0 | 1092/2184 |
| `rashba_spin` | 512 | 5.93 | 86,273 | 2,314× | 4.26e-14 | 0 | 5.97 | 85,696 | 2,298× | 1.43e-05 | 0 | 1527/3054 |
| `majorana_1d` | 1024 | 5.87 | 174,592 | 3,176× | 1.09e-14 | 0 | 5.76 | 177,782 | 3,234× | 1.52e-05 | 0 | 17623/35246 |
| `planar_jj` | 512 | 17.01 | 30,102 | 1,275× | 7.64e-11 | 0 | 10.72 | 47,764 | 2,024× | 7.42e-06 | 0 | 651/1303 |
| `majorana_3d` | 512 | 13.60 | 37,649 | 1,027× | 2.34e-15 | 0 | 8.58 | 59,642 | 1,627× | 5.52e-08 | 0 | 1362/2725 |
