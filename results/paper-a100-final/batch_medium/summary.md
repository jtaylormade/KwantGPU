# `Scan.batch_devices` Benchmark — 9 `medium`-Preset Devices (RTX A6000)

- **GPU**: NVIDIA A100-SXM4-40GB (39.52 GiB VRAM, CC 8.0)
- **Host**: gpu-b9-7.zaratan.umd.edu | CPU: x86_64 (128 cores)
- **Stack**: Python 3.12.16, NumPy 1.26.4, SciPy 1.17.1, CuPy 13.6.0, Kwant 1.5.0
- **Timestamp (UTC)**: 2026-12-20T16:36:28Z
- **Setup**: midpoint `(energy, params)`, `lead_groups == 1`, Gaussian onsite disorder `(B, N_sites)` (`matrix_term=TAU_Z` for BdG 4-orbital devices `majorana_1d`, `planar_jj`, `majorana_3d`). Warm median of `repeats` runs after 2 warmups. `out="cupy"` uses GPU-resident inputs & outputs; `out="numpy"` includes host↔device transfer. Accuracy checked against freshly built stock Kwant 1.5 systems on `n_check` disordered devices.

| Device | Sites/Orbs | `B` | Layout | Stock Kwant (ms/dev) | Stock Full Batch (s) | FP64 `cupy` (ms) | FP64 dev/s | FP64 Speedup | FP64 max \|ΔT\| | FP32 `cupy` (ms) | FP32 dev/s | FP32 Speedup | FP32/64 | FP32 max \|ΔT\| |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qpc` | 2048/2048 | 512 | `diag_1d(3)` | 49.51 | 25.35 | 26.83 | 19,084 | 945× | 2.26e-13 | 33.30 | 15,377 | 761× | 0.81× | 4.43e-05 |
| `rtd` | 320/320 | 1024 | `diag_1d(3)` | 16.27 | 16.66 | 3.65 | 280,740 | 4,567× | 5.17e-14 | 10.49 | 97,635 | 1,588× | 0.35× | 2.52e-06 |
| `ab_ring` | 420/420 | 1024 | `dense(60)` | 16.57 | 16.97 | 7.56 | 135,414 | 2,244× | 8.88e-15 | 19.79 | 51,755 | 858× | 0.38× | 8.24e-07 |
| `graphene` | 610/610 | 1024 | `dense(3)` | 23.79 | 24.36 | 6.32 | 162,113 | 3,857× | 3.46e-13 | 28.09 | 36,449 | 867× | 0.22× | 1.30e-04 |
| `hall6` | 1440/1440 | 256 | `btri_side` | 62.97 | 16.12 | 23.30 | 10,985 | 692× | 3.54e-13 | 168.24 | 1,522 | 96× | 0.14× | 1.40e-04 |
| `rashba_spin` | 384/768 | 512 | `diag_packed(2)` | 39.17 | 20.06 | 11.57 | 44,239 | 1,733× | 7.18e-13 | 18.96 | 26,998 | 1,058× | 0.61× | 8.83e-05 |
| `majorana_1d` | 120/480 | 1024 | `dense(8)` | 26.31 | 26.95 | 4.48 | 228,419 | 6,011× | 4.46e-13 | 4.26 | 240,426 | 6,327× | 1.05× | 2.13e-04 |
| `planar_jj` | 264/1056 | 512 | `diag_packed(2)` | 58.81 | 30.11 | 34.68 | 14,762 | 868× | 8.07e-12 | 56.52 | 9,058 | 533× | 0.61× | 3.38e-04 |
| `majorana_3d` | 180/720 | 512 | `dense(3)` | 37.74 | 19.32 | 27.46 | 18,648 | 704× | 5.00e-15 | 15.25 | 33,572 | 1,267× | 1.80× | 3.58e-07 |

## `out="numpy"` (Host↔GPU Round-Trip) & Detailed Accuracy

| Device | `B` | FP64 `numpy` (ms) | FP64 `numpy` dev/s | FP64 `numpy` Speedup | FP64 mean \|ΔT\| | FP64 nonfin | FP32 `numpy` (ms) | FP32 `numpy` dev/s | FP32 `numpy` Speedup | FP32 mean \|ΔT\| | FP32 nonfin | Chunk (64/32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qpc` | 512 | 23.63 | 21,668 | 1,073× | 4.45e-14 | 0 | 33.70 | 15,193 | 752× | 3.48e-06 | 0 | 520/1040 |
| `rtd` | 1024 | 3.92 | 261,482 | 4,253× | 2.73e-15 | 0 | 10.63 | 96,338 | 1,567× | 3.23e-07 | 0 | 13443/26886 |
| `ab_ring` | 1024 | 7.91 | 129,521 | 2,146× | 1.40e-15 | 0 | 20.11 | 50,918 | 844× | 2.35e-07 | 0 | 3566/7133 |
| `graphene` | 1024 | 6.28 | 163,170 | 3,882× | 4.74e-14 | 0 | 28.23 | 36,269 | 863× | 1.91e-05 | 0 | 4236/8473 |
| `hall6` | 256 | 22.47 | 11,391 | 717× | 1.34e-14 | 0 | 169.50 | 1,510 | 95× | 5.01e-06 | 0 | 1092/2184 |
| `rashba_spin` | 512 | 12.17 | 42,077 | 1,648× | 4.00e-14 | 0 | 19.10 | 26,801 | 1,050× | 7.39e-06 | 0 | 1527/3054 |
| `majorana_1d` | 1024 | 4.62 | 221,426 | 5,827× | 3.62e-14 | 0 | 4.37 | 234,223 | 6,163× | 1.52e-05 | 0 | 17623/35246 |
| `planar_jj` | 512 | 31.15 | 16,438 | 967× | 5.26e-13 | 0 | 56.54 | 9,056 | 533× | 7.43e-06 | 0 | 651/1303 |
| `majorana_3d` | 512 | 25.22 | 20,299 | 766× | 3.82e-16 | 0 | 15.44 | 33,163 | 1,252× | 5.48e-08 | 0 | 1362/2725 |
