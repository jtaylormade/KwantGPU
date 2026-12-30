# `Scan.batch_devices` Benchmark — 9 `medium`-Preset Devices (RTX A6000)

- **GPU**: NVIDIA H100 80GB HBM3 (79.19 GiB VRAM, CC 9.0)
- **Host**: gpu-a6-4.zaratan.umd.edu | CPU: x86_64 (96 cores)
- **Stack**: Python 3.12.16, NumPy 1.26.4, SciPy 1.17.1, CuPy 13.6.0, Kwant 1.5.0
- **Timestamp (UTC)**: 2026-12-20T08:55:47Z
- **Setup**: midpoint `(energy, params)`, `lead_groups == 1`, Gaussian onsite disorder `(B, N_sites)` (`matrix_term=TAU_Z` for BdG 4-orbital devices `majorana_1d`, `planar_jj`, `majorana_3d`). Warm median of `repeats` runs after 2 warmups. `out="cupy"` uses GPU-resident inputs & outputs; `out="numpy"` includes host↔device transfer. Accuracy checked against freshly built stock Kwant 1.5 systems on `n_check` disordered devices.

| Device | Sites/Orbs | `B` | Layout | Stock Kwant (ms/dev) | Stock Full Batch (s) | FP64 `cupy` (ms) | FP64 dev/s | FP64 Speedup | FP64 max \|ΔT\| | FP32 `cupy` (ms) | FP32 dev/s | FP32 Speedup | FP32/64 | FP32 max \|ΔT\| |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qpc` | 2048/2048 | 512 | `diag_1d(3)` | 35.85 | 18.36 | 11.34 | 45,140 | 1,618× | 1.92e-13 | 15.78 | 32,452 | 1,163× | 0.72× | 4.43e-05 |
| `rtd` | 320/320 | 1024 | `diag_1d(3)` | 11.71 | 11.99 | 2.37 | 431,824 | 5,056× | 7.79e-14 | 2.52 | 407,144 | 4,767× | 0.94× | 4.89e-06 |
| `ab_ring` | 420/420 | 1024 | `dense(60)` | 11.98 | 12.27 | 3.89 | 263,278 | 3,154× | 9.55e-15 | 13.31 | 76,908 | 921× | 0.29× | 8.24e-07 |
| `graphene` | 610/610 | 1024 | `dense(3)` | 17.43 | 17.85 | 4.41 | 231,996 | 4,043× | 2.72e-13 | 18.34 | 55,846 | 973× | 0.24× | 1.30e-04 |
| `hall6` | 1440/1440 | 256 | `btri_side` | 43.89 | 11.24 | 11.45 | 22,362 | 981× | 5.36e-13 | 93.36 | 2,742 | 120× | 0.12× | 1.72e-04 |
| `rashba_spin` | 384/768 | 512 | `diag_packed(2)` | 26.76 | 13.70 | 5.49 | 93,210 | 2,494× | 6.99e-13 | 11.54 | 44,378 | 1,188× | 0.48× | 8.83e-05 |
| `majorana_1d` | 120/480 | 1024 | `dense(8)` | 17.93 | 18.36 | 2.52 | 406,538 | 7,289× | 1.46e-13 | 2.47 | 413,761 | 7,418× | 1.02× | 2.13e-04 |
| `planar_jj` | 264/1056 | 512 | `diag_packed(2)` | 42.22 | 21.61 | 16.68 | 30,690 | 1,296× | 1.44e-11 | 34.04 | 15,041 | 635× | 0.49× | 3.38e-04 |
| `majorana_3d` | 180/720 | 512 | `dense(3)` | 27.22 | 13.93 | 13.37 | 38,308 | 1,043× | 5.22e-15 | 8.65 | 59,203 | 1,611× | 1.55× | 2.99e-07 |

## `out="numpy"` (Host↔GPU Round-Trip) & Detailed Accuracy

| Device | `B` | FP64 `numpy` (ms) | FP64 `numpy` dev/s | FP64 `numpy` Speedup | FP64 mean \|ΔT\| | FP64 nonfin | FP32 `numpy` (ms) | FP32 `numpy` dev/s | FP32 `numpy` Speedup | FP32 mean \|ΔT\| | FP32 nonfin | Chunk (64/32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qpc` | 512 | 12.05 | 42,505 | 1,524× | 4.66e-14 | 0 | 16.16 | 31,690 | 1,136× | 3.48e-06 | 0 | 520/1040 |
| `rtd` | 1024 | 2.53 | 404,735 | 4,739× | 3.90e-15 | 0 | 2.75 | 371,866 | 4,354× | 3.20e-07 | 0 | 13443/26886 |
| `ab_ring` | 1024 | 4.26 | 240,322 | 2,879× | 1.15e-15 | 0 | 13.57 | 75,485 | 904× | 2.35e-07 | 0 | 3566/7133 |
| `graphene` | 1024 | 3.70 | 276,794 | 4,824× | 4.21e-14 | 0 | 19.85 | 51,593 | 899× | 1.91e-05 | 0 | 4236/8473 |
| `hall6` | 256 | 11.75 | 21,780 | 956× | 1.32e-14 | 0 | 93.76 | 2,730 | 120× | 4.12e-06 | 0 | 1092/2184 |
| `rashba_spin` | 512 | 5.75 | 89,079 | 2,384× | 4.26e-14 | 0 | 11.73 | 43,663 | 1,168× | 7.39e-06 | 0 | 1527/3054 |
| `majorana_1d` | 1024 | 2.75 | 372,547 | 6,679× | 1.03e-14 | 0 | 2.63 | 389,510 | 6,983× | 1.52e-05 | 0 | 17623/35246 |
| `planar_jj` | 512 | 16.88 | 30,326 | 1,280× | 5.70e-13 | 0 | 34.11 | 15,010 | 634× | 7.39e-06 | 0 | 651/1303 |
| `majorana_3d` | 512 | 13.52 | 37,858 | 1,030× | 4.79e-16 | 0 | 8.75 | 58,483 | 1,592× | 5.52e-08 | 0 | 1362/2725 |
