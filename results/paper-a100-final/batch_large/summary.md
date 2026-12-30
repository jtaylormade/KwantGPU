# `Scan.batch_devices` Benchmark — 9 `large`-Preset Devices (RTX A6000)

- **GPU**: NVIDIA A100-SXM4-40GB (39.52 GiB VRAM, CC 8.0)
- **Host**: gpu-b9-7.zaratan.umd.edu | CPU: x86_64 (128 cores)
- **Stack**: Python 3.12.16, NumPy 1.26.4, SciPy 1.17.1, CuPy 13.6.0, Kwant 1.5.0
- **Timestamp (UTC)**: 2026-12-20T16:37:42Z
- **Setup**: midpoint `(energy, params)`, `lead_groups == 1`, Gaussian onsite disorder `(B, N_sites)` (`matrix_term=TAU_Z` for BdG 4-orbital devices `majorana_1d`, `planar_jj`, `majorana_3d`). Warm median of `repeats` runs after 2 warmups. `out="cupy"` uses GPU-resident inputs & outputs; `out="numpy"` includes host↔device transfer. Accuracy checked against freshly built stock Kwant 1.5 systems on `n_check` disordered devices.

| Device | Sites/Orbs | `B` | Layout | Stock Kwant (ms/dev) | Stock Full Batch (s) | FP64 `cupy` (ms) | FP64 dev/s | FP64 Speedup | FP64 max \|ΔT\| | FP32 `cupy` (ms) | FP32 dev/s | FP32 Speedup | FP32/64 | FP32 max \|ΔT\| |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qpc` | 8192/8192 | 256 | `diag_1d(3)` | 171.97 | 44.02 | 105.54 | 2,426 | 417× | 1.42e-12 | 137.56 | 1,861 | 320× | 0.77× | 5.93e-06 |
| `rtd` | 1280/1280 | 512 | `diag_1d(3)` | 31.24 | 15.99 | 7.76 | 65,973 | 2,061× | 3.38e-13 | 15.78 | 32,440 | 1,013× | 0.49× | 1.52e-05 |
| `ab_ring` | 956/956 | 512 | `dense(96)` | 23.73 | 12.15 | 13.38 | 38,255 | 908× | 1.62e-13 | 53.46 | 9,577 | 227× | 0.25× | 1.49e-05 |
| `graphene` | 1502/1502 | 512 | `dense(3)` | 40.07 | 20.51 | 14.66 | 34,933 | 1,400× | 1.54e-13 | 39.86 | 12,846 | 515× | 0.37× | 4.56e-05 |
| `hall6` | 5760/5760 | 128 | `btri_side` | 167.34 | 21.42 | 63.06 | 2,030 | 340× | 1.20e-11 | 284.64 | 450 | 75× | 0.22× | 5.34e-04 |
| `rashba_spin` | 1536/3072 | 256 | `diag_packed(2)` | 99.34 | 25.43 | 53.86 | 4,753 | 472× | 2.76e-12 | 54.64 | 4,685 | 465× | 0.99× | 3.79e-04 |
| `majorana_1d` | 300/1200 | 512 | `dense(8)` | 32.34 | 16.56 | 5.61 | 91,322 | 2,953× | 1.22e-14 | 5.06 | 101,151 | 3,271× | 1.11× | 4.11e-05 |
| `planar_jj` | 680/2720 | 128 | `diag_packed(2)` | 119.35 | 15.28 | 44.26 | 2,892 | 345× | 3.71e-12 | 26.45 | 4,839 | 578× | 1.67× | 8.15e-06 |
| `majorana_3d` | 1000/4000 | 64 | `dense(3)` | 182.60 | 11.69 | 64.77 | 988 | 180× | 1.77e-13 | 36.87 | 1,736 | 317× | 1.76× | 1.79e-06 |

## `out="numpy"` (Host↔GPU Round-Trip) & Detailed Accuracy

| Device | `B` | FP64 `numpy` (ms) | FP64 `numpy` dev/s | FP64 `numpy` Speedup | FP64 mean \|ΔT\| | FP64 nonfin | FP32 `numpy` (ms) | FP32 `numpy` dev/s | FP32 `numpy` Speedup | FP32 mean \|ΔT\| | FP32 nonfin | Chunk (64/32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qpc` | 256 | 106.86 | 2,396 | 412× | 2.97e-13 | 0 | 138.34 | 1,851 | 318× | 7.30e-07 | 0 | None/None |
| `rtd` | 512 | 8.22 | 62,261 | 1,945× | 6.11e-14 | 0 | 15.95 | 32,109 | 1,003× | 3.54e-06 | 0 | 1659/3318 |
| `ab_ring` | 512 | 11.91 | 42,989 | 1,020× | 3.42e-14 | 0 | 55.28 | 9,262 | 220× | 3.76e-06 | 0 | 1075/2150 |
| `graphene` | 512 | 15.16 | 33,773 | 1,353× | 4.17e-14 | 0 | 40.37 | 12,683 | 508× | 9.84e-06 | 0 | 1010/2021 |
| `hall6` | 128 | 63.54 | 2,015 | 337× | 4.39e-13 | 0 | 284.92 | 449 | 75× | 2.80e-05 | 0 | 139/279 |
| `rashba_spin` | 256 | 53.98 | 4,742 | 471× | 3.53e-13 | 0 | 54.52 | 4,696 | 466× | 4.50e-05 | 0 | 206/413 |
| `majorana_1d` | 512 | 5.29 | 96,737 | 3,129× | 6.90e-16 | 0 | 5.59 | 91,546 | 2,961× | 1.17e-06 | 0 | 7013/14027 |
| `planar_jj` | 128 | 38.99 | 3,283 | 392× | 9.29e-13 | 0 | 26.52 | 4,827 | 576× | 1.43e-06 | 0 | 169/338 |
| `majorana_3d` | 64 | 63.43 | 1,009 | 184× | 1.76e-14 | 0 | 36.95 | 1,732 | 316× | 2.80e-07 | 0 | 86/172 |
