# `Scan.batch_devices` Benchmark — 9 `large`-Preset Devices (RTX A6000)

- **GPU**: NVIDIA RTX A6000 (47.39 GiB VRAM, CC 8.6)
- **Host**: PHYSLDREN0033091 | CPU: x86_64 (128 cores)
- **Stack**: Python 3.11.18, NumPy 1.26.4, SciPy 1.17.1, CuPy 13.6.0, Kwant 1.5.0
- **Timestamp (UTC)**: 2026-12-21T02:07:09Z
- **Setup**: midpoint `(energy, params)`, `lead_groups == 1`, Gaussian onsite disorder `(B, N_sites)` (`matrix_term=TAU_Z` for BdG 4-orbital devices `majorana_1d`, `planar_jj`, `majorana_3d`). Warm median of `repeats` runs after 2 warmups. `out="cupy"` uses GPU-resident inputs & outputs; `out="numpy"` includes host↔device transfer. Accuracy checked against freshly built stock Kwant 1.5 systems on `n_check` disordered devices.

| Device | Sites/Orbs | `B` | Layout | Stock Kwant (ms/dev) | Stock Full Batch (s) | FP64 `cupy` (ms) | FP64 dev/s | FP64 Speedup | FP64 max \|ΔT\| | FP32 `cupy` (ms) | FP32 dev/s | FP32 Speedup | FP32/64 | FP32 max \|ΔT\| |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qpc` | 8192/8192 | 256 | `diag_1d(3)` | 122.15 | 31.27 | 474.61 | 539 | 66× | 6.84e-13 | 401.70 | 637 | 78× | 1.18× | 6.33e-08 |
| `rtd` | 1280/1280 | 512 | `diag_1d(3)` | 20.72 | 10.61 | 20.07 | 25,505 | 528× | 1.59e-13 | 11.50 | 44,535 | 923× | 1.75× | 1.52e-05 |
| `ab_ring` | 956/956 | 512 | `dense(96)` | 15.39 | 7.88 | 46.61 | 10,984 | 169× | 1.84e-14 | 38.75 | 13,212 | 203× | 1.20× | 6.30e-06 |
| `graphene` | 1502/1502 | 512 | `dense(3)` | 26.53 | 13.59 | 50.65 | 10,109 | 268× | 1.04e-13 | 30.92 | 16,560 | 439× | 1.64× | 9.14e-06 |
| `hall6` | 5760/5760 | 128 | `btri_side` | 112.00 | 14.34 | 299.87 | 427 | 48× | 1.19e-12 | 324.96 | 394 | 44× | 0.92× | 5.34e-04 |
| `rashba_spin` | 1536/3072 | 256 | `diag_packed(2)` | 69.19 | 17.71 | 235.12 | 1,089 | 75× | 6.84e-13 | 84.26 | 3,038 | 210× | 2.79× | 9.43e-05 |
| `majorana_1d` | 300/1200 | 512 | `dense(8)` | 21.06 | 10.78 | 6.90 | 74,163 | 1,562× | 1.15e-14 | 5.13 | 99,801 | 2,102× | 1.35× | 7.50e-06 |
| `planar_jj` | 680/2720 | 128 | `diag_packed(2)` | 80.09 | 10.25 | 163.04 | 785 | 63× | 8.54e-13 | 28.18 | 4,541 | 364× | 5.78× | 4.40e-06 |
| `majorana_3d` | 1000/4000 | 64 | `dense(3)` | 123.80 | 7.92 | 238.99 | 268 | 33× | 2.79e-13 | 43.16 | 1,483 | 184× | 5.54× | 1.79e-06 |

## `out="numpy"` (Host↔GPU Round-Trip) & Detailed Accuracy

| Device | `B` | FP64 `numpy` (ms) | FP64 `numpy` dev/s | FP64 `numpy` Speedup | FP64 mean \|ΔT\| | FP64 nonfin | FP32 `numpy` (ms) | FP32 `numpy` dev/s | FP32 `numpy` Speedup | FP32 mean \|ΔT\| | FP32 nonfin | Chunk (64/32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qpc` | 256 | 473.90 | 540 | 66× | 3.33e-13 | 0 | 402.72 | 636 | 78× | 5.63e-08 | 0 | None/None |
| `rtd` | 512 | 20.60 | 24,857 | 515× | 3.61e-14 | 0 | 11.71 | 43,721 | 906× | 5.17e-06 | 0 | 1659/3318 |
| `ab_ring` | 512 | 45.88 | 11,158 | 172× | 7.11e-15 | 0 | 39.02 | 13,121 | 202× | 3.40e-06 | 0 | 1075/2150 |
| `graphene` | 512 | 50.17 | 10,205 | 271× | 3.59e-14 | 0 | 30.91 | 16,563 | 439× | 4.97e-06 | 0 | 1010/2021 |
| `hall6` | 128 | 300.67 | 426 | 48× | 7.77e-14 | 0 | 325.78 | 393 | 44× | 5.07e-05 | 0 | 139/279 |
| `rashba_spin` | 256 | 234.32 | 1,093 | 76× | 1.64e-13 | 0 | 84.28 | 3,037 | 210× | 2.81e-05 | 0 | 206/413 |
| `majorana_1d` | 512 | 6.98 | 73,330 | 1,544× | 8.11e-16 | 0 | 5.19 | 98,703 | 2,079× | 1.36e-06 | 0 | 7013/14027 |
| `planar_jj` | 128 | 163.05 | 785 | 63× | 3.11e-13 | 0 | 28.30 | 4,524 | 362× | 1.20e-06 | 0 | 169/338 |
| `majorana_3d` | 64 | 239.10 | 268 | 33× | 2.97e-14 | 0 | 43.25 | 1,480 | 183× | 3.29e-07 | 0 | 86/172 |
