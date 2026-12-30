# `Scan.batch_devices` Benchmark — 9 `large`-Preset Devices (RTX A6000)

- **GPU**: NVIDIA H100 80GB HBM3 (79.19 GiB VRAM, CC 9.0)
- **Host**: gpu-a6-4.zaratan.umd.edu | CPU: x86_64 (96 cores)
- **Stack**: Python 3.12.16, NumPy 1.26.4, SciPy 1.17.1, CuPy 13.6.0, Kwant 1.5.0
- **Timestamp (UTC)**: 2026-12-20T08:56:33Z
- **Setup**: midpoint `(energy, params)`, `lead_groups == 1`, Gaussian onsite disorder `(B, N_sites)` (`matrix_term=TAU_Z` for BdG 4-orbital devices `majorana_1d`, `planar_jj`, `majorana_3d`). Warm median of `repeats` runs after 2 warmups. `out="cupy"` uses GPU-resident inputs & outputs; `out="numpy"` includes host↔device transfer. Accuracy checked against freshly built stock Kwant 1.5 systems on `n_check` disordered devices.

| Device | Sites/Orbs | `B` | Layout | Stock Kwant (ms/dev) | Stock Full Batch (s) | FP64 `cupy` (ms) | FP64 dev/s | FP64 Speedup | FP64 max \|ΔT\| | FP32 `cupy` (ms) | FP32 dev/s | FP32 Speedup | FP32/64 | FP32 max \|ΔT\| |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qpc` | 8192/8192 | 256 | `diag_1d(3)` | 131.63 | 33.70 | 53.74 | 4,764 | 627× | 1.48e-12 | 72.66 | 3,523 | 464× | 0.74× | 1.70e-05 |
| `rtd` | 1280/1280 | 512 | `diag_1d(3)` | 22.67 | 11.61 | 4.10 | 124,822 | 2,829× | 2.32e-13 | 9.49 | 53,975 | 1,223× | 0.43× | 1.52e-05 |
| `ab_ring` | 956/956 | 512 | `dense(96)` | 17.21 | 8.81 | 6.08 | 84,167 | 1,449× | 1.67e-13 | 42.78 | 11,969 | 206× | 0.14× | 1.49e-05 |
| `graphene` | 1502/1502 | 512 | `dense(3)` | 30.19 | 15.46 | 6.65 | 77,028 | 2,326× | 1.84e-13 | 25.71 | 19,918 | 601× | 0.26× | 4.56e-05 |
| `hall6` | 5760/5760 | 128 | `btri_side` | 122.66 | 15.70 | 35.14 | 3,643 | 447× | 2.13e-11 | 172.17 | 743 | 91× | 0.20× | 1.70e-04 |
| `rashba_spin` | 1536/3072 | 256 | `diag_packed(2)` | 73.50 | 18.82 | 29.28 | 8,743 | 643× | 1.23e-12 | 31.23 | 8,197 | 602× | 0.94× | 2.38e-04 |
| `majorana_1d` | 300/1200 | 512 | `dense(8)` | 23.01 | 11.78 | 2.86 | 179,132 | 4,122× | 1.49e-13 | 2.78 | 184,127 | 4,236× | 1.03× | 4.13e-05 |
| `planar_jj` | 680/2720 | 128 | `diag_packed(2)` | 90.18 | 11.54 | 21.11 | 6,064 | 547× | 4.05e-12 | 15.48 | 8,269 | 746× | 1.36× | 1.14e-05 |
| `majorana_3d` | 1000/4000 | 64 | `dense(3)` | 135.64 | 8.68 | 32.50 | 1,969 | 267× | 7.99e-14 | 19.98 | 3,203 | 434× | 1.63× | 1.21e-06 |

## `out="numpy"` (Host↔GPU Round-Trip) & Detailed Accuracy

| Device | `B` | FP64 `numpy` (ms) | FP64 `numpy` dev/s | FP64 `numpy` Speedup | FP64 mean \|ΔT\| | FP64 nonfin | FP32 `numpy` (ms) | FP32 `numpy` dev/s | FP32 `numpy` Speedup | FP32 mean \|ΔT\| | FP32 nonfin | Chunk (64/32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qpc` | 256 | 55.15 | 4,642 | 611× | 3.21e-13 | 0 | 73.28 | 3,493 | 460× | 2.15e-06 | 0 | None/None |
| `rtd` | 512 | 4.57 | 112,072 | 2,540× | 4.99e-14 | 0 | 9.77 | 52,431 | 1,188× | 3.54e-06 | 0 | 1659/3318 |
| `ab_ring` | 512 | 6.83 | 74,954 | 1,290× | 2.94e-14 | 0 | 43.13 | 11,871 | 204× | 3.76e-06 | 0 | 1075/2150 |
| `graphene` | 512 | 7.17 | 71,413 | 2,156× | 5.25e-14 | 0 | 25.41 | 20,146 | 608× | 9.84e-06 | 0 | 1010/2021 |
| `hall6` | 128 | 35.66 | 3,590 | 440× | 5.81e-13 | 0 | 173.16 | 739 | 91× | 9.02e-06 | 0 | 139/279 |
| `rashba_spin` | 256 | 29.68 | 8,624 | 634× | 2.93e-13 | 0 | 31.46 | 8,137 | 598× | 3.91e-05 | 0 | 206/413 |
| `majorana_1d` | 512 | 3.08 | 166,299 | 3,826× | 3.01e-15 | 0 | 2.92 | 175,512 | 4,038× | 1.18e-06 | 0 | 7013/14027 |
| `planar_jj` | 128 | 21.24 | 6,028 | 544× | 1.34e-12 | 0 | 15.57 | 8,220 | 741× | 1.54e-06 | 0 | 169/338 |
| `majorana_3d` | 64 | 32.64 | 1,961 | 266× | 9.68e-15 | 0 | 20.09 | 3,185 | 432× | 2.19e-07 | 0 | 86/172 |
