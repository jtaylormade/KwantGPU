# `Scan.batch_devices` Benchmark — 9 `large`-Preset Devices (RTX A6000)

- **GPU**: NVIDIA H100 80GB HBM3 (79.19 GiB VRAM, CC 9.0)
- **Host**: gpu-a6-2.zaratan.umd.edu | CPU: x86_64 (96 cores)
- **Stack**: Python 3.12.16, NumPy 1.26.4, SciPy 1.17.1, CuPy 13.6.0, Kwant 1.5.0
- **Timestamp (UTC)**: 2026-12-19T21:33:43Z
- **Setup**: midpoint `(energy, params)`, `lead_groups == 1`, Gaussian onsite disorder `(B, N_sites)` (`matrix_term=TAU_Z` for BdG 4-orbital devices `majorana_1d`, `planar_jj`, `majorana_3d`). Warm median of `repeats` runs after 2 warmups. `out="cupy"` uses GPU-resident inputs & outputs; `out="numpy"` includes host↔device transfer. Accuracy checked against freshly built stock Kwant 1.5 systems on `n_check` disordered devices.

| Device | Sites/Orbs | `B` | Layout | Stock Kwant (ms/dev) | Stock Full Batch (s) | FP64 `cupy` (ms) | FP64 dev/s | FP64 Speedup | FP64 max \|ΔT\| | FP32 `cupy` (ms) | FP32 dev/s | FP32 Speedup | FP32/64 | FP32 max \|ΔT\| |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qpc` | 8192/8192 | 256 | `diag_1d(3)` | 132.37 | 33.89 | 72.93 | 3,510 | 465× | 1.49e-12 | 31.68 | 8,080 | 1,070× | 2.30× | 1.84e-05 |
| `rtd` | 1280/1280 | 512 | `diag_1d(3)` | 23.00 | 11.78 | 4.25 | 120,536 | 2,772× | 2.32e-13 | 3.78 | 135,292 | 3,112× | 1.12× | 1.52e-05 |
| `ab_ring` | 956/956 | 512 | `dense(96)` | 17.35 | 8.88 | 6.10 | 84,000 | 1,458× | 1.67e-13 | 5.45 | 93,922 | 1,630× | 1.12× | 4.08e-04 |
| `graphene` | 1502/1502 | 512 | `dense(3)` | 29.90 | 15.31 | 6.69 | 76,552 | 2,289× | 1.84e-13 | 8.65 | 59,199 | 1,770× | 0.77× | 4.56e-05 |
| `hall6` | 5760/5760 | 128 | `btri_side` | 122.86 | 15.73 | 35.60 | 3,596 | 442× | 2.13e-11 | 25.66 | 4,988 | 613× | 1.39× | 1.19e-02 |
| `rashba_spin` | 1536/3072 | 256 | `diag_packed(2)` | 73.11 | 18.72 | 29.59 | 8,652 | 633× | 1.23e-12 | 17.14 | 14,934 | 1,092× | 1.73× | 9.02e-04 |
| `majorana_1d` | 300/1200 | 512 | `dense(8)` | 22.24 | 11.38 | 2.83 | 180,724 | 4,018× | 1.49e-13 | 2.77 | 184,506 | 4,103× | 1.02× | 4.13e-05 |
| `planar_jj` | 680/2720 | 128 | `diag_packed(2)` | 89.67 | 11.48 | 21.25 | 6,024 | 540× | 4.05e-12 | 15.37 | 8,329 | 747× | 1.38× | 1.14e-05 |
| `majorana_3d` | 1000/4000 | 64 | `dense(3)` | 135.42 | 8.67 | 32.77 | 1,953 | 264× | 7.99e-14 | 20.03 | 3,195 | 433× | 1.64× | 1.21e-06 |

## `out="numpy"` (Host↔GPU Round-Trip) & Detailed Accuracy

| Device | `B` | FP64 `numpy` (ms) | FP64 `numpy` dev/s | FP64 `numpy` Speedup | FP64 mean \|ΔT\| | FP64 nonfin | FP32 `numpy` (ms) | FP32 `numpy` dev/s | FP32 `numpy` Speedup | FP32 mean \|ΔT\| | FP32 nonfin | Chunk (64/32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qpc` | 256 | 74.30 | 3,446 | 456× | 3.18e-13 | 0 | 32.41 | 7,900 | 1,046× | 1.15e-05 | 0 | 64/129 |
| `rtd` | 512 | 4.77 | 107,250 | 2,467× | 4.99e-14 | 0 | 4.17 | 122,719 | 2,822× | 3.54e-06 | 0 | 1659/3318 |
| `ab_ring` | 512 | 6.47 | 79,121 | 1,373× | 2.94e-14 | 0 | 5.73 | 89,430 | 1,552× | 3.14e-05 | 0 | 1075/2150 |
| `graphene` | 512 | 7.19 | 71,179 | 2,128× | 5.25e-14 | 0 | 8.98 | 57,009 | 1,704× | 9.84e-06 | 0 | 1010/2021 |
| `hall6` | 128 | 36.18 | 3,538 | 435× | 5.81e-13 | 0 | 26.00 | 4,924 | 605× | 2.90e-04 | 0 | 139/279 |
| `rashba_spin` | 256 | 29.86 | 8,572 | 627× | 2.93e-13 | 0 | 17.35 | 14,755 | 1,079× | 1.04e-04 | 0 | 206/413 |
| `majorana_1d` | 512 | 3.07 | 166,870 | 3,710× | 3.01e-15 | 0 | 2.92 | 175,451 | 3,901× | 1.18e-06 | 0 | 7013/14027 |
| `planar_jj` | 128 | 21.41 | 5,978 | 536× | 1.34e-12 | 0 | 15.45 | 8,284 | 743× | 1.54e-06 | 0 | 169/338 |
| `majorana_3d` | 64 | 32.84 | 1,949 | 264× | 9.68e-15 | 0 | 20.10 | 3,184 | 431× | 2.19e-07 | 0 | 86/172 |
