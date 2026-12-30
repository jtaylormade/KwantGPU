# `Scan.batch_devices` Benchmark — 9 `large`-Preset Devices (RTX A6000)

- **GPU**: Tesla V100-SXM2-32GB (31.73 GiB VRAM, CC 7.0)
- **Host**: gpu-a5-1.zaratan.umd.edu | CPU: x86_64 (40 cores)
- **Stack**: Python 3.12.16, NumPy 1.26.4, SciPy 1.17.1, CuPy 13.6.0, Kwant 1.5.0
- **Timestamp (UTC)**: 2026-12-21T02:11:12Z
- **Setup**: midpoint `(energy, params)`, `lead_groups == 1`, Gaussian onsite disorder `(B, N_sites)` (`matrix_term=TAU_Z` for BdG 4-orbital devices `majorana_1d`, `planar_jj`, `majorana_3d`). Warm median of `repeats` runs after 2 warmups. `out="cupy"` uses GPU-resident inputs & outputs; `out="numpy"` includes host↔device transfer. Accuracy checked against freshly built stock Kwant 1.5 systems on `n_check` disordered devices.

| Device | Sites/Orbs | `B` | Layout | Stock Kwant (ms/dev) | Stock Full Batch (s) | FP64 `cupy` (ms) | FP64 dev/s | FP64 Speedup | FP64 max \|ΔT\| | FP32 `cupy` (ms) | FP32 dev/s | FP32 Speedup | FP32/64 | FP32 max \|ΔT\| |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qpc` | 8192/8192 | 256 | `diag_1d(3)` | 191.30 | 48.97 | 188.31 | 1,359 | 260× | 1.49e-12 | 231.90 | 1,104 | 211× | 0.81× | 1.74e-05 |
| `rtd` | 1280/1280 | 512 | `diag_1d(3)` | 32.61 | 16.70 | 9.26 | 55,298 | 1,803× | 2.32e-13 | 16.11 | 31,781 | 1,036× | 0.57× | 1.52e-05 |
| `ab_ring` | 956/956 | 512 | `dense(96)` | 24.28 | 12.43 | 20.30 | 25,217 | 612× | 1.67e-13 | 95.46 | 5,363 | 130× | 0.21× | 1.49e-05 |
| `graphene` | 1502/1502 | 512 | `dense(3)` | 43.86 | 22.46 | 20.05 | 25,535 | 1,120× | 1.84e-13 | 42.35 | 12,090 | 530× | 0.47× | 4.56e-05 |
| `hall6` | 5760/5760 | 128 | `btri_side` | 182.59 | 23.37 | 97.71 | 1,310 | 239× | 2.12e-11 | 321.66 | 398 | 73× | 0.30× | 5.34e-04 |
| `rashba_spin` | 1536/3072 | 256 | `diag_packed(2)` | 108.30 | 27.73 | 81.48 | 3,142 | 340× | 3.00e-12 | 74.24 | 3,448 | 373× | 1.10× | 3.79e-04 |
| `majorana_1d` | 300/1200 | 512 | `dense(8)` | 33.37 | 17.09 | 6.80 | 75,242 | 2,511× | 1.49e-13 | 6.92 | 73,962 | 2,468× | 0.98× | 4.13e-05 |
| `planar_jj` | 680/2720 | 128 | `diag_packed(2)` | 130.99 | 16.77 | 67.13 | 1,907 | 250× | 2.80e-12 | 35.76 | 3,579 | 469× | 1.88× | 8.15e-06 |
| `majorana_3d` | 1000/4000 | 64 | `dense(3)` | 193.61 | 12.39 | 100.86 | 635 | 123× | 8.75e-14 | 49.17 | 1,302 | 252× | 2.05× | 1.79e-06 |

## `out="numpy"` (Host↔GPU Round-Trip) & Detailed Accuracy

| Device | `B` | FP64 `numpy` (ms) | FP64 `numpy` dev/s | FP64 `numpy` Speedup | FP64 mean \|ΔT\| | FP64 nonfin | FP32 `numpy` (ms) | FP32 `numpy` dev/s | FP32 `numpy` Speedup | FP32 mean \|ΔT\| | FP32 nonfin | Chunk (64/32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qpc` | 256 | 192.95 | 1,327 | 254× | 3.21e-13 | 0 | 234.38 | 1,092 | 209× | 2.17e-06 | 0 | None/None |
| `rtd` | 512 | 10.18 | 50,278 | 1,640× | 5.01e-14 | 0 | 16.56 | 30,916 | 1,008× | 3.54e-06 | 0 | 1659/3318 |
| `ab_ring` | 512 | 19.87 | 25,768 | 626× | 2.94e-14 | 0 | 96.10 | 5,328 | 129× | 3.76e-06 | 0 | 1075/2150 |
| `graphene` | 512 | 21.29 | 24,054 | 1,055× | 5.24e-14 | 0 | 43.24 | 11,841 | 519× | 9.84e-06 | 0 | 1010/2021 |
| `hall6` | 128 | 98.96 | 1,294 | 236× | 5.80e-13 | 0 | 323.19 | 396 | 72× | 2.80e-05 | 0 | 139/279 |
| `rashba_spin` | 256 | 82.04 | 3,120 | 338× | 3.45e-13 | 0 | 74.71 | 3,426 | 371× | 4.50e-05 | 0 | 206/413 |
| `majorana_1d` | 512 | 7.12 | 71,878 | 2,399× | 3.01e-15 | 0 | 7.06 | 72,551 | 2,421× | 1.18e-06 | 0 | 7013/14027 |
| `planar_jj` | 128 | 65.34 | 1,959 | 257× | 7.81e-13 | 0 | 35.91 | 3,564 | 467× | 1.44e-06 | 0 | 169/338 |
| `majorana_3d` | 64 | 101.03 | 633 | 123× | 1.02e-14 | 0 | 49.26 | 1,299 | 252× | 2.80e-07 | 0 | 86/172 |
