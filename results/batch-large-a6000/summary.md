# `Scan.batch_devices` Benchmark — 9 `large`-Preset Devices (RTX A6000)

- **GPU**: NVIDIA RTX A6000 (47.39 GiB VRAM, CC 8.6)
- **Host**: PHYSLDREN0033091 | CPU: x86_64 (128 cores)
- **Stack**: Python 3.11.18, NumPy 1.26.4, SciPy 1.17.1, CuPy 13.6.0, Kwant 1.5.0
- **Timestamp (UTC)**: 2026-12-19T20:52:56Z
- **Setup**: midpoint `(energy, params)`, `lead_groups == 1`, Gaussian onsite disorder `(B, N_sites)` (`matrix_term=TAU_Z` for BdG 4-orbital devices `majorana_1d`, `planar_jj`, `majorana_3d`). Warm median of `repeats` runs after 2 warmups. `out="cupy"` uses GPU-resident inputs & outputs; `out="numpy"` includes host↔device transfer. Accuracy checked against freshly built stock Kwant 1.5 systems on `n_check` disordered devices.

| Device | Sites/Orbs | `B` | Layout | Stock Kwant (ms/dev) | Stock Full Batch (s) | FP64 `cupy` (ms) | FP64 dev/s | FP64 Speedup | FP64 max \|ΔT\| | FP32 `cupy` (ms) | FP32 dev/s | FP32 Speedup | FP32/64 | FP32 max \|ΔT\| |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qpc` | 8192/8192 | 256 | `diag_1d(3)` | 147.83 | 37.84 | 666.64 | 384 | 57× | 1.65e-12 | 72.34 | 3,539 | 523× | 9.21× | 1.84e-05 |
| `rtd` | 1280/1280 | 512 | `diag_1d(3)` | 22.95 | 11.75 | 20.20 | 25,347 | 582× | 3.36e-13 | 5.24 | 97,675 | 2,242× | 3.85× | 1.52e-05 |
| `ab_ring` | 956/956 | 512 | `dense(96)` | 17.07 | 8.74 | 46.74 | 10,953 | 187× | 2.33e-13 | 8.88 | 57,667 | 984× | 5.26× | 4.08e-04 |
| `graphene` | 1502/1502 | 512 | `dense(3)` | 29.67 | 15.19 | 52.56 | 9,741 | 289× | 1.28e-13 | 12.79 | 40,046 | 1,188× | 4.11× | 4.56e-05 |
| `hall6` | 5760/5760 | 128 | `btri_side` | 133.48 | 17.09 | 304.70 | 420 | 56× | 1.20e-11 | 51.43 | 2,489 | 332× | 5.92× | 1.12e-02 |
| `rashba_spin` | 1536/3072 | 256 | `diag_packed(2)` | 86.58 | 22.16 | 224.64 | 1,140 | 99× | 2.47e-12 | 38.64 | 6,625 | 574× | 5.81× | 1.04e-03 |
| `majorana_1d` | 300/1200 | 512 | `dense(8)` | 30.08 | 15.40 | 8.31 | 61,598 | 1,853× | 1.62e-14 | 5.91 | 86,675 | 2,607× | 1.41× | 4.11e-05 |
| `planar_jj` | 680/2720 | 128 | `diag_packed(2)` | 112.26 | 14.37 | 204.32 | 626 | 70× | 3.72e-12 | 31.29 | 4,091 | 459× | 6.53× | 8.15e-06 |
| `majorana_3d` | 1000/4000 | 64 | `dense(3)` | 165.90 | 10.62 | 400.67 | 160 | 26× | 1.19e-13 | 45.94 | 1,393 | 231× | 8.72× | 1.79e-06 |

## `out="numpy"` (Host↔GPU Round-Trip) & Detailed Accuracy

| Device | `B` | FP64 `numpy` (ms) | FP64 `numpy` dev/s | FP64 `numpy` Speedup | FP64 mean \|ΔT\| | FP64 nonfin | FP32 `numpy` (ms) | FP32 `numpy` dev/s | FP32 `numpy` Speedup | FP32 mean \|ΔT\| | FP32 nonfin | Chunk (64/32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qpc` | 256 | 667.30 | 384 | 57× | 3.22e-13 | 0 | 73.21 | 3,497 | 517× | 1.16e-05 | 0 | 64/129 |
| `rtd` | 512 | 20.74 | 24,686 | 567× | 5.56e-14 | 0 | 5.46 | 93,817 | 2,153× | 3.54e-06 | 0 | 1659/3318 |
| `ab_ring` | 512 | 45.78 | 11,183 | 191× | 3.92e-14 | 0 | 9.05 | 56,560 | 966× | 3.14e-05 | 0 | 1075/2150 |
| `graphene` | 512 | 51.04 | 10,032 | 298× | 3.69e-14 | 0 | 13.25 | 38,648 | 1,147× | 9.84e-06 | 0 | 1010/2021 |
| `hall6` | 128 | 305.65 | 419 | 56× | 4.32e-13 | 0 | 51.72 | 2,475 | 330× | 2.63e-04 | 0 | 139/279 |
| `rashba_spin` | 256 | 224.43 | 1,141 | 99× | 3.22e-13 | 0 | 37.63 | 6,803 | 589× | 1.39e-04 | 0 | 206/413 |
| `majorana_1d` | 512 | 8.45 | 60,604 | 1,823× | 7.17e-16 | 0 | 6.53 | 78,439 | 2,359× | 1.17e-06 | 0 | 7013/14027 |
| `planar_jj` | 128 | 204.44 | 626 | 70× | 9.34e-13 | 0 | 31.41 | 4,075 | 457× | 1.43e-06 | 0 | 169/338 |
| `majorana_3d` | 64 | 400.58 | 160 | 27× | 1.11e-14 | 0 | 46.09 | 1,389 | 230× | 2.80e-07 | 0 | 86/172 |
