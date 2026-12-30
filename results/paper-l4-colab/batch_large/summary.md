# `Scan.batch_devices` Benchmark — 9 `large`-Preset Devices (RTX A6000)

- **GPU**: NVIDIA L4 (22.03 GiB VRAM, CC 8.9)
- **Host**: da12293d5249 | CPU: x86_64 (12 cores)
- **Stack**: Python 3.12.3, NumPy 1.26.4, SciPy 1.14.1, CuPy 13.6.0, Kwant 1.5.0
- **Timestamp (UTC)**: 2026-12-20T22:07:08Z
- **Setup**: midpoint `(energy, params)`, `lead_groups == 1`, Gaussian onsite disorder `(B, N_sites)` (`matrix_term=TAU_Z` for BdG 4-orbital devices `majorana_1d`, `planar_jj`, `majorana_3d`). Warm median of `repeats` runs after 2 warmups. `out="cupy"` uses GPU-resident inputs & outputs; `out="numpy"` includes host↔device transfer. Accuracy checked against freshly built stock Kwant 1.5 systems on `n_check` disordered devices.

| Device | Sites/Orbs | `B` | Layout | Stock Kwant (ms/dev) | Stock Full Batch (s) | FP64 `cupy` (ms) | FP64 dev/s | FP64 Speedup | FP64 max \|ΔT\| | FP32 `cupy` (ms) | FP32 dev/s | FP32 Speedup | FP32/64 | FP32 max \|ΔT\| |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qpc` | 8192/8192 | 256 | `diag_1d(3)` | 166.91 | 42.73 | 831.10 | 308 | 51× | 6.37e-11 | 753.30 | 340 | 57× | 1.10× | 5.93e-06 |
| `rtd` | 1280/1280 | 512 | `diag_1d(3)` | 32.81 | 16.80 | 27.48 | 18,630 | 611× | 1.45e-13 | 23.04 | 22,225 | 729× | 1.19× | 1.52e-05 |
| `ab_ring` | 956/956 | 512 | `dense(96)` | 26.43 | 13.53 | 63.14 | 8,109 | 214× | 2.44e-13 | 88.15 | 5,808 | 154× | 0.72× | 1.49e-05 |
| `graphene` | 1502/1502 | 512 | `dense(3)` | 40.06 | 20.51 | 69.15 | 7,404 | 297× | 1.21e-13 | 57.92 | 8,840 | 354× | 1.19× | 4.56e-05 |
| `hall6` | 5760/5760 | 128 | `btri_side` | 181.23 | 23.20 | 435.38 | 294 | 53× | 1.21e-11 | 528.37 | 242 | 44× | 0.82× | 5.34e-04 |
| `rashba_spin` | 1536/3072 | 256 | `diag_packed(2)` | 97.25 | 24.90 | 315.93 | 810 | 79× | 2.24e-12 | 137.98 | 1,855 | 180× | 2.29× | 3.79e-04 |
| `majorana_1d` | 300/1200 | 512 | `dense(8)` | 33.06 | 16.93 | 9.65 | 53,050 | 1,754× | 6.00e-14 | 6.62 | 77,363 | 2,557× | 1.46× | 4.06e-05 |
| `planar_jj` | 680/2720 | 128 | `diag_packed(2)` | 129.77 | 16.61 | 288.12 | 444 | 58× | 4.59e-12 | 45.76 | 2,797 | 363× | 6.30× | 8.15e-06 |
| `majorana_3d` | 1000/4000 | 64 | `dense(3)` | 213.13 | 13.64 | 603.68 | 106 | 23× | 7.42e-14 | 83.14 | 770 | 164× | 7.26× | 1.79e-06 |

## `out="numpy"` (Host↔GPU Round-Trip) & Detailed Accuracy

| Device | `B` | FP64 `numpy` (ms) | FP64 `numpy` dev/s | FP64 `numpy` Speedup | FP64 mean \|ΔT\| | FP64 nonfin | FP32 `numpy` (ms) | FP32 `numpy` dev/s | FP32 `numpy` Speedup | FP32 mean \|ΔT\| | FP32 nonfin | Chunk (64/32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qpc` | 256 | 835.27 | 306 | 51× | 6.18e-12 | 0 | 756.51 | 338 | 56× | 7.30e-07 | 0 | None/None |
| `rtd` | 512 | 28.70 | 17,837 | 585× | 2.55e-14 | 0 | 22.40 | 22,856 | 750× | 3.54e-06 | 0 | 1659/3318 |
| `ab_ring` | 512 | 64.44 | 7,945 | 210× | 3.64e-14 | 0 | 89.25 | 5,737 | 152× | 3.76e-06 | 0 | 1075/2150 |
| `graphene` | 512 | 71.28 | 7,183 | 288× | 3.65e-14 | 0 | 58.39 | 8,769 | 351× | 9.84e-06 | 0 | 1010/2021 |
| `hall6` | 128 | 437.01 | 293 | 53× | 4.29e-13 | 0 | 529.85 | 242 | 44× | 2.80e-05 | 0 | 139/279 |
| `rashba_spin` | 256 | 316.94 | 808 | 79× | 2.74e-13 | 0 | 137.65 | 1,860 | 181× | 4.50e-05 | 0 | 206/413 |
| `majorana_1d` | 512 | 9.93 | 51,580 | 1,705× | 2.26e-15 | 0 | 6.71 | 76,334 | 2,523× | 1.15e-06 | 0 | 7013/14027 |
| `planar_jj` | 128 | 288.66 | 443 | 58× | 9.39e-13 | 0 | 46.79 | 2,736 | 355× | 1.43e-06 | 0 | 169/338 |
| `majorana_3d` | 64 | 603.79 | 106 | 23× | 9.26e-15 | 0 | 83.67 | 765 | 163× | 2.80e-07 | 0 | 86/172 |
