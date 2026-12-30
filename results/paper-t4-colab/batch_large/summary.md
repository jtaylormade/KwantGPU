# `Scan.batch_devices` Benchmark — 9 `large`-Preset Devices (RTX A6000)

- **GPU**: Tesla T4 (14.56 GiB VRAM, CC 7.5)
- **Host**: eb602a429c18 | CPU: x86_64 (2 cores)
- **Stack**: Python 3.12.3, NumPy 1.26.4, SciPy 1.14.1, CuPy 13.6.0, Kwant 1.5.0
- **Timestamp (UTC)**: 2026-12-20T23:09:32Z
- **Setup**: midpoint `(energy, params)`, `lead_groups == 1`, Gaussian onsite disorder `(B, N_sites)` (`matrix_term=TAU_Z` for BdG 4-orbital devices `majorana_1d`, `planar_jj`, `majorana_3d`). Warm median of `repeats` runs after 2 warmups. `out="cupy"` uses GPU-resident inputs & outputs; `out="numpy"` includes host↔device transfer. Accuracy checked against freshly built stock Kwant 1.5 systems on `n_check` disordered devices.

| Device | Sites/Orbs | `B` | Layout | Stock Kwant (ms/dev) | Stock Full Batch (s) | FP64 `cupy` (ms) | FP64 dev/s | FP64 Speedup | FP64 max \|ΔT\| | FP32 `cupy` (ms) | FP32 dev/s | FP32 Speedup | FP32/64 | FP32 max \|ΔT\| |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qpc` | 8192/8192 | 256 | `diag_1d(3)` | 204.46 | 52.34 | 1313.60 | 195 | 40× | 6.83e-11 | 1123.16 | 228 | 47× | 1.17× | 1.74e-05 |
| `rtd` | 1280/1280 | 512 | `diag_1d(3)` | 36.02 | 18.44 | 52.86 | 9,687 | 349× | 3.38e-14 | 36.04 | 14,207 | 512× | 1.47× | 1.52e-05 |
| `ab_ring` | 956/956 | 512 | `dense(96)` | 25.90 | 13.26 | 115.18 | 4,445 | 115× | 1.60e-13 | 175.65 | 2,915 | 76× | 0.66× | 1.49e-05 |
| `graphene` | 1502/1502 | 512 | `dense(3)` | 41.43 | 21.21 | 125.93 | 4,066 | 168× | 2.06e-13 | 79.64 | 6,429 | 266× | 1.58× | 4.56e-05 |
| `hall6` | 5760/5760 | 128 | `btri_side` | 264.81 | 33.90 | 815.41 | 157 | 42× | 2.13e-11 | 747.45 | 171 | 45× | 1.09× | 5.34e-04 |
| `rashba_spin` | 1536/3072 | 256 | `diag_packed(2)` | 121.08 | 31.00 | 601.56 | 426 | 52× | 4.19e-10 | 245.56 | 1,043 | 126× | 2.45× | 3.79e-04 |
| `majorana_1d` | 300/1200 | 512 | `dense(8)` | 34.50 | 17.66 | 28.80 | 17,780 | 613× | 6.93e-14 | 20.24 | 25,294 | 873× | 1.42× | 4.08e-05 |
| `planar_jj` | 680/2720 | 128 | `diag_packed(2)` | 136.25 | 17.44 | 547.18 | 234 | 32× | 6.04e-12 | 88.40 | 1,448 | 197× | 6.19× | 8.15e-06 |
| `majorana_3d` | 1000/4000 | 64 | `dense(3)` | 363.24 | 23.25 | 986.63 | 65 | 24× | 8.48e-14 | 156.85 | 408 | 148× | 6.29× | 1.79e-06 |

## `out="numpy"` (Host↔GPU Round-Trip) & Detailed Accuracy

| Device | `B` | FP64 `numpy` (ms) | FP64 `numpy` dev/s | FP64 `numpy` Speedup | FP64 mean \|ΔT\| | FP64 nonfin | FP32 `numpy` (ms) | FP32 `numpy` dev/s | FP32 `numpy` Speedup | FP32 mean \|ΔT\| | FP32 nonfin | Chunk (64/32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qpc` | 256 | 1322.90 | 194 | 40× | 7.93e-12 | 0 | 1130.43 | 226 | 46× | 2.17e-06 | 0 | None/None |
| `rtd` | 512 | 49.38 | 10,369 | 373× | 9.82e-15 | 0 | 30.99 | 16,521 | 595× | 3.54e-06 | 0 | 1659/3318 |
| `ab_ring` | 512 | 116.18 | 4,407 | 114× | 2.58e-14 | 0 | 104.09 | 4,919 | 127× | 3.76e-06 | 0 | 1075/2150 |
| `graphene` | 512 | 127.54 | 4,014 | 166× | 4.71e-14 | 0 | 78.90 | 6,489 | 269× | 9.84e-06 | 0 | 1010/2021 |
| `hall6` | 128 | 818.77 | 156 | 41× | 5.83e-13 | 0 | 771.42 | 166 | 44× | 2.80e-05 | 0 | 114/279 |
| `rashba_spin` | 256 | 604.18 | 424 | 51× | 1.40e-11 | 0 | 248.81 | 1,029 | 125× | 4.50e-05 | 0 | 194/413 |
| `majorana_1d` | 512 | 23.73 | 21,572 | 744× | 2.43e-15 | 0 | 20.58 | 24,877 | 858× | 1.16e-06 | 0 | 7013/14027 |
| `planar_jj` | 128 | 551.17 | 232 | 32× | 8.47e-13 | 0 | 95.53 | 1,340 | 183× | 1.44e-06 | 0 | 169/338 |
| `majorana_3d` | 64 | 1000.64 | 64 | 23× | 8.60e-15 | 0 | 157.17 | 407 | 148× | 2.80e-07 | 0 | 59/167 |
