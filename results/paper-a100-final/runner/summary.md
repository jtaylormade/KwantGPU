| Device | Size | Sites | Orbs | Pts | Precision | Backend | Reduction | Lead FB | Cold (s) | Warm Cached (ms) | Warm Fresh (ms) | Stock (s) | Speedup (cached) | Max |ΔT| | Unitarity | Nonfinite |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qpc | medium | 2048 | 2048 | 24 | fp64 | cuda | chain | 0 | 45.040 | 6.05 | 10.08 | 1.276 | 211.1x | 2.28e-13 | 5.33e-15 | 0 |
| qpc | medium | 2048 | 2048 | 24 | fp32 | cuda | chain | 0 | 3.806 | 4.60 | 8.12 | 1.276 | 277.7x | 1.37e-04 | 1.31e-04 | 0 |
| rtd | medium | 320 | 320 | 48 | fp64 | cuda | chain | 0 | 4.404 | 3.38 | 5.94 | 0.778 | 230.1x | 2.93e-14 | 4.19e-15 | 0 |
| rtd | medium | 320 | 320 | 48 | fp32 | cuda | chain | 0 | 1.218 | 2.89 | 5.98 | 0.778 | 268.9x | 3.00e-06 | 2.15e-06 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp64 | cuda | chain | 0 | 1.225 | 3.44 | 6.28 | 0.534 | 155.0x | 3.33e-14 | 1.11e-15 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp32 | cuda | chain | 0 | 1.129 | 3.27 | 5.71 | 0.534 | 163.4x | 1.71e-05 | 5.72e-06 | 0 |
| graphene | medium | 610 | 610 | 32 | fp64 | cuda | chain | 2 | 0.663 | 3.05 | 14.89 | 0.782 | 256.7x | 4.39e-13 | 5.33e-15 | 0 |
| graphene | medium | 610 | 610 | 32 | fp32 | cuda | chain | 2 | 0.541 | 3.02 | 14.79 | 0.782 | 259.2x | 8.65e-05 | 2.44e-05 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp64 | cuda | chain | 0 | 27.225 | 21.26 | 62.55 | 1.502 | 70.6x | 5.02e-12 | 8.40e-13 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp32 | cuda | chain | 0 | 7.102 | 170.30 | 211.62 | 1.502 | 8.8x | 1.55e-04 | 1.55e-04 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp64 | cuda | chain | 0 | 5.169 | 6.40 | 9.95 | 1.329 | 207.8x | 4.57e-13 | 7.82e-14 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp32 | cuda | chain | 0 | 1.707 | 5.73 | 9.30 | 1.329 | 232.1x | 1.72e-04 | 2.99e-04 | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp64 | cuda | chain | 0 | 7.093 | 3.36 | 8.15 | 1.364 | 406.4x | 1.32e-12 | — | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp32 | cuda | chain | 0 | 0.815 | 3.50 | 8.27 | 1.364 | 390.3x | 8.62e-04 | — | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp64 | cuda | chain | 0 | 1.586 | 15.71 | 29.64 | 1.467 | 93.4x | 1.29e-11 | 8.88e-15 | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp32 | cuda | chain | 0 | 0.563 | 11.22 | 25.14 | 1.467 | 130.8x | 1.81e-04 | 2.19e-04 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp64 | cuda | chain | 0 | 6.309 | 13.34 | 32.90 | 0.675 | 50.6x | 5.72e-12 | 1.11e-15 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp32 | cuda | chain | 0 | 0.682 | 8.54 | 28.00 | 0.675 | 79.1x | 3.18e-06 | 1.27e-06 | 0 |
