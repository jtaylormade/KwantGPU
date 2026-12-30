| Device | Size | Sites | Orbs | Pts | Precision | Backend | Reduction | Lead FB | Cold (s) | Warm Cached (ms) | Warm Fresh (ms) | Stock (s) | Speedup (cached) | Max |ΔT| | Unitarity | Nonfinite |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qpc | medium | 2048 | 2048 | 24 | fp64 | cuda | chain | 0 | 13.047 | 3.46 | 5.60 | 0.883 | 255.6x | 2.82e-13 | 4.44e-15 | 0 |
| qpc | medium | 2048 | 2048 | 24 | fp32 | cuda | chain | 0 | 0.543 | 2.81 | 4.89 | 0.883 | 313.9x | 1.37e-04 | 1.31e-04 | 0 |
| rtd | medium | 320 | 320 | 48 | fp64 | cuda | chain | 0 | 0.084 | 1.87 | 3.81 | 0.567 | 303.6x | 6.97e-14 | 5.97e-15 | 0 |
| rtd | medium | 320 | 320 | 48 | fp32 | cuda | chain | 0 | 0.030 | 1.94 | 3.83 | 0.567 | 293.1x | 3.95e-06 | 2.16e-06 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp64 | cuda | chain | 0 | 0.165 | 2.21 | 3.79 | 0.377 | 170.2x | 6.23e-14 | 1.11e-15 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp32 | cuda | chain | 0 | 0.470 | 2.12 | 3.72 | 0.377 | 177.9x | 1.71e-05 | 5.72e-06 | 0 |
| graphene | medium | 610 | 610 | 32 | fp64 | cuda | chain | 2 | 0.129 | 1.99 | 10.34 | 0.568 | 285.2x | 4.38e-13 | 4.22e-15 | 0 |
| graphene | medium | 610 | 610 | 32 | fp32 | cuda | chain | 2 | 0.053 | 1.96 | 10.61 | 0.568 | 289.3x | 8.65e-05 | 2.44e-05 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp64 | cuda | chain | 0 | 0.834 | 11.22 | 38.05 | 1.036 | 92.3x | 5.05e-12 | 2.05e-12 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp32 | cuda | chain | 0 | 0.829 | 94.79 | 122.32 | 1.036 | 10.9x | 1.55e-04 | 1.55e-04 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp64 | cuda | chain | 0 | 0.103 | 3.59 | 5.79 | 0.884 | 246.3x | 4.67e-13 | 7.82e-14 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp32 | cuda | chain | 0 | 0.117 | 3.28 | 6.98 | 0.884 | 269.8x | 1.72e-04 | 2.99e-04 | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp64 | cuda | chain | 0 | 0.125 | 2.00 | 5.00 | 0.914 | 457.5x | 1.68e-12 | — | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp32 | cuda | chain | 0 | 0.072 | 2.07 | 5.08 | 0.914 | 441.5x | 8.62e-04 | — | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp64 | cuda | chain | 0 | 0.137 | 8.67 | 17.18 | 1.046 | 120.8x | 1.82e-11 | 1.24e-14 | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp32 | cuda | chain | 0 | 0.119 | 6.41 | 15.02 | 1.046 | 163.2x | 1.81e-04 | 2.19e-04 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp64 | cuda | chain | 0 | 0.094 | 7.34 | 20.20 | 0.473 | 64.5x | 5.73e-12 | 8.88e-16 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp32 | cuda | chain | 0 | 0.084 | 4.88 | 17.28 | 0.473 | 97.1x | 3.18e-06 | 1.27e-06 | 0 |
