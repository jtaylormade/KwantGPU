| Device | Size | Sites | Orbs | Pts | Precision | Backend | Reduction | Lead FB | Cold (s) | Warm Cached (ms) | Warm Fresh (ms) | Stock (s) | Speedup (cached) | Max |ΔT| | Unitarity | Nonfinite |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qpc | medium | 2048 | 2048 | 24 | fp64 | cuda | chain | 0 | 3.853 | 3.59 | 5.78 | 0.996 | 277.1x | 2.82e-13 | 4.44e-15 | 0 |
| qpc | medium | 2048 | 2048 | 24 | fp32 | cuda | chain | 0 | 0.166 | 2.84 | 5.01 | 0.996 | 350.2x | 1.37e-04 | 1.31e-04 | 0 |
| rtd | medium | 320 | 320 | 48 | fp64 | cuda | chain | 0 | 0.041 | 2.02 | 4.09 | 0.595 | 294.4x | 6.97e-14 | 5.97e-15 | 0 |
| rtd | medium | 320 | 320 | 48 | fp32 | cuda | chain | 0 | 0.025 | 1.98 | 4.06 | 0.595 | 300.3x | 3.95e-06 | 2.16e-06 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp64 | cuda | chain | 0 | 0.127 | 3.06 | 4.68 | 0.376 | 123.1x | 6.23e-14 | 1.11e-15 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp32 | cuda | chain | 0 | 0.492 | 2.89 | 4.47 | 0.376 | 130.3x | 1.71e-05 | 5.72e-06 | 0 |
| graphene | medium | 610 | 610 | 32 | fp64 | cuda | chain | 2 | 0.050 | 2.10 | 9.92 | 0.569 | 270.5x | 4.38e-13 | 4.22e-15 | 0 |
| graphene | medium | 610 | 610 | 32 | fp32 | cuda | chain | 2 | 0.045 | 2.04 | 9.86 | 0.569 | 279.1x | 8.65e-05 | 2.44e-05 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp64 | cuda | chain | 0 | 0.629 | 20.58 | 66.00 | 1.060 | 51.5x | 6.96e-10 | 1.11e-12 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp32 | cuda | chain | 0 | 0.262 | 20.86 | 66.35 | 1.060 | 50.8x | 3.54e-04 | 8.37e-04 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp64 | cuda | chain | 0 | 0.096 | 2.82 | 5.08 | 0.931 | 330.6x | 5.37e-13 | 2.75e-13 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp32 | cuda | chain | 0 | 0.101 | 2.64 | 4.90 | 0.931 | 353.2x | 4.83e-04 | 7.31e-04 | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp64 | cuda | chain | 0 | 0.105 | 5.67 | 5.71 | 0.928 | 163.5x | 1.68e-12 | — | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp32 | cuda | chain | 0 | 0.069 | 5.76 | 5.75 | 0.928 | 161.0x | 8.62e-04 | — | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp64 | cuda | chain | 0 | 0.129 | 7.20 | 18.94 | 1.067 | 148.2x | 1.84e-09 | 1.24e-14 | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp32 | cuda | chain | 0 | 0.119 | 5.70 | 17.53 | 1.067 | 187.3x | 9.18e-04 | 7.86e-04 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp64 | cuda | chain | 0 | 0.160 | 6.36 | 18.80 | 0.498 | 78.4x | 5.73e-12 | 6.66e-16 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp32 | cuda | chain | 0 | 0.079 | 4.39 | 16.93 | 0.498 | 113.5x | 3.30e-06 | 1.29e-06 | 0 |
