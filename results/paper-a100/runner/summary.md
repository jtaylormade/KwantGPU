| Device | Size | Sites | Orbs | Pts | Precision | Backend | Reduction | Lead FB | Cold (s) | Warm Cached (ms) | Warm Fresh (ms) | Stock (s) | Speedup (cached) | Max |ΔT| | Unitarity | Nonfinite |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qpc | medium | 2048 | 2048 | 24 | fp64 | cuda | chain | 0 | 0.447 | 6.51 | 10.41 | 1.193 | 183.3x | 4.79e-13 | 7.99e-15 | 0 |
| qpc | medium | 2048 | 2048 | 24 | fp32 | cuda | chain | 0 | 0.227 | 7.87 | 11.78 | 1.193 | 151.6x | 1.44e-04 | 1.43e-04 | 0 |
| rtd | medium | 320 | 320 | 48 | fp64 | cuda | chain | 0 | 0.047 | 3.64 | 7.41 | 0.844 | 231.6x | 3.33e-14 | 4.19e-15 | 0 |
| rtd | medium | 320 | 320 | 48 | fp32 | cuda | chain | 0 | 0.031 | 6.87 | 10.73 | 0.844 | 122.8x | 3.93e-06 | 3.95e-06 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp64 | cuda | chain | 0 | 0.212 | 5.47 | 8.34 | 0.533 | 97.5x | 5.05e-14 | 1.11e-15 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp32 | cuda | chain | 0 | 0.175 | 9.08 | 11.89 | 0.533 | 58.7x | 5.11e-06 | 3.58e-06 | 0 |
| graphene | medium | 610 | 610 | 32 | fp64 | cuda | chain | 2 | 0.094 | 3.67 | 18.00 | 0.819 | 223.1x | 4.45e-13 | 4.00e-15 | 0 |
| graphene | medium | 610 | 610 | 32 | fp32 | cuda | chain | 2 | 0.076 | 7.51 | 22.24 | 0.819 | 109.0x | 1.10e-04 | 3.30e-05 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp64 | cuda | chain | 0 | 0.557 | 42.87 | 128.46 | 1.638 | 38.2x | 6.96e-10 | 1.42e-12 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp32 | cuda | chain | 0 | 0.482 | 44.88 | 130.99 | 1.638 | 36.5x | 4.54e-04 | 5.27e-04 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp64 | cuda | chain | 0 | 0.201 | 5.38 | 9.55 | 1.467 | 272.7x | 1.97e-12 | 2.75e-13 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp32 | cuda | chain | 0 | 0.200 | 7.23 | 11.64 | 1.467 | 203.0x | 2.48e-04 | 4.53e-04 | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp64 | cuda | chain | 0 | 0.172 | 12.33 | 12.47 | 1.436 | 116.4x | 1.59e-12 | — | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp32 | cuda | chain | 0 | 0.141 | 10.46 | 10.45 | 1.436 | 137.3x | 8.62e-04 | — | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp64 | cuda | chain | 0 | 0.243 | 14.91 | 38.04 | 1.631 | 109.3x | 1.84e-09 | 7.11e-15 | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp32 | cuda | chain | 0 | 0.222 | 13.61 | 36.41 | 1.631 | 119.8x | 7.79e-04 | 1.20e-03 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp64 | cuda | chain | 0 | 0.164 | 13.01 | 37.16 | 0.755 | 58.0x | 5.74e-12 | 6.66e-16 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp32 | cuda | chain | 0 | 0.138 | 11.40 | 35.36 | 0.755 | 66.2x | 4.01e-06 | 9.81e-07 | 0 |
