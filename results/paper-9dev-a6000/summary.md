| Device | Size | Sites | Orbs | Pts | Precision | Backend | Reduction | Lead FB | Cold (s) | Warm Cached (ms) | Warm Fresh (ms) | Stock (s) | Speedup (cached) | Max |ΔT| | Unitarity | Nonfinite |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qpc | medium | 2048 | 2048 | 24 | fp64 | cuda | chain | 0 | 0.335 | 9.91 | 19.10 | 1.142 | 115.2x | 1.51e-13 | 5.33e-15 | 0 |
| qpc | medium | 2048 | 2048 | 24 | fp32 | cuda | chain | 0 | 0.149 | 4.86 | 13.23 | 1.142 | 235.0x | 1.44e-04 | 1.43e-04 | 0 |
| rtd | medium | 320 | 320 | 48 | fp64 | cuda | local | 0 | 0.200 | 176.52 | 181.60 | 0.633 | 3.6x | 1.42e-13 | 2.64e-15 | 0 |
| rtd | medium | 320 | 320 | 48 | fp32 | cuda | local | 0 | 0.476 | 177.64 | 205.42 | 0.633 | 3.6x | 1.45e-06 | 1.51e-06 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp64 | cuda | chain | 0 | 0.188 | 5.54 | 7.55 | 0.430 | 77.6x | 4.47e-14 | 1.11e-15 | 0 |
| ab_ring | medium | 420 | 420 | 32 | fp32 | cuda | chain | 0 | 0.139 | 5.89 | 8.93 | 0.430 | 73.0x | 5.11e-06 | 3.58e-06 | 0 |
| graphene | medium | 610 | 610 | 32 | fp64 | cuda | chain | 2 | 0.058 | 2.88 | 11.92 | 0.680 | 235.9x | 4.39e-13 | 5.33e-15 | 0 |
| graphene | medium | 610 | 610 | 32 | fp32 | cuda | chain | 2 | 0.047 | 4.49 | 13.09 | 0.680 | 151.4x | 1.10e-04 | 3.30e-05 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp64 | cuda | chain | 0 | 0.398 | 31.96 | 101.66 | 1.185 | 37.1x | 6.96e-10 | 1.41e-12 | 0 |
| hall6 | medium | 1440 | 1440 | 24 | fp32 | cuda | chain | 0 | 0.441 | 31.68 | 95.11 | 1.185 | 37.4x | 4.54e-04 | 5.27e-04 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp64 | cuda | chain | 0 | 0.130 | 5.79 | 8.64 | 1.084 | 187.1x | 5.30e-13 | 2.75e-13 | 0 |
| rashba_spin | medium | 384 | 768 | 32 | fp32 | cuda | chain | 0 | 0.125 | 4.50 | 11.17 | 1.084 | 240.7x | 2.48e-04 | 4.53e-04 | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp64 | cuda | chain | 0 | 0.104 | 7.81 | 8.26 | 1.114 | 142.6x | 1.73e-12 | — | 0 |
| majorana_1d | medium | 120 | 480 | 48 | fp32 | cuda | chain | 0 | 0.092 | 10.60 | 8.42 | 1.114 | 105.1x | 8.62e-04 | — | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp64 | cuda | chain | 0 | 0.166 | 15.72 | 31.77 | 1.270 | 80.8x | 1.84e-09 | 8.88e-15 | 0 |
| planar_jj | medium | 264 | 1056 | 24 | fp32 | cuda | chain | 0 | 0.137 | 8.63 | 24.75 | 1.270 | 147.2x | 7.79e-04 | 1.20e-03 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp64 | cuda | chain | 0 | 0.118 | 10.42 | 28.42 | 0.620 | 59.5x | 5.72e-12 | 8.88e-16 | 0 |
| majorana_3d | medium | 180 | 720 | 16 | fp32 | cuda | chain | 0 | 0.133 | 7.69 | 24.36 | 0.620 | 80.7x | 4.01e-06 | 9.81e-07 | 0 |
