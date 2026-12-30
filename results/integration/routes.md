# Observed dispatch and setup

Ordinary `Scan.transmissions` on the large preset's parameter grid, then
`batch_devices` for one device, the paper batch and 512. Different Scan
instances were used for the setup and warm measurements.

| GPU | Device | Sweep | B=1 | Paper B | Paper | B=512 |
| --- | --- | --- | --- | --- | --- | --- |
| H100 | qpc | cyclic | quadtree | 256 | real | real |
| H100 | rtd | cyclic | cyclic H | 512 | cyclic H | cyclic H |
| H100 | ab_ring | cyclic | cyclic H | 512 | fused | fused |
| H100 | graphene | cyclic | cyclic H | 512 | cyclic H | cyclic H |
| H100 | hall6 | cyclic | cyclic | 128 | fused | fused |
| H100 | rashba_spin | cyclic | cyclic | 256 | fused | fused fold |
| H100 | majorana_1d | cyclic | cyclic | 512 | cyclic | cyclic |
| H100 | planar_jj | cyclic | cyclic | 128 | fused | fused fold |
| H100 | majorana_3d | cyclic | cyclic | 64 | fused fold | fused fold |
| A100 | qpc | cyclic | quadtree | 256 | real | real |
| A100 | rtd | cyclic | cyclic H | 512 | cyclic H | cyclic H |
| A100 | ab_ring | cyclic | cyclic H | 512 | fused | fused |
| A100 | graphene | cyclic | cyclic H | 512 | cyclic H | cyclic H |
| A100 | hall6 | cyclic | cyclic | 128 | fused | fused |
| A100 | rashba_spin | cyclic | cyclic | 256 | fused | fused fold |
| A100 | majorana_1d | cyclic | cyclic | 512 | cyclic | cyclic |
| A100 | planar_jj | cyclic | cyclic | 128 | fused | fused fold |
| A100 | majorana_3d | cyclic | cyclic | 64 | fused fold | fused fold |
| A6000 | qpc | cyclic | quadtree | 256 | real | real |
| A6000 | rtd | cyclic | cyclic H | 512 | cyclic H | cyclic H |
| A6000 | ab_ring | cyclic | cyclic H | 512 | fused | fused |
| A6000 | graphene | cyclic | cyclic H | 512 | cyclic H | cyclic H |
| A6000 | hall6 | cyclic | cyclic | 128 | fused | fused |
| A6000 | rashba_spin | cyclic | cyclic | 256 | fused | fused |
| A6000 | majorana_1d | cyclic | cyclic | 512 | cyclic | cyclic |
| A6000 | planar_jj | cyclic | cyclic | 128 | fused | fused |
| A6000 | majorana_3d | cyclic | cyclic | 64 | fold | fold |

## Setup in ms

Cold is the first solve on a fresh Scan after libraries have warmed. Plan is
the geometry subset of build. Build includes the plan, lead factors and
device-side preparation. First includes any remaining lazy compilation and
library initialization on that process. Compilation is shared across cases
and was not timed in isolation. There is no graph capture, parameter tracing
or dedicated warm-up in the fixed tree. Break-even uses cold time once and
warm time thereafter. The last pair toggles just retention of chain base,
injection tables and coefficients, holding the cyclic solver at 2 GiB.

| GPU | Device | B | Route | Old cold | Cold | Plan | Build | First | Old warm | Warm | Break-even calls | No cache | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H100 | qpc | 256 | real | 436.22 | 129.64 | 57.32 | 101.14 | 611.86 | 51.03 | 28.40 | 1 | — | — |
| H100 | rtd | 512 | cyclic H | 22.24 | 21.59 | 0.00 | — | 27.96 | 4.13 | 4.00 | 1 | 4.20 | 3.92 |
| H100 | ab_ring | 512 | fused | 483.17 | 19.84 | 6.76 | 16.45 | 30.57 | 6.12 | 3.35 | 1 | 6.60 | 6.07 |
| H100 | graphene | 512 | cyclic H | 82.53 | 83.03 | 0.00 | — | 88.09 | 6.70 | 6.96 | no gain | 7.20 | 6.89 |
| H100 | hall6 | 128 | fused | 647.47 | 108.05 | 28.09 | 95.74 | 246.80 | 35.33 | 12.27 | 1 | 35.68 | 34.80 |
| H100 | rashba_spin | 256 | fused | 387.78 | 60.43 | 18.29 | 46.04 | 71.11 | 29.38 | 14.32 | 1 | 29.48 | 29.07 |
| H100 | majorana_1d | 512 | cyclic | 135.58 | 134.22 | 0.00 | — | 172.76 | 2.90 | 2.20 | 1 | 2.56 | 2.11 |
| H100 | planar_jj | 128 | fused | 271.59 | 76.92 | 24.42 | 62.01 | 96.97 | 21.19 | 14.87 | 1 | 21.56 | 21.07 |
| H100 | majorana_3d | 64 | fused fold | 372.27 | 363.84 | 0.00 | — | 491.26 | 32.52 | 20.13 | 1 | 30.75 | 30.31 |
| H100 | wire100 | 64 | cyclic | 48.71 | 47.93 | 0.00 | — | 49.23 | 2.30 | 1.59 | 1 | 1.98 | 1.52 |
| H100 | strip10 | 128 | real | 131.74 | 245.83 | 39.99 | 99.06 | 1489.11 | 41.10 | 37.22 | 31 | — | — |
| H100 | strip30 | 32 | real | 349.93 | 347.82 | 139.41 | 314.61 | 3460.91 | 51.68 | 33.03 | 1 | — | — |
| H100 | strip100 | 32 | real | 1303.11 | 1269.26 | 575.05 | 1138.16 | 4467.76 | 201.91 | 130.73 | 1 | — | — |
| H100 | cube12 | 64 | apf | 193.39 | 158.71 | 17.65 | 147.70 | 940.68 | 61.56 | 10.88 | 1 | — | — |
| H100 | cube16 | 64 | apf | 697.61 | 314.80 | 44.15 | 274.10 | 345.88 | 252.52 | 40.48 | 1 | — | — |
| H100 | cube20 | 32 | apf | 1670.11 | 899.74 | 128.18 | 807.31 | 4185.92 | 333.33 | 92.19 | 1 | — | — |
| H100 | film_wide | 64 | apf | 127.09 | 91.94 | 12.79 | 86.79 | 124.57 | 49.93 | 4.89 | 1 | — | — |
| A100 | qpc | 256 | real | 677.87 | 195.35 | 85.18 | 145.77 | 204.23 | 99.09 | 49.51 | 1 | — | — |
| A100 | rtd | 512 | cyclic H | 33.36 | 31.90 | 0.00 | — | 35.79 | 7.90 | 6.74 | 1 | 7.08 | 6.68 |
| A100 | ab_ring | 512 | fused | 450.66 | 32.79 | 11.24 | 26.10 | 39.75 | 11.37 | 6.24 | 1 | 11.97 | 11.28 |
| A100 | graphene | 512 | cyclic H | 123.21 | 122.42 | 0.00 | — | 130.69 | 12.59 | 13.00 | no gain | 13.37 | 12.93 |
| A100 | hall6 | 128 | fused | 933.72 | 176.38 | 45.94 | 153.29 | 187.32 | 62.51 | 22.98 | 1 | 63.26 | 62.09 |
| A100 | rashba_spin | 256 | fused | 605.90 | 99.18 | 29.52 | 73.31 | 106.46 | 53.11 | 25.80 | 1 | 53.27 | 52.75 |
| A100 | majorana_1d | 512 | cyclic | 207.40 | 210.79 | 0.00 | — | 213.14 | 4.67 | 3.37 | 4 | 3.86 | 3.29 |
| A100 | planar_jj | 128 | fused | 401.50 | 118.04 | 38.53 | 91.11 | 124.57 | 43.83 | 26.86 | 1 | 39.05 | 38.45 |
| A100 | majorana_3d | 64 | fused fold | 497.24 | 469.74 | 0.00 | — | 533.34 | 63.07 | 32.93 | 1 | 57.11 | 56.57 |
| A6000 | qpc | 256 | real | 925.26 | 310.89 | 64.58 | 153.86 | 313.58 | 494.28 | 152.84 | 1 | — | — |
| A6000 | rtd | 512 | cyclic H | 41.27 | 42.50 | 0.00 | — | 69.33 | 20.12 | 19.68 | 4 | 19.93 | 19.29 |
| A6000 | ab_ring | 512 | fused | 368.15 | 52.33 | 7.94 | 18.25 | 71.68 | 46.61 | 34.04 | 1 | 45.42 | 43.45 |
| A6000 | graphene | 512 | cyclic H | 140.00 | 135.07 | 0.00 | — | 172.25 | 52.50 | 49.94 | 1 | 48.49 | 47.84 |
| A6000 | hall6 | 128 | fused | 966.22 | 286.84 | 32.76 | 146.10 | 323.12 | 305.22 | 136.27 | 1 | 305.28 | 304.45 |
| A6000 | rashba_spin | 256 | fused | 625.45 | 236.82 | 20.63 | 64.25 | 237.00 | 219.81 | 165.40 | 1 | 220.10 | 219.73 |
| A6000 | majorana_1d | 512 | cyclic | 148.07 | 147.09 | 0.00 | — | 153.99 | 6.87 | 6.05 | 1 | 6.39 | 6.02 |
| A6000 | planar_jj | 128 | fused | 467.85 | 307.01 | 27.39 | 110.54 | 314.29 | 203.20 | 191.45 | 1 | 203.46 | 203.05 |
| A6000 | majorana_3d | 64 | fold | 740.91 | 528.13 | 0.00 | — | 606.00 | 401.58 | 193.28 | 1 | 402.04 | 401.52 |
| A6000 | wire100 | 64 | cyclic | 52.92 | 52.67 | 0.00 | — | 54.40 | 3.05 | 2.22 | 1 | 2.55 | 2.20 |
| A6000 | strip10 | 128 | real | 538.13 | 473.92 | 49.90 | 209.77 | 663.47 | 389.85 | 159.75 | 1 | — | — |
| A6000 | strip30 | 32 | real | 781.50 | 650.51 | 146.75 | 491.38 | 663.86 | 405.28 | 154.56 | 1 | — | — |
| A6000 | strip100 | 32 | real | 3250.29 | 2334.83 | 614.04 | 1634.28 | 2430.57 | 1914.98 | 694.55 | 1 | — | — |
| A6000 | cube12 | 64 | real | 335.39 | 526.69 | 18.08 | 460.14 | 533.91 | 207.36 | 66.50 | 3 | — | — |
| A6000 | cube16 | 64 | real | 1348.11 | 723.34 | 42.74 | 403.35 | 743.10 | 797.74 | 320.01 | 1 | — | — |
| A6000 | cube20 | 32 | real | 2229.79 | 3130.78 | 125.27 | 2343.79 | 3167.53 | 1109.85 | 780.66 | 4 | — | — |
| A6000 | film_wide | 64 | apf | 170.68 | 182.76 | 14.62 | 144.14 | 190.15 | 96.44 | 38.54 | 2 | — | — |

## Six-lead crossover at 8 GiB

All recursive includes the 12-wide lead blocks. Retry counts are per invocation,
averaged over the first call and three warm calls. They count individual rejected
inverse blocks, not whole devices. The tree uses native LU.

| GPU | B | Native | Recursive W48 | All recursive | Retried blocks | Fused tree |
| --- | --- | --- | --- | --- | --- | --- |
| H100 | 128 | 34.30 | 33.88 | 41.78 | 172 | 12.29 |
| H100 | 192 | 46.66 | 44.09 | 48.50 | 243 | 16.40 |
| H100 | 256 | 58.10 | 52.69 | 56.05 | 326 | 20.73 |
| H100 | 320 | 69.43 | 61.76 | 64.23 | 424 | 24.95 |
| H100 | 384 | 80.41 | 70.09 | 71.57 | 508 | 28.95 |
| H100 | 448 | 93.83 | 80.55 | 79.43 | 612 | 34.10 |
| H100 | 512 | 104.42 | 88.84 | 86.84 | 693 | 38.42 |
| H100 | 2048 | 413.47 | 353.01 | 351.56 | 2684 | 155.02 |
| A100 | 128 | 71.39 | 59.41 | 75.38 | 169 | 26.95 |
| A100 | 192 | 97.51 | 77.44 | 84.96 | 251 | 31.67 |
| A100 | 256 | 106.53 | 95.08 | 99.71 | 329 | 40.49 |
| A100 | 320 | 137.91 | 112.16 | 115.43 | 427 | 49.33 |
| A100 | 384 | 153.07 | 132.14 | 130.95 | 519 | 59.85 |
| A100 | 448 | 174.39 | 149.72 | 147.98 | 616 | 68.96 |
| A100 | 512 | 196.04 | 166.87 | 164.15 | 701 | 78.27 |
| A100 | 2048 | 783.38 | 664.89 | 655.13 | 2714 | 335.18 |

## Two-ended fold versus tree at 8 GiB

Each entry is a forced route in ms. The QPC real tree appears separately in
the selected-route comparison.

| GPU | Device | B | Native cyclic | Recursive cyclic | Fused fold | Fused tree |
| --- | --- | --- | --- | --- | --- | --- |
| H100 | qpc | 256 | 57.81 | 43.49 | 40.82 | 27.92 |
| H100 | qpc | 512 | 115.36 | 85.90 | 81.35 | 52.35 |
| H100 | qpc | 2048 | 460.23 | 346.31 | 324.87 | 204.33 |
| H100 | rashba_spin | 256 | 22.96 | 19.89 | 18.02 | 14.22 |
| H100 | rashba_spin | 512 | 41.02 | 32.60 | 26.07 | 26.04 |
| H100 | rashba_spin | 16384 | 1248.15 | 934.98 | 717.98 | 827.29 |
| H100 | planar_jj | 128 | 20.63 | 20.19 | 19.09 | 14.76 |
| H100 | planar_jj | 512 | 62.98 | 53.59 | 37.03 | 48.79 |
| H100 | planar_jj | 2048 | 252.96 | 215.32 | 133.37 | 188.40 |
| H100 | majorana_3d | 64 | 29.77 | 25.13 | 20.22 | 32.99 |
| H100 | majorana_3d | 512 | 188.04 | 146.79 | 71.78 | 228.92 |
| H100 | majorana_3d | 4096 | 1471.60 | 1133.31 | 521.09 | 1823.27 |
| A100 | qpc | 256 | 125.27 | 90.11 | 89.37 | 53.06 |
| A100 | qpc | 512 | 228.28 | 178.70 | 157.52 | 101.91 |
| A100 | qpc | 2048 | 912.30 | 719.75 | 630.51 | 402.49 |
| A100 | rashba_spin | 256 | 50.03 | 37.61 | 32.60 | 25.76 |
| A100 | rashba_spin | 512 | 78.79 | 61.88 | 48.95 | 48.48 |
| A100 | rashba_spin | 16384 | 2407.32 | 1804.55 | 1331.62 | 1556.52 |
| A100 | planar_jj | 128 | 43.23 | 36.69 | 31.07 | 26.76 |
| A100 | planar_jj | 512 | 120.23 | 105.43 | 68.35 | 92.11 |
| A100 | planar_jj | 2048 | 485.92 | 421.09 | 254.26 | 362.34 |
| A100 | majorana_3d | 64 | 55.73 | 49.08 | 32.54 | 60.18 |
| A100 | majorana_3d | 512 | 376.15 | 311.60 | 133.60 | 438.56 |
| A100 | majorana_3d | 4096 | 2970.18 | 2432.51 | 991.32 | 3476.68 |

## Width checks at the default budget

Times include dispatch and checks. Loss measures additional latency against
the fastest forced method. The first six trials informed the compact-chain
exception. The last four geometries per GPU were held out.

| GPU | Cross section and length | Width | B | Cyclic | Native fold | Fused fold | Fused tree | Auto | Auto ms | Loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H100 | 3x4x31 | 48 | 96 | 9.30 | 11.76 | 10.13 | 6.88 | cyclic | 9.67 | 40.7% |
| H100 | 3x5x26 | 60 | 384 | 27.72 | 21.56 | 14.49 | 30.23 | fused fold | 14.63 | 1.0% |
| H100 | 4x5x51 | 80 | 96 | 31.46 | 24.21 | 20.29 | 31.33 | fused fold | 20.33 | 0.2% |
| H100 | 4x6x30 | 96 | 192 | 46.76 | 30.78 | 21.82 | 39.32 | fused fold | 21.90 | 0.4% |
| H100 | 5x6x31 | 120 | 96 | 43.64 | 32.40 | 21.95 | 36.53 | fused fold | 22.18 | 1.1% |
| H100 | 6x6x24 | 144 | 384 | 553.68 | 127.25 | 89.14 | 183.06 | fused fold | 89.43 | 0.3% |
| H100 | 2x7x43 | 56 | 320 | 31.95 | 24.79 | 17.03 | 28.86 | fused fold | 17.20 | 1.0% |
| H100 | 3x6x37 | 72 | 160 | 31.06 | 22.68 | 19.01 | 25.53 | fused fold | 19.21 | 1.0% |
| H100 | 4x7x27 | 112 | 128 | 42.64 | 29.63 | 21.18 | 45.31 | fused fold | 21.30 | 0.6% |
| H100 | 5x7x35 | 140 | 224 | 374.85 | 128.46 | 93.32 | 188.36 | fused fold | 93.21 | 0.0% |
| A6000 | 3x4x31 | 48 | 96 | 61.26 | 33.98 | 45.16 | 80.41 | fold | 34.19 | 0.6% |
| A6000 | 3x5x26 | 60 | 384 | 367.46 | 163.22 | 153.52 | 451.45 | fold | 159.60 | 4.0% |
| A6000 | 4x5x51 | 80 | 96 | 370.61 | 178.28 | 250.15 | 491.61 | fold | 178.51 | 0.1% |
| A6000 | 4x6x30 | 96 | 192 | 614.90 | 270.08 | 314.13 | 668.45 | fold | 270.33 | 0.1% |
| A6000 | 5x6x31 | 120 | 96 | 611.54 | 274.48 | 311.43 | 618.64 | fold | 277.32 | 1.0% |
| A6000 | 6x6x24 | 144 | 384 | 4631.32 | 1177.38 | 1807.98 | 3194.13 | fold | 1177.88 | 0.0% |
| A6000 | 2x7x43 | 56 | 320 | 426.25 | 180.16 | 188.46 | 415.10 | fold | 179.94 | 0.0% |
| A6000 | 3x6x37 | 72 | 160 | 383.59 | 172.07 | 261.97 | 363.02 | fold | 174.42 | 1.4% |
| A6000 | 4x7x27 | 112 | 128 | 602.95 | 275.45 | 321.57 | 803.19 | fold | 275.56 | 0.0% |
| A6000 | 5x7x35 | 140 | 224 | 3526.53 | 1056.26 | 1607.71 | 3389.33 | fold | 1056.44 | 0.0% |
