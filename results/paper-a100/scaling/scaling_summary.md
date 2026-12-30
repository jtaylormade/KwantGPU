# KwantGPU System-Size & Batch-Size Scaling Summary

- Backend: `cuda` | Points/size: `8`

## System-Size Scaling (1D / 2D / 3D)

| Dim | Device | Sites | Orbs | Width | Method | CPU 1c (s) | FP64 Warm (ms) | FP32 Warm (ms) | RSS (MB) | VRAM (MB) | Status |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| 1D | majorana_1d | 100 | 400 | 1 | chain | 0.235 | 60.02 | 58.81 | 680.1 | 441.9 | ok |
| 1D | majorana_1d | 300 | 1200 | 1 | chain | 0.302 | 59.50 | 57.02 | 707.9 | 449.9 | ok |
| 1D | majorana_1d | 1000 | 4000 | 1 | chain | 0.511 | 58.36 | 57.66 | 750.7 | 461.9 | ok |
| 1D | majorana_1d | 3000 | 12000 | 1 | general | 1.101 | 3360.49 | 3314.55 | 987.7 | 551.9 | ok |
| 1D | majorana_1d | 10000 | 40000 | 1 | general | 3.281 | 9306.71 | 9332.45 | 1130.9 | 655.9 | ok |
| 1D | majorana_1d | 30000 | 120000 | 1 | general | skip | 26431.26 | 26606.74 | 1332.2 | 871.9 | ok |
| 1D | majorana_1d | 100000 | 400000 | 1 | general | skip | 86611.75 | 86676.93 | 2065.3 | 1571.9 | ok |
| 2D | qpc | 98 | 98 | 7 | chain | 0.113 | 19.60 | 33.43 | 2485.6 | 793.9 | ok |
| 2D | qpc | 300 | 300 | 12 | chain | 0.158 | 19.26 | 39.38 | 2485.6 | 795.9 | ok |
| 2D | qpc | 990 | 990 | 22 | chain | 0.254 | 31.49 | 54.89 | 2485.6 | 813.9 | ok |
| 2D | qpc | 3003 | 3003 | 39 | chain | 0.556 | 69.57 | 59.31 | 2485.6 | 921.9 | ok |
| 2D | qpc | 10011 | 10011 | 71 | chain | skip | 81.46 | 79.15 | 2485.6 | 1515.9 | ok |
| 2D | qpc | 30012 | 30012 | 122 | general | skip | 7948.91 | 7887.45 | 2485.6 | 1101.9 | ok |
| 2D | qpc | 99904 | 99904 | 224 | general | skip | 24989.60 | 24990.33 | 2485.6 | 2545.9 | ok |
| 3D | majorana_3d | 99 | 396 | 9 | chain | 0.329 | 97.37 | 92.21 | 2485.6 | 835.9 | ok |
| 3D | majorana_3d | 304 | 1216 | 16 | chain | 0.807 | 103.85 | 104.98 | 2485.6 | 961.9 | ok |
| 3D | majorana_3d | 1008 | 4032 | 36 | general | 4.129 | 5369.58 | 5416.13 | 2485.6 | 1015.9 | ok |
| 3D | majorana_3d | 2997 | 11988 | 81 | general | 16.839 | 15549.83 | 15494.11 | 2485.6 | 1931.9 | ok |
| 3D | — | 10000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section)) |
| 3D | — | 30000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section)) |
| 3D | — | 100000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section)) |

## Batch-Size Scaling (`Scan.batch_devices`)

| Target | Sites | Precision | Batch | Out | Latency (ms) | Dev/s | Speedup vs 1c | VRAM (MB) | Status |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| majorana_1d | 100 | float64 | 1 | cupy | 9.91 | 100.9 | 3.1x | 813.9 | ok |
| majorana_1d | 100 | float64 | 1 | numpy | 9.93 | 100.7 | 3.1x | 811.9 | ok |
| majorana_1d | 100 | float64 | 8 | cupy | 10.30 | 776.3 | 23.8x | 813.9 | ok |
| majorana_1d | 100 | float64 | 8 | numpy | 10.17 | 787.0 | 24.1x | 813.9 | ok |
| majorana_1d | 100 | float64 | 32 | cupy | 10.19 | 3141.5 | 96.1x | 819.9 | ok |
| majorana_1d | 100 | float64 | 32 | numpy | 10.16 | 3150.6 | 96.4x | 819.9 | ok |
| majorana_1d | 100 | float64 | 128 | cupy | 10.13 | 12638.8 | 386.7x | 837.9 | ok |
| majorana_1d | 100 | float64 | 128 | numpy | 10.09 | 12681.9 | 388.0x | 837.9 | ok |
| majorana_1d | 100 | float64 | 512 | cupy | 10.13 | 50566.4 | 1547.1x | 905.9 | ok |
| majorana_1d | 100 | float64 | 512 | numpy | 10.51 | 48692.8 | 1489.8x | 905.9 | ok |
| majorana_1d | 100 | float64 | 2048 | cupy | 11.83 | 173055.3 | 5294.6x | 1163.9 | ok |
| majorana_1d | 100 | float64 | 2048 | numpy | 12.06 | 169863.2 | 5197.0x | 1163.9 | ok |
| majorana_1d | 100 | float64 | 8192 | cupy | 18.03 | 454433.1 | 13903.4x | 2253.9 | ok |
| majorana_1d | 100 | float64 | 8192 | numpy | 20.18 | 406019.8 | 12422.2x | 2253.9 | ok |
| majorana_1d | 100 | float32 | 1 | cupy | 10.63 | 94.1 | 2.9x | 811.9 | ok |
| majorana_1d | 100 | float32 | 1 | numpy | 10.30 | 97.1 | 3.0x | 811.9 | ok |
| majorana_1d | 100 | float32 | 8 | cupy | 10.15 | 788.3 | 24.1x | 811.9 | ok |
| majorana_1d | 100 | float32 | 8 | numpy | 10.17 | 786.3 | 24.1x | 811.9 | ok |
| majorana_1d | 100 | float32 | 32 | cupy | 9.98 | 3206.6 | 98.1x | 815.9 | ok |
| majorana_1d | 100 | float32 | 32 | numpy | 10.37 | 3087.1 | 94.4x | 815.9 | ok |
| majorana_1d | 100 | float32 | 128 | cupy | 10.23 | 12513.9 | 382.9x | 825.9 | ok |
| majorana_1d | 100 | float32 | 128 | numpy | 10.12 | 12642.3 | 386.8x | 825.9 | ok |
| majorana_1d | 100 | float32 | 512 | cupy | 10.27 | 49840.7 | 1524.9x | 859.9 | ok |
| majorana_1d | 100 | float32 | 512 | numpy | 10.63 | 48157.6 | 1473.4x | 859.9 | ok |
| majorana_1d | 100 | float32 | 2048 | cupy | 11.14 | 183873.6 | 5625.6x | 995.9 | ok |
| majorana_1d | 100 | float32 | 2048 | numpy | 11.43 | 179221.3 | 5483.3x | 991.9 | ok |
| majorana_1d | 100 | float32 | 8192 | cupy | 15.75 | 520290.3 | 15918.2x | 1533.9 | ok |
| majorana_1d | 100 | float32 | 8192 | numpy | 17.37 | 471535.3 | 14426.6x | 1533.9 | ok |
| strip_16x64 | 1024 | float64 | 1 | cupy | 7.76 | 128.8 | 4.0x | 813.9 | ok |
| strip_16x64 | 1024 | float64 | 1 | numpy | 7.77 | 128.7 | 4.0x | 813.9 | ok |
| strip_16x64 | 1024 | float64 | 8 | cupy | 8.30 | 963.4 | 29.9x | 823.9 | ok |
| strip_16x64 | 1024 | float64 | 8 | numpy | 8.20 | 975.5 | 30.3x | 823.9 | ok |
| strip_16x64 | 1024 | float64 | 32 | cupy | 8.38 | 3817.8 | 118.6x | 849.9 | ok |
| strip_16x64 | 1024 | float64 | 32 | numpy | 8.43 | 3795.7 | 117.9x | 849.9 | ok |
| strip_16x64 | 1024 | float64 | 128 | cupy | 8.89 | 14395.3 | 447.3x | 963.9 | ok |
| strip_16x64 | 1024 | float64 | 128 | numpy | 9.09 | 14074.7 | 437.3x | 961.9 | ok |
| strip_16x64 | 1024 | float64 | 512 | cupy | 11.22 | 45632.7 | 1417.9x | 1419.9 | ok |
| strip_16x64 | 1024 | float64 | 512 | numpy | 12.01 | 42624.5 | 1324.4x | 1407.9 | ok |
| strip_16x64 | 1024 | float64 | 2048 | cupy | 20.23 | 101229.3 | 3145.3x | 3243.9 | ok |
| strip_16x64 | 1024 | float64 | 2048 | numpy | 24.60 | 83268.0 | 2587.2x | 3197.9 | ok |
| strip_16x64 | 1024 | float64 | 8192 | cupy | 70.13 | 116813.7 | 3629.5x | 3471.9 | ok |
| strip_16x64 | 1024 | float64 | 8192 | numpy | 89.05 | 91989.4 | 2858.2x | 3471.9 | ok |
| strip_16x64 | 1024 | float32 | 1 | cupy | 10.82 | 92.5 | 2.9x | 811.9 | ok |
| strip_16x64 | 1024 | float32 | 1 | numpy | 11.10 | 90.1 | 2.8x | 811.9 | ok |
| strip_16x64 | 1024 | float32 | 8 | cupy | 11.41 | 701.2 | 21.8x | 819.9 | ok |
| strip_16x64 | 1024 | float32 | 8 | numpy | 11.51 | 695.2 | 21.6x | 819.9 | ok |
| strip_16x64 | 1024 | float32 | 32 | cupy | 12.47 | 2565.3 | 79.7x | 845.9 | ok |
| strip_16x64 | 1024 | float32 | 32 | numpy | 11.41 | 2804.4 | 87.1x | 843.9 | ok |
| strip_16x64 | 1024 | float32 | 128 | cupy | 11.47 | 11158.9 | 346.7x | 935.9 | ok |
| strip_16x64 | 1024 | float32 | 128 | numpy | 11.67 | 10966.9 | 340.8x | 935.9 | ok |
| strip_16x64 | 1024 | float32 | 512 | cupy | 11.89 | 43052.1 | 1337.7x | 1305.9 | ok |
| strip_16x64 | 1024 | float32 | 512 | numpy | 13.01 | 39355.7 | 1222.8x | 1305.9 | ok |
| strip_16x64 | 1024 | float32 | 2048 | cupy | 21.80 | 93963.2 | 2919.5x | 2791.9 | ok |
| strip_16x64 | 1024 | float32 | 2048 | numpy | 26.35 | 77724.9 | 2415.0x | 2789.9 | ok |
| strip_16x64 | 1024 | float32 | 8192 | cupy | 71.67 | 114300.0 | 3551.4x | 4899.9 | ok |
| strip_16x64 | 1024 | float32 | 8192 | numpy | 90.61 | 90413.1 | 2809.2x | 4899.9 | ok |
| rashba12 | 144 | float64 | 1 | cupy | 7.15 | 139.8 | 14.2x | 815.9 | ok |
| rashba12 | 144 | float64 | 1 | numpy | 7.07 | 141.5 | 14.4x | 815.9 | ok |
| rashba12 | 144 | float64 | 8 | cupy | 7.52 | 1064.3 | 108.5x | 843.9 | ok |
| rashba12 | 144 | float64 | 8 | numpy | 7.59 | 1053.8 | 107.4x | 843.9 | ok |
| rashba12 | 144 | float64 | 32 | cupy | 7.74 | 4133.4 | 421.3x | 925.9 | ok |
| rashba12 | 144 | float64 | 32 | numpy | 7.61 | 4207.4 | 428.8x | 925.9 | ok |
| rashba12 | 144 | float64 | 128 | cupy | 8.61 | 14858.6 | 1514.5x | 1227.9 | ok |
| rashba12 | 144 | float64 | 128 | numpy | 8.79 | 14555.5 | 1483.6x | 1227.9 | ok |
| rashba12 | 144 | float64 | 512 | cupy | 16.60 | 30834.6 | 3142.9x | 2459.9 | ok |
| rashba12 | 144 | float64 | 512 | numpy | 17.67 | 28980.0 | 2953.9x | 2445.9 | ok |
| rashba12 | 144 | float64 | 2048 | cupy | 58.63 | 34929.7 | 3560.3x | 4403.9 | ok |
| rashba12 | 144 | float64 | 2048 | numpy | 59.34 | 34515.1 | 3518.1x | 4353.9 | ok |
| rashba12 | 144 | float64 | 8192 | cupy | 230.43 | 35551.1 | 3623.7x | 4467.9 | ok |
| rashba12 | 144 | float64 | 8192 | numpy | 233.19 | 35130.7 | 3580.8x | 4467.9 | ok |
| rashba12 | 144 | float32 | 1 | cupy | 7.08 | 141.3 | 14.4x | 813.9 | ok |
| rashba12 | 144 | float32 | 1 | numpy | 7.13 | 140.2 | 14.3x | 813.9 | ok |
| rashba12 | 144 | float32 | 8 | cupy | 8.00 | 1000.2 | 102.0x | 827.9 | ok |
| rashba12 | 144 | float32 | 8 | numpy | 7.64 | 1047.0 | 106.7x | 827.9 | ok |
| rashba12 | 144 | float32 | 32 | cupy | 7.44 | 4301.8 | 438.5x | 873.9 | ok |
| rashba12 | 144 | float32 | 32 | numpy | 7.57 | 4225.7 | 430.7x | 873.9 | ok |
| rashba12 | 144 | float32 | 128 | cupy | 7.69 | 16634.3 | 1695.5x | 1027.9 | ok |
| rashba12 | 144 | float32 | 128 | numpy | 7.79 | 16424.7 | 1674.1x | 1027.9 | ok |
| rashba12 | 144 | float32 | 512 | cupy | 12.30 | 41634.8 | 4243.8x | 1633.9 | ok |
| rashba12 | 144 | float32 | 512 | numpy | 12.48 | 41021.7 | 4181.3x | 1633.9 | ok |
| rashba12 | 144 | float32 | 2048 | cupy | 35.90 | 57048.8 | 5814.9x | 4105.9 | ok |
| rashba12 | 144 | float32 | 2048 | numpy | 37.02 | 55321.0 | 5638.8x | 4105.9 | ok |
| rashba12 | 144 | float32 | 8192 | cupy | 139.55 | 58703.1 | 5983.5x | 4377.9 | ok |
| rashba12 | 144 | float32 | 8192 | numpy | 142.30 | 57567.2 | 5867.7x | 4377.9 | ok |
| hall24 | 1152 | float64 | 1 | cupy | 20.26 | 49.3 | 2.7x | 819.9 | ok |
| hall24 | 1152 | float64 | 1 | numpy | 19.61 | 51.0 | 2.8x | 817.9 | ok |
| hall24 | 1152 | float64 | 8 | cupy | 18.66 | 428.7 | 23.2x | 837.9 | ok |
| hall24 | 1152 | float64 | 8 | numpy | 18.73 | 427.0 | 23.2x | 841.9 | ok |
| hall24 | 1152 | float64 | 32 | cupy | 18.73 | 1708.5 | 92.6x | 891.9 | ok |
| hall24 | 1152 | float64 | 32 | numpy | 19.03 | 1681.8 | 91.2x | 891.9 | ok |
| hall24 | 1152 | float64 | 128 | cupy | 19.32 | 6623.7 | 359.2x | 1091.9 | ok |
| hall24 | 1152 | float64 | 128 | numpy | 19.70 | 6498.7 | 352.4x | 1089.9 | ok |
| hall24 | 1152 | float64 | 512 | cupy | 23.07 | 22191.0 | 1203.2x | 1857.9 | ok |
| hall24 | 1152 | float64 | 512 | numpy | 24.41 | 20973.9 | 1137.2x | 1849.9 | ok |
| hall24 | 1152 | float64 | 2048 | cupy | 56.45 | 36279.0 | 1967.1x | 3339.9 | ok |
| hall24 | 1152 | float64 | 2048 | numpy | 61.77 | 33153.7 | 1797.7x | 3779.9 | ok |
| hall24 | 1152 | float64 | 8192 | cupy | 208.75 | 39243.7 | 2127.9x | 4185.9 | ok |
| hall24 | 1152 | float64 | 8192 | numpy | 230.89 | 35480.0 | 1923.8x | 4293.9 | ok |
| hall24 | 1152 | float32 | 1 | cupy | 22.34 | 44.8 | 2.4x | 815.9 | ok |
| hall24 | 1152 | float32 | 1 | numpy | 22.18 | 45.1 | 2.4x | 815.9 | ok |
| hall24 | 1152 | float32 | 8 | cupy | 20.85 | 383.8 | 20.8x | 829.9 | ok |
| hall24 | 1152 | float32 | 8 | numpy | 21.20 | 377.4 | 20.5x | 827.9 | ok |
| hall24 | 1152 | float32 | 32 | cupy | 21.26 | 1505.5 | 81.6x | 877.9 | ok |
| hall24 | 1152 | float32 | 32 | numpy | 21.49 | 1489.3 | 80.8x | 877.9 | ok |
| hall24 | 1152 | float32 | 128 | cupy | 21.40 | 5981.2 | 324.3x | 1029.9 | ok |
| hall24 | 1152 | float32 | 128 | numpy | 21.44 | 5971.0 | 323.8x | 1029.9 | ok |
| hall24 | 1152 | float32 | 512 | cupy | 21.91 | 23369.7 | 1267.2x | 1597.9 | ok |
| hall24 | 1152 | float32 | 512 | numpy | 23.20 | 22071.3 | 1196.8x | 1597.9 | ok |
| hall24 | 1152 | float32 | 2048 | cupy | 37.43 | 54708.4 | 2966.4x | 3905.9 | ok |
| hall24 | 1152 | float32 | 2048 | numpy | 42.95 | 47678.2 | 2585.2x | 3909.9 | ok |
| hall24 | 1152 | float32 | 8192 | cupy | 146.38 | 55962.3 | 3034.4x | 5015.9 | ok |
| hall24 | 1152 | float32 | 8192 | numpy | 167.73 | 48839.7 | 2648.2x | 4957.9 | ok |
