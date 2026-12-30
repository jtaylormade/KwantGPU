# KwantGPU System-Size & Batch-Size Scaling Summary

- Backend: `cuda` | Points/size: `8`

## System-Size Scaling (1D / 2D / 3D)

| Dim | Device | Sites | Orbs | Width | Method | CPU 1c (s) | FP64 Warm (ms) | FP32 Warm (ms) | RSS (MB) | VRAM (MB) | Status |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| 1D | majorana_1d | 100 | 400 | 1 | chain | 0.149 | 1.86 | 1.98 | 1681.1 | 1096.1 | ok |
| 1D | majorana_1d | 300 | 1200 | 1 | chain | 0.202 | 1.90 | 1.99 | 1681.1 | 1104.1 | ok |
| 1D | majorana_1d | 1000 | 4000 | 1 | chain | 0.406 | 1.90 | 2.01 | 1681.1 | 1116.1 | ok |
| 1D | majorana_1d | 3000 | 12000 | 1 | chain | 0.997 | 1.95 | 2.06 | 1681.1 | 1160.1 | ok |
| 1D | majorana_1d | 10000 | 40000 | 1 | chain | 3.201 | 2.28 | 2.16 | 1681.1 | 1314.1 | ok |
| 1D | majorana_1d | 30000 | 120000 | 1 | chain | skip | 4.21 | 3.46 | 2508.6 | 1572.1 | ok |
| 1D | majorana_1d | 100000 | 400000 | 1 | general | skip | 685.74 | 680.53 | 3328.8 | 3446.1 | ok |
| 2D | qpc | 98 | 98 | 7 | chain | 0.075 | 1.86 | 1.76 | 3413.9 | 1094.1 | ok |
| 2D | qpc | 300 | 300 | 12 | chain | 0.099 | 1.90 | 1.81 | 3413.9 | 1096.1 | ok |
| 2D | qpc | 990 | 990 | 22 | chain | 0.172 | 2.74 | 2.53 | 3413.9 | 1112.1 | ok |
| 2D | qpc | 3003 | 3003 | 39 | chain | 0.421 | 5.15 | 3.12 | 3413.9 | 1222.1 | ok |
| 2D | qpc | 10011 | 10011 | 71 | chain | skip | 9.67 | 7.72 | 3413.9 | 1818.1 | ok |
| 2D | qpc | 30012 | 30012 | 122 | quadtree | skip | 25.56 | 45.86 | 3413.9 | 1700.1 | ok |
| 2D | qpc | 99904 | 99904 | 224 | quadtree | skip | 86.33 | 155.00 | 3413.9 | 4172.1 | ok |
| 3D | majorana_3d | 99 | 396 | 9 | chain | 0.204 | 6.62 | 4.65 | 3512.9 | 1118.1 | ok |
| 3D | majorana_3d | 304 | 1216 | 16 | chain | 0.429 | 7.35 | 6.15 | 3512.9 | 1174.1 | ok |
| 3D | majorana_3d | 1008 | 4032 | 36 | chain | 1.870 | 20.83 | 17.03 | 3512.9 | 1664.1 | ok |
| 3D | majorana_3d | 2997 | 11988 | 81 | general | 10.413 | 160.83 | 139.20 | 3512.9 | 2210.1 | ok |
| 3D | — | 10000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by H100 driver wrapper for sites > 3000) |
| 3D | — | 30000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by H100 driver wrapper for sites > 3000) |
| 3D | — | 100000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by H100 driver wrapper for sites > 3000) |

## Batch-Size Scaling (`Scan.batch_devices`)

| Target | Sites | Precision | Batch | Out | Latency (ms) | Dev/s | Speedup vs 1c | VRAM (MB) | Status |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| majorana_1d | 100 | float64 | 1 | cupy | 2.23 | 448.6 | 8.7x | 1100.1 | ok |
| majorana_1d | 100 | float64 | 1 | numpy | 2.27 | 440.2 | 8.6x | 1100.1 | ok |
| majorana_1d | 100 | float64 | 8 | cupy | 2.28 | 3505.8 | 68.3x | 1102.1 | ok |
| majorana_1d | 100 | float64 | 8 | numpy | 2.33 | 3431.8 | 66.9x | 1102.1 | ok |
| majorana_1d | 100 | float64 | 32 | cupy | 2.28 | 14063.9 | 274.2x | 1108.1 | ok |
| majorana_1d | 100 | float64 | 32 | numpy | 2.34 | 13671.2 | 266.5x | 1108.1 | ok |
| majorana_1d | 100 | float64 | 128 | cupy | 2.30 | 55657.3 | 1085.0x | 1126.1 | ok |
| majorana_1d | 100 | float64 | 128 | numpy | 2.36 | 54252.4 | 1057.7x | 1126.1 | ok |
| majorana_1d | 100 | float64 | 512 | cupy | 2.33 | 220179.5 | 4292.4x | 1194.1 | ok |
| majorana_1d | 100 | float64 | 512 | numpy | 2.45 | 209306.9 | 4080.5x | 1194.1 | ok |
| majorana_1d | 100 | float64 | 2048 | cupy | 2.96 | 690781.1 | 13466.9x | 1452.1 | ok |
| majorana_1d | 100 | float64 | 2048 | numpy | 3.26 | 628118.0 | 12245.3x | 1452.1 | ok |
| majorana_1d | 100 | float64 | 8192 | cupy | 5.54 | 1479248.8 | 28838.2x | 2542.1 | ok |
| majorana_1d | 100 | float64 | 8192 | numpy | 6.22 | 1316786.3 | 25671.0x | 2542.1 | ok |
| majorana_1d | 100 | float32 | 1 | cupy | 2.37 | 422.4 | 8.2x | 1100.1 | ok |
| majorana_1d | 100 | float32 | 1 | numpy | 2.41 | 414.2 | 8.1x | 1100.1 | ok |
| majorana_1d | 100 | float32 | 8 | cupy | 2.39 | 3350.4 | 65.3x | 1100.1 | ok |
| majorana_1d | 100 | float32 | 8 | numpy | 2.44 | 3275.7 | 63.9x | 1100.1 | ok |
| majorana_1d | 100 | float32 | 32 | cupy | 2.37 | 13486.9 | 262.9x | 1102.1 | ok |
| majorana_1d | 100 | float32 | 32 | numpy | 2.45 | 13037.0 | 254.2x | 1102.1 | ok |
| majorana_1d | 100 | float32 | 128 | cupy | 2.39 | 53666.0 | 1046.2x | 1116.1 | ok |
| majorana_1d | 100 | float32 | 128 | numpy | 2.49 | 51494.5 | 1003.9x | 1116.1 | ok |
| majorana_1d | 100 | float32 | 512 | cupy | 2.39 | 213895.8 | 4169.9x | 1150.1 | ok |
| majorana_1d | 100 | float32 | 512 | numpy | 2.54 | 201244.3 | 3923.3x | 1148.1 | ok |
| majorana_1d | 100 | float32 | 2048 | cupy | 2.83 | 722851.2 | 14092.1x | 1284.1 | ok |
| majorana_1d | 100 | float32 | 2048 | numpy | 3.10 | 660877.3 | 12883.9x | 1284.1 | ok |
| majorana_1d | 100 | float32 | 8192 | cupy | 4.78 | 1712915.6 | 33393.6x | 1808.1 | ok |
| majorana_1d | 100 | float32 | 8192 | numpy | 5.37 | 1526538.1 | 29760.1x | 1808.1 | ok |
| strip_16x64 | 1024 | float64 | 1 | cupy | 4.11 | 243.3 | 5.4x | 1102.1 | ok |
| strip_16x64 | 1024 | float64 | 1 | numpy | 4.18 | 239.2 | 5.3x | 1102.1 | ok |
| strip_16x64 | 1024 | float64 | 8 | cupy | 4.46 | 1793.8 | 40.0x | 1112.1 | ok |
| strip_16x64 | 1024 | float64 | 8 | numpy | 4.51 | 1772.8 | 39.5x | 1112.1 | ok |
| strip_16x64 | 1024 | float64 | 32 | cupy | 4.45 | 7184.8 | 160.1x | 1138.1 | ok |
| strip_16x64 | 1024 | float64 | 32 | numpy | 4.58 | 6981.7 | 155.5x | 1138.1 | ok |
| strip_16x64 | 1024 | float64 | 128 | cupy | 4.64 | 27563.2 | 614.1x | 1252.1 | ok |
| strip_16x64 | 1024 | float64 | 128 | numpy | 4.86 | 26364.3 | 587.4x | 1252.1 | ok |
| strip_16x64 | 1024 | float64 | 512 | cupy | 5.37 | 95299.3 | 2123.2x | 1698.1 | ok |
| strip_16x64 | 1024 | float64 | 512 | numpy | 5.74 | 89122.7 | 1985.6x | 1698.1 | ok |
| strip_16x64 | 1024 | float64 | 2048 | cupy | 8.68 | 235879.5 | 5255.2x | 3532.1 | ok |
| strip_16x64 | 1024 | float64 | 2048 | numpy | 10.07 | 203305.9 | 4529.5x | 3532.1 | ok |
| strip_16x64 | 1024 | float64 | 8192 | cupy | 32.15 | 254835.7 | 5677.5x | 3836.1 | ok |
| strip_16x64 | 1024 | float64 | 8192 | numpy | 38.08 | 215107.2 | 4792.4x | 3844.1 | ok |
| strip_16x64 | 1024 | float32 | 1 | cupy | 4.47 | 223.6 | 5.0x | 1100.1 | ok |
| strip_16x64 | 1024 | float32 | 1 | numpy | 4.52 | 221.1 | 4.9x | 1102.1 | ok |
| strip_16x64 | 1024 | float32 | 8 | cupy | 9.72 | 823.2 | 18.3x | 1106.1 | ok |
| strip_16x64 | 1024 | float32 | 8 | numpy | 9.77 | 819.1 | 18.2x | 1106.1 | ok |
| strip_16x64 | 1024 | float32 | 32 | cupy | 4.69 | 6827.9 | 152.1x | 1120.1 | ok |
| strip_16x64 | 1024 | float32 | 32 | numpy | 4.81 | 6651.5 | 148.2x | 1120.1 | ok |
| strip_16x64 | 1024 | float32 | 128 | cupy | 10.16 | 12595.5 | 280.6x | 1176.1 | ok |
| strip_16x64 | 1024 | float32 | 128 | numpy | 10.34 | 12374.6 | 275.7x | 1176.1 | ok |
| strip_16x64 | 1024 | float32 | 512 | cupy | 10.76 | 47577.3 | 1060.0x | 1404.1 | ok |
| strip_16x64 | 1024 | float32 | 512 | numpy | 11.21 | 45670.2 | 1017.5x | 1404.1 | ok |
| strip_16x64 | 1024 | float32 | 2048 | cupy | 17.81 | 115020.2 | 2562.5x | 2316.1 | ok |
| strip_16x64 | 1024 | float32 | 2048 | numpy | 19.14 | 106992.1 | 2383.7x | 2310.1 | ok |
| strip_16x64 | 1024 | float32 | 8192 | cupy | 34.90 | 234749.9 | 5230.0x | 3892.1 | ok |
| strip_16x64 | 1024 | float32 | 8192 | numpy | 40.64 | 201583.3 | 4491.1x | 3892.1 | ok |
| rashba12 | 144 | float64 | 1 | cupy | 3.73 | 267.8 | 13.5x | 1106.1 | ok |
| rashba12 | 144 | float64 | 1 | numpy | 3.79 | 264.1 | 13.3x | 1104.1 | ok |
| rashba12 | 144 | float64 | 8 | cupy | 3.90 | 2049.4 | 103.0x | 1134.1 | ok |
| rashba12 | 144 | float64 | 8 | numpy | 3.93 | 2035.1 | 102.3x | 1134.1 | ok |
| rashba12 | 144 | float64 | 32 | cupy | 3.89 | 8228.5 | 413.4x | 1214.1 | ok |
| rashba12 | 144 | float64 | 32 | numpy | 3.98 | 8030.8 | 403.5x | 1214.1 | ok |
| rashba12 | 144 | float64 | 128 | cupy | 4.66 | 27492.5 | 1381.3x | 1516.1 | ok |
| rashba12 | 144 | float64 | 128 | numpy | 4.70 | 27224.5 | 1367.9x | 1516.1 | ok |
| rashba12 | 144 | float64 | 512 | cupy | 9.05 | 56578.1 | 2842.7x | 2748.1 | ok |
| rashba12 | 144 | float64 | 512 | numpy | 9.18 | 55790.8 | 2803.2x | 2734.1 | ok |
| rashba12 | 144 | float64 | 2048 | cupy | 30.97 | 66130.6 | 3322.7x | 4692.1 | ok |
| rashba12 | 144 | float64 | 2048 | numpy | 31.28 | 65473.7 | 3289.7x | 4642.1 | ok |
| rashba12 | 144 | float64 | 8192 | cupy | 121.95 | 67176.0 | 3375.2x | 5224.1 | ok |
| rashba12 | 144 | float64 | 8192 | numpy | 122.81 | 66704.3 | 3351.5x | 4648.1 | ok |
| rashba12 | 144 | float32 | 1 | cupy | 3.69 | 271.1 | 13.6x | 1102.1 | ok |
| rashba12 | 144 | float32 | 1 | numpy | 3.73 | 267.8 | 13.5x | 1102.1 | ok |
| rashba12 | 144 | float32 | 8 | cupy | 3.91 | 2045.4 | 102.8x | 1112.1 | ok |
| rashba12 | 144 | float32 | 8 | numpy | 3.97 | 2017.3 | 101.4x | 1112.1 | ok |
| rashba12 | 144 | float32 | 32 | cupy | 3.98 | 8037.1 | 403.8x | 1150.1 | ok |
| rashba12 | 144 | float32 | 32 | numpy | 4.04 | 7914.9 | 397.7x | 1150.1 | ok |
| rashba12 | 144 | float32 | 128 | cupy | 35.10 | 3646.8 | 183.2x | 1272.1 | ok |
| rashba12 | 144 | float32 | 128 | numpy | 35.10 | 3646.7 | 183.2x | 1272.1 | ok |
| rashba12 | 144 | float32 | 512 | cupy | 37.44 | 13676.0 | 687.1x | 1748.1 | ok |
| rashba12 | 144 | float32 | 512 | numpy | 37.56 | 13631.1 | 684.9x | 1748.1 | ok |
| rashba12 | 144 | float32 | 2048 | cupy | 49.79 | 41132.0 | 2066.7x | 3700.1 | ok |
| rashba12 | 144 | float32 | 2048 | numpy | 50.05 | 40919.2 | 2056.0x | 3700.1 | ok |
| rashba12 | 144 | float32 | 8192 | cupy | 104.65 | 78280.6 | 3933.2x | 4070.1 | ok |
| rashba12 | 144 | float32 | 8192 | numpy | 107.21 | 76412.0 | 3839.3x | 4070.1 | ok |
| hall24 | 1152 | float64 | 1 | cupy | 8.91 | 112.2 | 4.0x | 1108.1 | ok |
| hall24 | 1152 | float64 | 1 | numpy | 8.95 | 111.8 | 4.0x | 1108.1 | ok |
| hall24 | 1152 | float64 | 8 | cupy | 8.13 | 984.2 | 35.2x | 1130.1 | ok |
| hall24 | 1152 | float64 | 8 | numpy | 8.19 | 976.7 | 35.0x | 1130.1 | ok |
| hall24 | 1152 | float64 | 32 | cupy | 8.15 | 3928.0 | 140.6x | 1188.1 | ok |
| hall24 | 1152 | float64 | 32 | numpy | 8.26 | 3872.3 | 138.6x | 1188.1 | ok |
| hall24 | 1152 | float64 | 128 | cupy | 8.31 | 15404.0 | 551.3x | 1408.1 | ok |
| hall24 | 1152 | float64 | 128 | numpy | 8.52 | 15022.7 | 537.7x | 1406.1 | ok |
| hall24 | 1152 | float64 | 512 | cupy | 10.07 | 50834.4 | 1819.4x | 2254.1 | ok |
| hall24 | 1152 | float64 | 512 | numpy | 10.48 | 48855.9 | 1748.6x | 2246.1 | ok |
| hall24 | 1152 | float64 | 2048 | cupy | 27.98 | 73186.0 | 2619.4x | 3892.1 | ok |
| hall24 | 1152 | float64 | 2048 | numpy | 29.48 | 69459.3 | 2486.0x | 4156.1 | ok |
| hall24 | 1152 | float64 | 8192 | cupy | 107.29 | 76354.6 | 2732.8x | 4652.1 | ok |
| hall24 | 1152 | float64 | 8192 | numpy | 111.96 | 73166.6 | 2618.7x | 4670.1 | ok |
| hall24 | 1152 | float32 | 1 | cupy | 8.95 | 111.8 | 4.0x | 1104.1 | ok |
| hall24 | 1152 | float32 | 1 | numpy | 9.06 | 110.4 | 4.0x | 1104.1 | ok |
| hall24 | 1152 | float32 | 8 | cupy | 8.18 | 978.3 | 35.0x | 1116.1 | ok |
| hall24 | 1152 | float32 | 8 | numpy | 8.27 | 966.8 | 34.6x | 1114.1 | ok |
| hall24 | 1152 | float32 | 32 | cupy | 55.91 | 572.4 | 20.5x | 1148.1 | ok |
| hall24 | 1152 | float32 | 32 | numpy | 55.90 | 572.4 | 20.5x | 1150.1 | ok |
| hall24 | 1152 | float32 | 128 | cupy | 56.03 | 2284.6 | 81.8x | 1278.1 | ok |
| hall24 | 1152 | float32 | 128 | numpy | 56.39 | 2270.1 | 81.2x | 1278.1 | ok |
| hall24 | 1152 | float32 | 512 | cupy | 57.03 | 8977.5 | 321.3x | 1690.1 | ok |
| hall24 | 1152 | float32 | 512 | numpy | 57.53 | 8899.0 | 318.5x | 1690.1 | ok |
| hall24 | 1152 | float32 | 2048 | cupy | 64.15 | 31922.8 | 1142.5x | 3406.1 | ok |
| hall24 | 1152 | float32 | 2048 | numpy | 66.67 | 30720.5 | 1099.5x | 3406.1 | ok |
| hall24 | 1152 | float32 | 8192 | cupy | 113.52 | 72165.1 | 2582.8x | 4680.1 | ok |
| hall24 | 1152 | float32 | 8192 | numpy | 120.54 | 67962.9 | 2432.4x | 4684.1 | ok |
