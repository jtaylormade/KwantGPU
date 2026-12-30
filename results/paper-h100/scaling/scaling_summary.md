# KwantGPU System-Size & Batch-Size Scaling Summary

- Backend: `cuda` | Points/size: `8`

## System-Size Scaling (1D / 2D / 3D)

| Dim | Device | Sites | Orbs | Width | Method | CPU 1c (s) | FP64 Warm (ms) | FP32 Warm (ms) | RSS (MB) | VRAM (MB) | Status |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| 1D | majorana_1d | 100 | 400 | 1 | chain | 0.146 | 30.30 | 31.38 | 1574.0 | 924.1 | ok |
| 1D | majorana_1d | 300 | 1200 | 1 | chain | 0.206 | 30.95 | 35.59 | 1574.0 | 906.1 | ok |
| 1D | majorana_1d | 1000 | 4000 | 1 | chain | 0.410 | 31.03 | 32.69 | 1574.0 | 918.1 | ok |
| 1D | majorana_1d | 3000 | 12000 | 1 | general | 1.032 | 1610.75 | 1603.67 | 1574.0 | 960.1 | ok |
| 1D | majorana_1d | 10000 | 40000 | 1 | general | 3.220 | 4431.65 | 4435.44 | 1574.0 | 1066.1 | ok |
| 1D | majorana_1d | 30000 | 120000 | 1 | general | skip | 12666.32 | 12720.28 | 1574.0 | 1256.1 | ok |
| 1D | majorana_1d | 100000 | 400000 | 1 | general | skip | 42058.76 | 42009.57 | 2252.2 | 2024.1 | ok |
| 2D | qpc | 98 | 98 | 7 | chain | 0.084 | 10.89 | 10.86 | 2435.4 | 1236.1 | ok |
| 2D | qpc | 300 | 300 | 12 | chain | 0.096 | 11.07 | 10.99 | 2435.4 | 1238.1 | ok |
| 2D | qpc | 990 | 990 | 22 | chain | 0.170 | 18.45 | 17.96 | 2435.4 | 1254.1 | ok |
| 2D | qpc | 3003 | 3003 | 39 | chain | 0.448 | 39.09 | 18.18 | 2435.4 | 1364.1 | ok |
| 2D | qpc | 10011 | 10011 | 71 | chain | skip | 45.71 | 40.51 | 2435.4 | 1958.1 | ok |
| 2D | qpc | 30012 | 30012 | 122 | general | skip | 3003.03 | 3000.07 | 2435.4 | 1544.1 | ok |
| 2D | qpc | 99904 | 99904 | 224 | general | skip | 9935.69 | 9978.20 | 2435.4 | 2996.1 | ok |
| 3D | majorana_3d | 99 | 396 | 9 | chain | 0.206 | 53.86 | 38.32 | 2435.4 | 1282.1 | ok |
| 3D | majorana_3d | 304 | 1216 | 16 | chain | 0.444 | 58.76 | 52.64 | 2435.4 | 1408.1 | ok |
| 3D | majorana_3d | 1008 | 4032 | 36 | chain | 1.868 | 71.34 | 59.86 | 2435.4 | 2550.1 | ok |
| 3D | majorana_3d | 2997 | 11988 | 81 | general | 10.580 | 6311.44 | 6303.75 | 2435.4 | 2388.1 | ok |
| 3D | — | 10000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by H100 driver wrapper for sites > 3000) |
| 3D | — | 30000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by H100 driver wrapper for sites > 3000) |
| 3D | — | 100000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by H100 driver wrapper for sites > 3000) |

## Batch-Size Scaling (`Scan.batch_devices`)

| Target | Sites | Precision | Batch | Out | Latency (ms) | Dev/s | Speedup vs 1c | VRAM (MB) | Status |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| majorana_1d | 100 | float64 | 1 | cupy | 5.41 | 185.0 | 3.5x | 1288.1 | ok |
| majorana_1d | 100 | float64 | 1 | numpy | 5.48 | 182.6 | 3.4x | 1286.1 | ok |
| majorana_1d | 100 | float64 | 8 | cupy | 5.45 | 1467.9 | 27.5x | 1288.1 | ok |
| majorana_1d | 100 | float64 | 8 | numpy | 5.49 | 1457.2 | 27.3x | 1288.1 | ok |
| majorana_1d | 100 | float64 | 32 | cupy | 5.50 | 5818.9 | 109.0x | 1294.1 | ok |
| majorana_1d | 100 | float64 | 32 | numpy | 5.62 | 5697.3 | 106.7x | 1294.1 | ok |
| majorana_1d | 100 | float64 | 128 | cupy | 5.50 | 23274.3 | 435.9x | 1312.1 | ok |
| majorana_1d | 100 | float64 | 128 | numpy | 5.58 | 22944.7 | 429.7x | 1312.1 | ok |
| majorana_1d | 100 | float64 | 512 | cupy | 5.50 | 93094.7 | 1743.4x | 1380.1 | ok |
| majorana_1d | 100 | float64 | 512 | numpy | 5.67 | 90350.2 | 1692.0x | 1380.1 | ok |
| majorana_1d | 100 | float64 | 2048 | cupy | 6.19 | 330674.1 | 6192.7x | 1638.1 | ok |
| majorana_1d | 100 | float64 | 2048 | numpy | 6.49 | 315557.5 | 5909.6x | 1638.1 | ok |
| majorana_1d | 100 | float64 | 8192 | cupy | 8.78 | 932553.1 | 17464.4x | 2728.1 | ok |
| majorana_1d | 100 | float64 | 8192 | numpy | 9.46 | 865590.5 | 16210.4x | 2728.1 | ok |
| majorana_1d | 100 | float32 | 1 | cupy | 5.59 | 178.9 | 3.4x | 1286.1 | ok |
| majorana_1d | 100 | float32 | 1 | numpy | 5.64 | 177.2 | 3.3x | 1286.1 | ok |
| majorana_1d | 100 | float32 | 8 | cupy | 5.54 | 1443.1 | 27.0x | 1286.1 | ok |
| majorana_1d | 100 | float32 | 8 | numpy | 5.64 | 1417.5 | 26.5x | 1286.1 | ok |
| majorana_1d | 100 | float32 | 32 | cupy | 5.58 | 5739.9 | 107.5x | 1290.1 | ok |
| majorana_1d | 100 | float32 | 32 | numpy | 5.67 | 5639.2 | 105.6x | 1290.1 | ok |
| majorana_1d | 100 | float32 | 128 | cupy | 5.59 | 22890.6 | 428.7x | 1300.1 | ok |
| majorana_1d | 100 | float32 | 128 | numpy | 5.71 | 22427.8 | 420.0x | 1300.1 | ok |
| majorana_1d | 100 | float32 | 512 | cupy | 7.29 | 70204.7 | 1314.8x | 1334.1 | ok |
| majorana_1d | 100 | float32 | 512 | numpy | 5.77 | 88758.7 | 1662.2x | 1334.1 | ok |
| majorana_1d | 100 | float32 | 2048 | cupy | 6.11 | 335087.9 | 6275.4x | 1470.1 | ok |
| majorana_1d | 100 | float32 | 2048 | numpy | 6.41 | 319583.3 | 5985.0x | 1466.1 | ok |
| majorana_1d | 100 | float32 | 8192 | cupy | 8.41 | 974271.2 | 18245.7x | 2008.1 | ok |
| majorana_1d | 100 | float32 | 8192 | numpy | 9.07 | 903077.9 | 16912.4x | 2008.1 | ok |
| strip_16x64 | 1024 | float64 | 1 | cupy | 4.17 | 240.0 | 5.3x | 1288.1 | ok |
| strip_16x64 | 1024 | float64 | 1 | numpy | 4.21 | 237.4 | 5.2x | 1288.1 | ok |
| strip_16x64 | 1024 | float64 | 8 | cupy | 4.53 | 1767.4 | 38.8x | 1298.1 | ok |
| strip_16x64 | 1024 | float64 | 8 | numpy | 4.59 | 1742.8 | 38.2x | 1298.1 | ok |
| strip_16x64 | 1024 | float64 | 32 | cupy | 4.57 | 7001.3 | 153.5x | 1326.1 | ok |
| strip_16x64 | 1024 | float64 | 32 | numpy | 4.62 | 6924.9 | 151.8x | 1326.1 | ok |
| strip_16x64 | 1024 | float64 | 128 | cupy | 4.69 | 27272.8 | 598.0x | 1438.1 | ok |
| strip_16x64 | 1024 | float64 | 128 | numpy | 4.87 | 26307.9 | 576.8x | 1436.1 | ok |
| strip_16x64 | 1024 | float64 | 512 | cupy | 5.42 | 94386.3 | 2069.6x | 1894.1 | ok |
| strip_16x64 | 1024 | float64 | 512 | numpy | 5.91 | 86700.0 | 1901.0x | 1884.1 | ok |
| strip_16x64 | 1024 | float64 | 2048 | cupy | 8.73 | 234677.5 | 5145.7x | 3718.1 | ok |
| strip_16x64 | 1024 | float64 | 2048 | numpy | 10.15 | 201729.9 | 4423.2x | 3672.1 | ok |
| strip_16x64 | 1024 | float64 | 8192 | cupy | 32.54 | 251734.6 | 5519.7x | 3946.1 | ok |
| strip_16x64 | 1024 | float64 | 8192 | numpy | 38.57 | 212403.6 | 4657.3x | 3946.1 | ok |
| strip_16x64 | 1024 | float32 | 1 | cupy | 4.17 | 239.6 | 5.3x | 1286.1 | ok |
| strip_16x64 | 1024 | float32 | 1 | numpy | 4.21 | 237.4 | 5.2x | 1286.1 | ok |
| strip_16x64 | 1024 | float32 | 8 | cupy | 4.42 | 1810.5 | 39.7x | 1292.1 | ok |
| strip_16x64 | 1024 | float32 | 8 | numpy | 4.50 | 1777.8 | 39.0x | 1292.1 | ok |
| strip_16x64 | 1024 | float32 | 32 | cupy | 4.47 | 7163.5 | 157.1x | 1306.1 | ok |
| strip_16x64 | 1024 | float32 | 32 | numpy | 5.33 | 6001.5 | 131.6x | 1306.1 | ok |
| strip_16x64 | 1024 | float32 | 128 | cupy | 4.54 | 28180.9 | 617.9x | 1362.1 | ok |
| strip_16x64 | 1024 | float32 | 128 | numpy | 4.78 | 26801.4 | 587.7x | 1362.1 | ok |
| strip_16x64 | 1024 | float32 | 512 | cupy | 5.20 | 98482.6 | 2159.4x | 1590.1 | ok |
| strip_16x64 | 1024 | float32 | 512 | numpy | 5.58 | 91726.3 | 2011.2x | 1590.1 | ok |
| strip_16x64 | 1024 | float32 | 2048 | cupy | 12.05 | 169992.2 | 3727.3x | 2502.1 | ok |
| strip_16x64 | 1024 | float32 | 2048 | numpy | 13.42 | 152607.9 | 3346.2x | 2496.1 | ok |
| strip_16x64 | 1024 | float32 | 8192 | cupy | 27.33 | 299796.0 | 6573.5x | 4078.1 | ok |
| strip_16x64 | 1024 | float32 | 8192 | numpy | 33.29 | 246048.0 | 5395.0x | 4054.1 | ok |
| rashba12 | 144 | float64 | 1 | cupy | 3.92 | 255.2 | 12.7x | 1292.1 | ok |
| rashba12 | 144 | float64 | 1 | numpy | 3.94 | 254.0 | 12.6x | 1290.1 | ok |
| rashba12 | 144 | float64 | 8 | cupy | 4.04 | 1981.6 | 98.7x | 1320.1 | ok |
| rashba12 | 144 | float64 | 8 | numpy | 4.09 | 1954.4 | 97.3x | 1320.1 | ok |
| rashba12 | 144 | float64 | 32 | cupy | 4.06 | 7872.6 | 392.0x | 1400.1 | ok |
| rashba12 | 144 | float64 | 32 | numpy | 4.12 | 7759.8 | 386.4x | 1400.1 | ok |
| rashba12 | 144 | float64 | 128 | cupy | 4.77 | 26816.2 | 1335.2x | 1702.1 | ok |
| rashba12 | 144 | float64 | 128 | numpy | 4.88 | 26248.0 | 1306.9x | 1702.1 | ok |
| rashba12 | 144 | float64 | 512 | cupy | 9.21 | 55595.8 | 2768.2x | 2934.1 | ok |
| rashba12 | 144 | float64 | 512 | numpy | 9.38 | 54612.7 | 2719.3x | 2920.1 | ok |
| rashba12 | 144 | float64 | 2048 | cupy | 30.99 | 66078.2 | 3290.2x | 4878.1 | ok |
| rashba12 | 144 | float64 | 2048 | numpy | 31.74 | 64526.2 | 3212.9x | 4828.1 | ok |
| rashba12 | 144 | float64 | 8192 | cupy | 121.52 | 67410.7 | 3356.5x | 4942.1 | ok |
| rashba12 | 144 | float64 | 8192 | numpy | 122.36 | 66948.5 | 3333.5x | 4942.1 | ok |
| rashba12 | 144 | float32 | 1 | cupy | 3.55 | 281.9 | 14.0x | 1288.1 | ok |
| rashba12 | 144 | float32 | 1 | numpy | 3.58 | 279.6 | 13.9x | 1288.1 | ok |
| rashba12 | 144 | float32 | 8 | cupy | 3.79 | 2108.5 | 105.0x | 1298.1 | ok |
| rashba12 | 144 | float32 | 8 | numpy | 3.85 | 2078.9 | 103.5x | 1298.1 | ok |
| rashba12 | 144 | float32 | 32 | cupy | 3.84 | 8325.5 | 414.5x | 1336.1 | ok |
| rashba12 | 144 | float32 | 32 | numpy | 3.90 | 8208.5 | 408.7x | 1336.1 | ok |
| rashba12 | 144 | float32 | 128 | cupy | 4.09 | 31261.8 | 1556.6x | 1458.1 | ok |
| rashba12 | 144 | float32 | 128 | numpy | 4.16 | 30788.7 | 1533.0x | 1458.1 | ok |
| rashba12 | 144 | float32 | 512 | cupy | 8.82 | 58046.9 | 2890.3x | 1934.1 | ok |
| rashba12 | 144 | float32 | 512 | numpy | 6.61 | 77470.3 | 3857.4x | 1934.1 | ok |
| rashba12 | 144 | float32 | 2048 | cupy | 17.82 | 114936.3 | 5722.9x | 3886.1 | ok |
| rashba12 | 144 | float32 | 2048 | numpy | 18.15 | 112854.9 | 5619.3x | 3886.1 | ok |
| rashba12 | 144 | float32 | 8192 | cupy | 68.89 | 118922.0 | 5921.3x | 4256.1 | ok |
| rashba12 | 144 | float32 | 8192 | numpy | 69.70 | 117539.6 | 5852.5x | 4256.1 | ok |
| hall24 | 1152 | float64 | 1 | cupy | 9.90 | 101.0 | 3.6x | 1294.1 | ok |
| hall24 | 1152 | float64 | 1 | numpy | 10.01 | 99.9 | 3.6x | 1294.1 | ok |
| hall24 | 1152 | float64 | 8 | cupy | 9.25 | 864.4 | 31.0x | 1314.1 | ok |
| hall24 | 1152 | float64 | 8 | numpy | 9.39 | 852.3 | 30.5x | 1316.1 | ok |
| hall24 | 1152 | float64 | 32 | cupy | 9.30 | 3441.0 | 123.2x | 1366.1 | ok |
| hall24 | 1152 | float64 | 32 | numpy | 9.42 | 3397.1 | 121.7x | 1364.1 | ok |
| hall24 | 1152 | float64 | 128 | cupy | 9.53 | 13429.4 | 481.0x | 1566.1 | ok |
| hall24 | 1152 | float64 | 128 | numpy | 9.77 | 13106.2 | 469.4x | 1562.1 | ok |
| hall24 | 1152 | float64 | 512 | cupy | 11.36 | 45063.8 | 1614.0x | 2332.1 | ok |
| hall24 | 1152 | float64 | 512 | numpy | 11.77 | 43496.4 | 1557.9x | 2324.1 | ok |
| hall24 | 1152 | float64 | 2048 | cupy | 28.72 | 71320.0 | 2554.4x | 3814.1 | ok |
| hall24 | 1152 | float64 | 2048 | numpy | 30.42 | 67330.8 | 2411.5x | 4254.1 | ok |
| hall24 | 1152 | float64 | 8192 | cupy | 105.82 | 77414.3 | 2772.7x | 4660.1 | ok |
| hall24 | 1152 | float64 | 8192 | numpy | 113.61 | 72107.7 | 2582.6x | 4768.1 | ok |
| hall24 | 1152 | float32 | 1 | cupy | 9.79 | 102.2 | 3.7x | 1290.1 | ok |
| hall24 | 1152 | float32 | 1 | numpy | 9.83 | 101.7 | 3.6x | 1290.1 | ok |
| hall24 | 1152 | float32 | 8 | cupy | 9.08 | 881.0 | 31.6x | 1300.1 | ok |
| hall24 | 1152 | float32 | 8 | numpy | 9.15 | 874.2 | 31.3x | 1300.1 | ok |
| hall24 | 1152 | float32 | 32 | cupy | 9.15 | 3497.3 | 125.3x | 1326.1 | ok |
| hall24 | 1152 | float32 | 32 | numpy | 9.27 | 3452.9 | 123.7x | 1326.1 | ok |
| hall24 | 1152 | float32 | 128 | cupy | 9.34 | 13700.2 | 490.7x | 1436.1 | ok |
| hall24 | 1152 | float32 | 128 | numpy | 9.58 | 13359.6 | 478.5x | 1434.1 | ok |
| hall24 | 1152 | float32 | 512 | cupy | 10.32 | 49628.3 | 1777.5x | 1822.1 | ok |
| hall24 | 1152 | float32 | 512 | numpy | 10.80 | 47413.5 | 1698.2x | 1822.1 | ok |
| hall24 | 1152 | float32 | 2048 | cupy | 17.01 | 120392.6 | 4312.0x | 3376.1 | ok |
| hall24 | 1152 | float32 | 2048 | numpy | 18.64 | 109847.3 | 3934.3x | 3376.1 | ok |
| hall24 | 1152 | float32 | 8192 | cupy | 64.58 | 126857.0 | 4543.5x | 4688.1 | ok |
| hall24 | 1152 | float32 | 8192 | numpy | 72.13 | 113575.0 | 4067.8x | 4296.1 | ok |
