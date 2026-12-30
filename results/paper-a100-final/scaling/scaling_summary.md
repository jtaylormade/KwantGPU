# KwantGPU System-Size & Batch-Size Scaling Summary

- Backend: `cuda` | Points/size: `8`

## System-Size Scaling (1D / 2D / 3D)

| Dim | Device | Sites | Orbs | Width | Method | CPU 1c (s) | FP64 Warm (ms) | FP32 Warm (ms) | RSS (MB) | VRAM (MB) | Status |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| 1D | majorana_1d | 100 | 400 | 1 | chain | 0.220 | 3.17 | 3.38 | 1733.8 | 644.1 | ok |
| 1D | majorana_1d | 300 | 1200 | 1 | chain | 0.304 | 3.25 | 3.41 | 1733.8 | 652.1 | ok |
| 1D | majorana_1d | 1000 | 4000 | 1 | chain | 0.599 | 3.28 | 3.43 | 1733.8 | 664.1 | ok |
| 1D | majorana_1d | 3000 | 12000 | 1 | chain | 1.466 | 3.32 | 3.36 | 1733.8 | 708.1 | ok |
| 1D | majorana_1d | 10000 | 40000 | 1 | chain | 4.614 | 4.06 | 3.88 | 1733.8 | 862.1 | ok |
| 1D | majorana_1d | 30000 | 120000 | 1 | chain | skip | 8.67 | 6.92 | 2454.9 | 1120.1 | ok |
| 1D | majorana_1d | 100000 | 400000 | 1 | general | skip | 830.46 | 805.65 | 3273.9 | 2986.1 | ok |
| 2D | qpc | 98 | 98 | 7 | chain | 0.108 | 2.65 | 2.58 | 3359.5 | 692.1 | ok |
| 2D | qpc | 300 | 300 | 12 | chain | 0.143 | 2.75 | 2.65 | 3359.5 | 694.1 | ok |
| 2D | qpc | 990 | 990 | 22 | chain | 0.240 | 4.38 | 4.59 | 3359.5 | 710.1 | ok |
| 2D | qpc | 3003 | 3003 | 39 | chain | 0.562 | 9.37 | 5.05 | 3359.5 | 820.1 | ok |
| 2D | qpc | 10011 | 10011 | 71 | chain | skip | 17.65 | 14.08 | 3359.5 | 1414.1 | ok |
| 2D | qpc | 30012 | 30012 | 122 | quadtree | skip | 49.76 | 87.60 | 3359.5 | 1296.1 | ok |
| 2D | qpc | 99904 | 99904 | 224 | quadtree | skip | 145.96 | 257.58 | 3386.5 | 3768.1 | ok |
| 3D | majorana_3d | 99 | 396 | 9 | chain | 0.348 | 11.63 | 7.92 | 3460.3 | 714.1 | ok |
| 3D | majorana_3d | 304 | 1216 | 16 | chain | 0.668 | 13.29 | 10.80 | 3460.3 | 770.1 | ok |
| 3D | majorana_3d | 1008 | 4032 | 36 | chain | 2.589 | 36.59 | 29.75 | 3460.3 | 1260.1 | ok |
| 3D | majorana_3d | 2997 | 11988 | 81 | general | 14.302 | 216.28 | 183.85 | 3460.3 | 1694.1 | ok |
| 3D | — | 10000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by A100 driver wrapper for sites > 3000) |
| 3D | — | 30000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by A100 driver wrapper for sites > 3000) |
| 3D | — | 100000 | — | — | — | — | — | — | — | — | skipped_cost_guard (3D general-LU CPU/GPU exceeded practical runtime budget (40k+ orbitals, dense 3D cross-section); guard applied by A100 driver wrapper for sites > 3000) |

## Batch-Size Scaling (`Scan.batch_devices`)

| Target | Sites | Precision | Batch | Out | Latency (ms) | Dev/s | Speedup vs 1c | VRAM (MB) | Status |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| majorana_1d | 100 | float64 | 1 | cupy | 3.74 | 267.3 | 10.2x | 696.1 | ok |
| majorana_1d | 100 | float64 | 1 | numpy | 3.84 | 260.6 | 9.9x | 696.1 | ok |
| majorana_1d | 100 | float64 | 8 | cupy | 3.84 | 2082.2 | 79.3x | 698.1 | ok |
| majorana_1d | 100 | float64 | 8 | numpy | 3.92 | 2043.3 | 77.8x | 698.1 | ok |
| majorana_1d | 100 | float64 | 32 | cupy | 3.85 | 8321.8 | 317.0x | 704.1 | ok |
| majorana_1d | 100 | float64 | 32 | numpy | 3.92 | 8152.9 | 310.6x | 704.1 | ok |
| majorana_1d | 100 | float64 | 128 | cupy | 3.87 | 33093.6 | 1260.7x | 722.1 | ok |
| majorana_1d | 100 | float64 | 128 | numpy | 3.96 | 32322.7 | 1231.4x | 722.1 | ok |
| majorana_1d | 100 | float64 | 512 | cupy | 4.27 | 119887.7 | 4567.2x | 790.1 | ok |
| majorana_1d | 100 | float64 | 512 | numpy | 4.62 | 110928.8 | 4225.9x | 790.1 | ok |
| majorana_1d | 100 | float64 | 2048 | cupy | 5.49 | 372946.9 | 14207.7x | 1048.1 | ok |
| majorana_1d | 100 | float64 | 2048 | numpy | 5.70 | 359195.2 | 13683.8x | 1048.1 | ok |
| majorana_1d | 100 | float64 | 8192 | cupy | 11.20 | 731217.6 | 27856.2x | 2138.1 | ok |
| majorana_1d | 100 | float64 | 8192 | numpy | 12.76 | 642007.7 | 24457.7x | 2138.1 | ok |
| majorana_1d | 100 | float32 | 1 | cupy | 3.98 | 251.5 | 9.6x | 696.1 | ok |
| majorana_1d | 100 | float32 | 1 | numpy | 4.10 | 244.0 | 9.3x | 696.1 | ok |
| majorana_1d | 100 | float32 | 8 | cupy | 4.07 | 1967.4 | 74.9x | 696.1 | ok |
| majorana_1d | 100 | float32 | 8 | numpy | 4.46 | 1792.9 | 68.3x | 696.1 | ok |
| majorana_1d | 100 | float32 | 32 | cupy | 4.54 | 7055.6 | 268.8x | 698.1 | ok |
| majorana_1d | 100 | float32 | 32 | numpy | 4.16 | 7686.0 | 292.8x | 698.1 | ok |
| majorana_1d | 100 | float32 | 128 | cupy | 4.13 | 31025.9 | 1182.0x | 712.1 | ok |
| majorana_1d | 100 | float32 | 128 | numpy | 4.21 | 30430.6 | 1159.3x | 712.1 | ok |
| majorana_1d | 100 | float32 | 512 | cupy | 4.16 | 122932.3 | 4683.2x | 746.1 | ok |
| majorana_1d | 100 | float32 | 512 | numpy | 4.23 | 121008.2 | 4609.9x | 744.1 | ok |
| majorana_1d | 100 | float32 | 2048 | cupy | 5.23 | 391647.4 | 14920.1x | 880.1 | ok |
| majorana_1d | 100 | float32 | 2048 | numpy | 5.38 | 380607.0 | 14499.5x | 880.1 | ok |
| majorana_1d | 100 | float32 | 8192 | cupy | 9.74 | 840855.0 | 32032.9x | 1404.1 | ok |
| majorana_1d | 100 | float32 | 8192 | numpy | 10.57 | 775306.1 | 29535.8x | 1404.1 | ok |
| strip_16x64 | 1024 | float64 | 1 | cupy | 6.77 | 147.7 | 6.2x | 698.1 | ok |
| strip_16x64 | 1024 | float64 | 1 | numpy | 6.83 | 146.4 | 6.1x | 698.1 | ok |
| strip_16x64 | 1024 | float64 | 8 | cupy | 7.17 | 1115.3 | 46.8x | 708.1 | ok |
| strip_16x64 | 1024 | float64 | 8 | numpy | 7.28 | 1098.3 | 46.1x | 708.1 | ok |
| strip_16x64 | 1024 | float64 | 32 | cupy | 7.25 | 4411.7 | 185.1x | 734.1 | ok |
| strip_16x64 | 1024 | float64 | 32 | numpy | 7.69 | 4163.5 | 174.7x | 734.1 | ok |
| strip_16x64 | 1024 | float64 | 128 | cupy | 7.68 | 16675.8 | 699.6x | 848.1 | ok |
| strip_16x64 | 1024 | float64 | 128 | numpy | 7.81 | 16383.6 | 687.3x | 848.1 | ok |
| strip_16x64 | 1024 | float64 | 512 | cupy | 9.56 | 53557.4 | 2246.9x | 1294.1 | ok |
| strip_16x64 | 1024 | float64 | 512 | numpy | 9.91 | 51653.8 | 2167.1x | 1294.1 | ok |
| strip_16x64 | 1024 | float64 | 2048 | cupy | 17.10 | 119783.2 | 5025.3x | 3128.1 | ok |
| strip_16x64 | 1024 | float64 | 2048 | numpy | 18.16 | 112780.0 | 4731.5x | 3128.1 | ok |
| strip_16x64 | 1024 | float64 | 8192 | cupy | 60.31 | 135829.2 | 5698.5x | 3432.1 | ok |
| strip_16x64 | 1024 | float64 | 8192 | numpy | 67.23 | 121849.9 | 5112.0x | 3440.1 | ok |
| strip_16x64 | 1024 | float32 | 1 | cupy | 7.46 | 134.1 | 5.6x | 696.1 | ok |
| strip_16x64 | 1024 | float32 | 1 | numpy | 7.70 | 129.8 | 5.4x | 698.1 | ok |
| strip_16x64 | 1024 | float32 | 8 | cupy | 16.30 | 490.8 | 20.6x | 702.1 | ok |
| strip_16x64 | 1024 | float32 | 8 | numpy | 15.61 | 512.5 | 21.5x | 702.1 | ok |
| strip_16x64 | 1024 | float32 | 32 | cupy | 7.66 | 4177.4 | 175.3x | 716.1 | ok |
| strip_16x64 | 1024 | float32 | 32 | numpy | 7.74 | 4132.8 | 173.4x | 716.1 | ok |
| strip_16x64 | 1024 | float32 | 128 | cupy | 16.40 | 7802.8 | 327.4x | 772.1 | ok |
| strip_16x64 | 1024 | float32 | 128 | numpy | 16.73 | 7648.9 | 320.9x | 772.1 | ok |
| strip_16x64 | 1024 | float32 | 512 | cupy | 17.58 | 29123.7 | 1221.8x | 1000.1 | ok |
| strip_16x64 | 1024 | float32 | 512 | numpy | 17.90 | 28606.2 | 1200.1x | 1000.1 | ok |
| strip_16x64 | 1024 | float32 | 2048 | cupy | 30.38 | 67401.8 | 2827.7x | 1912.1 | ok |
| strip_16x64 | 1024 | float32 | 2048 | numpy | 32.18 | 63649.7 | 2670.3x | 1906.1 | ok |
| strip_16x64 | 1024 | float32 | 8192 | cupy | 57.05 | 143598.2 | 6024.5x | 3488.1 | ok |
| strip_16x64 | 1024 | float32 | 8192 | numpy | 64.32 | 127353.8 | 5343.0x | 3488.1 | ok |
| rashba12 | 144 | float64 | 1 | cupy | 5.97 | 167.4 | 13.1x | 702.1 | ok |
| rashba12 | 144 | float64 | 1 | numpy | 6.02 | 166.0 | 13.0x | 700.1 | ok |
| rashba12 | 144 | float64 | 8 | cupy | 6.30 | 1270.2 | 99.4x | 730.1 | ok |
| rashba12 | 144 | float64 | 8 | numpy | 6.37 | 1255.5 | 98.2x | 730.1 | ok |
| rashba12 | 144 | float64 | 32 | cupy | 6.33 | 5054.4 | 395.4x | 810.1 | ok |
| rashba12 | 144 | float64 | 32 | numpy | 6.32 | 5067.3 | 396.4x | 810.1 | ok |
| rashba12 | 144 | float64 | 128 | cupy | 7.58 | 16892.0 | 1321.3x | 1112.1 | ok |
| rashba12 | 144 | float64 | 128 | numpy | 7.62 | 16807.7 | 1314.7x | 1112.1 | ok |
| rashba12 | 144 | float64 | 512 | cupy | 15.94 | 32122.6 | 2512.7x | 2344.1 | ok |
| rashba12 | 144 | float64 | 512 | numpy | 16.62 | 30801.1 | 2409.3x | 2330.1 | ok |
| rashba12 | 144 | float64 | 2048 | cupy | 57.61 | 35551.2 | 2780.8x | 4288.1 | ok |
| rashba12 | 144 | float64 | 2048 | numpy | 57.83 | 35415.7 | 2770.2x | 4238.1 | ok |
| rashba12 | 144 | float64 | 8192 | cupy | 228.49 | 35852.3 | 2804.4x | 4820.1 | ok |
| rashba12 | 144 | float64 | 8192 | numpy | 229.54 | 35688.2 | 2791.6x | 4246.1 | ok |
| rashba12 | 144 | float32 | 1 | cupy | 5.71 | 175.0 | 13.7x | 700.1 | ok |
| rashba12 | 144 | float32 | 1 | numpy | 5.79 | 172.6 | 13.5x | 698.1 | ok |
| rashba12 | 144 | float32 | 8 | cupy | 6.17 | 1296.9 | 101.4x | 708.1 | ok |
| rashba12 | 144 | float32 | 8 | numpy | 6.58 | 1215.3 | 95.1x | 708.1 | ok |
| rashba12 | 144 | float32 | 32 | cupy | 6.15 | 5202.0 | 406.9x | 746.1 | ok |
| rashba12 | 144 | float32 | 32 | numpy | 6.24 | 5127.8 | 401.1x | 746.1 | ok |
| rashba12 | 144 | float32 | 128 | cupy | 61.00 | 2098.4 | 164.1x | 868.1 | ok |
| rashba12 | 144 | float32 | 128 | numpy | 61.01 | 2098.0 | 164.1x | 868.1 | ok |
| rashba12 | 144 | float32 | 512 | cupy | 65.74 | 7788.8 | 609.2x | 1344.1 | ok |
| rashba12 | 144 | float32 | 512 | numpy | 66.01 | 7756.8 | 606.7x | 1344.1 | ok |
| rashba12 | 144 | float32 | 2048 | cupy | 87.29 | 23461.6 | 1835.2x | 3296.1 | ok |
| rashba12 | 144 | float32 | 2048 | numpy | 87.92 | 23292.7 | 1822.0x | 3296.1 | ok |
| rashba12 | 144 | float32 | 8192 | cupy | 186.08 | 44023.8 | 3443.6x | 3666.1 | ok |
| rashba12 | 144 | float32 | 8192 | numpy | 186.57 | 43907.9 | 3434.5x | 3666.1 | ok |
| hall24 | 1152 | float64 | 1 | cupy | 15.70 | 63.7 | 3.4x | 704.1 | ok |
| hall24 | 1152 | float64 | 1 | numpy | 15.80 | 63.3 | 3.4x | 704.1 | ok |
| hall24 | 1152 | float64 | 8 | cupy | 14.62 | 547.3 | 29.4x | 726.1 | ok |
| hall24 | 1152 | float64 | 8 | numpy | 14.53 | 550.7 | 29.6x | 726.1 | ok |
| hall24 | 1152 | float64 | 32 | cupy | 14.80 | 2162.7 | 116.2x | 784.1 | ok |
| hall24 | 1152 | float64 | 32 | numpy | 14.84 | 2156.0 | 115.8x | 782.1 | ok |
| hall24 | 1152 | float64 | 128 | cupy | 15.19 | 8426.1 | 452.7x | 1004.1 | ok |
| hall24 | 1152 | float64 | 128 | numpy | 15.34 | 8342.5 | 448.2x | 1000.1 | ok |
| hall24 | 1152 | float64 | 512 | cupy | 18.63 | 27476.2 | 1476.3x | 1850.1 | ok |
| hall24 | 1152 | float64 | 512 | numpy | 19.33 | 26486.7 | 1423.1x | 1842.1 | ok |
| hall24 | 1152 | float64 | 2048 | cupy | 50.79 | 40321.1 | 2166.4x | 3488.1 | ok |
| hall24 | 1152 | float64 | 2048 | numpy | 52.97 | 38661.6 | 2077.3x | 3752.1 | ok |
| hall24 | 1152 | float64 | 8192 | cupy | 194.27 | 42168.7 | 2265.7x | 4248.1 | ok |
| hall24 | 1152 | float64 | 8192 | numpy | 201.73 | 40609.7 | 2181.9x | 4266.1 | ok |
| hall24 | 1152 | float32 | 1 | cupy | 16.06 | 62.3 | 3.3x | 700.1 | ok |
| hall24 | 1152 | float32 | 1 | numpy | 16.18 | 61.8 | 3.3x | 700.1 | ok |
| hall24 | 1152 | float32 | 8 | cupy | 15.13 | 528.6 | 28.4x | 712.1 | ok |
| hall24 | 1152 | float32 | 8 | numpy | 15.17 | 527.2 | 28.3x | 710.1 | ok |
| hall24 | 1152 | float32 | 32 | cupy | 97.80 | 327.2 | 17.6x | 746.1 | ok |
| hall24 | 1152 | float32 | 32 | numpy | 96.82 | 330.5 | 17.8x | 746.1 | ok |
| hall24 | 1152 | float32 | 128 | cupy | 97.17 | 1317.2 | 70.8x | 874.1 | ok |
| hall24 | 1152 | float32 | 128 | numpy | 98.62 | 1297.9 | 69.7x | 860.1 | ok |
| hall24 | 1152 | float32 | 512 | cupy | 102.54 | 4993.1 | 268.3x | 1286.1 | ok |
| hall24 | 1152 | float32 | 512 | numpy | 102.04 | 5017.5 | 269.6x | 1286.1 | ok |
| hall24 | 1152 | float32 | 2048 | cupy | 117.64 | 17408.9 | 935.4x | 3002.1 | ok |
| hall24 | 1152 | float32 | 2048 | numpy | 115.13 | 17788.3 | 955.8x | 3002.1 | ok |
| hall24 | 1152 | float32 | 8192 | cupy | 199.55 | 41052.2 | 2205.7x | 3836.1 | ok |
| hall24 | 1152 | float32 | 8192 | numpy | 207.81 | 39421.4 | 2118.1x | 4100.1 | ok |
