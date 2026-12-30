# Majorana `majorana_1d` Peak Batch `B=8,192`

- **GPU**: Tesla V100-SXM2-32GB (CC 7.0, 32494 MiB)
- **Timestamp (UTC)**: 2026-12-21T02:15:18Z
- **Accuracy max |T_fp32 - T_fp64|**: `2.009e-03`

| Target | Sites | Precision | Batch | Out | Latency (ms) | Dev/s | Speedup vs 1c | VRAM (MB) | Status |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| majorana_1d | 100 | float64 | 8192 | cupy | 23.00 | 356,102.7 | 10,949.6x | 1,721.4 | ok |
| majorana_1d | 100 | float64 | 8192 | numpy | 25.77 | 317,945.2 | 9,776.3x | 1,721.4 | ok |
| majorana_1d | 100 | float32 | 8192 | cupy | 24.97 | 328,009.9 | 10,085.8x | 1,027.4 | ok |
| majorana_1d | 100 | float32 | 8192 | numpy | 26.75 | 306,288.4 | 9,417.9x | 1,029.4 | ok |
