# Majorana `majorana_1d` Peak Batch `B=8,192`

- **GPU**: Tesla T4
- **Timestamp (UTC)**: 2026-12-20T23:18:39Z
- **Accuracy max |T_fp32 - T_fp64|**: `2.009e-03`

| Target | Sites | Precision | Batch | Out | Latency (ms) | Dev/s | Speedup vs 1c | VRAM (MB) | Status |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| majorana_1d | 100 | float64 | 8192 | cupy | 104.43 | 78,447.1 | 2,583.6x | 1516.9 | ok |
| majorana_1d | 100 | float64 | 8192 | numpy | 104.96 | 78,046.1 | 2,570.4x | 1516.9 | ok |
| majorana_1d | 100 | float32 | 8192 | cupy | 88.19 | 92,885.7 | 3,059.2x | 822.9 | ok |
| majorana_1d | 100 | float32 | 8192 | numpy | 89.49 | 91,542.4 | 3,014.9x | 824.9 | ok |
