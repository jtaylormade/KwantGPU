# Majorana `majorana_1d` Peak Batch `B=8,192`

- **GPU**: NVIDIA L4
- **Timestamp (UTC)**: 2026-12-20T22:16:31Z
- **Accuracy max |T_fp32 - T_fp64|**: `2.009e-03`

| Target | Sites | Precision | Batch | Out | Latency (ms) | Dev/s | Speedup vs 1c | VRAM (MB) | Status |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| majorana_1d | 100 | float64 | 8192 | cupy | 29.80 | 274,887.5 | 9,118.2x | 1,606.0 | ok |
| majorana_1d | 100 | float64 | 8192 | numpy | 31.83 | 257,378.5 | 8,537.4x | 1,606.0 | ok |
| majorana_1d | 100 | float32 | 8192 | cupy | 16.62 | 492,828.7 | 16,347.5x | 912.0 | ok |
| majorana_1d | 100 | float32 | 8192 | numpy | 18.14 | 451,541.9 | 14,978.0x | 914.0 | ok |
