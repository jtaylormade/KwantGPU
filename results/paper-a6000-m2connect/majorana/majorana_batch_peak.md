# Majorana `majorana_1d` Peak Batch `B=8,192`

- **GPU**: NVIDIA RTX A6000
- **Timestamp (UTC)**: 2026-12-21T02:09:59Z
- **Accuracy max |T_float32 - T_mixed|**: `2.009e-03`

| Target | Sites | Precision | Batch | Out | Latency (ms) | Dev/s | Speedup vs 1c | VRAM (MB) | Status |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| majorana_1d | 100 | mixed | 8192 | cupy | 24.41 | 335,534.5 | 6,140.5x | 1983.2 | ok |
| majorana_1d | 100 | mixed | 8192 | numpy | 24.96 | 328,170.0 | 6,005.7x | 1785.2 | ok |
| majorana_1d | 100 | float32 | 8192 | cupy | 20.36 | 402,259.8 | 7,361.6x | 1189.2 | ok |
| majorana_1d | 100 | float32 | 8192 | numpy | 21.11 | 388,100.4 | 7,102.4x | 1091.2 | ok |
