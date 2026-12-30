# Multi-Device ML Batching Benchmarks (`ml-batch-v1`)

Warm FP64 (`complex128`) throughput and accuracy measurements for `Scan.batch_devices(...)` on `m2connect` (`NVIDIA RTX A6000`, 48 GiB VRAM, Python 3.11.18, NumPy 1.26.4, CuPy 13.6.0, Kwant 1.5.0). Median of 5 warm runs after kernel compilation and lead self-energy caching.

| Case | Batch `B` | Width `w` / Edges | Layout | `out="cupy"` | `out="numpy"` | Stock Kwant (1 dev) | Speedup (`cupy`) | Max \|ΔT\| vs Kwant | Chunk |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `majorana_L100` | 4096 | w=4, e=99 | dense (`reduce_edges`) | 17.32 ms (**236,478 dev/s**) | 18.39 ms (222,772 dev/s) | 21.45 ms | **5,072×** | 1.71e-14 | 21,183 |
| `strip_16x64` | 1024 | w=16, e=63 | diagonal-packed | 62.91 ms (**16,277 dev/s**) | 63.99 ms (16,002 dev/s) | 24.91 ms | **406×** | 3.66e-13 | 2,080 |
| `rashba12` | 512 | w=48, e=11 | `btri` (`bs=4`) | 95.20 ms (**5,378 dev/s**) | 92.41 ms (5,541 dev/s) | 62.74 ms | **337×** | 9.78e-11 | 1,106 |
| `rashba24` | 128 | w=96, e=23 | `btri` (`bs=4`, Herm) | 220.25 ms (**581 dev/s**) | 220.37 ms (581 dev/s) | 223.88 ms | **130×** | 1.69e-12 | 144 |
| `hall24` (3-term) | 256 | w=24, e=47 | `btri_side` (`bs=1`) | 49.61 ms (**5,161 dev/s**) | 49.70 ms (5,151 dev/s) | 40.79 ms | **211×** | 1.94e-12 | 1,246 |

Notes:
- All cases executed in a single GPU chunk (`chunk_samples >= B`) with `lead_groups == 1` (shared lead self-energy broadcast with zero copy) and `cupy_vs_numpy_max_diff == 0.0`.
- Accuracy was checked on 4 randomly chosen devices per case against freshly built stock `kwant.smatrix` systems with identical per-site onsite perturbations.
- Re-run command: `./run.sh benchmark_batch_devices.py --out results/ml-batch-v1/benchmarks.json --repeats 5`.
- Full test suite: `KWANT_GPU_TESTS=1 ./run.sh -m pytest -q test_*.py` → **629 passed, 0 failed**.
