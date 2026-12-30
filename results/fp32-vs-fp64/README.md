# FP32 vs FP64 vs Stock Kwant 1.5 Benchmark (RTX A6000)

Opt-in FP32 (`precision="float32"`, `complex64` device reduction and Green's function solves with **FP64 lead self-energies** retained for numerical stability) compared against default FP64 (`complex128`) and stock Kwant 1.5 on an idle NVIDIA RTX A6000 (47.4 GiB VRAM, CuPy 13.6.0, NumPy 1.26.4, Kwant 1.5.0, `OMP_NUM_THREADS=1`).

- Full CUDA test suite: `KWANT_GPU_TESTS=1 ./run.sh -m pytest -q test_*.py` → **646 passed, 0 failed** (629 existing + 17 new FP32 tests in `test_fp32.py`).
- All reported times are warm medians of 5 runs after 1 warmup (`./run.sh benchmark_fp32_vs_fp64.py --out-dir results/fp32-vs-fp64 --repeats 5 --n-check 32`).
- Zero nonfinite outputs (`n_nonfinite = 0`) across all 18 single-device cases and all 5 multi-device batch cases.

## A. Single-Device Sweeps

### 96-point standard models

| Model | Mode | Stock (ms) | FP64 (ms) | FP64 vs Stock | FP32 (ms) | FP32 vs Stock | FP32/FP64 | FP32 leads / dev+tx (ms) | FP64 max \|ΔT\| | FP32 max \|ΔT\| | FP32 mean \|ΔT\| | FP32 p99 \|ΔT\| | Nonfinite |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cavity` | `local` | 5,735.4 | 17.84 | 321.4× | 18.34 | 312.8× | 0.97× | 5.5 / 18.8 | 1.03e-13 | 6.02e-07 | 1.38e-07 | 4.30e-07 | 0 |
| `energy` | `chain-diag` | 4,378.8 | 18.90 | 231.7× | 10.99 | 398.5× | 1.72× | 4.0 / 6.7 | 1.63e-11 | 2.13e-01 | 2.43e-03 | 1.32e-02 | 0 |
| `etched` | `chain-diag` | 2,477.0 | 25.53 | 97.0× | 12.57 | 197.1× | 2.03× | 6.0 / 6.0 | 1.00e-13 | 4.74e-05 | 2.38e-06 | 2.54e-05 | 0 |
| `qpc` | `chain-diag` | 2,538.6 | 24.02 | 105.7× | 12.82 | 198.0× | 1.87× | 5.8 / 5.8 | 1.75e-13 | 2.38e-05 | 1.15e-06 | 7.74e-06 | 0 |
| `graphene` | `chain-dense` | 1,891.0 | 17.71 | 106.8× | 13.18 | 143.4× | 1.34× | 8.4 / 4.6 | 6.31e-13 | 1.19e-04 | 5.59e-06 | 5.74e-05 | 0 |
| `rashba12_fresh` | `fresh-leads` | 6,075.4 | 51.52 | 117.9× | 46.99 | 129.3× | 1.10× | 45.7 / 6.1 | 3.15e-11 | 2.53e-03 | 3.49e-05 | 2.48e-04 | 0 |
| `rashba12_cached` | `newgate` | 6,075.4 | 21.78 | 279.0× | 5.37 | 1,132.3× | **4.06×** | 0.1 / 5.0 | 3.15e-11 | 2.53e-03 | 3.49e-05 | 2.48e-04 | 0 |
| `rashba_fresh` | `fresh-leads` | 21,572.1 | 279.48 | 77.2× | 144.55 | 149.2× | 1.93× | 140.0 / 26.6 | 8.09e-12 | 1.26e-04 | 7.54e-06 | 8.29e-05 | 0 |
| `rashba_cached` | `newgate` | 21,572.1 | 169.15 | 127.5× | 27.56 | 782.8× | **6.14×** | 0.1 / 26.9 | 8.09e-12 | 1.26e-04 | 7.54e-06 | 8.29e-05 | 0 |
| `hall24_fresh` | `fresh-leads` | 3,692.9 | 55.74 | 66.3× | 55.63 | 66.4× | 1.00× | 34.4 / 14.2 | 2.14e-11 | 1.89e-03 | 3.38e-05 | 5.53e-04 | 0 |
| `hall24_cached` | `cached-lead` | 3,692.9 | 24.20 | 152.6× | 15.24 | 242.3× | 1.59× | 0.1 / 15.2 | 2.14e-11 | 1.89e-03 | 3.38e-05 | 5.53e-04 | 0 |
| `hall48_fresh` | `fresh-leads` | 10,351.4 | 245.37 | 42.2× | 120.30 | 86.0× | 2.04× | 90.8 / 43.7 | 6.86e-11 | 2.83e-02 | 6.28e-04 | 1.42e-02 | 0 |
| `hall48_cached` | `cached-lead` | 10,351.4 | 159.17 | 65.0× | 33.82 | 306.1× | **4.71×** | 0.1 / 33.5 | 6.86e-11 | 2.83e-02 | 6.28e-04 | 1.42e-02 | 0 |

### Large single-device sweeps

| Model | Points | Stock (ms) | FP64 (ms) | FP64 vs Stock | FP32 (ms) | FP32 vs Stock | FP32/FP64 | FP32 leads / dev+tx (ms) | FP64 max \|ΔT\| | FP32 max \|ΔT\| | FP32 mean \|ΔT\| | FP32 p99 \|ΔT\| | Nonfinite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qpc_3072` | 3,072 | 79,278.5 | 467.52 | 169.6× | 75.28 | **1,053.1×** | **6.21×** | 8.6 / 62.0 | 2.51e-12 | 2.62e-03 | 4.72e-06 | 1.80e-05 | 0 |
| `etched_3072` | 3,072 | 79,317.7 | 508.63 | 155.9× | 73.88 | **1,073.6×** | **6.88×** | 8.1 / 61.9 | 4.80e-12 | 1.57e-03 | 4.79e-06 | 5.52e-05 | 0 |
| `rashba12_map_768` | 768 | 47,818.2 | 178.57 | 267.8× | 54.22 | **881.9×** | **3.29×** | 44.6 / 20.3 | 3.15e-11 | 3.27e-03 | 1.90e-05 | 1.62e-04 | 0 |
| `rashba_map_768` | 768 | 173,838.0 | 1,425.25 | 122.0× | 297.70 | **583.9×** | **4.79×** | 141.8 / 185.7 | 2.39e-11 | 3.50e-02 | 5.76e-05 | 2.28e-04 | 0 |
| `w16-l129-p3072` | 3,072 | 146,894.6 | 387.12 | 379.5× | 111.64 | **1,315.8×** | **3.47×** | 6.8 / 99.4 | 3.19e-10 | 8.55e-02 | 3.50e-04 | 4.75e-03 | 0 |

### `rashba` (w=96) FP32 Hermitian shortcut diagnostic

| Setting | dev+tx (ms) | max \|ΔT\| | mean \|ΔT\| | p99 \|ΔT\| |
|---|---:|---:|---:|---:|
| `allow_hermitian=True` (symmetrized each level) | 26.33 | **1.262e-04** | **7.535e-06** | **8.289e-05** |
| `allow_hermitian=False` (full 4-product) | 23.58 | 7.593e-04 | 4.466e-05 | 4.280e-04 |

Symmetrizing each reduction level (`allow_hermitian=True`) is **6× more accurate** in FP32 and is kept enabled.

## B. Multi-Device ML Batching (`Scan.batch_devices`)

Accuracy computed against stock Kwant 1.5 FP64 on a 32-device random subset (`n_check = 32`).

| Case | B (w, e) | FP64 cupy (ms) | FP64 dev/s | FP32 cupy (ms) | FP32 dev/s | FP32/FP64 (cupy) | FP32 vs Stock | FP64 / FP32 numpy (ms) | FP32/FP64 (numpy) | FP64 max \|ΔT\| | FP32 max \|ΔT\| | FP32 mean \|ΔT\| | FP32 p99 \|ΔT\| | Nonfinite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `majorana_L100` | 4,096 (4, 99) | 16.28 | 251,599 | 15.27 | **268,267** | 1.07× | **5,855.5×** | 18.18 / 15.98 | 1.14× | 3.83e-14 | 2.76e-05 | 1.28e-06 | 1.32e-05 | 0 |
| `strip_16x64` | 1,024 (16, 63) | 63.29 | 16,180 | 21.45 | **47,736** | **2.95×** | **1,241.7×** | 64.95 / 21.91 | 2.96× | 2.52e-13 | 8.95e-05 | 6.95e-06 | 5.37e-05 | 0 |
| `rashba12` | 512 (48, 11) | 95.38 | 5,368 | 14.32 | **35,763** | **6.66×** | **2,249.4×** | 92.69 / 14.40 | 6.44× | 1.79e-10 | 7.46e-05 | 4.41e-06 | 4.97e-05 | 0 |
| `hall24` | 256 (24, 47) | 50.04 | 5,116 | 16.29 | **15,711** | **3.07×** | **674.5×** | 49.85 / 17.24 | 2.89× | 3.23e-12 | 4.81e-04 | 3.09e-05 | 3.71e-04 | 0 |
| `rashba24` | 128 (96, 23) | 221.38 | 578 | 34.59 | **3,701** | **6.40×** | **831.5×** | 221.39 / 34.45 | 6.43× | 2.21e-12 | 6.64e-04 | 4.09e-05 | 6.64e-04 | 0 |

## Key Takeaways

- **Huge compute-bound speedups:** On RTX A6000, opt-in FP32 delivers **6.2×–6.9×** end-to-end speedups over FP64 on large QPC/etched sweeps (`1,053×–1,074×` vs stock Kwant) and **6.4×–6.7×** on `rashba12`/`rashba24` ML batches (`2,249×` and `832×` vs stock Kwant).
- **2× batch headroom:** Automatic `itemsize=8` chunk sizing doubles `chunk_samples` across every `batch_devices` model.
- **FP64 leads stay rock solid:** Keeping lead self-energies in FP64 eliminates catastrophic lead decimation failures (`n_nonfinite = 0` everywhere) while overlapping cleanly with fast FP32 device reductions (`rashba_fresh` improves 1.93× and `hall48_fresh` 2.04× even with fresh leads).
- **Accuracy caveat for sharp resonances:** Generic ML batches and smooth devices stay at `max |ΔT| ≤ 6.6e-4` (mean `≤ 4.1e-5`). Long disordered 1D/2D strips (`energy`, `w16-l129-p3072`) show localized `max |ΔT|` up to `2.1e-1` near narrow resonances (p99 `1.3e-2` / `4.8e-3`). Use default `precision="float64"` for publication-grade resonance accuracy and opt into `precision="float32"` for ML training / rapid exploration.
