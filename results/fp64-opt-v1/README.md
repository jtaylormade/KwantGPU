# Exact FP64 Optimization Benchmark (RTX A6000)

Exact FP64 (`complex128`) single-device optimizations on an idle NVIDIA RTX A6000 (47.4 GiB VRAM, CuPy 13.6.0, NumPy 1.26.4, Kwant 1.5.0, `OMP_NUM_THREADS=1`).

- Full CUDA test suite: `KWANT_GPU_TESTS=1 ./run.sh -m pytest -q test_*.py` → **659 passed, 0 failed** (646 existing + 13 new tests in `test_fp64_opt.py`).
- Timing: warm median of 5 runs after 1 warmup (`./run.sh benchmark_fp32_vs_fp64.py --out-dir results/fp64-opt-v1 --repeats 5 --n-check 32`), compared directly against `results/fp32-vs-fp64/benchmarks.json`.
- Zero nonfinite outputs (`n_nonfinite = 0`) across all 18 single-device and 5 multi-device batch cases; all FP64 `max |ΔT| ≤ 1.52e-10`.

## Optimizations Kept

1. **Deferred cuBLAS batched singularity check (`_kwantgpu/block_cuda.py: batched_solve`, `check_bad_flag`):** Eliminates per-solve GPU→CPU `dinfo` host syncs inside `_reduce`, `_reduce_side_parts`, `_real_decimate`, and `transmissions`, marking a 1-element device flag asynchronously and checking it once per call (still raising `np.linalg.LinAlgError` on any singular pivot).
2. **Scalar-tridiagonal `diagonal_join` kernel (`tridiag_diag_join`):** When a diagonal-bond packed basis has strictly tridiagonal slice diagonals (`self._diag_tridiag`, checked once on CPU in `device_basis`), replaces dense `O(w³)` `batched_gesv` with an `O(w²)` shared-memory Thomas kernel and dense pivoted fallback for any ill-conditioned `(sample, pair)` entries.
3. **Fused shared-memory FP64 Schur pair kernel (`schur_pair_fp64`):** For `complex128` chains with `5 ≤ w ≤ 32`, fuses `pivot` assembly, partial-pivoting LU, forward/back substitution, and 3M Schur update into a single kernel (split re/im shared memory, warp `__syncwarp()` for `w ≤ 16`, 64-thread block for `17 ≤ w ≤ 32`), falling back to cuBLAS only for flagged pivots.
4. **3M (Gauss) batched `complex128` matmul (`zgemm_3m`):** Fused split/sum + 3 `dgemm` + fused combine for `w ≥ 80` (`rashba`, `rashba_map`).
5. **2×2 block Schur inverse in `transmissions`:** For `complex128`, 2-terminal `m == w`, `min(sizes) ≥ 64` (falls back to full solve if `A` or `S` is singular or nonfinite).
6. **Precompiled local submatrix callbacks (`CompiledSweep._local_fast`):** Evaluates only parametrized onsite/hopping callables on `local_sites` instead of calling Kwant's `hamiltonian_submatrix` per point, retaining full finiteness and Hermiticity checks.
7. **Lowered `use_herm` threshold (`w ≥ 32`) in `_reduce` / `_real_decimate`:** Reuses Hermitian symmetry for `w = 48` (`hall48`, `rashba12`), keeping `_reduce_side_parts` non-symmetrized and FP32 `check_herm` at `w ≥ 64` to preserve FP32 accuracy and speed.

## Single-Device FP64 Before vs After

| Case | Mode | Stock (ms) | Prior FP64 (ms) | New FP64 (ms) | Δ% | Speedup | New vs Stock | FP64 max \|ΔT\| | FP32 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cavity` | `local` | 5,735.4 | 17.84 | **11.76** | -34.1% | **1.52×** | 487.6× | 1.03e-13 | 12.15 |
| `energy` | `chain-diag` | 4,378.8 | 18.90 | **16.15** | -14.5% | **1.17×** | 271.1× | 9.23e-11 | 13.50 |
| `etched` | `chain-diag` | 2,477.0 | 25.53 | **18.11** | -29.1% | **1.41×** | 136.8× | 1.16e-13 | 12.91 |
| `qpc` | `chain-diag` | 2,538.6 | 24.02 | **15.74** | -34.5% | **1.53×** | 161.3× | 6.45e-14 | 11.94 |
| `graphene` | `chain-dense` | 1,891.0 | 17.71 | **15.10** | -14.8% | **1.17×** | 125.3× | 1.17e-12 | 16.59 |
| `rashba12_fresh` | `fresh-leads` | 6,075.4 | 51.52 | **54.02** | +4.9% | **0.95×** | 112.5× | 3.15e-11 | 46.65 |
| `rashba12_cached` | `newgate` | 6,075.4 | 21.78 | **22.79** | +4.7% | **0.96×** | 266.5× | 3.15e-11 | 5.29 |
| `rashba_fresh` | `fresh-leads` | 21,572.1 | 279.48 | **276.87** | -0.9% | **1.01×** | 77.9× | 8.09e-12 | 148.65 |
| `rashba_cached` | `newgate` | 21,572.1 | 169.15 | **167.07** | -1.2% | **1.01×** | 129.1× | 8.09e-12 | 27.37 |
| `hall24_fresh` | `fresh-leads` | 3,692.9 | 55.74 | **56.70** | +1.7% | **0.98×** | 65.1× | 2.14e-11 | 47.14 |
| `hall24_cached` | `cached-lead` | 3,692.9 | 24.20 | **20.05** | -17.2% | **1.21×** | 184.2× | 2.14e-11 | 13.39 |
| `hall48_fresh` | `fresh-leads` | 10,351.4 | 245.37 | **243.07** | -0.9% | **1.01×** | 42.6× | 9.48e-12 | 117.59 |
| `hall48_cached` | `cached-lead` | 10,351.4 | 159.17 | **156.00** | -2.0% | **1.02×** | 66.4× | 9.48e-12 | 34.04 |
| `qpc_3072` | `chain-diag` | 79,278.5 | 467.52 | **211.61** | -54.7% | **2.21×** | 374.6× | 6.89e-13 | 60.21 |
| `etched_3072` | `chain-diag` | 79,317.7 | 508.63 | **272.85** | -46.4% | **1.86×** | 290.7× | 1.22e-12 | 72.33 |
| `rashba12_map_768` | `fresh-leads` | 47,818.2 | 178.57 | **178.25** | -0.2% | **1.00×** | 268.3× | 3.15e-11 | 53.47 |
| `rashba_map_768` | `fresh-leads` | 173,838.0 | 1425.25 | **1416.08** | -0.6% | **1.01×** | 122.8× | 2.39e-11 | 298.51 |
| `w16-l129-p3072` | `chain-diag` | 146,894.6 | 387.12 | **214.52** | -44.6% | **1.80×** | 684.8× | 1.52e-10 | 83.27 |

## Multi-Device Batch (`Scan.batch_devices`) FP64 Before vs After

| Case | B (w, e) | Prior FP64 cupy (ms) | New FP64 cupy (ms) | Δ% | Speedup | New dev/s | FP64 max \|ΔT\| | FP32 cupy (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `majorana_L100` | 4,096 (4, 99) | 16.28 | **16.30** | +0.1% | **1.00×** | 251,294 | 3.83e-14 | 15.69 |
| `strip_16x64` | 1,024 (16, 63) | 63.29 | **35.40** | -44.1% | **1.79×** | 28,928 | 4.21e-13 | 18.65 |
| `rashba12` | 512 (48, 11) | 95.38 | **94.33** | -1.1% | **1.01×** | 5,428 | 1.79e-10 | 14.72 |
| `hall24` | 256 (24, 47) | 50.04 | **39.68** | -20.7% | **1.26×** | 6,451 | 3.23e-12 | 13.82 |
| `rashba24` | 128 (96, 23) | 221.38 | **222.07** | +0.3% | **1.00×** | 576 | 2.19e-12 | 34.27 |

## Discarded Experiments

- **CuPy CUDA Graph capture:** `cupy.cuda.cublas.zgetrfBatched` raises `NotImplementedError: calling cuBLAS API during stream capture is currently unsupported` on CuPy 13.6.
- **CuPy `cublasZtrsmBatched` / recursive `trsm` / `getrf+getri+gemm`:** `2×ztrsm` tied `zgetrsBatched` (`1.00×`), recursive split was `0.82×–0.90×`, and `getrf+getri+gemm` was `1.00×–1.07×` (`0.45×` at `m=192`).
- **Diagonal `u_s`/`l_s` step (`mid_diag`) and symmetrization inside `_reduce_side_parts`:** Added kernel/write overhead (`hall24` `12.41 → 17.84 ms`) and broke FP32 accuracy (`hall24` `1.89e-3 → 1.43`).
- **Gauss-Jordan and column-parallel LU in `schur_pair_fp64`:** Slightly slower than flattened LU (`0.97×` and `0.72×–0.84×`) on RTX A6000.
- **2×2 block Schur inverse in `transmissions` for `sizes < 64`:** Slower on small widths (`0.92×` on `qpc_3072`, `0.77×` on `hall24`), so gated to `min(sizes) >= 64`.
