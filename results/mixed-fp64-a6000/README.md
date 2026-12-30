# Mixed FP64-via-FP32, wide chains and FP32 copy reduction: RTX A6000

GPU: NVIDIA RTX A6000 (CC 8.6, FP64:FP32 = 1:64), CuPy 13.6.0, Kwant 1.5.0, cuBLAS 12.6.
All timings are warm medians of 5 repeats on an idle GPU (`nvidia-smi` 0 %).
Raw data: `bench-after.json` (this change), `bench-before.json` (same benchmark before the
FP32 reduction rewrite, FP64 and FP32 only), `micro.json` / `micro.log` (kernel
microbenchmarks), `pytest-full.log`. Reproduce with
`./run.sh benchmark_mixed_micro.py` and
`./run.sh benchmark_mixed_fp64.py --tag after --precisions float64 mixed float32`.
Errors are max |ΔT| against stock Kwant FP64.

## 1. Chain / wide-lead width cap 96 -> 160

`majorana_3d` large (1,000 sites, 4,000 orbitals, w = 100, 24 points) now compiles to
`reduction == "chain"` with `lead_fallbacks == 0` and max |ΔT| = 1.3e-11 (< 1e-8):

| stock Kwant | prior `general` path | FP64 chain | mixed chain | FP32 chain |
|---|---|---|---|---|
| 3,608 ms | 3,369 ms (GPU) | 171 ms (err 1.3e-11) | **112 ms** (err 1.9e-11) | **20 ms** (err 1.9e-5) |

The btri kernels are gated on their 48 KiB static shared-memory budget (`3·w·bs` complex
values), so widths above 96 fall back to the dense kernels automatically.

## 2. `precision="mixed"` (FP64 accuracy on 1:64 GPUs)

Aliases: `"mixed"`, `"fp64_fp32"`, `"fp64_emulated"`, `"emulated"`. `"auto_fp64"` picks `"mixed"`
on CC 7.5 / 8.6 / 8.7 / 8.9 / 12.x and native `"float64"` on CC 7.0 / 8.0 / 9.0 / 10.0 (and
without CUDA). The default `"float64"` is untouched: a same-session A/B against `HEAD`
(3 interleaved rounds, 7 benchmark cases) gives identical errors to every printed digit and
timings within ±0.3 %.

Two kernels, both in `_kwantgpu/block_cuda.py`, enabled through a thread-local context that
`Scan` / `TransmissionBatch` enter only for `"mixed"`:

* `zgemm_ozaki`: Ozaki-scheme complex GEMM. Operands are split into 8 balanced 7-bit digits
  with per-row / per-column power-of-two scales, digit pairs `i + j = d` are fused along K into
  one INT8 tensor-core GEMM per level (levels merged in the INT32 output with `beta = 128`),
  and the levels are recombined in FP64. Complex products are one real 2K×2N block product.
* `batched_solve_mixed`: complex64 `getrf/getrs` + two FP64-accurate refinement steps whose
  residuals use the Ozaki product (6 digits first, 8 digits last). A slice is accepted when
  `rho·|dx_last| <= 1e-13·|x|` (`rho = |dx_first|/|x|`); a failing slice gets one more step from
  the same LU, then a native FP64 solve (so singular / ill-conditioned / non-finite slices
  behave exactly like `batched_solve`, including `bad_flag`). If more than 2 % of a call's
  slices need the extra work, that width runs natively for the next 24 solves, then re-probes
  (real Rashba pivots have κ up to ~1e4 and gain nothing from refinement).

Microbenchmark, per matrix, GEMM `(2w×w)@(w×2w)` and solve `w×w` with `2w` right-hand sides
(`micro.json`; accuracy is relative to native FP64 and always < 1e-12):

| w | native GEMM µs | Ozaki GEMM µs | speed-up | err | native solve µs | mixed solve µs | speed-up | err |
|---|---|---|---|---|---|---|---|---|
| 32 | 2.17 | 2.01 | 1.08× | 6e-16 | 3.62 | 3.67 | 0.99× | 1.5e-15 |
| 36 | 5.88 | 2.98 | 1.97× | 7e-16 | 5.63 | 5.52 | 1.02× | 1.3e-15 |
| 40 | 5.89 | 3.50 | 1.68× | 8e-16 | 6.62 | 6.28 | 1.05× | 1.4e-15 |
| 48 | 7.08 | 4.81 | 1.47× | 8e-16 | 9.92 | 9.05 | 1.10× | 1.2e-15 |
| 64 | 16.80 | 8.41 | 2.00× | 1.2e-15 | 20.05 | 16.74 | 1.20× | 1.2e-15 |
| 96 | 55.56 | 18.65 | 2.98× | 1.2e-15 | 57.83 | 42.17 | 1.37× | 1.6e-15 |
| 100 | 81.60 | 23.41 | 3.49× | 1.6e-15 | 74.54 | 50.99 | 1.46× | 1.7e-15 |
| 128 | 132.48 | 32.85 | 4.03× | 1.1e-15 | 131.32 | 83.10 | 1.58× | 2.6e-15 |

Gating (`OZAKI_GEMM_MIN_W = 33`, `MIXED_SOLVE_MIN_W = 48`): the Ozaki GEMM is used above w = 32
(where the fused FP64 pair kernel already runs and the GEMM is only 1.08×); the mixed solve
only from w = 48 (1.10×; 0.99–1.02× below). The digit count is 8 because 7 digits (5e-14 per
product) were amplified to 2.6e-9 in `hall48` over the chain levels (8 digits: 4e-11).
Everything below the gates, and every non-complex128 call, runs the unchanged native path.

### End to end (warm, ms)

| case | stock | FP64 | mixed | FP32 | mixed vs FP64 | FP32 vs FP64 | err FP64 / mixed / FP32 |
|---|---|---|---|---|---|---|---|
| majorana_3d large (w=100) | 3,608 | 170.9 | 111.8 | 20.0 | 1.53× | 8.6× | 1.3e-11 / 1.9e-11 / 1.9e-5 |
| rashba (w=96) fresh leads | 21,572 | 268.4 | 225.8 | 121.1 | 1.19× | 2.2× | 8e-12 / 1.7e-11 / 2e-4 |
| rashba (w=96) cached | 21,572 | 166.1 | 136.2 | 21.8 | 1.22× | 7.6× | 8e-12 / 9.5e-12 / 2e-4 |
| rashba12 (w=48) cached | 6,075 | 21.5 | 20.4 | 4.4 | 1.05× | 4.8× | 3e-11 / 2e-11 / 2.5e-3 |
| rashba_map (768) | 173,838 | 1,402 | 1,157 | 225.8 | 1.21× | 6.2× | 2.4e-11 / 7.3e-10 / 3.5e-2 |
| hall48 cached | 10,351 | 153.5 | 149.5 | 30.9 | 1.03× | 5.0× | 1e-11 / 4e-11 / 2.8e-2 |
| qpc_3072 (w=24) | 79,278 | 202.0 | 201.6 | 36.9 | 1.00× | 5.5× | 7e-13 / 7e-13 / 2.1e-3 |
| `batch_devices` rashba24 B=128 | | 221.1 | 186.8 | 27.3 | 1.18× | 8.1× | 2.5e-11 / 4e-12 / 1.6e-3 |
| `batch_devices` rashba12 B=512 | | 94.4 | 90.2 | 12.6 | 1.05× | 7.5× | 1.6e-10 / 1.6e-10 / 8e-5 |
| `batch_devices` planar_jj medium B=512 | | 155.8 | 139.2 | 18.5 | 1.12× | 8.4× | 3.5e-10 / 3.5e-10 / 1.2e-3 |
| `batch_devices` majorana_3d medium B=512 | | 134.2 | 106.7 | 12.7 | 1.26× | 10.6× | 1e-14 / 1e-14 / 3.2e-7 |
| `batch_devices` qpc medium B=512 | | 110.3 | 109.2 | 13.4 | 1.01× | 8.2× | 1.4e-13 / 1.4e-13 / 8.5e-5 |

Honest summary: on this GPU mixed is a modest 1.0-1.5× over native FP64 (best where the
reduction is wide and well conditioned: majorana_3d, w = 96-100), and costs nothing where it
cannot help (it falls back to native). Pure FP32 is 5-10× faster but only ~1e-3-1e-5 accurate.
All mixed results stay far inside the 1e-8 acceptance bound (worst 7.3e-10, `rashba_map`).

## 3. Pure FP32 `_reduce`

Stage profile (warm, ms, complex64): `_reduce` / `transmissions` / total

| case | _reduce | transmissions | total |
|---|---|---|---|
| rashba24 (w=96) | 12.4 | 4.2 | 21.9 |
| rashba12 (w=48) | 1.6 | 1.4 | 4.4 |
| qpc_3072 (w=24) | 15.0 | 3.9 | 36.5 |
| majorana_3d large (w=100) | 14.5 | 4.3 | 20.1 |
| majorana_3d medium (w=36) | 1.3 | 4.4 | 6.5 |

Changes kept (all measured; complex64 only, FP64 path unchanged):

* Fused shared-memory pair kernel for complex64, `5 <= w <= 44` (`schur_pair`, threads tuned
  per width, 4M complex products in FP32 instead of 3M cancellation): 4.2× (w=24), 2.4× (w=36),
  1.8× (w=44) per pair over the staged cuBLAS path; per-pivot accuracy equals cuBLAS FP32
  (controlled κ = 1e1…1e4 test, p99 within ±15 %).
* Copy-free cuBLAS level for even edge counts (`schur_pair_cm`): one gather kernel into the
  column-major layout cuBLAS factors in place, strided / pointer-array GEMMs on the edges where
  they are, one combine kernel; removes the `concatenate` / transpose / slice copies:
  1.6× (w=48), 1.25× (w=64), 1.13× (w=96) per pair. Odd levels keep the generic path (the
  pointer-array variant is slower there).
* End to end FP32 vs the pre-change baseline (`bench-before.json`): rashba cached 26.7→21.8 ms,
  rashba_map 261→226, qpc_3072 56.1→36.9, batch rashba24 33.7→27.3, planar_jj 25.3→18.5,
  majorana_3d 19.7→12.7, qpc 20.0→13.4. The max-error column of `qpc_3072` / `planar_jj` moved
  (8.9e-4→2.1e-3, 7.2e-4→1.2e-3) because the maximum over thousands of near-resonant points is
  rounding-chaotic; per-pivot accuracy and means of the controlled test are unchanged.

Rejected: solving `w >= 48` with the fused kernel (equal to cuBLAS at w = 48, 2-6× slower
above, shared-memory bound).

## Tests

`KWANT_GPU_TESTS=1 ./run.sh -m pytest -q test_*.py`: **755 passed, 0 failed** (710 existing +
45 in `test_mixed_fp64.py`: Ozaki GEMM and mixed-solve accuracy < 1e-12, ill-conditioned /
singular / NaN fallback, bit-identical default path, FP32 pair reductions, and `mixed` /
`auto_fp64` against stock Kwant FP64 at `atol=1e-8, rtol=0` on rashba12, rashba, hall48, qpc,
`majorana_3d` large (chain, no lead fallbacks), and `batch_devices` for rashba12 / rashba24 /
planar_jj / majorana_3d / qpc).
