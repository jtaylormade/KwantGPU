# Checking full FP64 cuDSS solutions

Use a per-system residual before extracting contact rows. Keep selective
refinement. On H100, across the 12 cube cases, this added a median 1.09%
to warm call time. Refining every row added 13.66%. The largest strip
sweep is a clear cost for both, with three repeated energies per call.
The guard is empirical and does not bound the forward error for every
ill-conditioned device.

## Why unitarity was insufficient

For the 180×360 strip at E=1.5, seed 32, row 10 of 32, the prepared tree
gave a 2.670e-9 transmission error. Growth 3.973e6 and pivot ratio
9.31e-8 triggered a single-device repeat. The original cuDSS result
differed from stock Kwant by 7.956e-8 on both GPUs. Its unitarity error
was only 7.54e-11. METIS and AMD in stock Kwant differed by 3.26e-12.
The new alternate tree gave 8.21e-12. Sending the original rejected row
to cuDSS alone reproduces the problem. Sending all 32 rows at once
changes the factorization and does not reproduce it.

On A6000 the relative residual was 4.893e-8 before refinement. One step
gave 2.445e-14 residual and 7.13e-12 transmission error. Two steps gave
3.72e-15 and 7.28e-12. The regression test sends this same device alone.

## Method and scope

For each full solution X compute `||AX−B||_F / ||B||_F` over all rows
and incident modes of that system. A zero source requires zero residual.
A fused complex128 CUDA kernel reduces CSR products directly to two sums
per 256-row tile. Only a vector of scores is read back to the host.
Nonfinite results and scores above **5e-11** trigger one cuDSS refinement
step on the failing subset in a new session. Test the refined solution
again, including when the solver already uses refinement. Persistent
failures use stock Kwant's default sparse linear solver on the same
equations. For reduced systems this retains the existing lead elimination.
Existing adaptive unitarity checks can still promote a whole batch.

The check is inside `BatchedCUDSS`, covering general geometries, sweeps,
disorder batches, cubes, the repeat after both trees fail, CUDA Graph
fallback and native FP64 retries from FP32 or mixed precision. Ordinary
single `smatrix` calls and pipeline solves check their full augmented
solution with the same criterion and retain their pivot-dependent minimum
refinement. The residual guard also applies with explicit IR step settings.
The old and raw controls below bypass it only inside the benchmark.

The factor-only `schur=True` pipeline and the specialized `WireGrid`,
`affine_wire`, and `smatrix_batch(..., affine=True)` paths have no full
solution to check. Compare important results with an ordinary call outside
a wire session. None of the paper benchmark drivers uses these paths.
The ordinary `Scan(..., affine=True)` option is unrelated.

The [cuDSS types documentation](https://docs.nvidia.com/cuda/cudss/latest/types.html)
defines `CUDSS_DATA_NPIVOTS` as a host count of perturbed 1×1 pivots.
It gives no per-system guarantee for uniform batches. An A6000 probe
with 0, 1, 2 and 0 perturbed diagonal entries returned one four-byte
integer containing 3. Requesting 16 bytes gave INVALID_VALUE. The
documented uniform-batch `IR_TOL` convergence check evaluates only the
first selected system. Neither mechanism supplies a per-device check.

## A6000 calibration and independent tests

The error is the largest absolute sector transmission difference against
an independent stock Kwant `smatrix`, among the sampled devices only.
Additional stress tests deliberately raised the static pivot perturbation
above the production setting 1e-6. At 1e-4 on the 30,012 and 64,800
strips (seed 33), and 5e-3 on cubes 12³ and 20³ and the six-lead Hall
geometry (seed 34), we checked 33 high-residual and boundary samples out
of 288 systems. Max errors were 4.48e-4 with no refinement and 1.06e-5
with one step alone. Across the two controls 49 sampled errors exceeded
1e-9. The smallest associated residual was 1.83179e-10, giving a 3.66×
margin at 5e-11. With the final check, 141 rows underwent selective
refinement and 126 reached the stock sparse backend. Both guarded
variants had largest sampled error 1.52e-10 or less.

After freezing the limit, seeds 1051 and 1052 supplied 688 systems in
18 batches and sweeps. These used cubes 12³, 16³ and 20³, the Hall
geometry, and strips of 30,012, 64,800 and 100,352 sites, with fresh
energies from [0.62, 1.88]. Among 122 probes the largest errors were
9.32e-11 selective and 9.61e-11 always. No residual retried. At seed
1063 we also stressed the two smaller calibration strips with 5e-5
and the two calibration cubes and Hall geometry with 5e-4. Of 288 rows,
36 underwent refinement and 27 needed stock. Among 36 probes, 15 raw
errors and six one-step errors exceeded 1e-9. Their maxima were 5.08e-5
and 5.40e-8. Both guarded methods gave at most 4.21e-10.

### Published cube workloads

We reproduced the Fig. 6(c) inputs at seed 42 and screened all 448
devices and energies without refinement. Per case we compared the five
largest residuals, at least four large residuals outside the original
probe range, and both endpoints, with overlaps removed. Of 78 distinct
probes, 66 were additional to the original `paper_v2` validation (device
zero for batches and the first 1–4 sweep energies). Even taking the
first 1–4 devices as already checked leaves 64 additional probes.

| Width | Batch / sweep count | Probes | Largest raw residual | Largest raw error | Largest previous adaptive error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 64 / 64 | 14 | 3.52e-12 | 1.34e-12 | 2.13e-12 |
| 16 | 64 / 64 | 13 | 1.90e-12 | 1.12e-12 | 7.39e-13 |
| 20 | 32 / 64 | 14 | 4.87e-12 | 1.51e-12 | 1.65e-12 |
| 24 | 16 / 32 | 13 | 1.21e-11 | 4.26e-12 | 2.69e-12 |
| 28 | 8 / 16 | 12 | 1.11e-11 | 6.71e-12 | 6.69e-12 |
| 32 | 8 / 16 | 12 | 1.86e-10 | 1.25e-10 | 5.29e-12 |

No sampled published cube result was invalidated. Only two raw 32³
sweep residuals exceeded the limit. Its previous adaptive check already
promoted the group to one IR step on both GPUs. The A6000 previous
adaptive route also promoted the 28³ sweep. Timings were taken only on
H100.

## H100 warm times and errors

Job 24958411 completed all 45 controls in 450 s (18.00 SU). Each row
uses the same ordinary forced FP64 cuDSS path, host point cache and
inputs, fresh symbolic cache per method, one warmup, then the median
of three synchronized calls in ms. B denotes a disorder batch, E an
energy sweep. Old retains adaptive unitarity without the new test. Both
new methods test the final residual. Errors include the warmup and all
timed calls versus the same high-residual A6000 stock samples. Values
in the final column follow the order old / selective / always.

| Geometry | Work | Old | Selective | Always | Selective cost | Always cost | Max errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 12³ | B64 | 65.29 | 66.15 | 81.45 | +1.3% | +24.7% | 7.0e-13 / 9.88e-13 / 4.30e-13 |
| 12³ | E64 | 216.11 | 213.35 | 236.86 | −1.3% | +9.6% | 2.40e-12 / 3.02e-12 / 2.06e-13 |
| 16³ | B64 | 223.38 | 226.35 | 261.69 | +1.3% | +17.2% | 1.04e-12 / 7.67e-13 / 6.39e-13 |
| 16³ | E64 | 691.83 | 692.08 | 745.77 | +0.0% | +7.8% | 1.85e-12 / 1.35e-12 / 4.19e-13 |
| 20³ | B32 | 285.52 | 285.63 | 332.65 | +0.0% | +16.5% | 2.27e-12 / 2.25e-12 / 1.65e-12 |
| 20³ | E64 | 1742.18 | 1747.78 | 1868.54 | +0.3% | +7.3% | 1.15e-12 / 1.58e-12 / 8.74e-13 |
| 24³ | B16 | 344.63 | 350.36 | 399.74 | +1.7% | +16.0% | 2.77e-12 / 3.17e-12 / 2.84e-12 |
| 24³ | E32 | 1866.14 | 1879.59 | 2057.19 | +0.7% | +10.2% | 4.72e-12 / 6.91e-12 / 1.12e-12 |
| 28³ | B8 | 407.91 | 415.67 | 471.34 | +1.9% | +15.5% | 9.29e-12 / 9.18e-12 / 9.24e-12 |
| 28³ | E16 | 1835.70 | 1851.75 | 2051.89 | +0.9% | +11.8% | 1.01e-11 / 5.12e-12 / 3.75e-12 |
| 32³ | B8 | 744.06 | 755.99 | 869.74 | +1.6% | +16.9% | 6.05e-12 / 6.08e-12 / 5.94e-12 |
| 32³ | E16 | 3721.51 | 3777.33 | 3795.36 | +1.5% | +2.0% | 4.06e-12 / 4.04e-12 / 4.04e-12 |
| 100,352 | B32 | 663.44 | 671.86 | 1110.86 | +1.3% | +67.4% | 5.40e-11 / 5.48e-11 / 3.46e-11 |
| 100,352 | E64 | 2691.45 | 3918.03 | 3989.01 | +45.6% | +48.2% | 2.28e-10 / 1.78e-11 / 3.75e-12 |
| 64,800 outlier | B1 | 84.73 | 321.43 | 88.80 | +279.3% | +4.8% | 7.96e-8 / 8.33e-12 / 8.33e-12 |

The singleton and three energies in the large strip each require a new
factorization for selective refinement. The 32³ sweep repeated two
energies at warmup before unitarity promoted the whole group. No other
H100 residual triggered refinement. No guarded row required stock on
H100. The outlier was the first case, with first-call times including
setup of 8455 / 2744 / 310 ms. No singleton exception was introduced.
After this job the code also handles explicit native IR failures and
nonfinite RHS norms. The table predates those defensive checks.

Reproduce the A6000 selection with `benchmarks.cudss_guard` actions
`diagnose` (step 0) and `stock`, then compare steps `old`, `selective`
and `always`. The H100 job used `benchmarks/cudss_guard_timing.sh`
with the resulting `sparse/*.ref*` files. The full benchmark driver
also records paired `residual_control` times and per-call counts for forced
cuDSS and the large cubes. Its unchecked control retains the old unitarity
check. The final source suite on A6000 passed 976 tests, with 74 skipped
and 13 warnings. The paired benchmark path was also exercised with mock
timing and real solves, including the known bad singleton.
