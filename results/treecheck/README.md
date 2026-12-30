# FP64 tree guards and selective repeats

Use the maximum absolute entry over each entire Schur block, reject growth
above 500,000 or a minimum-to-maximum LU diagonal ratio below 5×10⁻⁷,
and keep the relative conservation tolerance of 10⁻⁹. Check nonfinite
values independently. The augmented APF fronts keep their earlier 100,000
growth cap. The limits are empirical, in the same energy units as the
Hamiltonian. CPU, FP32, mixed, explicit graph capture and legacy routing
retain their existing checks.

A rejected row alone goes through a second GPU tree with shifted cuts,
a different leaf target, and pivoted LU. The second tree reuses the traced
Hamiltonian and first-pass lead self-energies. It is built once on demand.
Rows that fail again go through cuDSS and finally stock Kwant. The ordinary
batch, explicit tree and sweep paths use this sequence. The low-level
`reduce_hamiltonians` call now reads unstructured diagonal shifts in
global orbital order, correcting a permutation in direct calls.

## A6000 accuracy

Seeds 32–55, inclusive, gave 11,520 ordinary devices. Each strip used
B=32 at E=1.5 with uniform disorder in [−0.15, 0.15]. QPC and Hall used
the large presets at the midpoint with Gaussian disorder σ=0.15. Per batch
we checked row zero, maximal growth, minimal pivot and all flagged rows
from both orders, 313 distinct devices. A separate uniform random draw
from the unchecked rows of every batch added 120. Every error below is
the largest absolute sector transmission difference against stock Kwant
**among the compared devices only**. A false alarm means a flagged row
with raw error below 10⁻⁹. Counts use all rows as denominator.

Pairs give prepared / explicit results. The prepared path uses real
interiors for the strips and QPC and fused complex arithmetic for Hall.

| Case | Rows | Stock | Old flags | New flags | False alarms | Max unflagged error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30,012 | 768 | 85 | 13 / 3 | 3 / 3 | 1 / 2 | 8.84e-11 / 2.25e-10 |
| 64,800 | 768 | 87 | 15 / 12 | 4 / 4 | 2 / 3 | 2.01e-10 / 4.32e-10 |
| 100,352 | 768 | 93 | 31 / 21 | 10 / 10 | 9 / 9 | 6.47e-10 / 3.57e-10 |
| QPC | 6,144 | 82 | 7 / 5 | 1 / 1 | 1 / 1 | 1.72e-10 / 2.23e-10 |
| Hall | 3,072 | 86 | 4 / 3 | 1 / 1 | 0 / 0 | 4.67e-10 / 5.69e-10 |
| Total | 11,520 | 433 | 70 / 44 | 19 / 19 | 13 / 15 | 6.47e-10 / 5.69e-10 |

False alarms were 0.113% / 0.130%. The separate random sample gave
9.10e-11 / 6.94e-11 maximum. At seed 42 the prepared strip results
before any repeats were as follows.

| Sites | Row | Growth | Pivot ratio | Relative conservation | Error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30,012 | 26 | 140,173 | 9.46e-6 | 5.50e-13 | 1.30e-11 |
| 64,800 | 8 | 235,720 | 1.18e-6 | 1.04e-12 | 1.16e-10 |
| 100,352 | 21 | 126,064 | 3.99e-6 | 1.50e-12 | 6.97e-11 |

The old explicit check sampled three rows and columns. It saw 1,011
instead of 562,700 on the 30,012-site strip, seed 53, row 19. The error
was 1.63e-9 with zero reported conservation residual. Full growth catches
it, as does the new pivot limit (ratio 1.54e-7). The prepared tree also
missed one 1.59e-9 error on 64,800 sites at seed 46, row 4. Growth was
only 11,489 but the pivot ratio was 1.66e-7.

We moved the levels of isolated leaves and merged subtrees past E with
local potentials on each geometry, two seeds per cut, 21 offsets from
10⁻⁴ to 10⁻¹⁴. All 420 such devices were checked against stock. Ten
explicit errors above 10⁻⁸ had sampled growth below 100,000. The pivot
test caught them. Across ordinary and tuned cases both routes together
had 463 raw errors above 10⁻⁹, including 388 above 10⁻⁸. The revised
test caught every one. The smallest value of
`max(growth/500000, 5e-7/pivot, residual/1e-9)` among the 463 was 3.015,
unchanged at growth caps of 100,000 and 200,000. The largest tuned error
fell from 3.94e-3 to 7.50e-11. All 654 flagged results passed on the second
GPU tree, with no sparse or CPU solve.

A separate actual energy sweep approached one leaf pole at 1.70722877
and a merged pole at 1.48035177 on the 30,012-site strip with seed 601.
Thirty of 38 energies repeated on the GPU. Peak error fell from 7.04e-4
to 2.57e-11. The regression suite also checks the graphene and Rashba
outliers in cyclic reduction and a nonlinear gate with varying leads.

## Independent tree checks

After freezing the limits and code, we used seeds 901–916, eight seeds at
each of two new energies per geometry. The strips used 1.373 and 1.641,
QPC 0.338 and 0.414, Hall 0.843 and 1.051. Of 7,680 devices, 269 distinct
rows per path were checked against stock. These include both extrema,
all flags and two random draws per batch. There were three repeats per
path. The largest prepared error was 6.87e-10. The explicit tree missed
one case above 1e-9. Neither path missed a sampled error above 1e-8.

On the 100,352-site strip at seed 901, row 15, the explicit error was
1.684e-9, with growth 195,135, pivot ratio 1.5034e-6 and conservation
error 5.31e-16. Prepared gave 2.239e-10. Two stock MUMPS orderings
(METIS and AMD) differed by 8.03e-13 and cuDSS by 2.33e-11 from METIS.
The explicit path at 9e4297f also gave 1.684e-9. Choosing three or four
real products independently for elimination and contacts left this error
and the maximum of the other 31 rows (2.603e-11) unchanged to the shown
precision. No limit was adjusted after seeing this device.

## H100 tree measurements

Job 24958153 used 470 s, 18.80 SU. The candidate completed all 549
records with largest sampled error 5.69e-10. The comparison with 9e4297f
then stopped on the 64,800-site strip at seed 32, row 10. Only the
30,012-site case has paired multi-seed measurements. All times below are
milliseconds over 24 fixed-energy batches of 32, one per seed. The first
repeat includes lazy setup and any JIT compilation.

| Sites | Path | Growth cap | Flags | Median | Worst | Seed 42 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 30,012 | Scan at 9e4297f | 100k | 13 | 51.45 | 3326.31 | 71.30 |
| 30,012 | Scan | 100k | 13 | 40.25 | 3153.74 | 48.12 |
| 30,012 | Scan | 200k | 6 | 32.58 | 224.49 | 32.55 |
| 30,012 | Scan | 500k | 3 | 32.55 | 225.46 | 32.53 |
| 30,012 | Explicit at 9e4297f | 100k | 3 | 50.65 | 1350.46 | 50.58 |
| 30,012 | Explicit | 100k | 13 | 59.64 | 247.23 | 67.40 |
| 30,012 | Explicit | 200k | 6 | 51.95 | 252.07 | 51.83 |
| 30,012 | Explicit | 500k | 3 | 51.89 | 252.09 | 51.78 |
| 64,800 | Scan | 100k | 16 | 111.20 | 599.01 | 111.79 |
| 64,800 | Scan | 200k | 9 | 81.83 | 522.15 | 111.76 |
| 64,800 | Scan | 500k | 4 | 81.73 | 523.42 | 81.67 |
| 64,800 | Explicit | 100k | 16 | 155.21 | 561.08 | 155.67 |
| 64,800 | Explicit | 200k | 9 | 125.68 | 566.08 | 155.78 |
| 64,800 | Explicit | 500k | 4 | 125.57 | 564.21 | 125.56 |
| 100,352 | Scan | 100k | 32 | 179.49 | 1608.87 | 1608.87 |
| 100,352 | Scan | 200k | 17 | 157.48 | 722.23 | 135.48 |
| 100,352 | Scan | 500k | 10 | 135.54 | 715.98 | 135.68 |
| 100,352 | Explicit | 100k | 32 | 248.66 | 1169.67 | 1169.67 |
| 100,352 | Explicit | 200k | 17 | 226.25 | 796.47 | 204.13 |
| 100,352 | Explicit | 500k | 10 | 204.34 | 785.28 | 204.36 |

The explicit 30,012-site median increased 2.4% even though its worst
case improved. After both paths had seen their first repeat (seeds 37–55),
Scan medians changed from 33.34 to 32.53 and worst times from 181.66 to
48.29. Explicit medians changed from 50.59 to 51.87 and worst times
from 1293.56 to 67.86. Earlier seed-42 measurements at 9e4297f in job
24958001 gave 68.31, 160.48, 264.24 for Scan and 50.64, 3625.55,
198.16 for explicit. These are separate runs.

At 500k, the first alternate Scan plan took 143, 337 and 461 ms to build.
A single repeat with this plan cached added 16.20, 31.38 and 46.80 ms
in matched five-call median measurements. No row reached cuDSS at 500k
or 200k. At 100k, one row on the largest strip reached cuDSS on both
paths. On A6000 the 100k / 200k / 500k calibrated flag counts from full
growth and the pivot test were 13 / 6 / 3, 16 / 9 / 4, 32 / 17 / 10,
7 / 2 / 1 and 4 / 3 / 1 in table order of the five geometries.

The early sweep rule applies to checked real single-orbital planar
systems on Hopper with at least 8,000 sites, two contacts each at least
56 sites wide, and at least eight points. Fixed-energy local sweeps keep
their cached reduction. At 64 energies chain / tree times were 14.56 /
18.14 ms for 62×124, 16.62 / 13.39 for 64×128 and 20.45 / 13.85 for
56×180. The held-out 71×141 case gave 26.41 / 17.02 and QPC at 48
points gave 15.57 / 10.37. The narrow 24×420 case gave 5.27 / 8.68
at 64 points and stays on the chain. This rule trades some small-batch
wins for avoiding losses on narrow or smaller systems.

Use `benchmarks.tree_calibration`, `tree_holdout` and `tree_outliers`
for the accuracy checks, and `benchmarks/tree_timing.sh` for the timing
controls. The frozen tree passed 967 tests on the A6000, with 74 skipped.
