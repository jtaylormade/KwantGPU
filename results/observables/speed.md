# FP64 wave function and LDOS measurements

The [first implementation](README.md) used the augmented Kwant equations
for all wave functions and densities. These measurements compare it with
the same API after eliminating outgoing amplitudes at ordinary disjoint
contacts. Wave functions still use `lead.modes` in Kwant's order and
phase convention. The self-energy includes evanescent contributions.

For LDOS, a Hermitian lead with intercell hopping `t I` uses the existing
GPU transverse eigensolver. If the retarded eigenvalues of its self-energy
are `s`, each transverse eigenvector with `-2 Im(s) > 0` is multiplied by
`sqrt(-2 Im(s))`. The resulting source satisfies `W W† = Γ`. All copies of
a degenerate mode contribute. Near a threshold or for a general hopping,
Kwant supplies the modes. No artificial imaginary energy is used. A state
decoupled from the leads therefore supplies no incoming density. Adding a
finite broadening to a selected inverse could give that state a spurious
LDOS contribution.

The solver checks the full equation on physical orbitals, including
the self-energy, and checks the outgoing column flux when defined. With
a spectral source the flux uses `I + i W† X` for the `H - E + Σ` convention.
The pivot, growth, flux and relative residual limits and the refinement
policy are unchanged. A failed GPU retry reconstructs the original
augmented problem for the stock CPU solver. No result array is cached.

## Measurement protocol

The CPU runs stock Kwant 1.5 with MUMPS on one core and one BLAS thread.
All performance measurements use an H100 with 80 GB. Each median follows
two warm-ups and includes five complete synchronized calls. Both wave
measurements retrieve all incoming leads. Host results include the copy
to NumPy. The separate CuPy wave column keeps the answer on device, at
the winning NumPy batch size. All disorder runs start with NumPy shifts.

For each batch size, run a numerical check first. Replace each rejected
draw by the next draw from the same generator and repeat until clean.
Abort the timing if any subsequent call requires a retry. The clean
batch comparisons use the same one-core rates as the initial measurement
(two perturbed systems already built, Gaussian shifts with seed 12).
The validation compares the first clean row of each measured size against
an independently constructed perturbed Kwant system. All other rows still
pass the solver's numerical checks. The denser accuracy runs below
compare every energy in each sweep. The reported relative error is the
largest absolute difference divided by the largest reference magnitude.

The [benchmark driver](../../benchmarks/interior_speed.py) doubles the
batch starting at two. For paper devices it probes at least 64 devices
when possible since the fastest solver can change at larger sizes. It
stops at the first throughput decline after that, or when input plus
output reaches 1 GiB, a call takes three seconds or the batch reaches
32,768 devices. Workspace
is chunked independently with a default target of 6 GiB or one third of
free device memory, whichever is smaller.

## Peak disorder throughput

Times are microseconds per device. The CPU column is the one-core time
used for both speedups. Before uses the fastest clean size measured in
the original run. The exception is Rashba waves, where the original
run stopped before a clean batch. The extended profile supplies B = 64
for that row. The largest errors include the independently validated
sweeps and shifted devices. See the notes on additional baseline probes
below when attributing the gains to solver changes or batch size.

### Waves

| Device | CPU µs | Before µs | After µs | CuPy µs | Before speedup | After speedup | B before → after | Largest B | Method | Max error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qpc | 133,462 | 2373 | 212 | 153 | 56.25× | 629.6× | 4 → 128 | 256 | quadtree | 2.03e-12 |
| rtd | 23,160 | 456.3 | 12.95 | 9.102 | 50.75× | 1788× | 8 → 2048 | 4096 | quadtree | 4.86e-11 |
| ab_ring | 18,830 | 305.4 | 9.161 | 8.028 | 61.66× | 2055× | 8 → 8192 | 16384 | quadtree | 1.57e-12 |
| graphene | 30,540 | 524.4 | 28.63 | 22.35 | 58.24× | 1067× | 16 → 1024 | 2048 | chain | 1.96e-12 |
| hall6 | 138,756 | 1010 | 174.2 | 136.7 | 137.4× | 796.6× | 16 → 256 | 512 | quadtree | 2.41e-11 |
| rashba_spin | 78,342 | 985 | 115 | 81.62 | 79.53× | 681× | 64 → 256 | 512 | quadtree | 7.23e-12 |
| majorana_1d | 24,775 | 329.8 | 10.54 | 7.603 | 75.11× | 2351× | 8 → 2048 | 4096 | chain | 1.66e-11 |
| planar_jj | 121,634 | 1238 | 191.5 | 156.8 | 98.27× | 635.1× | 16 → 256 | 512 | quadtree | 1.89e-12 |
| majorana_3d | 146,544 | 1314 | 465.1 | 445.9 | 111.5× | 315× | 32 → 512 | 1024 | chain | 9.43e-13 |
| strip10 | 247,580 | 5752 | 575.3 | 381.6 | 43.04× | 430.3× | 2 → 128 | 128 | quadtree | 6.14e-12 |
| strip30 | 1,041,519 | 30,998 | 3574 | 2587 | 33.6× | 291.4× | 16 → 32 | 32 | quadtree | 9.55e-11 |
| strip100 | 5,704,574 | 200,848 | 39,010 | 32,975 | 28.4× | 146.2× | 2 → 4 | 4 | quadtree | 1.08e-10 |

### LDOS

| Device | CPU µs | Before µs | After µs | Before speedup | After speedup | B before → after | Largest B | Method | Max error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qpc | 136,247 | 914.7 | 153 | 149× | 890.4× | 128 → 128 | 256 | quadtree | 1.40e-12 |
| rtd | 22,439 | 415.4 | 9.184 | 54.02× | 2443× | 8 → 1024 | 2048 | quadtree | 3.29e-11 |
| ab_ring | 18,410 | 298.1 | 8.094 | 61.75× | 2274× | 8 → 32768 | 32768 | quadtree | 2.82e-13 |
| graphene | 30,543 | 457.8 | 22.4 | 66.71× | 1363× | 16 → 1024 | 2048 | chain | 2.13e-12 |
| hall6 | 126,149 | 212 | 125 | 595× | 1009× | 128 → 8192 | 16384 | quadtree | 1.65e-11 |
| rashba_spin | 74,592 | 186.9 | 78.68 | 399.1× | 948× | 64 → 16384 | 32768 | quadtree | 3.81e-12 |
| planar_jj | 119,823 | 718.1 | 142.6 | 166.9× | 840.3× | 2048 → 16384 | 32768 | quadtree | 3.31e-12 |
| majorana_3d | 137,765 | 1029 | 443.4 | 133.9× | 310.7× | 1024 → 8192 | 8192 | chain | 3.85e-13 |
| strip10 | 248,305 | 1849 | 330.4 | 134.3× | 751.4× | 256 → 4096 | 8192 | quadtree | 1.73e-11 |
| strip30 | 1,002,962 | 8515 | 2118 | 117.8× | 473.5× | 4096 → 2048 | 2048 | quadtree | 7.96e-11 |
| strip100 | 5,641,191 | 58,994 | 29,163 | 95.62× | 193.4× | 2 → 64 | 128 | quadtree | 1.77e-10 |

## Rejected draws

Counts pool the preflight checks over all tested disorder sizes. The same seed is restarted at each size, so the draws overlap. Cost is the mean time for one matched cuDSS retry, including setup, solving and verification. No retry enters a reported throughput.

| Device | Waves rejected / draws | Waves retry ms | LDOS rejected / draws | LDOS retry ms |
| --- | ---: | ---: | ---: | ---: |
| qpc | 3/513 (0.58%) | 337.1 | 3/513 (0.58%) | 50.6 |
| rtd | 10/8200 (0.12%) | 18.4 | 1/4095 (0.024%) | 18.18 |
| ab_ring | 4/32770 (0.012%) | 16.23 | 6/65540 (0.0092%) | 16.14 |
| graphene | 38/4132 (0.92%) | 22.44 | 38/4132 (0.92%) | 23.04 |
| hall6 | 0/1022 (0%) | — | 83/32849 (0.25%) | 41.68 |
| rashba_spin | 4/1026 (0.39%) | 32.33 | 248/65782 (0.38%) | 32.56 |
| majorana_1d | 0/8190 (0%) | — | — | — |
| planar_jj | 0/1022 (0%) | — | 9/65543 (0.014%) | 35.03 |
| majorana_3d | 3/2049 (0.15%) | 47.3 | 7/16389 (0.043%) | 47.44 |
| strip10 | 11/391 (2.8%) | 134.2 | 194/16576 (1.2%) | 61.3 |
| strip30 | 3/95 (3.2%) | 414.6 | 154/4248 (3.6%) | 149.6 |
| strip100 | 0/12 (0%) | — | 38/292 (13%) | 567.5 |

## Scalar calls

All times are milliseconds per call. The CUDA first call includes setup, with CUDA initialization and compilation potentially shared between devices. Warm calls still assemble the device and solve the equations. Lead, assembly and planning shares come from the original synchronized profile. Assembly includes the device Hamiltonian, open equations and grouping.

| Device | Call | Lead % | Assembly % | Plan % | CPU | Before | First GPU | After | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qpc | Waves | 32.8 | 37.6 | 12.8 | 143.8 | 58.67 | 840.1 | 27.14 | 5.3× |
| qpc | LDOS | 34.2 | 37.9 | 12.6 | 139.4 | 57.17 | 421.4 | 26.64 | 5.231× |
| rtd | Waves | 28.3 | 27.5 | 7.9 | 22.85 | 20 | 25.38 | 10.69 | 2.138× |
| rtd | LDOS | 28.1 | 27.2 | 8.8 | 23.23 | 19.93 | 16.52 | 10.62 | 2.187× |
| ab_ring | Waves | 22.1 | 31.9 | 7.0 | 18.83 | 18.6 | 42.72 | 11.1 | 1.697× |
| ab_ring | LDOS | 22.5 | 31.5 | 6.9 | 18.32 | 18.6 | 16.91 | 11.13 | 1.647× |
| graphene | Waves | 38.4 | 25.8 | 6.6 | 32.8 | 25.96 | 399.4 | 12.26 | 2.674× |
| graphene | LDOS | 35.9 | 26.2 | 7.6 | 32.36 | 25.59 | 26.34 | 12.19 | 2.655× |
| hall6 | Waves | 32.9 | 29.7 | 25.6 | 138.8 | 94.5 | 114.9 | 59.24 | 2.343× |
| hall6 | LDOS | 32.1 | 30.5 | 25.7 | 128.6 | 93.73 | 93.25 | 60.95 | 2.11× |
| rashba_spin | Waves | 40.8 | 34.7 | 6.1 | 81.27 | 42.22 | 43.48 | 38.89 | 2.09× |
| rashba_spin | LDOS | 41.1 | 35.1 | 6.1 | 87.54 | 41.6 | 29.34 | 24.08 | 3.636× |
| majorana_1d | Waves | 39.0 | 25.6 | 3.7 | 25.74 | 25.64 | 25.15 | 23.39 | 1.101× |
| planar_jj | Waves | 56.8 | 20.8 | 4.6 | 101.5 | 53.98 | 54.23 | 49.74 | 2.041× |
| planar_jj | LDOS | 57.4 | 20.9 | 4.6 | 100.4 | 53.34 | 54.4 | 50.17 | 2.001× |
| majorana_3d | Waves | 50.6 | 29.5 | 4.3 | 163.8 | 85.22 | 82.79 | 77.09 | 2.125× |
| majorana_3d | LDOS | 46.8 | 26.4 | 3.8 | 156.2 | 90.92 | 85.31 | 78.95 | 1.979× |

## Full energy and parameter sweeps

Times are milliseconds per point. Fresh clears the scan’s lead and open equation caches before each call. Reused repeats the same scan and recomputes the numerical solution. The paper presets pair each energy and parameter dictionary. The strip energies span 0.5 to 2.5. A fixed sweep that triggers a retry is rerun in full on a clean solver. An asterisk marks those forced solver choices.

| Device | Call | Points | Solver | CPU | First GPU | Fresh | Reused | Fresh speedup | Reused speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qpc | Waves | 48 | quadtree | 143.9 | 42.74 | 23.4 | 3.33 | 6.148× | 43.22× |
| qpc | LDOS | 48 | quadtree | 143.3 | 33.45 | 19.76 | 0.2166 | 7.252× | 661.7× |
| rtd | Waves | 96 | cuDSS* | 23.85 | 7.362 | 7.425 | 0.2186 | 3.213× | 109.1× |
| rtd | LDOS | 96 | quadtree | 30.86 | 4.335 | 4.202 | 0.05701 | 7.345× | 541.3× |
| ab_ring | Waves | 64 | quadtree | 19.29 | 6.395 | 3.369 | 0.1031 | 5.725× | 187.1× |
| ab_ring | LDOS | 64 | quadtree | 18.33 | 3.451 | 3.328 | 0.08075 | 5.509× | 227× |
| graphene | Waves | 64 | chain | 32.42 | 7.381 | 4.146 | 0.2141 | 7.82× | 151.4× |
| graphene | LDOS | 64 | chain | 32.81 | 4.234 | 4.056 | 0.1159 | 8.087× | 283× |
| hall6 | Waves | 48 | cuDSS* | 143.4 | 56.16 | 56.25 | 3.058 | 2.55× | 46.91× |
| hall6 | LDOS | 48 | cuDSS* | 131.3 | 55.83 | 55.8 | 0.8096 | 2.354× | 162.2× |
| rashba_spin | Waves | 64 | quadtree | 82.88 | 14.93 | 14.55 | 2.025 | 5.697× | 40.93× |
| rashba_spin | LDOS | 64 | quadtree | 86.87 | 12.76 | 12.47 | 0.1366 | 6.964× | 635.9× |
| majorana_1d | Waves | 101 | chain | 28.22 | 14.95 | 14.62 | 0.1415 | 1.93× | 199.4× |
| planar_jj | Waves | 48 | quadtree | 102.5 | 10.67 | 10.34 | 2.067 | 9.914× | 49.6× |
| planar_jj | LDOS | 48 | quadtree | 99.01 | 9.814 | 8.549 | 0.2343 | 11.58× | 422.6× |
| majorana_3d | Waves | 24 | chain | 165.5 | 72.74 | 72.25 | 0.9653 | 2.29× | 171.4× |
| majorana_3d | LDOS | 24 | chain | 159.8 | 76.26 | 75.01 | 0.6233 | 2.131× | 256.4× |
| strip10 | Waves | 64 | chain/quadtree | — | 84.52 | 46.68 | 7.686 | — | — |
| strip10 | LDOS | 64 | chain/quadtree | — | 34.66 | 20.85 | 0.5826 | — | — |
| strip30 | Waves | 64 | cuDSS* | — | 142.8 | 143.3 | 61.34 | — | — |
| strip30 | LDOS | 64 | cuDSS* | — | 48.38 | 48.47 | 23.69 | — | — |
| strip100 | Waves | 64 | cuDSS* | — | 809.5 | 724.6 | 470 | — | — |
| strip100 | LDOS | 64 | cuDSS* | — | 213 | 212.8 | 162.1 | — | — |

For the strips, the table reports GPU times for all 64 energies.
One-core timings for the earlier two-point controls do not represent
the full energy range, so those speedup cells are left blank.
Every strip energy was compared separately with stock Kwant on the
accuracy machine. A full one-core timing with the same warm-ups and
repetitions for the 100,352-site strip alone would exceed the allocation.

The fixed sweep checks rejected one RTD wave point (18.2 ms retry),
one Hall point in each observable (40.9 and 40.3 ms), one point per
observable on the 30,012-site strip (156 ms each), and two LDOS points
on the 100,352-site strip (1.15 s total). For this largest strip the
full wave sweep used cuDSS from the outset after the accuracy run showed
two tree retries. The default solver still verifies every result and
retries individual samples.

**Where time is still lost.** All nine devices won the warm scalar
comparisons, but the first GPU call was slower than a warm CPU call
for both QPC observables and waves on the RTD, ring and graphene.
The retarded 1D wire reached just 1.10× on warm scalar waves. Disorder
throughput is conditional on passing the solver checks. For example,
at the observed rejection rate on the largest strip, adding the mean
recovery cost can more than triple LDOS time and erase the tree's
advantage over direct cuDSS. Parameter changes in leads still require
Kwant to resolve the modes. On the largest strip the working set
exceeds the scan's 512 MiB assembly window. Reusing the leads still
requires rebuilding groups and sparse analyses for each window.

The ring, 3D Majorana device and 30,012-site strip reached the LDOS
benchmark limits with marginal gains on their last doubling (0.82%,
0.0033% and 0.49%). The largest LDOS probe was 32,768 devices.
The input plus output limit stopped the three strip wave runs while
throughput was still increasing at B = 128, 32 and 4 respectively.
Physical memory exhaustion was not tested. The timing budget also
precluded a second set of cube speed measurements. The initial
[cube timings](README.md) and the independent accuracy checks cover
12³ through 24³. LDOS is undefined for the non-Hermitian 1D device.

## What changed and what lost

* The original ring LDOS profile at B = 8 measured 302 µs per device.
  Synchronizing each phase gave 10.2% for applying disorder, 12.7%
  for factorization, 16.6% for solves, 10.9% for the full residual,
  13.7% for flux and 2.6% for host reads. About 33% remained in
  dispatch, array preparation, summation and other overhead. Lead and
  Hamiltonian assembly were already cached. The normal path loops over
  chunks in Python. Only rejected samples have their own solve.
* Early stopping understated the original ring throughput. Its change
  to the chain at B = 16 raised time to 462 µs, followed by 232, 59.7
  and 28.1 µs at B = 32, 128 and 512. At B = 512 the upward pass took
  67% and back substitution took 9%. Both the larger batch and the
  revised solver contribute to the improvement over B = 8.
* Before elimination of the lead variables, all four Rashba samples
  failed the cuDSS check for both observables. The synchronized
  diagnostic spent about 80% on factorizations, including retries.
  The auxiliary block made the sparse solve sensitive to pivoting.
  Eliminating it on the host preserved the physical source and fixed
  the defect in the four-sample test. At B = 4 on the new cuDSS path
  the LDOS took 1.36 ms per device with no retries. At B = 256 the
  quadtree won the route comparison at 81 µs against 523 µs on cuDSS.
  The old B = 4 results with retries are excluded from the tables.
* The tree packs the separator matrices directly for batched LU and
  GEMM. In the LDOS controls, direct packing cut RTD time from 26.9 to
  20.8 µs, Hall from 190 to 151 µs, and Rashba from 99 to 81 µs.
  The chain won on graphene at 29.9 µs against the tree's 56.5 µs.
  It also won on 3D Majorana waves at 479 µs against cuDSS at 998 µs.
  These comparisons include recovery, validation and the NumPy copy.
  The contact-only transmission paths retain their original kernels.
* Passing density matrices down the tree required extra products and
  boundary covariances. For the ring, QPC and Hall, this pass alone
  took 14.2, 80.8 and 89.5 µs per device compared with 6.91, 54.1
  and 41.4 µs for waves. It reached 392 µs against 535 µs on the
  30,012-site strip, but differed by 5.01 × 10⁻⁸ from the wave density.
  That route also lacks the full wave residual. It was discarded.
* The original scalar profile spent up to 57% of a call in lead
  modes. Ordinary calls cache the last geometry after verifying the
  sparse pattern, source and device ID. A constant lead is reusable
  only after rechecking its matrices. Parameter-dependent callbacks
  still run for ordinary calls. The superconducting devices therefore
  have smaller scalar gains. `Scan` may reuse immutable callbacks.
  The MUMPS cutoff stays at 512 orbitals for single NumPy calls.
  The 128-orbital wire lost on first use, 512 was near parity for
  first-call waves with CUDA already initialized, and repeated
  2,048-orbital waves won by 3.80×.
* For a single energy the host array uses pinned memory from 1 MiB
  through 2 GiB for waves, or through 512 MiB for LDOS. Increasing
  the ceiling from 512 MiB to 2 GiB cut the 100,352-site NumPy wave time
  at B = 4 from 105.2 to 39.0 ms per device. The last job repeated all
  three strip wave batches. The winning wave batches on the nine paper
  devices already had outputs below 512 MiB. Larger, previously losing
  paper-device batch sizes were not remeasured with the new ceiling.
  Each solver chunk goes straight to its destination.
  Larger allocations use ordinary host memory to bound page locking.
  Keeping the array on device avoids this transfer. LDOS returns one
  real number per orbital and never copies the mode array to the host.

## Accuracy and tests

The A6000 full suite passed 1,039 tests with 74 skips and 13 warnings.
The missing optional components accounted for all skips. The Rust affine
library accounted for 56, PyMetis for 10, the CPU Schur bridge for four,
the onsite kernel for two and the affine and wire LAPACK kernels for one
each. All 63 observable tests passed. A CPU-only observable run passed 21
with 42 GPU-specific skips.

Independent checks included all nine large devices, 1,013 sweep points
across waves and LDOS, 64 energies on each strip with both sparse and
tree routes, and clean and shifted cubes through 24³. In the forced tree
sweeps both observables flagged one energy on the 30,012-site strip and
two on the 100,352-site strip. Matched cuDSS restored all six results.

On the 64,800-site strip with seed 32, device 10, at energy point 32
of 64, cuDSS gave relative errors of 3.08 × 10⁻¹² for waves and
8.91 × 10⁻¹² for LDOS. At the two known tree poles, the initial wave
residuals were 1.07 × 10⁻⁸ and 5.38 × 10⁻⁹. The unchanged 5 × 10⁻¹¹
limit caught both. Matched cuDSS reduced them to 3.73 × 10⁻¹⁵ and
4.25 × 10⁻¹⁵. The largest wave or LDOS difference at the poles was
1.55 × 10⁻¹¹. No tolerance was relaxed.

## Reproduction and accounting

[Condensed results](speed.json) give times in µs per point, first calls,
solver choices, residuals, sample counts and job numbers. Use
`benchmarks/interior_speed.sh` with the indicated driver arguments and
the same one-core environment. Profile the first implementation with
`benchmarks/interior_profile.py` on the original package. The profile
synchronizes at phase boundaries for attribution, separately from the
end-to-end medians. For regular measurements the first of two warm-ups
is also recorded. On batches the warm-ups follow the numerical preflight.

| H100 job | Measurement | Seconds | SU |
| --- | --- | ---: | ---: |
| 24958894 | Original scalar profiles and ring and Rashba diagnostics | 42 | 1.68 |
| 24959314 | Solver selection, wire controls and covariance experiment | 114 | 4.56 |
| 24959336 | Scalar `single --stock` and `batch` including strips | 671 | 26.84 |
| 24959418 | Nine devices with `sweep --stock` | 647 | 25.88 |
| 24959456 | Strip sweeps except the largest wave sweep | 407 | 16.28 |
| 24959468 | `sweep --names strip100 --kinds wave_function --routes cudss` | 557 | 22.28 |
| 24959576 | Higher page-lock ceiling, three wave strip batches | 37 | 1.48 |
| **Speed phase** | **One H100 at a time** | **2,475** | **99.00** |

The initial port, including the extra doubling in job 24958722, cost
270.04 SU. The extra 758-second run added 30.32 SU to the initial
239.72. Its only faster result was the 30,012-site LDOS batch at B =
4,096 (117.79×), used above as the reference. All four Green's function
extensions lost. Green's functions retain the initial implementation's
numerical route and are covered by the initial report.
