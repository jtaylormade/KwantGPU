# FP64 wave functions, LDOS and Green’s functions

This report records the initial FP64 implementation. The
[follow-up measurements](speed.md) cover the revised contact equations,
full sweeps and clean disorder batches for waves and LDOS.

Use a finalized system with `import kwantgpu as kwant`.

```python
psi = kwant.wave_function(syst, 1.2)(0)     # One row per incoming mode
rho = kwant.ldos(syst, [1.2, 1.3])          # One orbital array per energy
g = kwant.greens_function(syst, 1.2)        # Kwant GreensFunction
```

Each function takes the same arguments as Kwant. A list of parameter
dicts, a vector of energies, or both paired pointwise return a list.
Use `scan = kwant.Scan(syst)` and the same methods for repeated calls.
For disorder, e.g. `scan.ldos(1.2, onsite_deltas=d)`, use the
[array conventions](../../docs/usage.md#wave-functions-ldos-and-retarded-greens-functions)
of the scan methods. Lattices need orbital counts for this option.
Self-energy leads work with Green’s functions. They cannot supply
incoming waves, and they rule out LDOS, as does disabling Hermiticity
checks. Mixed and single precision raise an error.

With `KWANTGPU_BACKEND=auto`, CPU-only installs use stock Kwant, as do
one-point NumPy requests up to 512 orbitals with MUMPS. Select `cpu`
to use stock Kwant at every size, or `cuda` to require CUDA. Unsupported
reductions use cuDSS. A failed numerical check triggers a retry as
described below. CPU disorder batches apply the shifts to the original
equations and use the stock solver. Requesting CuPy requires CUDA.

## Method

Kwant 1.5 assembles the same open equations on both backends. The wave
and LDOS solvers keep Kwant’s mode-matching variables, including
evanescent modes. The Green’s function solver uses Kwant’s real-space
equations with a negative unit source on each requested input orbital.
The contact block is held out of the sparse device graph and added only
at the root. Overlapping leads therefore share the physical unknowns and
retain independent sources.

The chain and quadtree store the solved coupling of each separator to its
surviving neighbors. For a separator with equation `A x + B y = 0`, the
upward pass already computed `T = solve(A, B)`. The reverse pass applies
`x = -T @ y` and restores Kwant orbital order. Large batches are split to
bound storage. Green’s functions discard these maps and extract the
requested blocks directly at the root. The fused trees, two-ended
transmission solver and augmented partial factorization are unchanged.

Every cuDSS solve uses at least one iterative refinement step. The residual
is the Frobenius norm of `A @ X - B` divided by that of `B`, taking the
maximum over RHS chunks. For reduced Green’s functions the equation is
the dense contact Schur complement with one negative unit source per
column. The denominator is therefore the square root of the column count.
Reconstructed waves and all cuDSS solves use the original full equations.
The threshold is 5 × 10⁻¹¹. The pivot and growth limits come from the
shared routing module. For checked systems with only mode leads the
outgoing flux per incident mode is checked using the FP64 tolerance in
the batched cuDSS module. A flagged sample uses cuDSS matching and six
refinement steps. If that fails the residual, conservation, or finite-value
check, the default Kwant solver repeats that sample on CPU.

The direct path shares `cudss_residual.relative`, `LIMIT`, `ir_failed`,
sessions and the sparse shift map builder with the scattering solver.
The dense contact solve uses the equivalent norm directly. The GPU code
uses a uniform batched session with replaceable RHS chunks, so the
single-system `DirectSolver` wrapper `checked_solve` does not apply.
The stock retry shares the per-point CPU path. It uses the original
host matrices and limits LDOS memory by solving RHS chunks.

## Measurements

The [driver](../../benchmarks/observables.py) pins the process to one CPU
core and sets BLAS and OpenMP to one thread via the
[Slurm script](../../benchmarks/observables_h100.sh). Each timing uses two
warm-ups and the median of the next five calls. The first warm-up is
recorded separately. It includes setup for a fresh scan. CUDA library
initialization and compilation can carry over between cases.

All results include the transfer to NumPy. The scalar measurement calls
the public function on the finalized system each time. The sweep and
disorder measurements repeat the same scan, which can reuse the assembled
equations, modes, sparse analysis and geometry. Each call performs the
numerical solve. The one-core reference calls stock Kwant with MUMPS on
each point. Both paths retrieve every incoming wave. Comparing a warm scan
with a fresh CPU loop includes the gain from reusing assembly and modes.
Use the first-call columns for a one-off sweep.

The nine devices use the large preset at the midpoint. Strips have
71 × 141, 122 × 246 and 224 × 448 sites. Cubes have full-face contacts.
The energy sweep spans ±0.0031 about the operating point and has four
points for systems below 10,000 sites and two otherwise. The retarded
1D wire also changes its bias with energy. Its Hamiltonian requires
`check_hermiticity=False`, so Kwant rejects LDOS. Disorder uses Gaussian
site shifts with seed 12 and the benchmark device’s disorder scale, or
0.15 in strips and cubes. The BdG perturbation multiplies the charge matrix.
The stock reference uses two independently shifted, prebuilt systems.
Batch speedup is the ratio of measured devices per second. Errors compare
both reference devices, all sweep points and each scalar case. The large
batch rows beyond those two are covered by solver checks.

[Route controls](screen.json) include setup on scalar calls and the full
reverse pass for waves and LDOS. On the H100, stock MUMPS beat CUDA at
128 orbitals, the 512-orbital single-energy timings were close and chains
won at 2,048. Automatic selection keeps single-point NumPy calls through
512 orbitals on MUMPS. Short prepared sweeps of waves or LDOS favored
cuDSS. The quadtree won for the six-lead Hall batch and wide planar
Green’s functions. Full cubes wider than the chain limit use cuDSS.

[Independent accuracy checks](accuracy.json) cover the RTX A6000. No
A6000 performance measurements were taken. The 64,800-site regression
uses the 180 × 360 strip, energy point 32 of 64 between 0.5 and 2.5, and
uniform shifts between −0.15 and 0.15. The seed-32 check uses device 10.

## Accuracy on the RTX A6000

The full GPU test suite against `aac6bca` passed 1,031 tests, including
55 observable tests. The 74 skips came from optional components absent
on this machine. They comprise 56 for Rust affine assembly, 10 for
PyMetis, four for the CPU Schur bridge, two for the onsite kernel and
one each for the affine and LAPACK wire kernels.

The separate accuracy run checked 88 combinations of solver, device and
observable on both a clean and a shifted system. Four additional shifted
devices use a 64,800-site strip. The largest differences relative to the
largest stock entry were 1.04 × 10⁻¹¹ for waves and 2.68 × 10⁻¹² for LDOS
on strip device 31 with seed 42. The largest Green’s function difference
was 5.94 × 10⁻¹¹ for the Rashba device on the chain. No sample required
the CPU fallback. For strip device 10 with seed 32 the largest residual
was 2.68 × 10⁻¹⁵ and the largest error was 3.08 × 10⁻¹². Tests with
corrupted interior entries and forced cuDSS refinement errors check both
retry paths.

## H100 results

All times include the transfer to NumPy. The table gives milliseconds
**per point or device**, including the first-call columns. Speedup is
the ratio of the unrounded median times per point. [Timing summaries](timings.json)
also give the full call durations, chunk sizes and job IDs. Each CPU
reference used one core and one BLAS thread. The H100 had 80 GB of
device memory. The software was Kwant 1.5.0 and CuPy 13.6.0.

For each batch we started with two devices and doubled the number until
throughput stopped increasing or a resource limit intervened. The table
shows the highest measured GPU throughput, the corresponding batch size
and solver, and the maximum error across all measured sizes. The error
is the largest absolute entrywise difference divided by the largest
absolute reference entry, maximized over the reference samples. Solver
names come from `scan.stats` on the last warm call. A sweep with changing
mode counts may be split into several groups, in which case the name
describes the final group.

The first pass stopped doubling when the input shifts plus the returned
arrays reached 2 GiB, the batch reached 32,768 devices or the median
call reached 15 s. Extended runs can raise the memory and count limits
to 8 GiB and 262,144 devices. The limits are checked after measuring a
size. They bound benchmark cost independently of the solver’s default
workspace target of 6 GiB or a third of free device memory, whichever
is smaller. The solver can reduce the device count and split RHS columns
while keeping one sparse factorization per device. The inputs, requested
output and one factorization must still fit.

The GPU lost two warm single-point comparisons on the 956-site
Aharonov–Bohm ring. Waves ran at 0.984× and LDOS at 0.973× the one-core
throughput. On the first call CUDA also lost the QPC wave sweep and
single-energy Green’s functions for the QPC, RTD and ring, plus the
single-energy waves and Green’s functions of the retarded 1D wire.
No measured warm sweep or peak disorder batch lost.

The largest errors were 2.88 × 10⁻¹¹ for waves and 3.09 × 10⁻¹² for LDOS
on the 100,352-site strip, and 5.91 × 10⁻¹¹ for Green’s functions on the
Rashba device. All were within the requested 10⁻⁹ tolerance.
The 24³ cube is the largest tested within the allocation. The memory
limit for larger cubes was not established.

The route controls (job 24958140) preceded the shared residual change.
Job 24958168 reached its time limit after 139 of 141 comparisons.
Job 24958527 passed all 55 observable tests and timed all 141 cases
again with the shared checks on the same GPU, node and CPU core. It
reused the original one-core timings for the 139 cases, regenerated
the reference arrays and timed both backends for the missing 24³ Green’s
function sweep and batch. Its 404 measured sizes had 43 GPU retries,
39 due to residuals, and no stock retries. Counts refer to the final
warm call for each size.

A dagger (†) marks rows where throughput was still increasing when
the benchmark reached its limit. All five final increases were below
0.3%. The first two jobs used 158.28 service units and the verification
run used 81.44, for a total of 239.72 on one H100.

| Geometry | Sites | Observable | Mode | Points | Solver | Kwant ms | KwantGPU ms | Speedup | Max error | First Kwant ms | First GPU ms |
| --- | ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qpc | 8,192 | ψ | single | 1 | chain | 134.2 | 58.67 | 2.287× | 1.72e-13 | 263.0 | 89.78 |
| qpc | 8,192 | ψ | sweep | 4 | cuDSS | 142.1 | 2.751 | 51.65× | 5.92e-13 | 137.3 | 283.8 |
| qpc | 8,192 | ψ | batch | 4 | cuDSS | 133.5 | 2.373 | 56.25× | 6.68e-13 | 136.0 | 24.52 |
| qpc | 8,192 | LDOS | single | 1 | chain | 135.8 | 57.17 | 2.375× | 1.00e-13 | 138.4 | 61.27 |
| qpc | 8,192 | LDOS | sweep | 4 | cuDSS | 137.0 | 1.887 | 72.61× | 2.67e-13 | 136.2 | 58.18 |
| qpc | 8,192 | LDOS | batch | 128 | cuDSS | 136.2 | 0.9147 | 149.0× | 3.32e-13 | 140.3 | 1.626 |
| qpc | 8,192 | G | single | 1 | chain | 293.6 | 52.70 | 5.571× | 4.90e-14 | 298.3 | 1933 |
| qpc | 8,192 | G | sweep | 4 | quadtree | 299.9 | 1.784 | 168.2× | 5.74e-14 | 296.9 | 58.91 |
| qpc | 8,192 | G | batch | 64 | quadtree | 291.9 | 0.2750 | 1061× | 8.62e-13 | 289.9 | 1.675 |
| rtd | 1,280 | ψ | single | 1 | chain | 22.65 | 20.00 | 1.133× | 9.45e-14 | 23.99 | 22.10 |
| rtd | 1,280 | ψ | sweep | 4 | cuDSS | 22.55 | 0.6526 | 34.55× | 1.69e-13 | 22.60 | 16.31 |
| rtd | 1,280 | ψ | batch | 8 | cuDSS | 23.16 | 0.4563 | 50.75× | 1.74e-13 | 22.65 | 3.868 |
| rtd | 1,280 | LDOS | single | 1 | chain | 22.76 | 19.93 | 1.142× | 1.01e-13 | 23.28 | 20.31 |
| rtd | 1,280 | LDOS | sweep | 4 | cuDSS | 23.26 | 0.5841 | 39.83× | 1.78e-13 | 22.68 | 19.48 |
| rtd | 1,280 | LDOS | batch | 8 | cuDSS | 22.44 | 0.4154 | 54.02× | 5.91e-14 | 24.37 | 3.865 |
| rtd | 1,280 | G | single | 1 | chain | 25.83 | 16.78 | 1.539× | 1.44e-14 | 27.84 | 2992 |
| rtd | 1,280 | G | sweep | 4 | chain | 25.60 | 1.358 | 18.85× | 1.44e-14 | 25.25 | 13.38 |
| rtd | 1,280 | G | batch | 1024 | chain | 26.60 | 0.0172 | 1547× | 3.07e-14 | 26.27 | 0.1917 |
| ab_ring | 956 | ψ | single | 1 | chain | 18.30 | 18.60 | 0.9839× | 2.93e-14 | 19.57 | 20.36 |
| ab_ring | 956 | ψ | sweep | 4 | cuDSS | 18.45 | 0.4730 | 39.00× | 9.76e-14 | 19.13 | 18.44 |
| ab_ring | 956 | ψ | batch | 8 | cuDSS | 18.83 | 0.3054 | 61.66× | 7.91e-13 | 18.10 | 3.306 |
| ab_ring | 956 | LDOS | single | 1 | chain | 18.10 | 18.60 | 0.9732× | 2.61e-14 | 19.12 | 19.16 |
| ab_ring | 956 | LDOS | sweep | 4 | cuDSS | 18.75 | 0.4497 | 41.69× | 4.15e-14 | 19.90 | 16.00 |
| ab_ring | 956 | LDOS | batch | 8 | cuDSS | 18.41 | 0.2981 | 61.75× | 7.52e-13 | 17.69 | 3.413 |
| ab_ring | 956 | G | single | 1 | chain | 18.39 | 15.32 | 1.201× | 1.68e-14 | 18.38 | 21.30 |
| ab_ring | 956 | G | sweep | 4 | chain | 18.12 | 1.370 | 13.23× | 3.08e-14 | 18.24 | 10.78 |
| ab_ring | 956 | G | batch | 4096 | chain | 17.96 | 0.0227 | 790.8× | 7.96e-13 | 18.65 | 0.0251 |
| graphene | 1,502 | ψ | single | 1 | chain | 31.18 | 25.96 | 1.201× | 2.56e-13 | 35.09 | 28.02 |
| graphene | 1,502 | ψ | sweep | 4 | cuDSS | 31.77 | 0.8248 | 38.52× | 4.46e-13 | 31.49 | 22.18 |
| graphene | 1,502 | ψ | batch | 16 | chain | 30.54 | 0.5244 | 58.24× | 1.97e-13 | 30.26 | 1.767 |
| graphene | 1,502 | LDOS | single | 1 | chain | 32.84 | 25.59 | 1.283× | 3.68e-14 | 32.13 | 26.36 |
| graphene | 1,502 | LDOS | sweep | 4 | cuDSS | 31.15 | 0.6879 | 45.28× | 7.15e-13 | 31.66 | 22.00 |
| graphene | 1,502 | LDOS | batch | 16 | chain | 30.54 | 0.4578 | 66.71× | 2.51e-13 | 30.48 | 1.681 |
| graphene | 1,502 | G | single | 1 | chain | 34.45 | 22.45 | 1.535× | 3.14e-14 | 34.98 | 27.64 |
| graphene | 1,502 | G | sweep | 4 | chain | 36.66 | 1.377 | 26.63× | 3.23e-14 | 34.71 | 17.63 |
| graphene | 1,502 | G | batch | 256 | chain | 33.20 | 0.0345 | 961.3× | 3.37e-14 | 33.20 | 0.1060 |
| hall6 | 5,760 | ψ | single | 1 | quadtree | 136.2 | 94.50 | 1.441× | 2.19e-13 | 148.0 | 96.94 |
| hall6 | 5,760 | ψ | sweep | 4 | cuDSS | 139.0 | 2.010 | 69.18× | 2.53e-13 | 139.9 | 74.22 |
| hall6 | 5,760 | ψ | batch | 16 | quadtree | 138.8 | 1.010 | 137.4× | 5.76e-13 | 152.7 | 7.450 |
| hall6 | 5,760 | LDOS | single | 1 | quadtree | 127.9 | 93.73 | 1.365× | 1.95e-13 | 136.5 | 109.2 |
| hall6 | 5,760 | LDOS | sweep | 4 | cuDSS | 129.2 | 1.349 | 95.80× | 1.69e-13 | 130.6 | 71.39 |
| hall6 | 5,760 | LDOS | batch | 128 | quadtree | 126.1 | 0.2120 | 595.0× | 7.28e-13 | 140.6 | 0.9780 |
| hall6 | 5,760 | G | single | 1 | quadtree | 246.4 | 83.18 | 2.962× | 8.90e-14 | 249.1 | 98.97 |
| hall6 | 5,760 | G | sweep | 4 | quadtree | 247.9 | 1.692 | 146.5× | 2.58e-13 | 249.3 | 61.44 |
| hall6 | 5,760 | G | batch | 64 | quadtree | 247.9 | 0.2446 | 1013× | 7.89e-13 | 253.2 | 1.478 |
| rashba_spin | 1,536 | ψ | single | 1 | chain | 81.92 | 42.22 | 1.940× | 9.41e-13 | 84.87 | 44.86 |
| rashba_spin | 1,536 | ψ | sweep | 4 | cuDSS | 82.44 | 35.13 | 2.347× | 1.61e-12 | 90.31 | 78.32 |
| rashba_spin | 1,536 | ψ | batch | 4 | cuDSS | 78.34 | 35.47 | 2.209× | 1.07e-12 | 76.48 | 50.68 |
| rashba_spin | 1,536 | LDOS | single | 1 | chain | 82.76 | 41.60 | 1.989× | 2.89e-13 | 94.55 | 43.75 |
| rashba_spin | 1,536 | LDOS | sweep | 4 | cuDSS | 81.21 | 34.50 | 2.354× | 5.85e-13 | 86.15 | 75.24 |
| rashba_spin | 1,536 | LDOS | batch | 64 | quadtree | 74.59 | 0.1869 | 399.1× | 3.92e-13 | 75.99 | 1.174 |
| rashba_spin | 1,536 | G | single | 1 | chain | 107.2 | 37.28 | 2.877× | 7.57e-14 | 108.0 | 43.84 |
| rashba_spin | 1,536 | G | sweep | 4 | chain | 111.5 | 1.279 | 87.21× | 3.24e-13 | 120.8 | 32.47 |
| rashba_spin | 1,536 | G | batch | 256 | quadtree | 109.7 | 0.1038 | 1056× | 5.91e-11 | 104.2 | 0.3260 |
| majorana_1d | 300 | ψ | single | 1 | chain | 28.27 | 25.64 | 1.103× | 7.40e-14 | 27.50 | 28.78 |
| majorana_1d | 300 | ψ | sweep | 4 | cuDSS | 27.86 | 0.4861 | 57.31× | 1.08e-13 | 27.58 | 21.60 |
| majorana_1d | 300 | ψ | batch | 8 | cuDSS | 24.77 | 0.3298 | 75.11× | 2.24e-12 | 29.22 | 4.233 |
| majorana_1d | 300 | G | single | 1 | chain | 34.42 | 16.86 | 2.042× | 5.72e-14 | 18.72 | 23.83 |
| majorana_1d | 300 | G | sweep | 4 | chain | 38.21 | 1.607 | 23.78× | 7.77e-14 | 19.56 | 12.62 |
| majorana_1d | 300 | G | batch | 32768† | chain | 23.55 | 0.0053 | 4476× | 1.86e-13 | 32.10 | 0.0068 |
| planar_jj | 680 | ψ | single | 1 | chain | 115.3 | 53.98 | 2.136× | 5.58e-13 | 133.4 | 56.74 |
| planar_jj | 680 | ψ | sweep | 4 | cuDSS | 116.7 | 2.200 | 53.03× | 5.84e-13 | 127.0 | 51.62 |
| planar_jj | 680 | ψ | batch | 16 | cuDSS | 121.6 | 1.238 | 98.27× | 8.81e-13 | 118.1 | 5.535 |
| planar_jj | 680 | LDOS | single | 1 | chain | 123.7 | 53.34 | 2.319× | 3.19e-13 | 165.4 | 55.25 |
| planar_jj | 680 | LDOS | sweep | 4 | cuDSS | 116.3 | 1.527 | 76.13× | 1.12e-13 | 127.7 | 51.23 |
| planar_jj | 680 | LDOS | batch | 2048 | cuDSS | 119.8 | 0.7181 | 166.9× | 2.33e-13 | 117.8 | 0.7646 |
| planar_jj | 680 | G | single | 1 | chain | 159.7 | 64.37 | 2.482× | 4.60e-14 | 163.9 | 78.67 |
| planar_jj | 680 | G | sweep | 4 | quadtree | 161.1 | 1.725 | 93.39× | 6.29e-15 | 161.4 | 65.96 |
| planar_jj | 680 | G | batch | 128 | quadtree | 157.9 | 0.2543 | 620.8× | 1.24e-14 | 153.6 | 0.9324 |
| majorana_3d | 1,000 | ψ | single | 1 | chain | 156.1 | 85.22 | 1.831× | 1.53e-13 | 162.8 | 87.68 |
| majorana_3d | 1,000 | ψ | sweep | 4 | cuDSS | 158.0 | 2.281 | 69.26× | 3.91e-13 | 159.0 | 87.94 |
| majorana_3d | 1,000 | ψ | batch | 32 | cuDSS | 146.5 | 1.314 | 111.5× | 7.28e-13 | 145.0 | 5.211 |
| majorana_3d | 1,000 | LDOS | single | 1 | chain | 161.6 | 90.92 | 1.777× | 8.36e-14 | 153.9 | 92.73 |
| majorana_3d | 1,000 | LDOS | sweep | 4 | cuDSS | 151.0 | 1.998 | 75.62× | 7.92e-14 | 151.5 | 82.59 |
| majorana_3d | 1,000 | LDOS | batch | 1024 | cuDSS | 137.8 | 1.029 | 133.9× | 1.56e-13 | 138.1 | 1.193 |
| majorana_3d | 1,000 | G | single | 1 | chain | 370.7 | 102.3 | 3.623× | 1.89e-14 | 379.2 | 110.8 |
| majorana_3d | 1,000 | G | sweep | 4 | chain | 390.6 | 1.921 | 203.3× | 6.12e-14 | 379.1 | 104.7 |
| majorana_3d | 1,000 | G | batch | 32 | chain | 364.3 | 0.6439 | 565.8× | 5.99e-15 | 387.0 | 3.840 |
| strip10 | 10,011 | ψ | single | 1 | chain | 246.9 | 86.62 | 2.850× | 1.61e-12 | 245.7 | 89.78 |
| strip10 | 10,011 | ψ | sweep | 2 | cuDSS | 243.5 | 7.080 | 34.40× | 1.19e-12 | 248.3 | 91.31 |
| strip10 | 10,011 | ψ | batch | 2 | cuDSS | 247.6 | 5.752 | 43.04× | 5.34e-13 | 247.1 | 68.22 |
| strip10 | 10,011 | LDOS | single | 1 | chain | 244.1 | 81.64 | 2.990× | 4.10e-13 | 248.2 | 85.56 |
| strip10 | 10,011 | LDOS | sweep | 2 | cuDSS | 243.3 | 3.902 | 62.37× | 4.34e-13 | 253.0 | 88.22 |
| strip10 | 10,011 | LDOS | batch | 256 | cuDSS | 248.3 | 1.849 | 134.3× | 1.37e-13 | 248.2 | 2.495 |
| strip10 | 10,011 | G | single | 1 | chain | 387.0 | 74.79 | 5.175× | 1.38e-13 | 403.4 | 90.59 |
| strip10 | 10,011 | G | sweep | 2 | quadtree | 387.7 | 4.140 | 93.64× | 2.25e-13 | 393.8 | 93.42 |
| strip10 | 10,011 | G | batch | 128 | quadtree | 392.5 | 0.3857 | 1018× | 9.89e-14 | 407.9 | 1.239 |
| strip30 | 30,012 | ψ | single | 1 | chain | 1052 | 256.1 | 4.108× | 2.66e-12 | 1041 | 259.9 |
| strip30 | 30,012 | ψ | sweep | 2 | cuDSS | 1038 | 49.10 | 21.13× | 2.34e-12 | 1030 | 247.1 |
| strip30 | 30,012 | ψ | batch | 16 | cuDSS | 1042 | 31.00 | 33.60× | 3.15e-12 | 1041 | 47.34 |
| strip30 | 30,012 | LDOS | single | 1 | chain | 998.8 | 217.9 | 4.583× | 5.60e-13 | 991.6 | 220.5 |
| strip30 | 30,012 | LDOS | sweep | 2 | cuDSS | 995.6 | 11.62 | 85.68× | 2.40e-13 | 999.4 | 210.0 |
| strip30 | 30,012 | LDOS | batch | 2048† | cuDSS | 1003 | 8.520 | 117.7× | 5.25e-13 | 1040 | 8.778 |
| strip30 | 30,012 | G | single | 1 | chain | 1790 | 194.6 | 9.197× | 1.14e-13 | 1801 | 198.3 |
| strip30 | 30,012 | G | sweep | 2 | quadtree | 1789 | 8.916 | 200.7× | 2.17e-13 | 1817 | 228.8 |
| strip30 | 30,012 | G | batch | 64 | quadtree | 1806 | 1.880 | 960.7× | 4.07e-13 | 1810 | 7.003 |
| strip100 | 100,352 | ψ | single | 1 | quadtree | 5676 | 1691 | 3.357× | 2.88e-11 | 5648 | 1700 |
| strip100 | 100,352 | ψ | sweep | 2 | quadtree | 5702 | 410.2 | 13.90× | 1.19e-11 | 5687 | 1692 |
| strip100 | 100,352 | ψ | batch | 2 | cuDSS | 5705 | 200.8 | 28.40× | 8.25e-12 | 5723 | 626.6 |
| strip100 | 100,352 | LDOS | single | 1 | quadtree | 5604 | 1394 | 4.019× | 3.09e-12 | 5553 | 1401 |
| strip100 | 100,352 | LDOS | sweep | 2 | quadtree | 5683 | 115.8 | 49.06× | 1.65e-12 | 5649 | 1433 |
| strip100 | 100,352 | LDOS | batch | 2 | cuDSS | 5641 | 58.99 | 95.62× | 1.12e-12 | 5638 | 472.2 |
| strip100 | 100,352 | G | single | 1 | quadtree | 10906 | 1305 | 8.359× | 2.44e-12 | 10880 | 1337 |
| strip100 | 100,352 | G | sweep | 2 | quadtree | 10958 | 32.85 | 333.6× | 1.35e-12 | 10964 | 793.5 |
| strip100 | 100,352 | G | batch | 16 | quadtree | 10924 | 9.117 | 1198× | 2.57e-12 | 10950 | 80.98 |
| cube12 | 1,728 | ψ | single | 1 | chain | 127.2 | 107.3 | 1.185× | 6.24e-13 | 132.7 | 121.9 |
| cube12 | 1,728 | ψ | sweep | 4 | cuDSS | 136.1 | 2.643 | 51.52× | 7.36e-13 | 129.4 | 91.97 |
| cube12 | 1,728 | ψ | batch | 64 | cuDSS | 128.1 | 1.476 | 86.79× | 6.36e-13 | 136.1 | 3.283 |
| cube12 | 1,728 | LDOS | single | 1 | chain | 127.7 | 111.4 | 1.146× | 1.91e-13 | 150.4 | 107.0 |
| cube12 | 1,728 | LDOS | sweep | 4 | cuDSS | 132.5 | 2.432 | 54.47× | 1.68e-13 | 132.3 | 92.21 |
| cube12 | 1,728 | LDOS | batch | 4096 | cuDSS | 130.9 | 1.297 | 100.9× | 3.77e-13 | 133.9 | 1.334 |
| cube12 | 1,728 | G | single | 1 | chain | 228.2 | 86.86 | 2.628× | 1.54e-14 | 232.8 | 89.02 |
| cube12 | 1,728 | G | sweep | 4 | chain | 235.1 | 2.480 | 94.76× | 5.10e-13 | 235.4 | 78.38 |
| cube12 | 1,728 | G | batch | 32 | chain | 229.6 | 0.7138 | 321.6× | 5.35e-13 | 230.3 | 3.288 |
| cube16 | 4,096 | ψ | single | 1 | cuDSS | 572.2 | 440.9 | 1.298× | 9.75e-13 | 576.1 | 456.0 |
| cube16 | 4,096 | ψ | sweep | 4 | cuDSS | 568.3 | 6.975 | 81.48× | 5.19e-13 | 573.8 | 362.5 |
| cube16 | 4,096 | ψ | batch | 8 | cuDSS | 565.0 | 5.512 | 102.5× | 7.92e-13 | 568.7 | 59.41 |
| cube16 | 4,096 | LDOS | single | 1 | cuDSS | 549.9 | 425.8 | 1.291× | 1.88e-13 | 570.6 | 443.8 |
| cube16 | 4,096 | LDOS | sweep | 4 | cuDSS | 563.2 | 5.739 | 98.13× | 2.80e-13 | 551.7 | 358.6 |
| cube16 | 4,096 | LDOS | batch | 32 | cuDSS | 562.0 | 4.239 | 132.6× | 3.51e-13 | 562.4 | 16.82 |
| cube16 | 4,096 | G | single | 1 | cuDSS | 1039 | 408.0 | 2.548× | 7.04e-15 | 1057 | 407.3 |
| cube16 | 4,096 | G | sweep | 4 | cuDSS | 1038 | 15.99 | 64.89× | 1.29e-14 | 1037 | 359.5 |
| cube16 | 4,096 | G | batch | 512† | cuDSS | 1025 | 11.72 | 87.48× | 8.64e-15 | 1025 | 12.59 |
| cube20 | 8,000 | ψ | single | 1 | cuDSS | 1771 | 1364 | 1.299× | 2.13e-12 | 1836 | 1372 |
| cube20 | 8,000 | ψ | sweep | 4 | cuDSS | 1833 | 18.61 | 98.52× | 7.79e-12 | 1840 | 1200 |
| cube20 | 8,000 | ψ | batch | 4 | cuDSS | 1777 | 16.26 | 109.3× | 1.79e-11 | 1779 | 340.8 |
| cube20 | 8,000 | LDOS | single | 1 | cuDSS | 1750 | 1368 | 1.279× | 7.77e-13 | 1739 | 1377 |
| cube20 | 8,000 | LDOS | sweep | 4 | cuDSS | 1810 | 14.26 | 127.0× | 1.48e-12 | 1814 | 1201 |
| cube20 | 8,000 | LDOS | batch | 16 | cuDSS | 1763 | 11.99 | 147.1× | 1.98e-12 | 1745 | 92.52 |
| cube20 | 8,000 | G | single | 1 | cuDSS | 3550 | 1304 | 2.723× | 2.02e-14 | 3529 | 1348 |
| cube20 | 8,000 | G | sweep | 4 | cuDSS | 3561 | 42.27 | 84.23× | 2.47e-14 | 3543 | 1214 |
| cube20 | 8,000 | G | batch | 256† | cuDSS | 3556 | 36.81 | 96.60× | 1.76e-14 | 3544 | 42.07 |
| cube24 | 13,824 | ψ | single | 1 | cuDSS | 5576 | 3621 | 1.540× | 2.64e-12 | 5626 | 3678 |
| cube24 | 13,824 | ψ | sweep | 2 | cuDSS | 5905 | 60.19 | 98.11× | 4.02e-12 | 5931 | 3484 |
| cube24 | 13,824 | ψ | batch | 8 | cuDSS | 5598 | 43.66 | 128.2× | 3.20e-12 | 5490 | 490.1 |
| cube24 | 13,824 | LDOS | single | 1 | cuDSS | 5555 | 3625 | 1.533× | 3.12e-13 | 5544 | 3610 |
| cube24 | 13,824 | LDOS | sweep | 2 | cuDSS | 5925 | 35.89 | 165.1× | 6.69e-13 | 5952 | 3433 |
| cube24 | 13,824 | LDOS | batch | 8 | cuDSS | 5507 | 28.76 | 191.5× | 6.49e-13 | 5472 | 474.3 |
| cube24 | 13,824 | G | single | 1 | cuDSS | 10017 | 3585 | 2.794× | 7.93e-15 | 10080 | 3554 |
| cube24 | 13,824 | G | sweep | 2 | cuDSS | 10277 | 123.3 | 83.38× | 1.49e-14 | 10214 | 4093 |
| cube24 | 13,824 | G | batch | 128† | cuDSS | 10812 | 104.6 | 103.4× | 2.19e-14 | 10089 | 131.8 |
