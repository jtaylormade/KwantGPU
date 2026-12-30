# Ordinary Scan integration

All times below measure FP64. These are development comparisons on the
uncommitted integration. They do not replace the archived paper benchmarks.

- [Old and new latency, selected method, retries, stock error and equal-budget controls](comparison.md)
- [Gains of each experimental method, including losses](methods.md)
- [Routing, setup, crossover and held-out widths](routes.md)
- [Full-batch disagreements and stock checks on the selected route](checks.md)
- [Chain preparation, mode solve, graph capture and guard overhead](contact.md)
- [Slurm reproduction instructions](rerun.md)

## Recommendation

Use the prepared spatial tree for suitable fixed-energy batches and the
two-ended fold for wide sparse two-terminal chains. Keep cyclic reduction
for clean wire sweeps and narrow contacts. Set `KWANTGPU_LEGACY=1` before
creating a Scan to restore the prior choices, budgets, arithmetic and
checks. The nonlinear gate correction and empty-delta fix remain active.
No new public call or graph capture is required.

At B=512 the H100 six-lead Hall bar fell from 139.56 to 38.42 ms and the
3D Majorana wire from 237.74 to 71.67 ms. The two A6000 changes were
1218.24 to 528.06 ms and 3204.33 to 1195.50 ms. Chunking contributes to
the result. On H100 the previous 3D wire solver took 204.97 ms with
8 GiB at B=512. The 100-site wire improved most at small batches.
At B=8192 the H100 change was 5.64 to 4.92 ms and the A6000 change
24.25 to 23.86 ms.

### Selection rules

The rules below run in order. Sizes are site counts unless otherwise marked.
For routing, low FP64 means the compute capabilities in
`_kwantgpu/precision.py`, including the RTX A6000. The H100 and A100 are
in the high-FP64 group. See `_kwantgpu/routing.py`, `prepared.py` and
`oneway.select_order` for the predicates.

1. **Prepared trees.** A fixed point means one scalar energy and one
   parameter mapping including the lead settings for every device. All
   arithmetic here uses double precision. Require a CUDA FP64 checked
   Hermitian finite Builder with disjoint contacts, at least 32 devices,
   and NumPy or CuPy real scalar shifts on every site. A common real
   diagonal matrix (e.g. the BdG charge operator) is supported for uniform
   orbitals. At least one open mode is required. Several leads, spin and
   multiple orbitals work. Overlapping contacts, self-energy leads,
   subsets, unchecked, non-Hermitian and matrix-valued disorder,
   DLPack-only inputs, vector energies or vector parameters bypass this
   preparation. There is no generalized overlap-matrix API. A changed
   scalar gate or field rebuilds the fixed tree. A new batch of shifts
   reuses it. The cache holds one setting on one device and stream.
2. **APF.** For three or more leads, use the augmented channel solve
   when the sum of lead interface sizes is at least 128 and at least
   10% of the device. Also use APF on high-FP64 GPUs for 3D two-terminal
   scalar devices with 256–800 contact sites. On low-FP64 GPUs prefer
   the real tree for these cubes. APF incorporates the lead self-energies
   before eliminating physical rows and leaves only the propagating
   channels. It changes the elimination problem. Wide contacts alone
   are insufficient. APF lost on the large spinful 3D wire and planar
   junction and on the 20³ A6000 cube. The four-probe wide film at 512
   went from 350.05 to 23.18 ms on H100.
3. **Real and fused trees.** For planar devices with at least 8,000
   sites, use real interior arithmetic if the actual Hamiltonian is
   exactly real and shifts multiply the identity. Otherwise use complex
   fused updates. Use the fused tree for planar devices with at least
   three leads and 3,000 sites. For two leads, at least 512 sites and
   B≥128, use it for scalar devices with at most 16 interface sites or
   at least 80 nominal contact orbitals (the wide case requires B<512
   on high-FP64 GPUs). These spatial trees use the existing quadtree
   elimination, recursively halving the device and undoing cuts from
   the leaves. The leaf target is 24 below 10,000 sites and 48 above.
   The new implementation precomputes placement and scatter maps,
   forms blocks in the solver layout and solves against open channels.
   There is no extra tuning solve. At the paper B, the fused tree paid
   for itself on the first fresh Scan on all three GPUs with warm
   libraries. Real and APF initialization can take longer. In particular,
   a flagged point on the H100 10k strip required a second symbolic
   analysis and raised the measured break-even to 31 calls.
4. **Two-ended fold.** For an otherwise eligible Hermitian two-lead
   FP64 chain, use nonzero disorder at one setting, B≥64, width above
   32 orbitals, two or more edges and aligned hopping blocks of width at
   most four. On high-FP64 GPUs dense width≤64 or packed layouts need
   B≥256. Packed width≤64 additionally needs width≥48 and B≥512.
   Use the fused fold with checked recursive solves at widths 48–160
   on these GPUs. On low-FP64 GPUs prefer native LU. Packed width≤64
   needs at least 256 devices per chunk there, and a width above 160
   with capacity under 32 keeps the sparse preference. Compact wide
   chains otherwise assigned to cuDSS can use the fold from 16 edges.
   End slices are eliminated towards the center with both sets of
   incoming modes. The graph experiment called `oneway` instead uses
   one incident lead only in the final contact solve.
5. **Remaining paths.** Preserve ordinary quadtree, cyclic chain, local
   reductions and cuDSS dispatch. Cache fixed chain coefficients, shift
   maps and formed base blocks, keyed by energy, parameter values, shift
   format, selected site indices, matrix content and order. Exploit
   Hermitian symmetry at widths 5–32 on fixed two-ended chains.
   Vectorize equal-sector contact sums on the small-sector path. Use
   native complex GEMM on high-FP64 cards where the three-real-product
   path had been used. Retain the latter on low-FP64 and mixed paths.
   The FP64 chain budget for formed blocks is min(8 GiB, free/6), up
   from min(2 GiB, free/6). Prepared trees use min(8 GiB, free/4).
   Explicit budgets take precedence. CPU, mixed, FP32 and the amplitude
   API keep their previous selection. The clean vector call to
   `batch_devices` delegates to the quadtree sweep instead of looping
   over every point. Older quadtree code could reference an unset
   `delta_map` when there were no perturbations. The legacy timing
   control includes that bug fix.

Use `scan.stats["algorithm"]` for the new methods. Existing cuDSS reports
`solver="cudss_batch"`. Chain `order_retries` and tree `fallbacks` count
affected transport points. Internal rejected inverse blocks are a separate
counter in the block experiment. An optional `KWANTGPU_CHAIN_ORDER` can
force an order within a chain for diagnostics. It does not override the
earlier tree choice.

### Why real arithmetic is restricted

The exact sparse device Hamiltonians in [refs.json](refs.json) are real
for the QPC, double barrier, graphene, the three strips, three cubes and
the wide film at the tested settings. The magnetic ring, Hall bar,
spin-orbit, superconducting and dissipative models have complex entries.
A real device still has complex retarded self-energies. The tree can
eliminate real interiors first, then add complex lead terms. It can do
this for quadtree energy and gate sweeps if every coefficient matrix and
all weights are real. `Scan.transmissions` keeps its 20,000-site planar
threshold. The 8,192-site QPC therefore uses cyclic reduction in that
API, while clean `batch_devices` sweeps can use the real tree at 8,000.

A real cyclic chain would need a real interior implementation plus a
complex contact solve. The real tree already lost to the specialized
chain on the saturated barrier and graphene, and the two-ended fold adds
complex lead terms at the first step. No direct real chain is enabled.
cuDSS supports real FP64 matrices. The assembled open-system coefficient
matrix here is complex, so changing its dtype would discard the
self-energy. Real cuDSS would need a separate interior-only solve or a
larger real representation. Neither was timed.

### Other candidates and losses

- **CUDA Graphs** stay explicit through `Scan.cuda_graph`. Repeated
  small shapes can benefit. Median capture-only speedups for the larger
  H100 controls were about 1.02×. A6000 medians were near 1.00×.
  The separate B=64 medium-chain experiment reproduced a 1.64× median
  old-to-replay gain on A6000, with median factors of 1.07× from the
  cache, 1.06× from solving for open modes and 1.03× from capture.
  Another 1.25× separated the general mode-solve control and prepared
  eager code, including input validation, precomputed order, different
  guards, status synchronization and stream handling. These paired
  medians do not multiply exactly. We retained the checks on ordinary
  calls. The fixed open-mode contact solve is used in the prepared trees.
  Changing just that solve on the cyclic chain lost on the medium wire,
  resonant barrier and Rashba cases.
- **Vertex separators** remain experimental. They remove actual separator
  vertices and keep their boundary variables until the parent step. Of the spatial, fill and
  refinement orders tested, the best beat the previous quadtree by
  1.55×, 1.73× and 1.63× for the three nominal H100 strips with the
  same 10 GiB cap. The real graph achieved 1.96×, 1.69× and 1.58×.
  The small advantages over real arithmetic on the two wider strips did
  not justify graph ordering in normal setup. The A6000 real tree beat
  every separator order on all three strips. No exhaustive re-search of
  all earlier cut heuristics was performed.
- **Single-incident contact solve** stays opt-in for two leads with one
  sector each. It performed well for the barrier at 512 and lost at
  65,536. **Blocked LU**, **recursive inversion of the whole cyclic
  route** and **recursive quadtree solves** stay out of the default.
  The first was sensitive to row order, and the tree already beat
  recursive cyclic reduction on the Hall bar. Replacing all Hall-bar
  solves, including 12-wide lead blocks, crossed native cyclic between
  B=192 and 256 on H100 and between 128 and 192 on A100. The selected
  tree uses native pivoted solves. The checked recursive implementation
  is used only by the high-FP64 fold. The earlier kernel campaign is
  preserved separately in [results/blocks](../blocks/h100/oneway/summary.md).
- **Holdout.** On four previously unused widths (56, 72, 112, 140),
  shapes and batches, the worst additional latency versus the fastest
  forced candidate was 1.0% on H100 and 1.4% on A6000.
  The earlier H100 width-48 case at B=96 still loses 40.7% to forcing
  the fused tree. The initial width-144 case chose cuDSS at 674 ms.
  The compact sparse-chain exception now takes 89 ms there.

### Numerical checks

The original cyclic sweep can eliminate a nearly resonant isolated
slice before it is connected to a lead. LU may succeed while subsequent
Schur updates lose accuracy through cancellation. The two regression
inputs are the graphene sample 29,100 (condition number about 7.7×10⁹)
and Rashba sample 2,912 (about 2.1×10¹⁰). Tests force small default
batches where the cyclic route is still used. They check one flagged
device and stock agreement on all three rows. A tuned dissipative-wire
near-hit and a singular tree leaf exercise other retries.

The FP64 cyclic guard checks the small fused pair's pivot against the
input scale at 1e−7, the wider cuBLAS LU minimum-to-maximum diagonal
ratio at 1e−6, and the tiny edge reduction at 1e−6. Nonfinite values
and sector conservation residuals are also checked. On applicable
two-terminal chains, failed devices switch to the end-connected order.
Sweeps without shifts and unsupported or non-Hermitian retry cases use
stock Kwant. The packed first join and side-contact reductions retain
their own earlier pivot tests and the new final-result checks. Tree
guards reject bad LU status, pivot ratio below 1e−7, growth above 1e5,
nonfinite values or relative conservation error above 1e−9. The prepared
tree sends only those rows to cuDSS with cached analysis when available,
then uses the checked ordinary route if needed. The initial CPU retry
on the largest strip took 27.5 s per batch. Reusing cuDSS reduced this
to 1.84 s including nine retries, against 2.53 s for legacy Scan.
The fold checks inverse residuals at 1e−11, sends bad blocks to full
partial-pivot LU on the original right-hand side, and isolates failed
transport rows for a cyclic retry. These safeguards do not bound forward error.

The [audit](checks.md) includes every device in the comparison with
a second solver. It checks the largest disagreements, every difference
above 1e−8 or nonfinite result, and random samples with stock Kwant.
The two routes can share lead preparation. The disagreement is a
screening statistic. The reported error uses stock Kwant. Among the nine H100
models, the largest selected-route stock error was 2.96×10⁻⁹ or less
on graphene. The H100 Hall bar and QPC checks used 16,384 devices each.
The checked RTX A6000 cyclic runs at 65,536 added 1.05% latency on
graphene, 0.16% on the barrier and 0.02% on the dissipative wire.


The two GPU audits covered 359,776 device rows in 35 batches. Stock
Kwant checked 448 of those rows, including the worst observed disagreements.
The largest selected absolute error was 2.9532×10⁻⁹ on graphene device
29,404. None of these stock comparisons exceeded 1e−8. The H100 graphene
guard repeated 18 of 65,536 devices (0.0275%) at 109,159 devices/s. The
largest retry rate was 9 of 512 (1.76%) on the 100,352-site strip.

### Remaining regressions

All measured FP64 disorder cases in the main comparison improved against
the original defaults. At an explicit 8 GiB, two H100 cases lost at
65,536 devices. Graphene increased from 536.88 to 597.49 ms (+11.3%),
and the barrier from 201.00 to 205.50 ms (+2.2%). In a separate
same-kernel control the tighter graphene guard took 566.94 to 599.44 ms
(+5.73%). With the original 2 GiB default the old graphene solver took
629.34 ms. Accuracy protection is retained at the higher budget.

On the nine ordinary cached sweeps the largest increase was 1.07% on
the H100 planar junction and 0.28% on the A6000 3D wire. On the separate
clean vector `batch_devices` controls, the largest increases were 1.99%
on the H100 12³ cube and 2.69% on the A6000 graphene gate sweep. In the
setup study the H100 10k strip and A6000 12³ and 20³ cubes cost more
on their first calls. Individual short profiles can show small reversals,
including graphene at 512 on H100 and A100. These are development runs
from successive builds, with later checks replacing earlier measurements
of affected paths. The versioned rerun is a separate experiment.
