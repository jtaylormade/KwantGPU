# GPU routing and precision

[KwantGPU](../README.md) · [Installation](installation.md) · [User guide](usage.md) · [GPU options](performance.md) · [Benchmarks](benchmarks.md)

Start with the default FP64 solver. Inspect `scan.stats` after a representative
batch to see which backend and reduction ran. Compare warmed calls with the
same input and check selected results against stock Kwant before changing
precision or solver options.

- [FP64 routing and optional kernels](#fp64-gpu-routing)
- [Explicit CUDA graph replay](#experimental-cuda-graph-replay)
- [Precision modes](#precision-modes)

A scan can eliminate slices along a chain, reduce a device recursively
with a tree, or eliminate the static interior around a local perturbation.
The general sparse solver uses cuDSS on CUDA. Which path is available
depends on the observable, device, contacts, precision and batch size.

## FP64 GPU routing

Ordinary `Scan.batch_devices` reuses the last chain's shift map and formed
base for repeated calls at one energy and parameter setting. The default
chain chunk budget is the smaller of 8 GiB and one sixth of free GPU memory.
An explicit `chunk_bytes` overrides it. Set `KWANTGPU_LEGACY=1` before
constructing a Scan to compare with the earlier routing, kernels, checks
and 2 GiB cap. The nonlinear gate and empty-delta fixes apply in either mode.
Inspect `scan.stats` for `algorithm` (or `solver` for cuDSS),
`order_retries` on chains and `fallbacks` on trees.

For an energy sweep with fixed leads, the solver checks a shared cell and
uniform hopping once and evaluates the self-energy at each distinct energy.
For small leads with hopping proportional to the identity, try
`KWANTGPU_UNIFORM_LEADS=cpu` with one BLAS thread. This evaluates the
uniform lead self-energies on the CPU and sends them to the GPU. The
device solve stays on the GPU. The default uses the GPU for both.
Call `scan.clear_leads()` before each timing to include the lead solve.
This option does not reduce device planning or kernel compilation time.

For a large batch of disordered wires, set `KWANTGPU_MERGE=fused` to try
the experimental four-thread FP64 reduction. It applies to dense chains
with four orbitals per slice, two ends, and one shared energy and parameter
point. It keeps partial pivoting and the usual per-device retry checks.
With one site per slice in chain order, real shifts on all sites and
either the identity or a diagonal `matrix_term` with four nonzero entries,
the first reduction step applies the shifts directly. Other supported
width-four inputs use the same kernel after the usual shift assembly.
Set `KWANTGPU_MERGE=paired` to keep the intermediate blocks of two
consecutive reduction rounds in shared memory. This option uses the same
input layout as `fused` and can fit a larger chunk in device memory. Check
`scan.stats.get("merge4")` for `"paired"`, `"fused"`, `"lanes"` (separate
assembly), or `None` (ordinary solver). Unset the variable to restore the
default. To compare the default, separate assembly and fused paths, run
`KWANTGPU_BACKEND=cuda python -m benchmarks.chain_trials`. For the paired
wire benchmark with independent cuDSS and stock Kwant checks run
`KWANTGPU_BACKEND=cuda WIRE_VARIANT=paired python -m benchmarks.paper_wire_fused`.

For the double barrier and graphene ribbon, try both settings together
before running the same `Scan.batch_devices` call.

```bash
export KWANTGPU_MERGE=direct
export KWANTGPU_CONTACT=fused
```

The direct kernel applies real scalar disorder as it reads the shared
Hamiltonian. It uses pivoted real FP64 elimination until the contact solve.
It requires a two-ended chain with 16 or 20 orbitals per slice, one energy
and parameter point, real interior blocks and real shifts on every site.
It does not accept a custom `matrix_term` or explicit site list. Other
inputs take the ordinary path. Check `scan.stats.get("direct_real")`.
For complex interiors of those widths, `KWANTGPU_MERGE=split` separates
the pivot and right-hand-side updates in the existing FP64 kernel.

On CUDA, `KWANTGPU_CONTACT=fused` uses dense products and reduces all
transmission and reflection terms together for two to six positive-width
sectors with at most 192 orbitals in total. A separate two-block solve
still takes precedence for wide contacts. The simpler
`KWANTGPU_CONTACT=dense` only combines the products for two equal sectors
of 16 to 32 orbitals each. Both options require native FP64. Unset both
variables for the default solver. See the
[Zaratan measurements](../results/chain-zaratan-20261227/README.md).

The prepared tree uses one energy and one shared parameter point at a time.
It accepts sparse onsite and hopping entries from `device_params`. For
`onsite_deltas` alone, it needs real shifts on all sites, with an optional
real diagonal matrix term.
It supports checked Hermitian systems with disjoint contacts, including
several leads and orbitals per site. By default it runs on the caller's
stream without graph capture or calibration. Other cases continue through the
general dispatch.

For a two-lead planar device with 512 to 7,999 sites and at least 80
contact orbitals, `KWANTGPU_EARLY_TREE=1` tries the prepared tree for
32 to 127 copies. The contact count uses the orbital count of the first
site for each interface site. Larger batches keep their usual routing.
Use `KWANTGPU_TREE_LEAF` to set the orbital limit per leaf to 12, 16, 24,
32, 48 or 64. The default is 24 below 10,000 sites and 48 otherwise.
Changing the limit rebuilds the prepared tree. Inspect `scan.stats` for
`method`, `leaf_max`, `depth` and `reused_preparation`. Larger leaves helped
the planar Josephson junction but slowed the quantum point contact, so
benchmark the setting for your geometry.

The following experimental options apply to prepared FP64 batches on CUDA.
All are off by default. See the [A100 measurements](../results/tree-a100-20261227/README.md)
for timings, memory costs and checks.

- `KWANTGPU_TREE_PACKED=1` packs real interior matrices directly for batched
  cuBLAS. The contact solve stays complex. This applies to real trees with
  scalar onsite shifts.
- `KWANTGPU_TREE_TILES=1` assembles and eliminates a small matrix in shared
  memory, including pivot checks. It requires onsite shifts and uses the
  packed path for real trees. Larger matrices still use cuBLAS. Together
  with `KWANTGPU_EARLY_TREE=1`, this also enables the tree at 32 to 127
  copies for two-lead planar devices with 512 to 7,999 sites, one orbital
  per site and at most 16 contact sites.
- `KWANTGPU_TREE_CHANNELS=1` combines channel sums for two to six sectors,
  each with open channels, up to 192 open channels in total.
- `KWANTGPU_TREE_GRAPH=1` records one CUDA graph for repeated calls with
  the same batch shape. It needs an onsite batch that fits in one chunk.
  Capture adds setup time and holds GPU memory. Each call copies in the
  new shifts and returns independent results. Checks and selective retries
  still run on every call. Use `scan.clear()` to release the cached plan
  and graph.

Inspect `scan.stats` for `algorithm`, `tree_tiles`, `fused_channels` and
`tree_graph_bytes` to check which options ran.

Energy and parameter sweeps of a large real planar device can also use
real arithmetic for the interior of the ordinary quadtree. Lead self-energies
and contact solves stay complex. CPU, FP32 and mixed modes retain their
existing automatic routing.

- For fixed batches of at least 32, use real interiors on large real planar
  devices and fused complex tree updates for complex devices. Prefer the
  channel-only factorization (APF) for very wide contacts and compact cubes
  on GPUs with high FP64 throughput.
- On checked two-lead chains with sparse bonds and at least 64 devices,
  fold wide chains inwards from both ends. On high-throughput FP64 GPUs
  use fused updates and checked recursive solves for widths 48 through
  160. Narrow chains keep cyclic reduction.
- On Hopper, checked real planar FP64 sweeps can use the tree from 8,000
  sites with two contacts of at least 56 sites each and at least eight
  points. Fixed-energy local sweeps retain their cached factorization.
  This crossover was measured on H100 only.
- Hermitian FP64 CUDA trees check pivots, full Schur block maxima, finiteness
  and current conservation. A flagged row triggers a second GPU tree with
  shifted cuts and pivoted LU. The plan is built on demand and cached.
  For transmission probabilities, persistent failures go to cuDSS, then
  stock Kwant. For `surface_smatrix` they raise `ArithmeticError` to preserve
  the channel basis. On a retry, `scan.stats` reports `tree_retries` and
  `retry_build_s`, plus `cudss_retries` and `stock_retries` for probabilities.
- Before retaining only contact rows, every full FP64 cuDSS solve checks
  `||AX−B||_F / ||B||_F` separately for each system. Rows above 5e-11
  or with nonfinite residuals receive one refinement step if needed.
  If the refined solution still fails, stock Kwant's sparse solver solves
  those equations. General batch statistics include `residual_retries`
  and `stock_retries`. See [cuDSS checks and costs](../results/cudss-guard/README.md).

See the [selection rules](../results/integration/README.md) and
[tree calibration and retry measurements](../results/treecheck/README.md).

## Experimental CUDA Graph replay

Use `Scan.cuda_graph` for repeated batches at one energy, device geometry,
parameter mapping and batch size. Only the real onsite shifts change. The
optional `pymetis>=2025.2` package adds graph cuts to the spatial cuts that
the planner evaluates. Ordinary `Scan` calls use eager execution by default.

```python
scan = kwant.Scan(system, compile=True)
with scan.cuda_graph(1.77, batch_size=64, tune=True) as solve:
    for shifts in batches:  # NumPy arrays of shape (64, len(system.sites))
        transmissions = solve(shifts)
    print(solve.stats)
```

Use a Hermitian system and FP64. A shift multiplies the identity on its site.
The result is a NumPy array with the sector ordering and diagonal convention
of `Scan.batch_devices`. Use one caller per plan and close it before switching
devices. Pass a fixed `params` dictionary to `cuda_graph` if needed.

The solver chooses which sites to eliminate together. CUDA Graph replay
records the resulting GPU operations once and resubmits them for new inputs.
By default the plan captures a tree. Set `algorithm="chain"` for a supported
two-terminal chain. For a parameterized chain, use `Scan(..., compile=True)`.

Four more options are available for repeated transmission calculations.
Choose one with, for example, `algorithm="real"` in the `cuda_graph` call.
Graph capture of each of these algorithms requires an explicit choice.
The one-incident-lead option differs from the two-ended chain fold above.

| Option | What changes | When to try it |
|---|---|---|
| `real` | Use real FP64 inside the device. Include the complex lead self-energies at the end. | The device Hamiltonian is entirely real. Complex hopping rules this out. |
| `oneway` | Inject from the lead with fewer channels. Check reflected plus transmitted probability for each incident channel. Conservation then gives the same total transmission in reverse. | Exactly two leads with one open sector each. This equality concerns the sums over channels. |
| `fused` | Write the same tree matrices directly in the layout used by the GPU linear algebra library, reducing copies. | Complex hopping or multiple leads. Small devices can be slower. |
| `apf` | Add the lead self-energies first and eliminate all physical sites. The last matrix is indexed by propagating channels. This is augmented partial factorization. | Wide contacts with few open channels. Dense contact blocks can increase workspace and setup time. |

The four options return sector probabilities. Use `smatrix` for individual
complex amplitudes.

With `tune=True`, the first call times the available replay plans, ordinary
routing and forced cuDSS. It retains the fastest route agreeing with cuDSS.
An explicit `algorithm` restricts the replay candidates. Calibration and
capture add setup time. Inspect `solve.stats["method"]` and, for replay,
`solve.stats["algorithm"]`. If no graph can be built or a numerical check
fails during replay, the plan switches to cuDSS. An installation without
CUDA can still use the other Scan methods.

## Precision modes

Precision is set per `Scan` (and overridable per `batch_devices` call):

| Mode | Meaning |
|---|---|
| `"float64"` (default) | Native FP64/complex128. Exactness reference; untouched by the mixed kernels below. |
| `"mixed"` (aliases `"fp64_fp32"`, `"fp64_emulated"`, `"emulated"`) | FP64 accuracy on 1:64 FP64:FP32 GPUs: wide complex128 solves/GEMMs go through FP32 LU + Ozaki INT8 refinement, with per-slice native-FP64 fallback (see [results/mixed-fp64-a6000/README.md](../results/mixed-fp64-a6000/README.md)). |
| `"auto_fp64"` | `"mixed"` on consumer/workstation parts (compute capability 7.5/8.6/8.7/8.9/12.x), native `"float64"` elsewhere (incl. no CUDA). |
| `"float32"` | complex64 device reductions/solves; lead self-energies stay FP64. For ML dataset generation where ~1e-3 accuracy suffices. |
