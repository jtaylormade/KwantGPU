# KwantGPU user guide

[KwantGPU](../README.md) · [Installation](installation.md) · [User guide](usage.md) · [GPU options](performance.md) · [Benchmarks](benchmarks.md)

Start with the [two-terminal quickstart](../README.md#quickstart) for a complete
example. The longer examples below use models from the repository. Run them
from the repository root after installing KwantGPU.

- [Energy and parameter sweeps](#single-device-sweeps)
- [Complex scattering amplitudes](#complex-scattering-from-lead-self-energies)
- [Wave functions, LDOS and Green’s functions](#wave-functions-ldos-and-retarded-greens-functions)
- [Disorder and device batches](#multi-device-batches)
- [API compatibility and limitations](#api-compatibility-and-limitations)

For `scan.transmissions`, supply one parameter dictionary per energy,
even when each dictionary is empty. For a fixed energy, pass a scalar
and a list of parameter dictionaries. The last two axes of the result
are outgoing and incoming sectors, in that order.

## Single-device sweeps

`kwant.Scan(system, compile=True)` traces arithmetic and NumPy functions
of real scalar parameters, including the field-dependent self-energy in
[majorana.py](../majorana.py). Kwant arrays, strings, dictionaries and other
objects can be shared across a sweep. Varying them between mappings can
require Python assembly. Lead callbacks may stay nonlinear.
`Scan(system, affine=True)` instead declares the device
Hamiltonian affine in its parameters. `scan.transmissions(...)` returns
sector transmission probabilities (diagonal entries are
`N_i - R_ii`, i.e. incident channel count minus normal reflection); calling
the scan returns full Kwant `SMatrix` objects.

```python
import numpy as np
import kwantgpu as kwant
from majorana import make_wire

wire = make_wire(physical=True)
scan = kwant.Scan(wire, compile=True, check_hermiticity=False)
bias = np.linspace(-.24, .24, 201)                       # meV
points = [dict(mu=.3, field=.8, bias=e) for e in bias]
T = scan.transmissions(bias, params=points)              # (201, sectors, sectors)
G_LL = T[:, 0, 0] + T[:, 1, 0]                           # e^2/h, incl. Andreev
print(scan.stats)  # backend, reduction, precision, lead_groups, ...
```

## Complex scattering from lead self-energies

Use the same scan to obtain a complex matrix per energy in the eigenbasis of
each lead sector's broadening matrix. The surface solver uses Sancho–Rubio
doubling for the small spin-mixing leads above. Other leads use the same
spectral, wide-lead and Kwant fallback paths as the contact transmission solver.

```python
matrices = scan.surface_smatrix(bias, params=points)
s = matrices[100]
r_he = s.submatrix((0, 1), (0, 0))  # left electron to left hole
R_he = s.transmission((0, 1), (0, 0))
```

One scalar energy and one parameter mapping return a single result. Each
result exposes the full complex NumPy array as `s.data`, with outgoing rows
and incoming columns. Use lead numbers or `(lead, sector)` pairs. For the same
input and output sector, `s.transmission` gives reflection, whereas the
diagonal of `scan.transmissions` gives channel count minus reflection.

This opt-in path requires disjoint periodic contacts and a chain, local or
quadtree reduction. Channels are ordered by decreasing broadening eigenvalue
within each sector. Numerical rank can be ambiguous at a band edge and
degenerate channels can rotate between evaluations. Use `scan(bias, params=points)`
for Kwant's Bloch channel basis, phases and lead metadata. Sector probabilities
and block singular values can be compared directly across the two bases.

On the default Hermitian FP64 CUDA quadtree path, `surface_smatrix`
repeats a failed growth, pivot or current check with different tree cuts
and the same contact order. If the second tree fails or the contact order
changes, it raises `ArithmeticError`. An ordinary Scan call can then
return scattering in Kwant's Bloch basis. These amplitudes cannot replace
the surface eigenchannels in the same sweep.

For a plain affine device the same pattern applies with
`kwant.Scan(system, affine=True)` and ordinary `params` dicts; see
[examples/strip_scan.py](../examples/strip_scan.py) and the three-axis Majorana
map in [examples/three_axes.py](../examples/three_axes.py)
(`PYTHONPATH=. ./run.sh examples/three_axes.py --mu-count 90 --output map.npz`).

## Wave functions, LDOS and retarded Green’s functions

For a finalized system `syst` with two ordinary leads, use the same
energy, parameters and lead indices as in Kwant 1.5.

```python
import numpy as np
import kwantgpu as kwant

wf = kwant.wave_function(syst, 1.2)
incoming = wf(0)                        # (modes in lead 0, orbitals)
rho = kwant.ldos(syst, [1.2, 1.3])       # list of two orbital arrays
g = kwant.greens_function(syst, 1.2)
t10 = g.transmission(1, 0)

scan = kwant.Scan(syst)
shifts = np.random.default_rng(1).normal(0., .1, (32, len(syst.sites)))
densities = scan.ldos(1.2, onsite_deltas=shifts)  # (32, orbitals)
waves_gpu = scan.wave_function(1.2, onsite_deltas=shifts, out="cupy")  # CUDA
```

Each function also accepts a list of parameter mappings. A vector of
energies and a list of mappings are paired point by point. Ordinary sweeps
return ordered lists. `Scan` has the same three methods and can reuse
the last set of equations for immutable systems with scalar parameters.
Wave functions use Kwant’s lead modes, preserving their order and phase.
CUDA solves for all incoming leads together. Each row of `wf(lead)`
is ready for `kwant.operator.Density` and `Current`. LDOS sums the squared
amplitudes on the GPU and transfers one real value per orbital to NumPy.
For a Hermitian lead with intercell hopping proportional to the identity,
LDOS can use a spectral factor of its broadening matrix. Near a band edge
it uses Kwant’s modes for the channel count and normalization.

Ordinary calls recompute the device Hamiltonian. They may reuse the last
geometry and the last mode or density source for a constant lead, after
checking the input matrices. `kwant.clear_cache()` releases these entries.
Use `scan.clear_leads()` to drop the modes and open equations of a scan.

With `onsite_deltas` or an explicit array output (`out="cupy"` or `"dlpack"`), the
scan methods return arrays with a leading device axis, as in
`batch_devices`.

| Method | Shape at a single energy |
|---|---|
| `scan.wave_function` | `(B, all_incoming_modes, orbitals)` |
| `scan.ldos` | `(B, orbitals)` |
| `scan.greens_function` | `(B, out_interface_orbitals, in_interface_orbitals)` |

Wave rows are concatenated in lead order. A sweep adds
a point axis after the device axis. If the total mode count changes,
the wave result is a list of device arrays, one per point. Use `sites`,
`matrix_term`, `check_hermiticity`, `check_finite`, `out` and `chunk_bytes`
as for `batch_devices`. DLPack returns an array implementing the protocol
(CuPy on CUDA, NumPy on CPU).

The general GPU solver uses cuDSS. For disjoint ordinary contacts the
solver can eliminate outgoing amplitudes, including evanescent modes,
before factorization. Overlapping or custom leads retain Kwant’s original
equations. Green’s functions only need the
contact solve. Wave functions and LDOS recover the remaining orbitals by
reversing the chain or quadtree elimination. Real interior couplings use
the same real FP64 maps for both components of the complex waves.
Inspect `scan.stats` for `method` (last group), `methods` (counts by solver
for open channels), `retries`
(all flagged samples), `residual_retries` (large or nonfinite residual),
`cudss_refinements` (repeat of an initial cuDSS solve), and `cpu_retries`.
`initial_residual` and `residual` are the largest relative Frobenius
residuals over samples and RHS chunks on the first and last GPU attempts.
Every cuDSS result is checked against the full open equations. The
contact-only Green’s function path checks the reduced equations at the root.
The default workspace target is the smaller of 6 GiB and one third of
free device memory. A single factorization, the cached equations and the
requested output must still fit. Large cuDSS solves split the incoming
columns while reusing the factorization. See the
[FP64 checks and one-core comparisons](../results/observables/README.md)
and [wave function and LDOS benchmarks](../results/observables/speed.md).

## Multi-device batches

`Scan.batch_devices` evaluates `B` devices at every shared energy or
parameter point. Put shared values in `params` and device-specific values
in `device_params`. For example, a hopping callback can read a random bond
amplitude directly from an array.

```python
import kwantgpu as kwant
import numpy as np

def hopping(a, b, t, dt):
    return -t + dt[a.tag[0], a.tag[1]]

# Build fsys with this hopping and an onsite callback taking V0.
scan = kwant.Scan(fsys, compile=True)
rng = np.random.default_rng(7)
dt = rng.normal(0, 0.05, (4096, length, width))
t = rng.uniform(0.98, 1.02, 4096)
T = scan.batch_devices(1.5, params={"V0": 0.2}, device_params={"t": t, "dt": dt})
```

Device `b` receives `V0=0.2`, `t=t[b]` and `dt=dt[b]`. All device axes must
have the same length. Use each parameter name in only one mapping.
NumPy, CuPy and DLPack arrays work, as do lists and tuples of arbitrary
Kwant values. A list of `M` shared mappings gives shape
`(B, M, n_sec, n_sec)`. A vector of energies pairs with these mappings
in order. Use `chunk_bytes` to bound temporary storage.

The optional `onsite_deltas` adds a per-device onsite perturbation
(`(B, N_sites)`, `(B, N_orbitals)`, or `(B, N_sites, norb, norb)`, optionally
restricted via `sites=` and scaled by a fixed `matrix_term`). With
`out="dlpack"` on a CUDA backend the resulting `(B, n_sec, n_sec)`
transmissions stay on the GPU and can be wrapped zero-copy by PyTorch:

```python
import torch
import kwantgpu as kwant

scan = kwant.Scan(wire, affine=True, check_hermiticity=False)
deltas = torch.randn(batch, n_interior, device="cuda") * 1.0  # meV
raw = scan.batch_devices(0.0, params=point, onsite_deltas=deltas,
                         sites=interior, matrix_term=TAU_Z, out="dlpack")
G = torch.from_dlpack(raw)          # zero-copy CUDA tensor, no host bounce
loss = model(G).mean()
```

A complete, self-contained version (Majorana nanowire, correlated disorder,
conductance extraction, optional self-check) is
[examples/pytorch_dlpack_training.py](../examples/pytorch_dlpack_training.py):

```bash
./run.sh examples/pytorch_dlpack_training.py --batch 512        # GPU + PyTorch
.env/bin/python examples/pytorch_dlpack_training.py --cpu --batch 16   # CPU smoke test
```

The `--cpu` mode forces the NumPy backend and needs neither CUDA nor
PyTorch, so it runs anywhere Kwant is installed.

`Scan.batch_devices` and `Scan.transmissions` retry flagged solves by default.
For FP64 cyclic chains, both calls gather flagged device and parameter
pairs together. Checked Hermitian chains with two end leads fold inward
from both leads. CUDA chains up to four orbitals wide first try two shifted
cuts and require agreement. When folding is unavailable, chains up to
32 orbitals wide can use the same cuts on either backend. Stock Kwant
solves any pairs still unresolved, including those with side contacts.
`scan.stats["order_retries"]` counts flagged pairs sent for recovery and
`scan.stats["stock_retries"]` counts the subset solved by stock Kwant.

For diagnostics, pass `retry=False` to keep the numerical checks and skip
re-solving flagged points. A warning gives the count. Read the zero-based
`(device, point)` pairs in `scan.stats["flagged_indices"]`. The device is
zero for a sweep without disorder. Unrepaired values can be badly wrong.
On clean strips at E = 2, transmission errors reached 16 to 91.
With `retry=False`, a small nonzero pivot or a large interior response
flags the point and the original calculation continues. You get the raw
value even if a previous call cached a repair. Only pairs without a finite
result, for example from an exactly singular pivot, return NaN. The default
`check_finite=True` still rejects nonfinite inputs.

## API compatibility and limitations

| API | Behaviour |
|---|---|
| `kwant.smatrix`, `Scan(...)`, `smatrix_batch` | GPU-accelerated (cuDSS; chain/local/general reductions). Single dict → one `SMatrix`; list of dicts or energy vector → ordered list. |
| `Scan.transmissions` | Batched sector probabilities; diagonal is `N_i − R_ii`. |
| `Scan.batch_devices` | Per-device parameters and optional onsite shifts. Supports chains, trees and cuDSS. `out` ∈ `{"numpy", "cupy", "dlpack"}`; `"cupy"`/`"dlpack"` are zero-copy on CUDA, `"dlpack"` on CPU returns a NumPy array. |
| `kwant.wave_function`, `Scan.wave_function` | FP64 CUDA or stock CPU. Returns a callable for one point. A self-energy-only lead cannot be an incoming lead. |
| `kwant.ldos`, `Scan.ldos` | FP64 CUDA or stock CPU. Zero per orbital with no open modes. As in Kwant, requires Hermiticity checks and leads with modes. |
| `kwant.greens_function`, `Scan.greens_function` | FP64 CUDA or stock CPU. Returns Kwant’s `GreensFunction` for one point. Supports self-energy leads and sorted lead subsets. |
| `kwant.Builder`, `lattice`, physics, plotting, … | Passed through unchanged; the installed Kwant package is not modified. `python -m kwantgpu script.py` optionally patches `kwant.smatrix` lookups process-wide for unmodified scripts. |

Limitations to know before submitting a large sweep:

- `TransportPipeline(..., schur=True)`, `WireGrid`, `affine_wire` and
  `smatrix_batch(..., affine=True)` use cuDSS only for factorization.
  They return no full sparse solution for the residual test. Compare
  important results with an ordinary call on the finalized system outside
  any wire session. `Scan(..., affine=True)` is a separate interface.
- Wave functions, LDOS and Green’s functions support native FP64 only.
  Scan precision overrides other than `float64` raise an error. Specify
  the lattice orbital counts for disorder batches. These methods use
  ordinary Kwant assembly even on a compiled scan. The `activated()`
  context and command-line wrapper still patch only `smatrix`.
- **Chain width cutoff `w ≤ 160` orbitals** per slice (and per wide-lead
  sector, 5–160). Wider or unsupported geometries fall back to the general
  path or stock Kwant, or raise `NoReduction` from `transmissions`.
- `compile=True` assumes pure, deterministic callbacks. In `device_params`,
  numerical arrays support fixed indices, tuples and slices, including
  matrix-valued callbacks. Python branches, arbitrary objects and changing
  lead parameters can require Python assembly. Inspect
  `scan.stats["compiled"]` and `compile_reason`. Keep parameters unchanged
  during a call. Scan reuses a plan when shared numerical NumPy arrays
  match the previous call in dtype, shape and contents. Editing an array
  between calls rebuilds the plan.
- `affine=True` is a caller guarantee (fixed matrices × real scalars);
  finite probes can reject bad declarations but cannot prove affinity.
  Validate one point against stock Kwant.
- The deprecated positional `args=` argument is still accepted for single
  calls; sweeps require `params=`. Upstream's exact-equality
  `test_arg_passing` comparison is not bitwise-reproducible across two
  independent cuDSS factorizations, which is the single known
  `cuda-fixture` failure above (all tolerance-based upstream tests pass).
- One CUDA transport solver per process; use a separate `Scan` per
  concurrent caller and keep systems/callbacks immutable during a batch.
- Non-Hermitian devices (e.g. retarded self-energies) need
  `check_hermiticity=False`; unitarity checks are then meaningless and
  accuracy must be judged against fresh stock solves.
- Backend selection: `KWANTGPU_BACKEND=auto|cpu|cuda`. `auto` may keep
  small, short scattering calls (≤6 points, ≤4,608 orbitals) on stock
  MUMPS when available. For wave functions, LDOS and Green’s functions
  the MUMPS cutoff is one point with ≤512 orbitals and NumPy output.
  `cuda` forces the GPU path and fails loudly without CUDA. If a numerical
  check fails, the affected device is retried with cuDSS matching and
  refinement, then with stock Kwant if the cuDSS check still fails.
