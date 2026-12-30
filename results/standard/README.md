# How far does the Kwant speedup carry over?

**Update.** The table below records the original comparison. The [new wide-lead benchmark](../wide-leads/README.md) supersedes the two Rashba timings and uses `Scan(system, compile=True).transmissions(...)` for both widths. The underlying spin-orbit and gate callbacks are unchanged.

On an RTX A6000, **none of eight 96-point problems reached 100× on the first call**. Five exceeded 100× when the scan was reused. The other three varied the lead Hamiltonian at every step, and stayed near 1–2× even after setup. A larger batch helps when work can be shared. The number of points alone is a poor predictor.

These are representative Kwant transport models built in this repository. The upstream [Kwant regression tests](../upstream/) check compatibility separately. The [earlier draft](../../paper/main.tex) covers a different rectangular-wire study. This benchmark does not support a general claim of 100× acceleration.

## Wall time and numerical agreement

**96 points per sweep.** Stock uses Kwant 1.5 with MUMPS. Both paths compute transmission from lead 0 to every other lead. The Hall case retains the requested subset of the scattering matrix. The last column is the largest absolute difference in any reported transmission, including both outputs for three-terminal devices.

| Model | Orbitals | Stock s | GPU first s | First speedup | GPU warm s | Warm speedup | Max abs ΔT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Three-terminal cavity, local gate and bond | 4,495 | 5.818 | 0.717 | 8.12× | 0.01935 | 300.7× | 1.03e-13 |
| Disordered strip, energy sweep | 2,064 | 4.414 | 0.638 | 6.92× | 0.01858 | 237.6× | 1.63e-11 |
| Etched constriction with antidot | 572 | 2.493 | 0.567 | 4.39× | 0.02426 | 102.8× | 1.01e-13 |
| Smooth quantum point contact | 1,152 | 2.565 | 0.666 | 3.85× | 0.02286 | 112.2× | 1.75e-13 |
| Graphene junction | 616 | 1.915 | 0.592 | 3.23× | 0.01742 | 109.9× | 6.32e-13 |
| Rashba wire, width 12 | 576 | 6.022 | 3.579 | 1.68× | 2.96846 | 2.0× | 4.24e-12 |
| Rashba wire, width 24 | 2,304 | 21.309 | 18.566 | 1.15× | 17.47435 | 1.2× | 2.15e-12 |
| Hall junction with a probe | 1,152 | 3.628 | 3.785 | 0.96× | 2.83017 | 1.3× | 7.13e-13 |

In a separate [full scattering calculation](graphene-96-full-1.json) the graphene sweep took 0.584 s on first use and 17.88 ms warm. The maximum absolute complex amplitude error was 3.39e-12. First-use times for the two graphene routes were close enough that one trial cannot establish a winner.

**Larger sweeps.** All rows below include model preparation in the first time. They compare the same conductance outputs with serial stock Kwant. The stock implementation constructs scattering matrices to obtain them. The last row requests the full matrices on both sides.

| Model | Points | Stock s | GPU first s | First speedup | GPU warm s | Warm speedup |
|---|---:|---:|---:|---:|---:|---:|
| Smooth quantum point contact | 3,072 | 79.303 | 1.084 | 73.1× | 0.492 | 161× |
| Etched constriction | 3,072 | 79.334 | 1.060 | 74.8× | 0.510 | 156× |
| [Disordered 2D strip](../widths/README.md), energy, gate, hopping and lead shift | 3,072 | 146.929 | 1.034 | 142.1× | 0.389 | 378× |
| [Majorana wire](../compiled/README.md), four conductances | 5,670 | 160.187 | 0.743 | 215.7× | 0.132 | 1,210× |
| Majorana wire, full S and four conductances | 5,670 | 160.187 | 1.588 | 100.9× | 0.634 | 253× |

The long point contact and etched sweeps agreed with the stock transmissions to within 4.81e-12. The maximum strip difference was 3.20e-10. The maximum Majorana conductance difference was 3.20e-11 in e²/h. With Kwant's own lead mode reuse, the strip and Majorana conductance speedups on first use were 111.8× and 115.6×. Compared with running the compiled Scan algorithm on the CPU, those ratios were 38.5× and 53.7×. The full gains include changing the algorithm, sharing work and, where requested, computing only the observable.

The [automatic compiler](../nonlinear/README.md) now accepts a physical Majorana callback directly. The table above retains the original explicit coefficient timings.

## Code changes by model

Keep the same finalized Builder. For a two-terminal model with one sector per lead the original code can look like this.

```python
import kwant
from standard_models import make_case

system, calls = make_case("etched", width=24, points=96)
G = [kwant.smatrix(system, **c).transmission(1, 0) for c in calls]
```

An import change alone preserves that loop. For the measured gate path, give the solver the entire sweep and retain the scan across subsequent calls.

```python
import kwantgpu as kwant
from standard_models import make_case

system, calls = make_case("etched", width=24, points=96)
energies = [c["energy"] for c in calls]
points = [c["params"] for c in calls]
scan = kwant.Scan(system, affine=True)
G = scan.transmissions(energies, params=points)[:, 1, 0]
print(scan.stats)
```

Pass a single energy if it is fixed. The parameter list must include every named real coefficient. For the affine route the device must satisfy H(p) = H₀ + Σ pⱼ Hⱼ with fixed matrices. Probes can detect some violations. Guarantee the dependence over the full range before enabling this option. For instance, supply the real and imaginary parts of a nonlinear self-energy as separate real coefficients. Keep the lattice, callbacks, disorder and attachments fixed for the lifetime of the scan. A new static disorder realization needs a new scan unless it is represented in the parameter basis.

| Device | Change to the sweep | What the solver does |
|---|---|---|
| [Point contact](../../qpc.py) and [etched constriction](../../standard_models.py) | Use the affine example above with the actual parameter names. Supply both gate and bond for the point contact. | Finds thin slices from graph distances or verified lattice coordinates. The etched geometry keeps the hole. |
| [Disordered strip](../../examples/strip_scan.py) | Pair an energy vector with a list of parameter dictionaries. | Reuses transverse lead eigenvectors across energies when the intercell hopping is a scalar times the identity. |
| [Graphene](../../graphene_case.py) | Use the affine example with the top gate. | Kwant supplies two projected self-energies for 44×11 contact hoppings. The device solve is batched. |
| [Three-terminal cavity](../../benchmark_compiled.py) | Use `scan = kwant.Scan(system)` and `T = scan.transmissions(energies, params=points)[:, 1:, 0]`. | Eliminates the static interior once per energy. Local callbacks may be nonlinear. |
| [Rashba, width 12](../../standard_models.py) | Use affine Scan with real `alpha` and `vg`. | 48 orbitals per slice fit. The original run evaluated both 48-orbital self-energies with Kwant at each alpha. |
| Rashba, width 24 | Use `scan = kwant.Scan(system)` then `matrices = scan(energies, params=points)`. | The original 64-orbital limit excluded 96-orbital slices. The general solver assembles and factors each system. |
| [Hall probe](../../standard_models.py) | Use the general scan below. The exponential Peierls phase is nonlinear in flux. | Preserves lead selection, changing channel counts and the lead phases. |
| [Majorana wire](../../benchmark_three_axes.py) | For the original timings, compute the field- and bias-dependent self-energy coefficients in Python. Use `Scan(system, affine=True, check_hermiticity=False)` for this dissipative device. | Combines electron and hole probabilities into four conductances. The diagonal is incident channels minus same-sector reflection. |

For the Hall junction, keep the original lead selection.

```python
import kwantgpu as kwant
from standard_models import make_case

system, calls = make_case("hall", width=24, points=96)
scan = kwant.Scan(system)
matrices = scan([c["energy"] for c in calls],
                params=[c["params"] for c in calls],
                in_leads=[0], out_leads=[1, 2])
T10 = [s.transmission(1, 0) for s in matrices]
T20 = [s.transmission(2, 0) for s in matrices]
```

The [runnable example](../../examples/standard_scan.py) checks three points with unmodified Kwant. The [benchmark](../../benchmark_standard.py) checks every point. If phases or individual amplitudes matter, call the scan directly for Kwant SMatrix objects. For a probability batch, indices are point, outgoing sector and incoming sector. The simple index `[:, 1, 0]` assumes one sector per lead.

## Where the original Rashba sweep spent its time

In [separate profiling runs](../../profile_standard.py) we synchronized the GPU at the beginning and end of lead evaluation. Median lead time as a fraction of the warm batch was 99.0% for the narrow Rashba wire, 56.2% for graphene, 25.8% for the point contact, 24.5% for the etched device, 23.5% for the cavity and 21.2% for the energy sweep. These timings include lead callbacks, grouping and self-energy construction. The narrow Rashba wire called Kwant for all 192 lead blocks. At this measured fraction even eliminating all device work would save about 1%. This profile motivated the new batched solver for nonuniform lead hoppings and the larger device slice limit. The three-terminal Hall case still uses a general solver.

## Measurement scope and reproduction

Runs used a shared Threadripper PRO 5995WX and RTX A6000, Kwant 1.5, MUMPS 5.8.2, CuPy 13.6 and one thread for BLAS and OpenMP. Each GPU process started with no other GPU compute jobs. Timers begin after imports, include building the model, making the sweep, first-use CUDA initialization, transfers, solving and observable extraction, and stop before validation and writing files. CUDA disk caches were populated. A machine that must compile kernels for the first time may take longer. Small timing differences are inconclusive on a shared host.

Each stock row is a single serial run. The 96-point set used one GPU process per case with two warm repeats. The long sweeps used three GPU processes per case. First times are medians across processes and warm times are medians over the two repeats per process pooled together. Warm speedups use the same full stock run as numerator. Each warm run reuses the scan and input grid and solves all points again. All comparisons enforce zero relative tolerance and absolute tolerance 1e-8. For paths returning full or selected scattering matrices we also checked shapes and every complex entry. The [project test log](suite.log) includes 13 conditioning warnings on deliberately narrow resonances. Accuracy near singularities needs an independent check.

Run in a fresh copy with the [configured CUDA stack](../../docs/installation.md#nvidia-gpus-on-linux). Each benchmark writes JSON plus a local stock reference array. Other routes require the corresponding reference array.

```bash
export OMP_NUM_THREADS=1
PYTHONPATH=. ./run.sh examples/standard_scan.py etched
for model in qpc etched energy graphene cavity rashba12 hall rashba; do
    ./run.sh benchmark_standard.py "$model" stock
    ./run.sh benchmark_standard.py "$model" scan
done
./run.sh benchmark_standard.py graphene full
for model in qpc etched; do
    ./run.sh benchmark_standard.py "$model" stock --points 3072
    for trial in 1 2 3; do
        ./run.sh benchmark_standard.py "$model" scan --points 3072 --trial "$trial"
    done
done
./run.sh profile_standard.py
KWANT_GPU_TESTS=1 ./run.sh -m pytest -q test_*.py
```
