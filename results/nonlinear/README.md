# Nonlinear parameter compilation

The [three-axis example](../../examples/three_axes.py) passes just three numbers per point to the [Kwant model](../../majorana.py) using `make_wire(physical=True)`. The parameters are chemical potential in meV, magnetic field in tesla and bias in meV. The energy passed to the scattering solver equals the bias. The default `make_wire()` still accepts the original six coefficients.

```python
import kwantgpu as kwant
from majorana import make_wire

system = make_wire(physical=True)
scan = kwant.Scan(system, compile=True, check_hermiticity=False)
biases = [-0.24, 0., 0.24]
points = [dict(bias=e, field=.8, mu=.3) for e in biases]
T = scan.transmissions(biases, params=points)
G_LL = T[:, 0, 0] + T[:, 1, 0]
print(scan.stats)
```

## What ran

The Python onsite computes the Zeeman energy, field-dependent parent gap and complex retarded superconducting self-energy. The compiler traces it once per parameterized site, shares identical subexpressions, and extracts six real functions multiplying fixed matrices. Two functions encode the potential and Zeeman terms and four encode the real and imaginary parts of the two self-energy coefficients. The device coefficient functions are evaluated in batches on the selected backend. Kwant supplies the graph and callbacks on the CPU. For the direct conductance path all 252 lead blocks ran through GPU self-energies. For full scattering matrices Kwant computed 63 groups of lead modes on the host and the GPU reduced the device.

On a disordered 300-site wire we compared all 7 biases × 9 fields × 90 chemical potentials to the [previous serial reference](../compiled/three-axes-mu90-stock-1.json). It uses independently evaluated coefficients from `majorana.point` and stock Kwant with MUMPS. The comparison covers every matrix element on the full path and all four local and nonlocal conductances on both paths. With dissipation the device is non-Hermitian, so neither calculation assumes unitarity.

| Output | First call | Warm call | First speedup | Warm speedup | Max abs ΔG in e²/h | Max abs ΔS |
|---|---:|---:|---:|---:|---:|---:|
| Conductances only | 0.918 s | 0.122 s | 174.5× | 1,310× | 3.52e-11 | — |
| Full complex S and conductances | 1.723 s | 0.621 s | 93.0× | 258× | 3.52e-11 | 1.07e-11 |

Timings are specific to this grid and host. The numerator for each speedup is the same single 160.187 s serial run. The first-call cost includes constructing the device and parameter grid, tracing, CUDA initialization, computation, transfers and observable extraction. Imports, validation and writing files are outside the timers. Three separate processes per method used populated CUDA disk caches. The table reports the median first call and median of the next two calls in each process pooled across the three processes. Warm runs reuse the scan and input grid and recalculate the results. First calls ranged from 0.915 to 0.923 s for conductances, and 1.720 to 1.741 s for full scattering. The [earlier explicit coefficient path](../compiled/README.md) took less time on first use. The new path removes manual coefficient preparation and retains similar warm throughput. Tests use absolute tolerance 1e-8 with no relative tolerance.

## Limitations and validation

The compiler is opt-in. Supply deterministic numeric callbacks with fixed site and orbital structure. Unsupported operations such as a Python branch on a traced parameter normally fall back to ordinary callback evaluation. Arbitrary Python semantics cannot be inferred from a trace. Avoid parameter type tests, mutation, hidden state or drawing randomness in the callbacks. A reference-point check can catch some invalid traces. Inspect `scan.stats["compiled"]`, `coefficient_count` or `compile_reason`. These measurements used a 64-orbital chain limit. The [wide-lead update](../wide-leads/README.md) raises that limit to 96 and retains the 256 MiB basis limit. The compiler supports up to 64 real coefficient functions. Large nonuniform lead blocks can still require CPU modes.

[Independent models](../../test_nonlinear_models.py) cover global nonlinear onsites, hopping phases in both lattice orientations, matrix-valued spin-orbit hopping and a Python branch. [Compiler tests](../../test_expression_scan.py) cover the superconducting model, closed channels, cache lifetime, mixed inputs, nonfinite output and Hermiticity. A branched fallback also exposed a numerical problem in cuDSS for a scalar device. Direct cuDSS solves now select six steps of iterative refinement when the factorization reports perturbed pivots. [Regression tests](../../test_refinement.py) cover serial and batch calls.

The [CUDA-host log](suite.log) records 499 passing project tests and 13 conditioning warnings in the existing narrow-resonance tests. [Download the output map](../../output/majorana-nonlinear.npz).

## Reproduction

Use the [configured CUDA environment](../../docs/installation.md#nvidia-gpus-on-linux) in a fresh copy. The measurements used a Threadripper PRO 5995WX and RTX A6000 with single-threaded BLAS and OpenMP. The benchmark script writes JSON under [results/compiled](../compiled/) and generates the local reference array with the stock run. Trials 4–6 use the optimized expression tracer.

```bash
export OMP_NUM_THREADS=1
PYTHONPATH=. ./run.sh examples/three_axes.py --mu-count 90 --output map.npz
./run.sh benchmark_three_axes.py stock --mu-count 90
for i in 4 5 6; do
    for method in nonlinear nonlinear-full; do
        ./run.sh benchmark_three_axes.py "$method" --mu-count 90 --repeat "$i"
    done
done
KWANT_GPU_TESTS=1 ./run.sh -m pytest -q test_*.py
```
