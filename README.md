# KwantGPU

Run [Kwant](https://kwant-project.org/) quantum transport calculations on NVIDIA GPUs.
Keep your existing device definitions and replace `import kwant` with
`import kwantgpu as kwant`. For energy sweeps and disorder ensembles, use
`Scan` to reuse the same finalized system across many calculations.

KwantGPU is an independent project built on Kwant 1.5.

[Installation](#installation) · [Quickstart](#quickstart) · [User guide](docs/usage.md) ·
[GPU options](docs/performance.md) · [Benchmarks](docs/benchmarks.md) ·
[How to cite](#how-to-cite)

## Installation

KwantGPU supports Python 3.10 or newer and Kwant 1.5. From an environment
with Kwant installed, run

```bash
git clone https://github.com/jtaylormade/KwantGPU.git
cd KwantGPU
python -m pip install .
python -c "import kwantgpu as kwant; print('CUDA available:', kwant.cuda_available())"
```

For NVIDIA GPUs, follow the [CUDA installation guide](docs/installation.md).
A CPU-only installation works for the quickstart. Ordinary solver calls use
stock Kwant on the CPU. The installed Kwant package stays unchanged.

## Quickstart

This example builds a wire with a single barrier and calculates the
transmission from lead 0 to lead 1 at 101 energies.

```python
import numpy as np
import kwantgpu as kwant

lat = kwant.lattice.chain(norbs=1)
wire = kwant.Builder()
wire[(lat(i) for i in range(40))] = 2.0
wire[lat(20)] = 2.5
wire[lat.neighbors()] = -1.0

lead = kwant.Builder(kwant.TranslationalSymmetry((-1,)))
lead[lat(0)] = 2.0
lead[lat(0), lat(1)] = -1.0
wire.attach_lead(lead)
wire.attach_lead(lead.reversed())

system = wire.finalized()
scan = kwant.Scan(system)
energies = np.linspace(0.5, 3.5, 101)
# Pair each energy with a parameter dictionary. This wire has no parameters.
T = scan.transmissions(energies, params=[{} for _ in energies])
print(T[:, 1, 0])  # One transmission probability per energy
print(scan.stats)  # Inspect the backend and solver
```

To average over disorder, reuse the same scan. Each row of `shifts` gives
the onsite potential changes for one copy, in finalized site order.

```python
rng = np.random.default_rng(42)
shifts = rng.normal(0, 0.1, size=(256, len(system.sites)))
T = scan.batch_devices(1.5, onsite_deltas=shifts)
print(T[:, 1, 0].mean())
```

## Choosing an interface

| Goal | What to use |
|---|---|
| Run existing Kwant code | `kwant.smatrix`, `kwant.wave_function`, `kwant.ldos`, `kwant.greens_function` |
| Sweep energies or parameters | `scan.transmissions(...)` for probabilities or `scan(...)` for full scattering matrices |
| Vary onsite potentials or hoppings across devices | `scan.batch_devices(...)` with `onsite_deltas` or `device_params` |
| Keep results on the GPU | `out="cupy"` or `out="dlpack"` with `batch_devices` |

The default uses double precision. Automatic backend selection can keep
small jobs on the CPU. See [API limitations](docs/usage.md#api-compatibility-and-limitations)
and [GPU performance](docs/performance.md) before running large batches.

## Examples and benchmarks

- [Barrier sweep](examples/barrier.py) checks the transmission against an analytic result.
- [Disordered strip](examples/strip_scan.py) sweeps energy and gate voltage and checks a point against stock Kwant.
- [PyTorch example](examples/pytorch_dlpack_training.py) passes a device batch to a training loop.
- [Benchmark guide](docs/benchmarks.md) explains the timing baselines, accuracy checks and reproduction commands.

See [Contributing](CONTRIBUTING.md) for the repository layout, tests and bug reports.

## How to cite

If you use KwantGPU in your research, please cite both the KwantGPU
manuscript and the original Kwant paper.

**KwantGPU**

Jacob R. Taylor and Sankar Das Sarma, *KwantGPU: Drop-in GPU acceleration of
Kwant for quantum-transport parameter sweeps and disorder ensembles* (2026).

arXiv identifier pending.

**Kwant**

Christoph W. Groth, Michael Wimmer, Anton R. Akhmerov and Xavier Waintal,
*Kwant: a software package for quantum transport*, New Journal of Physics
**16**, 063065 (2014). [DOI 10.1088/1367-2630/16/6/063065](https://doi.org/10.1088/1367-2630/16/6/063065)

[BibTeX for both papers](CITATION.bib) · [GitHub citation metadata](CITATION.cff)

For reproducibility, record the KwantGPU commit (`git rev-parse HEAD`),
Kwant version, hardware, precision and any nondefault solver options.
