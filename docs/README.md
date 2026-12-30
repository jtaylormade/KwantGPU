# KwantGPU documentation

New to KwantGPU? Start with the [quickstart](../README.md#quickstart).
It builds a two-terminal system, sweeps energy and averages over disorder.

| Guide | Topics |
|---|---|
| [Installation](installation.md) | CPU setup, NVIDIA libraries, backend selection |
| [User guide](usage.md) | Transmission, scattering amplitudes, wave functions, LDOS, Green’s functions and batches |
| [GPU performance](performance.md) | Solver selection, numerical checks, CUDA graphs and precision |
| [Benchmarks](benchmarks.md) | Timings, accuracy, comparison baselines and reproduction commands |
| [Contributing](../CONTRIBUTING.md) | Development setup, tests and bug reports |
| [How to cite](../README.md#how-to-cite) | Manuscript details, BibTeX and the original Kwant paper |

## Background reading

- [KwantGPU for physicists](kwantgpu_for_physicists.md) introduces the transport equations and Schur complements.
- [Schur complement diagrams](schur_tensor_diagrams.png) illustrate the elimination steps.
- [Mixed-precision notes](kwantgpu_ozaki_mixed_precision.pdf) explain the Ozaki approach.
