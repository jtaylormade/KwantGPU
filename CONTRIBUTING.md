# Contributing to KwantGPU

## Development environment

Use an environment with Kwant 1.5 and the [project dependencies](docs/installation.md).
From the repository root, install an editable copy and run the CPU tests.

```bash
python -m pip install -e . pytest
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q test_*.py
```

For a quick check, run `python -m pytest -q test_dropin.py test_scan.py`.
GPU tests are opt-in. On a CUDA machine configured with the
[Linux launcher](docs/installation.md#nvidia-gpus-on-linux), run

```bash
KWANT_GPU_TESTS=1 ./run.sh -m pytest -q test_*.py
```

## Repository layout

| Location | Contents |
|---|---|
| [kwantgpu.py](kwantgpu.py) | Public Kwant-compatible functions and backend selection |
| [_kwantgpu/scan.py](_kwantgpu/scan.py) | Sweep and device batch interfaces |
| [_kwantgpu/](_kwantgpu/) | Solver implementations, CUDA kernels and numerical checks |
| [examples/](examples/) | Standalone calculations and comparisons with Kwant |
| [docs/](docs/) | Usage, performance and benchmark guides |
| [benchmarks/](benchmarks/) and [results/](results/) | Measurement scripts and archived data |
| `test_*.py` | Tests organized by feature |

## Reporting a problem

Include a small runnable Kwant system, energy, parameters and random seed.
Report the expected and observed results, the full traceback if applicable,
and the output of `scan.stats` for the affected call. Include the commit
from `git rev-parse HEAD`, Python and Kwant versions, backend and precision.
For GPU issues, include the GPU model, driver and CuPy version.

## Proposing a change

Add a regression test that exercises the affected public API. For numerical
changes, compare a small case with stock Kwant and report the error and
tolerance. For performance changes, time both versions on the same inputs
and hardware. Record batch size, precision, warmup, transfers, retries and
whether setup was timed. See the [benchmark guide](docs/benchmarks.md).

Write new measurements to a separate output directory so previous results
remain reproducible. Keep local build products, GPU caches and large
scratch files out of the change.
