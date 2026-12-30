# Installation

[KwantGPU](../README.md) · [User guide](usage.md) · [GPU options](performance.md) · [Benchmarks](benchmarks.md)

## CPU or existing Kwant environment

Use Python 3.10 or newer, Kwant 1.5, NumPy 1.23–1.x and SciPy 1.10 or newer.
From the repository root, install the package and check that it imports.

```bash
python -m pip install .
python -c "import kwantgpu as kwant; print(kwant.cuda_available())"
python examples/barrier.py
```

The barrier example checks the transmission against an analytic solution.
A CUDA availability result of `False` is expected on CPU-only machines.
To install the optional graph partitioner, use `python -m pip install '.[partition]'`.

## NVIDIA GPUs on Linux

The tested setup uses Python 3.11, a CUDA 12 compatible NVIDIA driver,
CuPy, nvmath and cuDSS. Check that `nvidia-smi` can see the GPU. With
[micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)
installed, run these commands in a fresh checkout.

```bash
micromamba create -y -p "$PWD/env" -f environment.yml
env/bin/python -m pip install .
env/bin/python -m pip install -r requirements-cuda.txt
env/bin/python -m pip install --target cublas126 --no-deps nvidia-cublas-cu12==12.6.1.4
./run.sh -c "import kwantgpu as kwant; print(kwant.cuda_available())"
KWANTGPU_BACKEND=cuda ./run.sh examples/barrier.py
```

The [environment file](../environment.yml) pins the CPU dependencies.
The [CUDA requirements](../requirements-cuda.txt) pin the GPU libraries.
The [Linux launcher](../run.sh) uses the local `env` directory, limits
BLAS to one thread and preloads a matching cuBLAS 12.6 pair for this
process. A high-fill benchmark crashed with cuBLAS 12.9.2.10. The
separate `cublas126` directory keeps the workaround local to the launcher.

## Backend selection

Set `KWANTGPU_BACKEND` before starting Python.

| Value | Behavior |
|---|---|
| `auto` (default) | Select a backend for the workload. Small calls may stay on the CPU. |
| `cpu` | Use CPU paths, including stock Kwant for ordinary solver calls. |
| `cuda` | Request CUDA and raise an error if it is unavailable. |

If detection returns `False` on a GPU machine, check that the Python
interpreter running the script can import `cupy`, `cuda.bindings` and
`nvmath.bindings.cudss`. For the pinned environment, run the check through
`./run.sh`. Inspect `scan.stats` after a calculation to see which path ran.
