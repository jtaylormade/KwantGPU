# Installed Kwant 1.5 test suite

| Mode | Passed | Expected failures | Skipped | Tests invoking cuDSS | cuDSS calls |
|---|---:|---:|---:|---:|---:|
| Stock | 492 | 2 | 0 | 0 | 0 |
| Activated alias with CUDA forced | 492 | 2 | 0 | 9 | 23 |
| Extra solver fixture run | 13 | 0 | 0 | 13 | 30 |

The two expected failures are upstream marks on integer/float input in the continuum discretizer and on the unset Matplotlib backend. The activated run intercepts new lookups of the public scattering function. Most tests exercise other Kwant code or instantiate specific solvers. The extra run routes the scattering fixture to the GPU, retaining one copy of each applicable test body, with unchanged assertions. These are overlapping checks, not another 13 independent upstream tests. The new scan and surface methods have separate repository tests.

All runs used the installed conda-forge Kwant 1.5 package in an isolated test copy. Plotly 5.24.1 and tenacity were added for the optional plot tests. Four legacy MUMPS binding tests require an extension omitted from this distribution. In the test copy only, the official [Kwant 1.5.0 source](https://pypi.org/project/kwant/1.5.0/#files) file kwant/linalg/_mumps.pyx was compiled against the environment's sequential MUMPS libraries with Cython 3.3.2 and a conda GCC compiler. The source archive SHA-256 was 9859451d0e20364ce30777a5dd7ecb7a06956822612935a408ed4d81e5c8321b. No upstream test sources were changed. Stock solves use python-mumps.

With the test copy and its dependencies on PYTHONPATH, use the project wrapper from the repository root.

```bash
export KWANTGPU_BACKEND=cuda OMP_NUM_THREADS=1 MPLBACKEND=Agg
for mode in stock activated cuda-fixture; do
    ./run.sh run_kwant_tests.py --mode "$mode" --output "results/upstream/$mode-full.json" -q -ra --disable-warnings --tb=short
done
```
