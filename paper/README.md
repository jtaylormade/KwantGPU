# Early benchmark archive

This directory preserves the figures, source and reproduction commands for
the original pipeline benchmarks. For the submitted KwantGPU manuscript,
see [How to cite](../README.md#how-to-cite).

## Typesetting

All input figures and table rows are checked in. From this directory, use `latexmk -pdf main.tex` with REVTeX 4.2, Latin Modern and BibTeX installed. The equivalent sequence is `pdflatex main`, `bibtex main`, then two more `pdflatex main` passes. The packaging script generates a source archive with `main.bbl` and the bibliography database.

From the repository root, regenerate the figures and tables using `python paper/make_figures.py` with Matplotlib, NumPy and SciPy. The script reads the JSON timings, draws the potential from the same model as the QPC calculation, and reports the largest errors over all measured GPU trials. Timing ratios use unrounded medians. Run `bash paper/package.sh` to assemble the source archive and PDF with Tectonic.

## Timing experiments

Use the isolated Linux environment described in the [project README](../README.md). The runs use one NVIDIA RTX A6000 and do not require a GPU-enabled MUMPS build. Build the optional wire LAPACK extension with Cython 3 and a C compiler before starting the public API measurements. Limit BLAS to a single thread. The wrapper applies the cuBLAS 12.6 override used for the measurements.

In a new benchmark directory containing the source and environment, on an idle GPU, run the following from the project root. The two NPZ files store full reference scattering matrices. They are generated from stock Kwant and excluded from this repository. Keep the original reference available during all runs. Timings in the public API runner include solver setup and cleanup. Reference loading and comparisons follow the timer.

```bash
export OMP_NUM_THREADS=4
bash build_wire_lapack.sh
./run.sh benchmark_pipeline.py stock --reference pipeline-reference.npz > paper-stock-1.json
./run.sh benchmark_pipeline.py stock --bonds-per-gate 6 --reference grid-reference.npz > paper-grid-stock.json
for i in 2 3; do
    ./run.sh benchmark_pipeline.py stock --reference "paper-stock-$i.npz" > "paper-stock-$i.json"
done
bash run_public.sh all
for i in 1 2 3; do
    OMP_NUM_THREADS=1 ./run.sh benchmark_cpu_pool.py > "paper-pool-$i.json"
    ./run.sh benchmark_public.py auto --reference pipeline-reference.npz > "paper-auto-$i.json"
    ./run.sh benchmark_public.py auto-grid --reference pipeline-reference.npz > "paper-auto-grid-$i.json"
done
./run.sh benchmark_qpc.py --width 256
KWANT_GPU_TESTS=1 ./run.sh -m pytest -q test_*.py
```

`run_public.sh` skips completed files and checks for other GPU work between trials. The first two ordinary and general batch trials were collected separately with the same benchmark runner. The stock and GPU times are independent samples on a shared computer. One of the two repeat stock runs overlapped the beginning of the first GPU run. Repeat-stock scattering arrays were identical to the original reference. The six-process control uses a Linux process pool forked before CUDA initialization. It times building the model once, computing fixed lead modes, starting the workers, distributing points, collecting results and closing the pool.

* Table I uses [the original serial measurement](../results/pipeline/pipeline-stock-1.json) plus `paper-stock-{2,3}.json`, and the three `alias`, `batch`, `affine` and `grid` runs in [results/dropin](../results/dropin/). The batch rows call `smatrix_batch` directly. The additional `auto` and `auto-grid` measurements exercise the `smatrix(..., params=points)` shorthand. The files labeled `v1` are development runs excluded from the summary. The `v1-alias` and `v1-batch` files duplicate the first recorded trials.
* The Cartesian comparison uses [the stock grid](../results/wire/grid-stock.json) and `paper-cartesian-{1,2,3}.json`. The QPC data are in [session-native-qpc.json](../results/wire/session-native-qpc.json). The QPC and width sweeps use a separate lead process in a fresh, single-threaded application before initializing CUDA. The public API uses threads.
* Table II uses [paper_cases.py](../paper_cases.py) to fix the published energies independently of the optional band-edge search in [standard_models.py](../standard_models.py). The measured Rashba controls have Gaussian width W/8, height 0.9 and couplings 0.15 through 0.55. The standalone model tests use their own sweep. Use `bash run_public.sh standard` for these six-point controls. The runner forces CUDA on the accelerated rows, including the small cases now routed to MUMPS by default. The initial unrefined 48-wide spinful solve failed validation and was corrected before inclusion. See [test_refinement.py](../test_refinement.py).
* The width study uses [scale-stock and scale-single](../results/wire/) for widths 32, 64, 128, 256, 512 and 1024 with `--points 2`. Run `benchmark_pipeline.py stock` and `benchmark_wire.py` at each width with the same reference path in an environment without the optional Cython LAPACK extension. Use `--split --streams 2 --levels 10 --leaf 8 --dense-workers 6` for the split configuration with geometric ordering. The width series predates the dense condition warning. The GPU busy-time profile in [profile_wire.py](../profile_wire.py) also predates the warning. Those profiles are separate from the public API time measurements.
* For extreme poles see [session-checked-poles.json](../results/wire/session-checked-poles.json) and [the tests](../test_wire_edges.py). The $10^{-8}$ tolerance applies to the benchmark cases. It is not an error bound for arbitrary scattering problems.
