# Lead setup in FP64 sweeps

## Figure 1(a) and Table II

The paper uses `fig1-h100.jsonl` for all nine single-device sweeps. Run
`KWANTGPU_BACKEND=cuda OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.fig1leads`
on an idle H100. The benchmark sets `KWANTGPU_UNIFORM_LEADS=cpu` for
all devices and uses the updated surface solver on top of 1240c89.
Each pair of calls starts by clearing the lead cache. The first call
includes the lead solve and the second reuses those solutions. After
three warmup pairs we retain 11 synchronized times per mode and report
their medians. Device planning and compilation occur before timing.

The one-core reference is `stock_single_s` from
`../paper-h100-v3/runner_large/results.json`, as in the earlier figure.
We use the paper's corrected Rashba grid (point 26 shifted by 0.0001)
and retain the original CPU timing reference. Each of the nine GPU curves
is checked against stock Kwant at every point, with retries disabled.
The additional length tests use three stock checks each and do not enter
the paper. Their widths, lead matrices and sweep grids stay fixed.

## Development measurements

These tests include solving the leads on every sweep. The device plan and
compiled kernels are warm. Each timing brackets a full Scan.transmissions
call with CUDA synchronization. The script clears the lead cache before
each call, reverses the order on alternate rounds and discards four warmups
per route. The summaries report medians of 20 samples. One BLAS thread was
used. The stock error is the maximum absolute transmission difference
over every energy, sector pair and route against kwant.smatrix.

- original uses the previous lead solver.
- fixed avoids stacking identical cells and hoppings for a fixed uniform
  lead across energies. It keeps the GPU eigensolver.
- host also selects KWANTGPU_UNIFORM_LEADS=cpu for the uniform blocks.

The separate fixed-h100.txt run compares only original and fixed for the
double barrier. The four-device comparison uses compare.py. To reproduce
in a disposable benchmark checkout, use solver 1240c89 with the revised
_kwantgpu/surface.py overlaid. Supply the reference implementation as
_kwantgpu/old_surface.py from commit 113551d (Git blob 3289fe450447995b3b5a1e2d2c37080c5b756baa).
Run from the root on an idle CUDA GPU with Kwant, CuPy and MUMPS installed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=. KWANTGPU_BACKEND=cuda python results/lead-setup-20261228/compare.py
```

These are development measurements with the standard large device grids.
They do not replace Fig. 1(a), which reuses solved leads. In particular,
the Rashba grid here uses the unmodified point 26 and allows the usual
solver retries. The paper shifts that point slightly to avoid a retry.
The host option may be slower with many distinct lead cells or a
multithreaded BLAS. No compilation time is included in these timings.

The preliminary A100 screen (screen.py, screen-a100.txt) changes only the
placement of the uniform lead solve on the original code. It compares
against the original GPU route, with eight timed calls per route, and
includes instrumentation to record lead shapes. It does not measure the
combined optimization. See h100.txt and a100.txt for the combined development measurements.
