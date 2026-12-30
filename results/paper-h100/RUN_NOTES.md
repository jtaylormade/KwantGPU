# H100 run notes (Zaratan `gpu-a6-2`, job 24897891, repo HEAD edd98f9)

- Hardware: NVIDIA H100 80GB HBM3 (CC 9.0, driver 620.70.10, CUDA UMD 13.5), 2x Xeon Platinum 8468, 8 allocated CPUs, 48 GB RAM.
- Software: conda-forge py3.12.16 / Kwant 1.5.0 / python-mumps 0.0.6 / mumps-seq 5.8.2 / NumPy 1.26.4 / SciPy 1.17.1 (BLIS), CuPy 13.6.0 (cuda-12x wheels, cuBLAS 12.9.2.10), nvmath-python 1.1.0, nvidia-cudss-cu12 1.0.0.35 (pinned requirements-cuda.txt). Env built offline (compute nodes have no internet). See `repro/`.
- Deviations from a plain `run_paper_a100` call (all done by the scratch-side wrapper `repro/bounded_paper.py`, no repo file modified):
  1. 3D size-scaling rows above 3000 target sites are recorded as `skipped_cost_guard` (same guard as the Colab A100 report; the committed code has no guard and 3D 30k/100k sites run for hours).
  2. FP32 Majorana dataset runs `Scan.batch_devices(..., check_finite=False)`: with the default `check_finite=True` the FP32 pass raised `ArithmeticError: Nonfinite reduction` on H100 (~16 of 524,288 FP32 evaluations are nonfinite; FP64: 0). Reproduced with cuBLAS 12.6 `LD_PRELOAD` too. The count is reported in `majorana/majorana_demo.json`.
- pytest (`KWANT_GPU_TESTS=1`): 688 passed, 3 failed, 64 skipped. Failures: 2x `test_fresh_ballistic_wire[mumps-*]` (optional `libtransport.so` MUMPS bridge not built), 1x `test_fp32_hall48_decimate_end_to_end` (FP32 error 0.0678 > 0.05 tolerance).
- `standard_fp32_vs_fp64`: stock `.npz` references were regenerated on Zaratan with stock Kwant (rashba refs reused from `results/wide-leads-v2`); stock *timings* are the committed JSONs from the RTX A6000 host. `.npz` files are not copied back.
- `batch_medium/summary.md` title says "(RTX A6000)" — hard-coded in `benchmarks/batch_medium.py`; the GPU line in the file is the H100.
- A first full paper-suite attempt (stuck in 3D 30k scaling) and the intermediate attempt that crashed in the FP32 Majorana stage were discarded.
