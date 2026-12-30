# Hall v1 Benchmarks (RTX A6000, `m2connect:~/KwantGPU-test`)

- Test suite: `KWANT_GPU_TESTS=1 ./run.sh -m pytest -q test_*.py` -> **609 passed, 0 failed**.

## Hall(24, 96 pts)
- Stock `kwant.smatrix`: **3692.88 ms**
- `compile` (fresh leads): cold 834.64 ms, warm median **57.37 ms** (51.84–65.87 ms, **64.4x**), max |ΔT| = 2.14e-11, lead_fallbacks = 0, dbl_fb = 0
- `compile` (cached leads): cold 754.36 ms, warm median **22.67 ms** (22.57–23.11 ms, **162.9x**), max |ΔT| = 2.14e-11
- `compile-full` (fresh leads): cold 2355.12 ms, warm median **1637.27 ms** (**2.26x**), max |ΔT| = 1.87e-12
- `compile-full` (cached leads): cold 2286.79 ms, warm median **70.85 ms** (**52.1x**), max |ΔT| = 1.87e-12

## Hall(48, 96 pts)
- Stock `kwant.smatrix`: **10351.42 ms**
- `compile` (fresh leads): cold 872.07 ms, warm median **256.78 ms** (**40.3x**), max |ΔT| = 6.86e-11, lead_fallbacks = 0, dbl_fb = 0
- `compile` (cached leads): warm median **174.59 ms** (**59.3x**)

## Regression (warm median ms)
- `rashba12` (fresh): **52.95 ms** (prior 51.75 ms), fb=0, err=3.15e-11
- `rashba` (fresh): **295.19 ms** (prior 293.92 ms), fb=0, err=8.09e-12
- `rashba_map` (fresh): **1451.26 ms** (prior 1455.82 ms), fb=0, err=2.39e-11
- `qpc`: **18.22 ms**, err=1.75e-13
- `etched`: **19.24 ms**, err=1.03e-13
- `energy`: **15.70 ms**, err=1.61e-11
