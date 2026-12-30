# Large-Scale 1D Majorana Dataset Benchmark

- Grid: `32 disorder × 16 mu × 32 V_Z × 32 V_bias = 524,288` evaluations
- Wire: `L=100` sites (`400` BdG orbitals), disorder=`1.0` meV, L_c=`30.0` nm
- Backend: `cuda` (Ozaki `mixed` + `float32`; no direct GPU float64)

## Time-to-Dataset Comparison

| Method | Wall Time (s) | Evals/s | Speedup vs 1c CPU |
|---|---:|---:|---:|
| Stock Kwant 1-core (extrap.) | 9,125.4 | 57.5 | 1.0x |
| Stock Kwant 8-core (extrap.) | 1,140.7 | 459.6 | 8.0x |
| KwantGPU mixed (Ozaki) | 4.494 | 116,652 | 2030.4x |
| KwantGPU float32 | 3.618 | 144,915 | 2522.3x |

## Validation vs Stock `kwant.smatrix`

- Random subset: **64** points
- Mixed: median=1.43e-15, p95=1.78e-14, max=3.00e-13, fails(>1e-8)=0
- float32: median=7.87e-07, p95=6.81e-05, max=1.87e-04, fails(>1e-3)=0

