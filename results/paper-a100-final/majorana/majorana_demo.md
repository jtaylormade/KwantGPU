# Large-Scale 1D Majorana Dataset Benchmark

- Grid: `32 disorder × 16 mu × 32 V_Z × 32 V_bias = 524,288` evaluations
- Wire: `L=100` sites (`400` BdG orbitals), disorder=`1.0` meV, L_c=`30.0` nm
- Backend: `cuda`

## Time-to-Dataset Comparison

| Method | Wall Time (s) | Evals/s | Speedup vs 1c CPU |
|---|---:|---:|---:|
| Stock Kwant 1-core (extrap.) | 15,023.3 | 34.9 | 1.0x |
| Stock Kwant 8-core (extrap.) | 1,877.9 | 279.2 | 8.0x |
| KwantGPU FP64 | 4.801 | 109,194 | 3128.9x |
| KwantGPU FP32 | 10.355 | 50,632 | 1450.8x |

## Validation vs Stock `kwant.smatrix`

- Random subset: **64** points
- FP64: median=1.86e-15, p95=7.46e-14, max=1.28e-12, fails(>1e-8)=0
- FP32: median=7.87e-07, p95=6.81e-05, max=1.87e-04, fails(>1e-3)=0

