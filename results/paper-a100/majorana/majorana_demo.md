# Large-Scale 1D Majorana Dataset Benchmark

- Grid: `32 disorder × 16 mu × 32 V_Z × 32 V_bias = 524,288` evaluations
- Wire: `L=100` sites (`400` BdG orbitals), disorder=`1.0` meV, L_c=`30.0` nm
- Backend: `cuda`

## Time-to-Dataset Comparison

| Method | Wall Time (s) | Evals/s | Speedup vs 1c CPU |
|---|---:|---:|---:|
| Stock Kwant 1-core (extrap.) | 15,486.1 | 33.9 | 1.0x |
| Stock Kwant 12-core (extrap.) | 1,290.5 | 406.3 | 12.0x |
| KwantGPU FP64 | 6.063 | 86,478 | 2554.3x |
| KwantGPU FP32 | 5.777 | 90,762 | 2680.9x |

## Validation vs Stock `kwant.smatrix`

- Random subset: **64** points
- FP64: median=2.01e-15, p95=2.73e-13, max=8.07e-13, fails(>1e-8)=0
- FP32: median=7.30e-07, p95=1.46e-04, max=2.60e-04, fails(>1e-3)=0

