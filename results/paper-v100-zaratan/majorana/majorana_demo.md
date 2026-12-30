# Large-Scale 1D Majorana Dataset Benchmark

- Grid: `32 disorder × 16 mu × 32 V_Z × 32 V_bias = 524,288` evaluations
- Wire: `L=100` sites (`400` BdG orbitals), disorder=`1.0` meV, L_c=`30.0` nm
- Backend: `cuda`

## Time-to-Dataset Comparison

| Method | Wall Time (s) | Evals/s | Speedup vs 1c CPU |
|---|---:|---:|---:|
| Stock Kwant 1-core (extrap.) | 17,121.7 | 30.6 | 1.0x |
| Stock Kwant 8-core (extrap.) | 2,140.2 | 245.0 | 8.0x |
| KwantGPU FP64 | 5.229 | 100,265 | 3274.3x |
| KwantGPU FP32 | 53.936 | 9,721 | 317.4x |

## Validation vs Stock `kwant.smatrix`

- Random subset: **64** points
- FP64: median=1.55e-15, p95=1.02e-13, max=4.49e-13, fails(>1e-8)=0
- FP32: median=7.65e-07, p95=6.79e-05, max=1.87e-04, fails(>1e-3)=0

