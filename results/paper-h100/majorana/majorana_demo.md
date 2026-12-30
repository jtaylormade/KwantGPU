# Large-Scale 1D Majorana Dataset Benchmark

- Grid: `32 disorder × 16 mu × 32 V_Z × 32 V_bias = 524,288` evaluations
- Wire: `L=100` sites (`400` BdG orbitals), disorder=`1.0` meV, L_c=`30.0` nm
- Backend: `cuda`

## Time-to-Dataset Comparison

| Method | Wall Time (s) | Evals/s | Speedup vs 1c CPU |
|---|---:|---:|---:|
| Stock Kwant 1-core (extrap.) | 9,680.9 | 54.2 | 1.0x |
| Stock Kwant 8-core (extrap.) | 1,210.1 | 433.3 | 8.0x |
| KwantGPU FP64 | 3.330 | 157,426 | 2906.8x |
| KwantGPU FP32 | 3.242 | 161,727 | 2986.2x |

## Validation vs Stock `kwant.smatrix`

- Random subset: **64** points
- FP64: median=1.55e-15, p95=2.84e-14, max=4.49e-13, fails(>1e-8)=0
- FP32: median=7.65e-07, p95=6.79e-05, max=1.87e-04, fails(>1e-3)=0

