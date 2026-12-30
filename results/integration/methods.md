# Method gains over ordinary Scan

Entries are speed factors. 0.50 means twice as slow. The first timing is the
old Scan with a 10 GiB cap, in ms. Graph candidates use up to 10 GiB for their
private pool, with smaller chunks to fit. That pool includes intermediates,
whereas the Scan limit covers formed blocks. Forced cuDSS uses its own memory
estimator and bounds host CSR assembly. Its denominator is also Old 10.
The chain, tree and real pairs compare identical eager and captured arithmetic.
Divide the second gain by the first to isolate capture. The fused tree, spatial
vertex separator, fill, refine, APF and single-incident contact columns include
capture. Prep 2 is the ordinary cyclic code with caching and updated kernels
at the old 2 GiB chain cap, compared with the original default.
The last four gains use the 8 GiB old Scan. Recursive replaces every eligible
solve, fold uses the fused two-ended update, eager fused forces a tree, and
selected includes all guards. The block experiments force the candidate
and include their own numerical guards. See [the kernel study](../blocks/h100/oneway/summary.md)
for additional forced solves on strips and all nine devices.

NH means Hermiticity checking is disabled. C means complex Hamiltonian. Multi
means more than two contacts. Sector requires two leads with one sector each.
Width means the chain compiler found no compact reduction. A dash means
unmeasured. Losses are retained. Numerical accuracy is reported separately
for the selected method only.

| GPU | Device | B | Old 10 | cuDSS | Chain eager | Chain graph | Tree eager | Tree graph | Fused | Spatial | Fill | Refine | Real eager | Real graph | APF | Incident | Prep 2 | Recursive | Fold | Eager fused | Selected 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H100 | qpc | 256 | 51.05 | 0.25 | 0.75 | 0.77 | 1.05 | 1.07 | 1.86 | 1.19 | 1.45 | 1.39 | 2.05 | 2.10 | 1.36 | 1.07 | 0.89 | 1.18 | 1.26 | 1.84 | 1.81 |
| H100 | qpc | 512 | 96.63 | 0.24 | 0.71 | 0.73 | 1.04 | 1.05 | 1.86 | 1.13 | 1.42 | 1.35 | 2.07 | 2.09 | 1.28 | 1.05 | 0.88 | 1.20 | 1.27 | 1.97 | 1.92 |
| H100 | qpc | 2048 | 381.83 | 0.24 | 0.70 | 0.72 | 1.03 | 1.04 | 1.84 | 1.11 | 1.40 | 1.34 | 2.04 | 2.07 | 1.27 | 1.04 | 0.88 | 1.12 | 1.19 | 1.89 | 1.86 |
| H100 | rtd | 512 | 4.07 | 0.07 | 1.86 | 1.95 | 0.52 | 0.57 | 1.13 | 0.51 | 0.61 | 0.67 | 0.99 | 1.14 | 0.58 | 2.01 | 1.08 | 1.12 | 0.39 | — | 1.07 |
| H100 | rtd | 65536 | 198.93 | 0.03 | 0.93 | 0.95 | 0.24 | 0.24 | 0.49 | 0.21 | 0.25 | 0.27 | 0.49 | 0.50 | 0.24 | 0.24 | 0.98 | — | — | — | 0.98 |
| H100 | ab_ring | 512 | 6.09 | 0.15 | 1.31 | 1.35 | 0.83 | 1.02 | 2.08 | 1.18 | 1.61 | 1.61 | C | C | 1.30 | 1.36 | 1.01 | 1.06 | 0.32 | — | 1.85 |
| H100 | ab_ring | 16384 | 122.24 | 0.09 | 0.90 | 0.91 | 0.71 | 0.72 | 1.52 | 0.81 | 1.16 | 1.16 | C | C | 0.90 | 0.72 | 0.93 | — | — | — | 1.50 |
| H100 | graphene | 512 | 6.61 | 0.09 | 1.34 | 1.37 | 0.57 | 0.61 | 1.16 | 0.75 | 0.85 | 0.90 | 1.08 | 1.15 | 0.85 | 1.38 | 1.01 | 1.03 | 0.26 | — | 1.02 |
| H100 | graphene | 65536 | 532.18 | 0.05 | 0.92 | 0.93 | 0.39 | 0.40 | 0.76 | 0.50 | 0.57 | 0.61 | 0.75 | 0.77 | 0.58 | 0.40 | 0.88 | — | — | — | 0.90 |
| H100 | hall6 | 128 | 35.21 | 0.33 | multi | multi | 1.82 | 1.92 | 2.97 | 2.05 | 2.44 | 2.46 | C | C | 2.58 | sector | 1.02 | 0.84 | — | — | 2.89 |
| H100 | hall6 | 512 | 105.26 | 0.19 | multi | multi | 1.66 | 1.68 | 2.77 | 1.65 | 2.06 | 2.08 | C | C | 2.05 | sector | 1.01 | 1.21 | — | — | 2.75 |
| H100 | hall6 | 1024 | 206.10 | 0.19 | multi | multi | 1.68 | 1.69 | 2.82 | 1.61 | 2.02 | 2.04 | C | C | 2.01 | sector | 1.01 | — | — | — | 2.86 |
| H100 | hall6 | 2048 | 398.46 | 0.26 | multi | multi | 1.62 | 1.63 | 2.73 | 1.56 | 1.95 | 1.97 | C | C | 1.95 | sector | 1.01 | 1.18 | — | — | 2.67 |
| H100 | rashba_spin | 256 | 23.44 | 0.14 | 1.06 | 1.08 | 1.02 | 1.06 | 1.69 | 1.03 | 1.19 | 1.25 | C | C | 1.27 | sector | 1.01 | 1.18 | 1.30 | 1.65 | 1.65 |
| H100 | rashba_spin | 512 | 41.41 | 0.12 | 0.93 | 0.95 | 0.97 | 0.99 | 1.61 | 0.94 | 1.09 | 1.15 | C | C | 1.14 | sector | 1.00 | 1.27 | 1.59 | 1.60 | 1.59 |
| H100 | rashba_spin | 16384 | 1225.44 | 0.11 | 0.86 | 0.88 | 0.93 | 0.94 | 1.55 | 0.87 | 1.01 | 1.06 | C | C | 1.06 | sector | 0.98 | 1.34 | 1.74 | 1.51 | 1.74 |
| H100 | majorana_1d | 512 | 2.87 | 0.03 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.38 | 1.54 | NH | — | 1.35 |
| H100 | majorana_1d | 65536 | 81.19 | 0.0065 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.05 | — | — | — | 1.02 |
| H100 | planar_jj | 128 | 21.10 | 0.20 | 1.21 | 1.25 | 0.90 | 0.94 | 1.48 | 0.78 | 1.22 | 1.28 | C | C | 0.95 | sector | 1.01 | 1.05 | 1.11 | 1.43 | 1.43 |
| H100 | planar_jj | 512 | 63.45 | 0.14 | 1.01 | 1.02 | 0.78 | 0.79 | 1.32 | 0.62 | 1.02 | 1.07 | C | C | 0.75 | sector | 1.00 | 1.18 | 1.71 | 1.30 | 1.70 |
| H100 | planar_jj | 2048 | 247.86 | 0.14 | 0.99 | 1.00 | 0.77 | 0.78 | 1.29 | 0.60 | 1.00 | 1.05 | C | C | 0.73 | sector | 1.00 | 1.18 | 1.90 | 1.35 | 1.90 |
| H100 | majorana_3d | 64 | 32.47 | 0.38 | 1.23 | 1.25 | 0.70 | 0.72 | 1.00 | 0.35 | 1.35 | 1.20 | C | C | 0.44 | sector | 1.07 | 1.29 | 1.61 | 0.99 | 1.62 |
| H100 | majorana_3d | 512 | 207.01 | 0.30 | 0.98 | 1.00 | 0.62 | 0.63 | 0.90 | 0.28 | 1.18 | 1.04 | C | C | 0.35 | sector | 1.08 | 1.40 | 2.86 | 0.90 | 2.86 |
| H100 | majorana_3d | 4096 | 1604.76 | 0.29 | 0.95 | 0.97 | 0.60 | 0.61 | 0.87 | 0.27 | 1.14 | 1.01 | C | C | 0.34 | sector | 1.08 | 1.41 | 3.07 | 0.88 | 3.09 |
| H100 | wire100 | 1 | 2.18 | 1.67 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.58 | — | — | — | 1.52 |
| H100 | wire100 | 2 | 2.23 | 1.49 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.53 | — | — | — | 1.49 |
| H100 | wire100 | 4 | 2.23 | 1.28 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.54 | — | — | — | 1.49 |
| H100 | wire100 | 8 | 2.24 | 0.99 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.52 | — | — | — | 1.49 |
| H100 | wire100 | 16 | 2.23 | 0.69 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.52 | — | — | — | 1.48 |
| H100 | wire100 | 32 | 2.24 | 0.42 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.43 | — | — | — | 1.49 |
| H100 | wire100 | 64 | 2.25 | 0.23 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.55 | — | — | — | 1.49 |
| H100 | wire100 | 128 | 2.26 | 0.13 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.51 | — | — | — | 1.48 |
| H100 | wire100 | 256 | 2.25 | 0.07 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.51 | — | — | — | 1.45 |
| H100 | wire100 | 512 | 2.29 | 0.03 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.48 | — | — | — | 1.44 |
| H100 | wire100 | 1024 | 2.51 | 0.02 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.41 | — | — | — | 1.39 |
| H100 | wire100 | 2048 | 2.97 | 0.01 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.34 | — | — | — | 1.30 |
| H100 | wire100 | 4096 | 3.82 | 0.0071 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.24 | — | — | — | 1.22 |
| H100 | wire100 | 8192 | 5.56 | 0.0050 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.16 | — | — | — | 1.15 |
| H100 | strip10 | 128 | 40.73 | 0.26 | 0.68 | 0.70 | 1.07 | 1.09 | 1.58 | 1.10 | 1.49 | 1.55 | 1.91 | 1.96 | 1.28 | 1.10 | — | — | — | — | 1.08 |
| H100 | strip10 | 1024 | 292.16 | 0.24 | 0.61 | 0.63 | 1.04 | 1.06 | 1.56 | 0.98 | 1.41 | 1.47 | 1.94 | 1.96 | 1.15 | 1.06 | — | — | — | — | 1.61 |
| H100 | strip30 | 32 | 51.65 | 0.35 | 0.40 | 0.41 | 1.05 | 1.08 | 1.39 | 1.43 | 1.73 | 1.57 | 1.66 | 1.69 | 1.86 | 1.09 | — | — | — | — | 1.58 |
| H100 | strip30 | 1024 | 1132.88 | 0.25 | 0.28 | 0.28 | 1.02 | 1.03 | 1.48 | 1.12 | 1.53 | 1.36 | 1.83 | 1.84 | 1.40 | 1.04 | — | — | — | — | 1.66 |
| H100 | strip100 | 32 | 201.79 | 0.27 | width | width | 1.01 | 1.02 | 1.27 | 1.11 | 1.63 | 1.57 | 1.57 | 1.58 | 1.32 | 1.02 | — | — | — | — | 1.54 |
| H100 | strip100 | 512 | 2843.38 | 0.25 | width | width | 0.89 | 0.90 | 1.12 | 0.98 | 1.43 | 1.38 | 1.38 | 1.39 | 1.16 | 0.90 | — | — | — | — | 1.61 |
| H100 | cube12 | 64 | 61.87 | 0.95 | 3.33 | 3.41 | 3.00 | 3.30 | 4.05 | 3.86 | 4.40 | 4.90 | 4.61 | 4.91 | 6.14 | 3.42 | — | — | — | — | 5.99 |
| H100 | cube12 | 256 | 258.31 | 0.99 | 4.54 | 4.62 | 5.38 | 5.50 | 7.60 | 5.54 | 6.63 | 7.69 | 9.13 | 9.31 | 7.75 | 5.53 | — | — | — | — | 7.63 |
| H100 | cube16 | 64 | 252.68 | 1.15 | width | width | 3.15 | 3.22 | 3.75 | 3.83 | 4.43 | 4.68 | 4.68 | 4.73 | 6.50 | 3.23 | — | — | — | — | 6.24 |
| H100 | cube16 | 512 | 1817.67 | 1.04 | width | width | 3.83 | 3.91 | 4.76 | 4.19 | 5.07 | 5.37 | 6.11 | 6.22 | 6.74 | 3.93 | — | — | — | — | 6.37 |
| H100 | cube20 | 32 | 325.27 | 1.19 | width | width | 1.60 | 1.61 | 1.74 | 2.14 | 2.46 | 2.55 | 2.01 | 2.03 | 3.70 | 1.61 | — | — | — | — | 3.63 |
| H100 | cube20 | 256 | 2165.37 | 1.01 | width | width | 2.05 | 2.06 | 2.33 | 2.43 | 2.92 | 3.11 | 2.78 | 2.79 | 3.08 | 2.07 | — | — | — | — | 3.03 |
| H100 | film_wide | 64 | 49.96 | 1.24 | multi | multi | 4.40 | 5.43 | 7.32 | 6.25 | 6.83 | 7.03 | 6.62 | 7.69 | 13.96 | sector | — | — | — | — | 10.54 |
| H100 | film_wide | 512 | 348.01 | 0.97 | multi | multi | 7.36 | 7.46 | 11.50 | 8.10 | 9.30 | 9.87 | 12.26 | 12.46 | 15.44 | sector | — | — | — | — | 15.55 |
| A6000 | qpc | 256 | 494.73 | 0.84 | 0.76 | 0.77 | 1.12 | 1.13 | 1.35 | 0.97 | 1.13 | 1.10 | 1.75 | 1.75 | 0.92 | 1.13 | 0.97 | 0.79 | 0.97 | — | 3.23 |
| A6000 | qpc | 512 | 978.13 | 0.81 | 0.76 | 0.76 | 1.12 | 1.12 | 1.35 | 0.96 | 1.12 | 1.10 | 1.74 | 1.74 | 0.91 | 1.13 | 0.97 | 0.78 | 0.96 | — | 3.29 |
| A6000 | rtd | 512 | 20.09 | 0.14 | 1.13 | 1.14 | 0.40 | 0.40 | 0.53 | 0.22 | 0.28 | 0.34 | 0.66 | 0.67 | 0.22 | 1.21 | 1.03 | — | — | — | 1.05 |
| A6000 | ab_ring | 512 | 46.64 | 0.57 | 1.08 | 1.11 | 1.07 | 1.11 | 1.39 | 0.93 | 1.35 | 1.35 | C | C | 0.87 | 1.09 | 1.06 | — | — | — | 1.37 |
| A6000 | graphene | 512 | 52.49 | 0.31 | 1.13 | 1.17 | 0.62 | 0.62 | 0.77 | 0.58 | 0.68 | 0.69 | 1.06 | 1.08 | 0.61 | 1.14 | 1.05 | — | — | — | 1.05 |
| A6000 | hall6 | 128 | 305.21 | 1.19 | multi | multi | 1.90 | 1.92 | 2.24 | 1.51 | 1.97 | 1.86 | C | C | 1.59 | sector | 1.00 | — | — | — | 2.24 |
| A6000 | hall6 | 512 | 1165.94 | 0.78 | multi | multi | 1.88 | 1.88 | 2.21 | 1.44 | 1.90 | 1.79 | C | C | 1.53 | sector | 1.00 | — | — | — | 2.21 |
| A6000 | rashba_spin | 256 | 218.05 | 0.54 | 1.03 | 1.03 | 1.10 | 1.10 | 1.30 | 0.76 | 0.92 | 0.96 | C | C | 0.79 | sector | 0.99 | 0.97 | 0.98 | — | 1.31 |
| A6000 | rashba_spin | 512 | 432.30 | 0.53 | 1.02 | 1.02 | 1.11 | 1.11 | 1.31 | 0.76 | 0.92 | 0.96 | C | C | 0.78 | sector | 0.99 | 0.99 | 1.09 | — | 1.32 |
| A6000 | majorana_1d | 512 | 6.90 | 0.04 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.19 | — | — | — | 1.14 |
| A6000 | planar_jj | 128 | 203.12 | 0.70 | 1.08 | 1.08 | 0.91 | 0.91 | 1.06 | 0.58 | 0.95 | 1.04 | C | C | 0.60 | sector | 1.00 | 0.76 | 0.72 | — | 1.06 |
| A6000 | planar_jj | 512 | 790.96 | 0.70 | 1.07 | 1.07 | 0.91 | 0.91 | 1.07 | 0.57 | 0.94 | 1.02 | C | C | 0.59 | sector | 1.00 | 0.77 | 0.87 | — | 1.07 |
| A6000 | majorana_3d | 64 | 401.70 | 1.17 | 1.06 | 1.06 | 0.73 | 0.73 | 0.80 | 0.31 | 1.28 | 1.13 | C | C | 0.32 | sector | 1.00 | 0.80 | 1.52 | — | 2.07 |
| A6000 | majorana_3d | 512 | 3133.68 | 1.18 | 1.03 | 1.03 | 0.72 | 0.72 | 0.79 | 0.30 | 1.25 | 1.10 | C | C | 0.31 | sector | 1.00 | 0.80 | 1.96 | — | 2.74 |
| A6000 | wire100 | 1 | 2.42 | 1.84 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.95 | — | — | — | 1.55 |
| A6000 | wire100 | 2 | 2.56 | 1.67 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.77 | — | — | — | 1.49 |
| A6000 | wire100 | 4 | 2.66 | 1.38 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.59 | — | — | — | 1.47 |
| A6000 | wire100 | 8 | 2.76 | 1.05 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.56 | — | — | — | 1.45 |
| A6000 | wire100 | 16 | 2.83 | 0.70 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.55 | — | — | — | 1.40 |
| A6000 | wire100 | 32 | 2.91 | 0.41 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.52 | — | — | — | 1.39 |
| A6000 | wire100 | 64 | 3.03 | 0.23 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.51 | — | — | — | 1.37 |
| A6000 | wire100 | 128 | 3.10 | 0.12 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.60 | — | — | — | 1.36 |
| A6000 | wire100 | 256 | 3.32 | 0.07 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.55 | — | — | — | 1.33 |
| A6000 | wire100 | 512 | 4.07 | 0.04 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.34 | — | — | — | 1.31 |
| A6000 | wire100 | 1024 | 5.49 | 0.03 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.22 | — | — | — | 1.21 |
| A6000 | wire100 | 2048 | 8.11 | 0.02 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.11 | — | — | — | 1.09 |
| A6000 | wire100 | 4096 | 13.45 | 0.02 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.04 | — | — | — | 1.03 |
| A6000 | wire100 | 8192 | 24.67 | 0.02 | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | NH | 1.02 | — | — | — | 1.02 |
| A6000 | strip10 | 128 | 388.62 | 0.83 | 0.64 | 0.64 | 1.06 | 1.06 | 1.21 | 0.84 | 1.17 | 1.30 | 1.81 | 1.81 | 0.84 | 1.07 | — | — | — | — | 2.44 |
| A6000 | strip30 | 32 | 405.60 | 0.83 | 0.39 | 0.39 | 1.00 | 1.00 | 1.12 | 1.14 | 1.39 | 1.27 | 1.77 | 1.78 | 1.14 | 1.01 | — | — | — | — | 2.63 |
| A6000 | strip100 | 32 | 1915.30 | 0.87 | width | width | 0.99 | 0.99 | 1.07 | 1.13 | 1.45 | 1.38 | 1.93 | 1.93 | 1.07 | 0.99 | — | — | — | — | 2.75 |
| A6000 | cube12 | 64 | 207.75 | 1.00 | 1.14 | 1.14 | 1.25 | 1.25 | 1.36 | 1.21 | 1.47 | 1.74 | 2.21 | 2.21 | 1.44 | 1.15 | — | — | — | — | 3.12 |
| A6000 | cube16 | 64 | 818.40 | 1.05 | width | width | 0.95 | 0.95 | 1.00 | 1.10 | 1.30 | 1.39 | 1.91 | 1.91 | 1.35 | 0.96 | — | — | — | — | 2.54 |
| A6000 | cube20 | 32 | 1107.74 | 1.05 | width | width | 0.58 | 0.58 | 0.61 | 0.72 | 0.87 | 0.97 | 1.21 | 1.21 | 0.94 | 0.60 | — | — | — | — | 1.42 |
| A6000 | film_wide | 64 | 99.09 | 1.19 | multi | multi | 1.44 | 1.50 | 1.70 | 1.40 | 1.75 | 1.92 | 2.30 | 2.37 | 2.21 | sector | — | — | — | — | 2.43 |
| A6000 | film_wide | 512 | 652.79 | 1.00 | multi | multi | 1.35 | 1.35 | 1.56 | 1.16 | 1.43 | 1.56 | 1.88 | 1.88 | 1.79 | sector | — | — | — | — | 2.32 |

## Capture alone

| GPU | Arithmetic | Cases | Minimum | Median | Maximum |
| --- | --- | --- | --- | --- | --- |
| A6000 | chain | 14 | 1.00 | 1.00 | 1.03 |
| A6000 | real | 12 | 1.00 | 1.00 | 1.03 |
| A6000 | tree | 21 | 1.00 | 1.00 | 1.04 |
| H100 | chain | 24 | 1.01 | 1.02 | 1.05 |
| H100 | real | 21 | 1.00 | 1.02 | 1.16 |
| H100 | tree | 36 | 1.00 | 1.02 | 1.24 |
