# Selected-route accuracy

For each batch, compare every sector probability against another order or
solver. Sort devices by their maximum absolute disagreement. Call stock Kwant
for the five worst, eight random devices, and every disagreement above 1e−8
or nonfinite result. Disagreements alone do not determine which route is
accurate. JSONL records include the individual stock errors, indices and
additional quantiles. Throughput is one warm call on the audited array and
includes the checks and selective retries. It excludes the independent audit.

| GPU | Device | B | Selected | Retries | Fraction | Devices/s | Comparator | Diff p50 | Diff p99 | Diff max | Diff >1e−8 | Stock n | Nonfinite | Stock >1e−8 | Stock max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H100 | graphene | 65536 | cyclic H | 18 | 0.0275% | 109159 | oneway | 2.09e-13 | 3.09e-12 | 2.95e-09 | 0 | 13 | 0 | 0 | 2.95e-09 |
| H100 | rashba_spin | 16384 | fused fold | 0 | 0.0000% | 22875 | chain | 2.22e-13 | 1.88e-11 | 6.62e-07 | 1 | 13 | 0 | 0 | 1.40e-12 |
| H100 | hall6 | 16384 | fused | 9 | 0.0549% | 13822 | chain | 5.23e-13 | 4.76e-11 | 1.41e-08 | 3 | 13 | 0 | 0 | 3.37e-13 |
| H100 | qpc | 16384 | real | 2 | 0.0122% | 11357 | quadtree | 6.25e-13 | 2.11e-12 | 1.73e-10 | 0 | 13 | 0 | 0 | 8.09e-11 |
| H100 | rtd | 65536 | cyclic H | 0 | 0.0000% | 318980 | oneway | 7.82e-14 | 1.23e-13 | 5.15e-11 | 0 | 13 | 0 | 0 | 5.16e-11 |
| H100 | planar_jj | 2048 | fused fold | 0 | 0.0000% | 15429 | chain | 2.22e-13 | 3.86e-13 | 3.33e-10 | 0 | 13 | 0 | 0 | 4.99e-12 |
| H100 | majorana_3d | 4096 | fused fold | 0 | 0.0000% | 7903 | chain | 9.59e-14 | 1.60e-13 | 1.87e-12 | 0 | 13 | 0 | 0 | 2.32e-13 |
| H100 | majorana_1d | 65536 | cyclic | 0 | 0.0000% | 812683 | cudss | 6.88e-15 | 2.21e-12 | 6.49e-10 | 0 | 13 | 0 | 0 | 6.49e-10 |
| H100 | ab_ring | 16384 | fused | 0 | 0.0000% | 204146 | chain | 1.84e-14 | 1.06e-12 | 1.12e-09 | 0 | 13 | 0 | 0 | 1.21e-13 |
| H100 | strip10 | 1024 | real | 2 | 0.1953% | 5628 | quadtree | 4.17e-12 | 1.94e-11 | 6.14e-10 | 0 | 13 | 0 | 0 | 2.69e-10 |
| H100 | strip30 | 1024 | real | 9 | 0.8789% | 1453 | quadtree | 1.48e-11 | 6.08e-11 | 2.86e-10 | 0 | 13 | 0 | 0 | 7.19e-10 |
| H100 | strip100 | 512 | real | 9 | 1.7578% | 278 | quadtree | 4.86e-11 | 4.15e-10 | 3.43e-09 | 0 | 13 | 0 | 0 | 1.43e-09 |
| H100 | cube12 | 256 | apf | 0 | 0.0000% | 7490 | general | 6.79e-12 | 1.96e-11 | 4.65e-11 | 0 | 11 | 0 | 0 | 4.61e-11 |
| H100 | cube16 | 512 | apf | 0 | 0.0000% | 1783 | general | 1.78e-12 | 2.44e-12 | 4.33e-12 | 0 | 13 | 0 | 0 | 4.19e-12 |
| H100 | cube20 | 256 | apf | 0 | 0.0000% | 349 | general | 7.34e-11 | 1.00e-10 | 1.05e-10 | 0 | 13 | 0 | 0 | 1.05e-10 |
| H100 | wire100 | 8192 | cyclic | 0 | 0.0000% | 1615087 | cudss | 8.22e-15 | 1.55e-13 | 6.18e-12 | 0 | 13 | 0 | 0 | 5.00e-12 |
| H100 | film_wide | 512 | apf | 0 | 0.0000% | 21980 | general | 2.28e-13 | 4.02e-13 | 1.09e-12 | 0 | 13 | 0 | 0 | 1.11e-12 |
| A6000 | graphene | 65536 | cyclic H | 18 | 0.0275% | 10531 | oneway | 1.99e-13 | 3.07e-12 | 2.95e-09 | 0 | 13 | 0 | 0 | 2.95e-09 |
| A6000 | wire100 | 8192 | cyclic | 0 | 0.0000% | 342934 | cudss | 7.99e-15 | 1.67e-13 | 4.57e-12 | 0 | 13 | 0 | 0 | 4.57e-12 |
| A6000 | film_wide | 512 | apf | 0 | 0.0000% | 1827 | general | 1.30e-13 | 2.97e-13 | 7.15e-13 | 0 | 13 | 0 | 0 | 7.09e-13 |
| A6000 | graphene | 512 | cyclic H | 0 | 0.0000% | 10212 | oneway | 2.03e-13 | 2.06e-12 | 1.24e-11 | 0 | 12 | 0 | 0 | 1.22e-11 |
| A6000 | rashba_spin | 512 | fused | 0 | 0.0000% | 1573 | chain | 2.60e-13 | 2.24e-11 | 9.65e-11 | 0 | 13 | 0 | 0 | 5.71e-11 |
| A6000 | hall6 | 512 | fused | 0 | 0.0000% | 979 | chain | 5.47e-13 | 2.09e-11 | 4.60e-11 | 0 | 13 | 0 | 0 | 4.19e-11 |
| A6000 | qpc | 512 | real | 0 | 0.0000% | 1724 | quadtree | 6.63e-13 | 2.62e-12 | 7.38e-12 | 0 | 13 | 0 | 0 | 4.58e-12 |
| A6000 | rtd | 512 | cyclic H | 0 | 0.0000% | 25269 | oneway | 7.90e-14 | 1.13e-13 | 1.78e-12 | 0 | 13 | 0 | 0 | 1.82e-12 |
| A6000 | planar_jj | 512 | fused | 0 | 0.0000% | 697 | chain | 1.96e-12 | 5.92e-12 | 7.64e-12 | 0 | 13 | 0 | 0 | 6.95e-12 |
| A6000 | majorana_3d | 512 | fold | 0 | 0.0000% | 452 | chain | 1.16e-13 | 1.79e-13 | 5.69e-13 | 0 | 13 | 0 | 0 | 1.84e-13 |
| A6000 | majorana_1d | 512 | cyclic | 0 | 0.0000% | 83841 | cudss | 7.44e-15 | 2.05e-12 | 1.82e-11 | 0 | 13 | 0 | 0 | 1.82e-11 |
| A6000 | ab_ring | 512 | fused | 0 | 0.0000% | 15039 | chain | 1.73e-14 | 4.40e-13 | 1.42e-12 | 0 | 13 | 0 | 0 | 1.41e-13 |
| A6000 | strip10 | 128 | real | 1 | 0.7812% | 797 | quadtree | 4.10e-12 | 8.38e-12 | 3.86e-11 | 0 | 12 | 0 | 0 | 6.70e-12 |
| A6000 | strip30 | 32 | real | 0 | 0.0000% | 203 | quadtree | 1.46e-11 | 3.00e-11 | 3.37e-11 | 0 | 12 | 0 | 0 | 2.85e-11 |
| A6000 | strip100 | 32 | real | 0 | 0.0000% | 46 | quadtree | 4.99e-11 | 5.31e-10 | 5.97e-10 | 0 | 13 | 0 | 0 | 3.05e-10 |
| A6000 | cube12 | 64 | real | 0 | 0.0000% | 935 | general | 6.59e-12 | 1.83e-11 | 2.25e-11 | 0 | 13 | 0 | 0 | 2.27e-11 |
| A6000 | cube16 | 64 | real | 0 | 0.0000% | 203 | general | 1.68e-12 | 2.12e-12 | 2.12e-12 | 0 | 13 | 0 | 0 | 2.36e-12 |
| A6000 | cube20 | 32 | real | 0 | 0.0000% | 42 | general | 7.11e-11 | 9.92e-11 | 9.97e-11 | 0 | 11 | 0 | 0 | 1.00e-10 |
