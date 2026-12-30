# Where the prepared chain gains time

Matched B=64 cases from the earlier chain replay study. Times are milliseconds
with FP64 CuPy inputs and outputs, including validation and synchronization.
The old column uses legacy Scan. The next two columns force cyclic reduction
under the new code, with and without caching the base, weights and shift map.
Modes replaces just the final contact calculation with a solve on open-mode
columns and a projection onto sector probabilities. It uses the graph plan's
stream and includes a status synchronization. Eager and graph use identical
prepared operations on that stream. They precompute the contact ordering,
skip the general call's validation and dispatch, and use the graph's original
health checks. They are controls, not interchangeable guarded defaults.
The last three columns show individual speed factors. Dividing old by graph
also incorporates the changes between the controls.

| GPU | Geometry | Old | No cache | Cached | Modes | Eager | Graph | Cache gain | Modes gain | Capture gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H100 | wire | 1.82 | 2.23 | 1.92 | 1.99 | 1.36 | 0.34 | 1.16 | 0.96 | 4.01 |
| H100 | qpc | 3.90 | 4.06 | 3.74 | 2.88 | 2.15 | 2.05 | 1.08 | 1.30 | 1.05 |
| H100 | rtd | 1.87 | 2.28 | 1.96 | 2.01 | 1.38 | 0.32 | 1.16 | 0.97 | 4.30 |
| H100 | ab_ring | 2.33 | 2.48 | 1.97 | 2.09 | 1.36 | 0.55 | 1.25 | 0.95 | 2.45 |
| H100 | graphene | 2.11 | 2.33 | 1.97 | 2.07 | 1.36 | 0.47 | 1.18 | 0.96 | 2.89 |
| H100 | rashba_spin | 2.92 | 2.58 | 2.21 | 2.28 | 1.43 | 0.99 | 1.17 | 0.97 | 1.44 |
| H100 | square24 | 2.75 | 2.87 | 2.61 | 2.02 | 1.37 | 0.80 | 1.10 | 1.29 | 1.71 |
| H100 | square48 | 6.41 | 6.72 | 6.43 | 5.52 | 5.27 | 4.91 | 1.04 | 1.16 | 1.07 |
| H100 | wire3d | 4.18 | 4.73 | 4.44 | 3.92 | 3.76 | 2.08 | 1.07 | 1.13 | 1.80 |
| A6000 | wire | 2.19 | 2.32 | 2.10 | 2.14 | 1.38 | 0.86 | 1.11 | 0.98 | 1.61 |
| A6000 | qpc | 16.80 | 16.61 | 16.37 | 15.74 | 14.78 | 14.44 | 1.02 | 1.04 | 1.02 |
| A6000 | rtd | 2.13 | 2.36 | 2.09 | 2.14 | 1.39 | 0.76 | 1.13 | 0.98 | 1.83 |
| A6000 | ab_ring | 3.43 | 3.31 | 2.94 | 2.66 | 2.00 | 1.93 | 1.12 | 1.11 | 1.04 |
| A6000 | graphene | 2.94 | 2.84 | 2.56 | 2.25 | 1.60 | 1.52 | 1.11 | 1.14 | 1.05 |
| A6000 | rashba_spin | 7.69 | 7.11 | 6.61 | 6.70 | 5.96 | 5.89 | 1.07 | 0.99 | 1.01 |
| A6000 | square24 | 4.59 | 4.66 | 4.41 | 3.58 | 2.87 | 2.80 | 1.06 | 1.23 | 1.03 |
| A6000 | square48 | 37.27 | 36.51 | 36.27 | 34.32 | 33.66 | 33.39 | 1.01 | 1.06 | 1.01 |
| A6000 | wire3d | 18.26 | 17.72 | 17.77 | 16.12 | 15.96 | 15.48 | 1.00 | 1.10 | 1.03 |

## Cost of the tighter cyclic checks

B=65,536. All three controls use 8 GiB. The unchecked column turns off just
the new retry mask and its subsequent conservation check. Older checks
still run. The last column is the change in latency relative to unchecked
including retries. Small negative differences can occur because enabling
the mask also defers native pivot-status synchronization.

| GPU | Device | B | Old | Unchecked | Checked | Latency |
| --- | --- | --- | --- | --- | --- | --- |
| H100 | graphene | 65536 | 539.78 | 566.94 | 599.44 | +5.73% |
| H100 | rtd | 65536 | 200.56 | 205.97 | 205.17 | -0.39% |
| H100 | majorana_1d | 65536 | 82.41 | 80.66 | 80.84 | +0.22% |
| A6000 | graphene | 65536 | 6280.39 | 6009.84 | 6072.79 | +1.05% |
| A6000 | rtd | 65536 | 2301.86 | 2246.00 | 2249.69 | +0.16% |
| A6000 | majorana_1d | 65536 | 493.40 | 493.78 | 493.89 | +0.02% |

## Ordinary clean sweeps

The large preset's `Scan.transmissions` calls use cached leads. Old and
new alternate in the same process. Report the median of eleven pairs after
two warm-ups, including the ordinary host output. Check the selected result
at the first, middle and last points against stock Kwant.

| GPU | Device | Points | Old | New | Gain | Route | Retries | Max error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H100 | qpc | 48 | 15.57 | 15.57 | 1.00 | cyclic | 0 | 4.35e-14 |
| H100 | rtd | 96 | 2.79 | 2.49 | 1.12 | cyclic | 0 | 7.64e-14 |
| H100 | ab_ring | 64 | 2.97 | 2.52 | 1.18 | cyclic | 0 | 3.73e-14 |
| H100 | graphene | 64 | 3.29 | 2.86 | 1.15 | cyclic | 0 | 1.86e-13 |
| H100 | hall6 | 48 | 23.94 | 24.12 | 0.99 | cyclic | 0 | 6.31e-13 |
| H100 | rashba_spin | 64 | 12.90 | 12.99 | 0.99 | cyclic | 0 | 7.13e-12 |
| H100 | majorana_1d | 101 | 2.19 | 1.84 | 1.19 | cyclic | 0 | 1.33e-15 |
| H100 | planar_jj | 48 | 13.32 | 13.47 | 0.99 | cyclic | 0 | 4.61e-12 |
| H100 | majorana_3d | 24 | 13.82 | 13.53 | 1.02 | cyclic | 0 | 1.18e-11 |
| A6000 | qpc | 48 | 132.83 | 133.01 | 1.00 | cyclic | 0 | 9.68e-14 |
| A6000 | rtd | 96 | 6.16 | 5.72 | 1.08 | cyclic | 0 | 1.51e-13 |
| A6000 | ab_ring | 64 | 7.75 | 7.23 | 1.07 | cyclic | 0 | 4.11e-14 |
| A6000 | graphene | 64 | 10.39 | 9.95 | 1.04 | cyclic | 0 | 1.68e-13 |
| A6000 | hall6 | 48 | 109.87 | 110.00 | 1.00 | cyclic | 0 | 4.00e-13 |
| A6000 | rashba_spin | 64 | 49.40 | 49.46 | 1.00 | cyclic | 0 | 4.45e-12 |
| A6000 | majorana_1d | 101 | 4.03 | 3.43 | 1.18 | cyclic | 0 | 2.00e-15 |
| A6000 | planar_jj | 48 | 61.56 | 61.69 | 1.00 | cyclic | 0 | 5.14e-12 |
| A6000 | majorana_3d | 24 | 70.27 | 70.46 | 1.00 | cyclic | 0 | 1.34e-11 |
