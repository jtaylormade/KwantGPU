# Checked block inverses on the H100

## One-way profile

Each row below is a stream interval in ms, summed over one warmed FP64 call on the large 3D Majorana wire. Events divide nested calls into exclusive intervals. The step remainder includes mode products, dense differences, sign changes and lead projections. The outer remainder includes injection, lead setup and output handling. Instrumentation itself adds overhead. B=256 runs one chunk. At B=512 the 8 GiB budget splits the batch into 344 and 168 devices. Each chunk has 19 paired eliminations with 108 RHS, a bridge with 108 RHS and a central solve with 16 RHS.

| Operation | B=256 | B=512 |
|:---|---:|---:|
| getrf | 14.442 | 23.950 |
| getrs | 17.835 | 35.436 |
| LU setup and device status marking | 0.421 | 0.844 |
| Solve transpose and packing | 2.765 | 5.532 |
| Stack bonds and diagonals | 3.748 | 7.488 |
| RHS and other concatenation | 1.433 | 2.851 |
| Other contiguity copies | 1.448 | 2.890 |
| Sparse bond multiplication | 1.350 | 2.709 |
| Other work inside the one-way step | 12.149 | 24.091 |
| Deferred status check | 0.020 | 0.050 |
| Unitarity and exception guard | 0.387 | 0.766 |
| Outer remainder | 5.330 | 9.498 |
| Instrumented wall time | 61.332 | 116.108 |
| Host wait inside status check (overlapping) | 37.178 | 70.831 |

The host blocks on deferred status while the GPU finishes work already counted above. Adding that wait to the GPU times would double-count it.

## Tenth paired step, physical matrices

Both orientations from every device are packed into one batch before replay. Seven CUDA event intervals after warm-up. Each cell gives **ms / effective TFLOP/s**. Solve credit uses 8n²(n/3 + r) real operations per matrix. Inverse-only credit uses r=n. The raw job JSON used r=108 for the inverse-only row too, corrected here and in the script. Plain GEMM uses 8n²r. The no-check line is diagnostic only.

| Method | 512 matrices | 1,024 matrices |
|:---|---:|---:|
| cuBLAS LU | 1.785 / 3.24 | 3.092 / 3.74 |
| 16-column pivoted LU | 1.594 / 3.63 | 2.931 / 3.95 |
| getri + GEMM | 2.147 / 2.70 | 3.725 / 3.11 |
| getri + sparse bond and mode products | 2.292 / 2.53 | 3.906 / 2.96 |
| complex64 LU with two FP64 corrections | 3.585 / 1.61 | 6.665 / 1.74 |
| Out-of-place recursion, sparse, no check | 1.155 / 5.01 | 2.047 / 5.66 |
| Out-of-place recursion, sparse, solve residual | 1.746 / 3.32 | 2.977 / 3.89 |
| In-place recursion, inverse check, no RHS product | 0.934 / 5.85 | 1.625 / 6.72 |
| In-place recursion, inverse check and GEMM | 1.152 / 5.03 | 2.033 / 5.69 |
| Pure complex GEMM | 0.210 / 21.07 | 0.400 / 22.14 |

## End-to-end wire

Times in ms for a five-sample median after warm-up, with the same device-resident disorder for all methods. The maximum error column covers all methods against four independent stock Kwant scattering matrices. The 28 GiB budget is a separate experiment to fit 1,024 devices without splitting, run before the final retry change.

| Budget | B | Native one-way | Recursive solve | Fused update | Fused devices/s | Max error |
|:---|---:|---:|---:|---:|---:|---:|
| 8 GiB | 64 | 25.07 | 25.08 | 20.41 | 3,136 | 1.92e-13 |
| 8 GiB | 256 | 59.51 | 45.08 | 36.06 | 7,099 | 1.91e-13 |
| 8 GiB | 512 | 113.43 | 89.53 | 71.95 | 7,116 | 1.87e-13 |
| 8 GiB | 1024 | 214.40 | 164.57 | 129.87 | 7,885 | 1.87e-13 |
| 28 GiB | 64 | 25.09 | 24.45 | 20.43 | 3,132 | 1.92e-13 |
| 28 GiB | 256 | 59.48 | 45.38 | 36.26 | 7,061 | 1.91e-13 |
| 28 GiB | 512 | 101.22 | 75.41 | 58.36 | 8,773 | 1.9e-13 |
| 28 GiB | 1024 | 186.30 | 136.06 | 103.10 | 9,932 | 1.9e-13 |

## All large devices and quadtree strips

Cells give **devices/s / maximum absolute stock error**. Old uses Scan.batch_devices with automatic routing, including quadtree for qpc. The other columns use the corresponding TransmissionBatch order with the checked recursive solver. All methods get the same 8 GiB chunk budget, preset midpoint, resident disorder and FP64 output. The time is the median of three synchronized calls after warm-up. Errors use the first four stock Kwant systems, and also the worst point compared with the original solver if the batch difference exceeds 1e−8. A failed cell is excluded from recommendations. The solver comparisons cover every output, while stock checks are sampled.

For each large device the rows cover the paper batch, 512 and the prior H100 saturation endpoint. Duplicate sizes share a row. For rtd and majorana_1d the old sweep reached its 65,536 cap without a confirmed plateau. One-way does not support hall6's side contacts or majorana_1d's non-Hermitian self-energy. ab_ring and graphene have dense bond support, so their one-way rows include recursive solves with the ordinary dense products. The remaining supported one-way rows use the fused update.

Strip rows show the 71×141 and 180×360 quadtree plans. Additional old-only rows establish the plateau by doubling until two consecutive throughput gains fall below 5%. A dash means an intermediate baseline-only probe.

The supplement to the old error column uses each outlier's stored stock check of the old solver. The raw old row by itself has only its four fixed checks. The zero-based index for the largest Rashba disagreement is 2,912 at B=16,384. Stock Kwant confirmed that both cyclic paths miss the threshold there and the fused path passes.

| Device | B | Old | Recursive cyclic | One-way |
|:---|---:|---:|---:|---:|
| hall6 | 128 | 3,629 / 2.13e-11 | 3,018 / 2.97e-11 | N/A |
| hall6 | 512 | 4,857 / 2.13e-11 | 5,827 / 7.12e-11 | N/A |
| hall6 | 2,048 | 4,937 / 2.14e-11 | 5,843 / 7.01e-11 | N/A |
| rashba_spin | 256 | 10,903 / 9.6e-13 | 12,714 / 2.05e-11 | 13,961 / 1.05e-12 |
| rashba_spin | 512 | 12,367 / 9.6e-13 | 15,594 / 6.11e-11 | 19,482 / 1.05e-12 |
| rashba_spin | 16,384 | 13,098 / 6.62e-07 **fail** | 17,643 / 5.03e-07 **fail** | 22,922 / 1.3e-12 |
| planar_jj | 128 | 6,061 / 3.87e-12 | 6,256 / 4.06e-12 | 6,549 / 4.02e-12 |
| planar_jj | 512 | 8,060 / 3.87e-12 | 9,461 / 3.91e-12 | 13,683 / 4.03e-12 |
| planar_jj | 2,048 | 8,081 / 3.87e-12 | 9,471 / 3.98e-12 | 15,340 / 4.03e-12 |
| qpc | 256 | 4,758 / 1.48e-12 | 5,845 / 2.4e-12 | 6,221 / 1.84e-12 |
| qpc | 512 | 4,725 / 1.48e-12 | 5,945 / 2.4e-12 | 6,092 / 1.84e-12 |
| qpc | 2,048 | 5,032 / 1.48e-12 | 5,912 / 2.4e-12 | 6,310 / 1.84e-12 |
| majorana_3d | 64 | 1,968 / 6.26e-14 | 2,310 / 2.52e-13 | 3,171 / 1.74e-13 |
| majorana_3d | 512 | 2,497 / 6.13e-14 | 3,137 / 5.43e-13 | 7,169 / 1.73e-13 |
| majorana_3d | 4,096 | 2,556 / 6.13e-14 | 3,252 / 5.43e-13 | 7,952 / 1.73e-13 |
| rtd | 512 | 125,166 / 1.05e-13 | 131,710 / 1.03e-13 | 47,353 / 1.58e-13 |
| rtd | 65,536 | 326,609 / 1.05e-13 | 319,381 / 1.03e-13 | 210,580 / 1.55e-13 |
| ab_ring | 512 | 83,843 / 8.33e-14 | 84,044 / 8.08e-14 | 26,236 / 2.46e-14 |
| ab_ring | 16,384 | 133,808 / 8.33e-14 | 130,955 / 8.08e-14 | 90,011 / 2e-14 |
| graphene | 512 | 77,104 / 1.33e-13 | 78,132 / 1.34e-13 | 19,975 / 5.69e-13 |
| graphene | 65,536 | 121,521 / 4.5e-08 **fail** | 120,132 / 4.5e-08 **fail** | 66,600 / 5.68e-13 |
| majorana_1d | 512 | 179,019 / 7.11e-15 | 190,405 / 7.99e-15 | N/A |
| majorana_1d | 65,536 | 796,117 / 7.11e-15 | 793,759 / 7.99e-15 | N/A |

| Device | B | Old | Recursive quadtree |
|:---|---:|---:|---:|
| strip10k | 128 | 3,072 / 6.43e-13 | 2,793 / 7.23e-11 |
| strip10k | 256 | 3,451 / 6.43e-13 | – |
| strip10k | 512 | 3,486 / 6.43e-13 | 3,324 / 6.57e-11 |
| strip10k | 1,024 | 3,505 / 4.77e-12 | 3,329 / 1.77e-08 **fail** |
| strip65k | 32 | 256 / 2.13e-11 | 181 / 1.02e-08 **fail** |
| strip65k | 64 | 263 / 2.13e-11 | – |
| strip65k | 128 | 286 / 2.13e-11 | – |
| strip65k | 256 | 300 / 2.13e-11 | – |
| strip65k | 512 | 301 / 2.13e-11 | 200 / 2.8e-08 **fail** |

## Side contacts

The first Hall experiment retried a failed inverse by solving against identity, followed by a product with the original RHS. Errors reached 1.07e−7. Retrying on the original RHS fixes this. The following independent width selection experiment reports devices/s and stock error on the same four reference samples. Width 144 is the final contact solve. The widths of 46 and 48 occur in the interior and side elimination. The small 12-row solve also occurs during lead preparation.

| Replaced widths | B=128 | B=512 | B=2,048 |
|:---|---:|---:|---:|
| None | 3,615 / 2.1e-11 | 4,851 / 2.1e-11 | 4,938 / 2.1e-11 |
| All | 3,017 / 3e-11 | 5,831 / 7.1e-11 | 5,834 / 7e-11 |
| 12 | 3,633 / 2.1e-11 | 4,850 / 2.1e-11 | 4,943 / 2.1e-11 |
| 46 | 2,983 / 2.2e-11 | 4,910 / 2.2e-11 | 4,940 / 2.9e-11 |
| 48 | 3,684 / 3e-11 | 5,699 / 7e-11 | 5,792 / 7e-11 |
| 144 | 3,529 / 2.1e-11 | 4,899 / 2.1e-11 | 4,972 / 2.1e-11 |
| 46, 48 | 3,100 / 3e-11 | 5,769 / 7.1e-11 | 5,777 / 7e-11 |
| 46, 48, 144 | 3,024 / 3e-11 | 5,826 / 7.1e-11 | 5,837 / 7e-11 |
| 48, 144 | 3,567 / 3e-11 | 5,760 / 7e-11 | 5,834 / 7e-11 |
| 46, 144 | 2,969 / 2.2e-11 | 4,945 / 2.2e-11 | 4,967 / 2.9e-11 |

## Adoption guidance

- On this H100 use fused one-way at the measured widths 48, 64, 68 and 100 for the checked Hermitian two-terminal devices with 1×1 or 2×2 bonds. The gains are strongest for larger batches. The width-100 wire benefits from enough memory to avoid splitting a batch, with 9,932 devices/s at 1,024 devices and a 28 GiB chunk. The larger budget has only been tested on that device.
- On hall6 use the checked recursive side-contact chain at B=512 and 2,048. At B=128 the original path wins. Width 48 accounts for most of the observed gain. Replacing the final 144-row contact solve by itself did little.
- Keep the existing narrow routes for rtd, ab_ring and majorana_1d. The specialized narrow reduction kernels bypass the generic solve hook, so the cyclic comparison there changes mostly the final solve. The recursive quadtree is slower and misses the accuracy target at some sizes. Leave it disabled. Graphene's dense-bond one-way order is slower but passes the sampled accuracy test at the largest batch, unlike both cyclic paths.
- The FP64 residual test checks the individual inverse, not the accuracy of the whole chain. The stock comparisons show why numerical checks remain necessary. These recommendations only cover measured shapes on an H100, with no A6000 inference.

## Provenance

The final profile, end-to-end comparison and cross-device records are profile-24957708.json, end-24957708.json and wire-24957708.json. Job 24957727 checks all three graphene paths at the discrepant index. Job 24957707 isolates the side-contact widths. Jobs 24957680, 24957683, 24957688 and 24957691 are prior exploratory runs. The all-device table supersedes the initial cross-device job 24957691, which used the less accurate inverse retry. Only the 28 GiB series above uses the earlier wire build. The validation suite passed all 18 GPU cases covering nonlocal pivots, singular systems, layouts, odd widths and fused updates against dense solves.

Slurm recorded 704 seconds with billing=144, or 28.16 service units for these follow-ups, including failed jobs 24957678 (host scalar type) and 24957686 (NVRTC NaN literal). jobs.txt lists each allocation. The initial two-GPU survey used an additional 5.84 service units on Zaratan.
