# Prepared FP64 trees on the A100

These measurements time a full warmed `Scan.batch_devices` call with real
onsite shifts on every site. Each batch shares one energy and parameter
point. Inputs and outputs stay on the GPU. Times include finite, pivot,
growth and current checks and any repeat solves. Each comparison uses
the same disorder and the same A100-SXM4-40GB. The speedup divides the
default KwantGPU median by the candidate median. Neither stock Kwant
nor cuDSS contributes to the timings.

We synchronized the GPU on both sides of each call. Only the benchmark
process appeared in the samples before and after each timing loop. These
samples cannot establish continuous exclusive use. The revision field
records the local baseline, trial name and SHA-256 of the staged sources.
The JSONL files retain every timing, including slower settings.

## Search

In `graphscreen.jsonl` we captured just the tree evaluation on a private
stream. Graph replay reduced the median for 128 rings from 3.55 to 2.73 ms.
Capture alone took 202 ms and reserved 136 MiB. For 512 rings the speedup
fell to 1.05×. This first prototype is confined to the benchmark.

In `treespeed.jsonl` we tried the integrated options over 12 timed calls
per setting with two alternating disorder batches, reversing and rotating
method order. We checked both outputs against the default on every call.
All differences were below 3e-14. No retries were recorded. In the table
the last column includes packed storage only for the real interiors.
All times are in ms per batch.

| Device | Copies | Default | Fused channel sums | Packed real | Combined with graph |
|---|---:|---:|---:|---:|---:|
| Quantum point contact | 32 | 11.52 | 11.29 | 9.17 | 8.89 |
| Quantum point contact | 128 | 27.72 | 27.61 | 23.49 | 23.20 |
| 71 × 141 strip | 32 | 17.12 | 17.03 | 15.15 | 14.79 |
| AB ring | 128 | 3.31 | 2.69 | — | 2.54 |
| Six-lead Hall bar | 32 | 11.91 | 11.80 | — | 11.56 |
| Rashba strip | 128 | 15.02 | 14.91 | — | 14.72 |
| Planar Josephson junction | 128 | 26.82 | 26.70 | — | 26.49 |

Graph replay reserves a private pool until the cached graph is discarded.
For 128 junctions this took 2.15 GiB for a 1% gain. For 32 quantum point
contacts it took 310 MiB and saved 0.18 ms beyond packing and fusing
the channel sums. On a memory-limited workload, try packing alone first.

## Shared-memory elimination and validation

In `tiles1.jsonl` we changed the disorder seed to 318903 and ran 16
calls per method. The table shows the last candidate specified for
each case, including the cases where another configuration won. Each
timed result was checked against the default for the corresponding
input. We compared the second input of each final candidate against
cuDSS and checked the eight largest disagreements and 16 random rows
against stock Kwant, counting overlaps once per batch.

| Device | Copies | Options | Default (ms) | Candidate (ms) | Gain | Stock checks | Max stock error |
|---|---:|---|---:|---:|---:|---:|---:|
| AB ring | 32 | early+tiles+channels+graph | 3.529 | 1.070 | 3.30× | 20 | 1.13e-13 |
| AB ring | 128 | tiles+channels+graph | 3.395 | 1.747 | 1.94× | 23 | 1.75e-13 |
| AB ring | 512 | tiles+channels+graph | 7.263 | 4.489 | 1.62× | 24 | 8.13e-14 |
| Quantum point contact | 32 | tiles+channels | 10.871 | 7.491 | 1.45× | 20 | 1.95e-12 |
| 71 × 141 strip | 32 | packed+channels+graph | 15.859 | 13.218 | 1.20× | 20 | 6.14e-12 |
| Six-lead Hall bar | 32 | tiles+channels | 9.935 | 9.046 | 1.10× | 17 | 3.50e-12 |
| Rashba strip | 128 | tiles+channels | 15.064 | 14.000 | 1.08× | 23 | 5.23e-12 |
| Planar Josephson junction | 128 | tiles+channels | 26.913 | 24.800 | 1.09× | 23 | 6.43e-12 |

The largest absolute differences were 6.84e-12 or less for 1,024
comparisons to cuDSS and 6.43e-12 or less for 170 checks against stock
Kwant. All 16 calls of each final candidate beat the corresponding
default call. No benchmark device needed a repeat solve.

The ring fits entirely in small matrices. The 32-copy default uses a
chain. Fusing only the chain's contact sums took 3.10 ms. Switching to
the tree and eliminating in shared memory took 2.63 ms. Combining
channel sums brought this to 1.82 ms and graph replay to 1.07 ms. The
graph pool held 10 MiB. These are repeated-call timings. The first
call includes preparation and may include seconds of CUDA compilation.
The first-call values in the logs depend on which earlier trials have
already compiled the kernels.

For a node with at most 32 eliminated and 50 total orbitals, a CUDA block
gathers the matrix, selects a row pivot at every step and updates the
trailing matrix. It checks pivot ratios and growth and writes the Hermitian
part of the Schur complement. Larger nodes use cuBLAS. A separate GPU
test checked real and complex blocks against NumPy, including forced row
swaps, invalid pivots and preexisting error flags. We also made one leaf
singular in one of 32 copies. Only that device needed a retry and the
result agreed with stock Kwant. Reversing the input, changing the batch
size and forcing single-device chunks gave the expected results.

## Confirmation on another A100

In `tilecheck.jsonl` we fixed the timed input to the first disorder batch
with seed 916728, the seed of the 32-ring contact experiment. The 32-copy
results below use that same seed for the other devices too. The earlier
Rashba and junction measurements on the H100 used seed 191232. Compare
methods within each GPU and run. Both the default and candidate were
remeasured. We reversed their order on alternate calls. We still checked
two distinct inputs during warmup. This time the cuDSS and stock checks
covered the timed input.

| Device | Copies | Default (ms) | Candidate (ms) | Gain | Graph pool (MiB) | Stock checks | Max stock error |
|---|---:|---:|---:|---:|---:|---:|---:|
| AB ring | 32 | 3.499 | 1.064 | 3.29× | 10 | 19 | 1.43e-12 |
| AB ring | 128 | 3.331 | 1.735 | 1.92× | 40 | 24 | 1.43e-12 |
| AB ring | 512 | 7.253 | 4.479 | 1.62× | 160 | 23 | 1.43e-12 |
| Quantum point contact | 32 | 11.025 | 8.098 | 1.36× | 276 | 19 | 2.81e-12 |
| Quantum point contact | 128 | 24.525 | 16.456 | 1.49× | 1,105 | 22 | 4.59e-12 |
| 71 × 141 strip | 32 | 15.869 | 13.059 | 1.22× | 323 | 19 | 7.62e-12 |
| Six-lead Hall bar | 32 | 11.901 | 10.610 | 1.12× | 269 | 20 | 1.65e-12 |
| Rashba strip | 32 | 15.559 | 7.124 | 2.18× | 277 | 22 | 3.24e-12 |
| Planar Josephson junction | 32 | 18.107 | 10.112 | 1.79× | 388 | 20 | 5.01e-12 |

All nine final candidates used channel sums and graph replay. All used
shared-memory elimination except the Rashba strip and junction, which
used the previously available early tree with 48 and 64 orbitals per
leaf, respectively. At 32 copies the ring also needed early tree selection.
The largest absolute difference was below 1.08e-11 for 960 comparisons
with cuDSS and below 7.63e-12 for 188 stock Kwant checks. The counts
include repeated prefixes across batch sizes. No retries were recorded.
Both the tile and retry tests passed again.

The gains in the table include previous optimizations. On this same
input the early tree alone took 7.30 ms for the Rashba strip and 10.40 ms
for the junction. Adding channel sums and graph replay saved 2.5% and
2.8%, respectively. The 32-copy ring also benefited from switching the
elimination order. The first run isolates the changes for that case.
The new A100 entries in Table S3 use the paired measurements above,
rounded directly to two decimals. The H100 entries are unchanged.

## Reproduction

Run each command from the repository root on an idle A100 with the CUDA
dependencies, cuDSS and Kwant installed. Each script checks GPU process
IDs. Use the raw samples to compare runs on the same hardware.

```bash
export KWANTGPU_BACKEND=cuda OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset KWANTGPU_LEGACY KWANTGPU_MERGE KWANTGPU_CONTACT KWANTGPU_EARLY_TREE
unset KWANTGPU_TREE_LEAF KWANTGPU_TREE_PACKED KWANTGPU_TREE_TILES
unset KWANTGPU_TREE_CHANNELS KWANTGPU_TREE_GRAPH TREE_FIXED TREE_CASES
python -m benchmarks.tree_graph_trials
SCREEN_GRAPH=1 TREE_SEED=917299 python -m benchmarks.tree_speed
TREE_SEED=318903 TREE_CASES='ab_ring:32:fused:early+tiles:early+tiles+channels:early+tiles+channels+graph ab_ring:128:tiles:tiles+channels:tiles+channels+graph ab_ring:512:tiles:tiles+channels+graph qpc:32:packed:packed+channels+graph:tiles:tiles+channels strip10:32:tiles:packed+channels+graph hall6:32:tiles:tiles+channels rashba_spin:128:tiles:tiles+channels planar_jj:128:tiles:tiles+channels' python -m benchmarks.tree_speed
TREE_SEED=916728 TREE_FIXED=1 TREE_CASES='ab_ring:32:early+tiles+channels+graph ab_ring:128:tiles+channels+graph ab_ring:512:tiles+channels+graph qpc:32:tiles+channels:tiles+channels+graph qpc:128:tiles+channels+graph strip10:32:packed+channels+graph:tiles+channels+graph hall6:32:tiles+channels+graph rashba_spin:32:early+leaf48:early+leaf48+channels+graph planar_jj:32:early+leaf64:early+leaf64+channels+graph' python -m benchmarks.tree_speed
```
