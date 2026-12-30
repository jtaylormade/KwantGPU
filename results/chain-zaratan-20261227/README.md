# FP64 chain trials on Zaratan, December 27, 2026

Each entry times a warm, synchronized `Scan.batch_devices` call on one GPU. The baseline uses the original reduction from `1240c89`. The new kernel assigns four CUDA threads to each pair of adjacent edges, one per matrix column. The fused path adds disorder while reading each pair in the first round. It sizes automatic chunks from the smaller output of this round. The paired option runs two rounds per launch, keeps their intermediate blocks in shared memory and sizes automatic chunks from the second output. All paths preserve partial pivoting and per-device retries. The default solver is unchanged. The revised manuscript uses the opt-in paired kernel for the H100 disorder batches of 1D wires in Figs. 1(b) and 7 and Table II.

For 32,768 independent 299-site wires at 0.13 meV, the fused solver took 12.30 ms on the H100 and 24.82 ms on the A100. This is 3.66× and 3.58× faster, respectively. With just 512 devices the gains were 1.33× and 1.44×. The benefits apply to device batching at one working point. No sweep speedup is inferred.

The original width-four kernel uses 768 bytes of CUDA local memory per thread on both GPUs. The four-thread versions use zero according to the CUDA kernel attributes. The separate assembly column isolates the change in matrix solve. The fused column also eliminates the full per-device edge array at the first level and adjusts the automatic chunk size. An explicit `chunk_bytes` still takes precedence.

## PRB wire benchmarks

The 100-site result comes from `samewire-h100.jsonl` (job 24994403) and the 300-site result from `pairedwire-h100.jsonl` (job 24994313). Both use zero bias, a fixed smoothed interior potential and independent Gaussian shifts with standard deviation 0.50 meV on every site, including the barriers. The shift seed is 20403354. The 100-site input SHA-256 is recorded in `full_input_sha256`. The earlier 100-site data in `pairedwire-h100.jsonl` used only interior shifts and no smoothed potential. They are retained for the historical kernel trials below.

Each job used one exclusive 80 GB H100. At each batch size the default and paired solvers alternated order over 11 synchronized calls each after warm-up. Both used FP64 with GPU-resident disorder and output. Retries were disabled. No calculation was flagged.

| Sites | Peak batch | Default (ms) | Paired (ms) | Same GPU gain | Wires/s | CPU ms/wire | Speedup over one core |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100 | 65,536 | 30.0370 | 7.4879 | 4.01× | 8,752,272 | 17.455695 | 152,777× |
| 300 | 65,536 | 81.6238 | 17.6733 | 4.62× | 3,708,192 | 23.008259 | 85,319× |

Both peak rates occur at the largest tested batch. For 300 sites the first batch reaching 95% of that rate has 32,768 devices.

For 100 sites we timed stock Kwant 1.5.0 with MUMPS on one pinned Xeon Platinum 8468 core for eight realizations five times each. The median of 17.373974 ms is scaled by 17.92847196 / 17.844538 from the common 120-site control. Its input hash matches the archived control in `paper-h100-v3/fig7_reference.json`. For 300 sites use the stock median in `paper-h100-final/batch_large/results.json`. Multiply the respective time in seconds by the unrounded measured rate. The 2,538 workstation estimate divides the 300-site rate by the measured throughput of one 64-core Threadripper PRO 5995WX from `paper-h100-final/scaling/cpu_multicore_64_all9_m2connect.json`. The MUMPS estimate scales the 300-site one-core speedup by 23.3 / 27.0 from `mumps-offload/nine.jsonl`. Energy sweeps, maps and the matched comparison in Fig. 8 retain their original timings.

At both peak batches all 65,536 results were checked against cuDSS. The eight largest disagreements and 16 random devices per length were recomputed in stock Kwant. For 100 sites the maximum absolute differences were below 4.53e-11 against cuDSS and 4.55e-11 against stock Kwant. For 300 sites the maximum absolute difference against stock Kwant was at most 6.90e-10.

### Independent checks and choice of launch geometry

The first fused run (`prbwire-h100.jsonl`) took 7.982 and 18.808 ms for 65,536 wires at 100 and 300 sites. The second H100 (`confirmwire-h100.jsonl`) took 7.989 and 18.876 ms, within 0.4%. On A100 the same two cases took 15.765 and 38.868 ms (`confirmwire-a100.jsonl`). Both repeated the full independent checks. For the single-round kernel, varying the launch from 32 to 512 threads gave at most 1.2% over 128 threads (`launchwire-h100.jsonl`, 20 calls each).

The two-round experiment (`twowire-*.jsonl`) kept the fused chunk sizing rule and varied the kernel alone. Medians of 16 calls at 65,536 devices are shown below. All tested two-round variants gave identical transmissions to the fused version across both lengths and all three batch sizes. The H100 performed best at 128 threads and the A100 at 64. The integrated implementation also adjusts automatic chunk sizing. The main results above are from a separate run with those changes enabled.

| GPU | Sites | One round (ms) | Two rounds, 128 threads (ms) | Two rounds, 64 threads (ms) |
|---|---:|---:|---:|---:|
| H100 | 100 | 7.926 | 7.193 | 7.478 |
| H100 | 300 | 18.723 | 18.217 | 19.525 |
| A100 | 100 | 15.756 | 15.152 | 14.441 |
| A100 | 300 | 38.128 | 36.302 | 34.649 |

The integrated A100 run (`finalwire-a100.jsonl`, job 24994434) took 14.415 ms and 35.263 ms for 65,536 devices at 100 and 300 sites, down from 57.620 and 159.994 ms. Both cuDSS checks covered all devices. The largest stock error across the two samples of 24 was 8.96e-10 or less. A second H100 run stopped before its first timing because the process check found other GPU users. It contributes no data.

The follow-up H100 experiments in `div2wire-h100.jsonl` and `three2wire-h100.jsonl` did not improve on the paired kernel. The benchmark-only contact solve in `orbwire-h100.jsonl` combines an 8 by 8 Gauss–Jordan solve and four two-orbital sector sums in one launch. For 512 devices at 100 and 300 sites the paired times of 1.681 and 1.710 ms fell to 0.804 and 0.844 ms. At 65,536 devices the times fell from 7.224 and 17.548 ms to 5.861 and 16.152 ms. The largest change from paired was below 7.51e-14. This fixed-layout experiment lacks a new full cuDSS audit and an external mid-run process sample. It is excluded from the paper’s peak rates.

## Disordered Majorana wires

Median milliseconds for an entire batch, with GPU-resident FP64 input and output. The three paths run on the same inputs and card, alternating forward and reverse order over 11 repetitions. All transmission sectors are included. Setup, CUDA compilation and host transfers are excluded. These ratios compare KwantGPU versions.

| GPU | Sites | Energy (meV) | Devices | Original (ms) | Four threads (ms) | Fused (ms) | Original / fused |
|---|---:|---:|---:|---:|---:|---:|---:|
| H100 | 100 | 0 | 512 | 1.676 | 1.628 | 1.626 | 1.03× |
| H100 | 100 | 0 | 8,192 | 4.931 | 2.573 | 2.015 | 2.45× |
| H100 | 100 | 0 | 32,768 | 18.387 | 9.600 | 7.159 | 2.57× |
| H100 | 300 | 0 | 512 | 2.218 | 1.631 | 1.638 | 1.35× |
| H100 | 300 | 0 | 8,192 | 14.364 | 8.128 | 6.385 | 2.25× |
| H100 | 300 | 0 | 32,768 | 46.293 | 20.813 | 12.829 | 3.61× |
| H100 | 299 | 0.13 | 512 | 2.199 | 1.632 | 1.651 | 1.33× |
| H100 | 299 | 0.13 | 8,192 | 11.392 | 5.075 | 3.278 | 3.48× |
| H100 | 299 | 0.13 | 32,768 | 44.991 | 20.376 | 12.299 | 3.66× |
| H100 | 1000 | 0.21 | 1,024 | 5.844 | 3.060 | 3.072 | 1.90× |
| H100 | 1000 | 0.21 | 8,192 | 32.798 | 13.766 | 7.658 | 4.28× |
| H100 | 1000 | 0.21 | 16,384 | 65.472 | 26.978 | 13.977 | 4.68× |
| A100 | 100 | 0 | 512 | 2.609 | 2.340 | 2.345 | 1.11× |
| A100 | 100 | 0 | 8,192 | 9.815 | 4.736 | 3.573 | 2.75× |
| A100 | 100 | 0 | 32,768 | 33.229 | 17.916 | 12.683 | 2.62× |
| A100 | 300 | 0 | 512 | 3.417 | 2.372 | 2.378 | 1.44× |
| A100 | 300 | 0 | 8,192 | 25.882 | 14.504 | 10.623 | 2.44× |
| A100 | 300 | 0 | 32,768 | 86.630 | 41.701 | 25.220 | 3.43× |
| A100 | 299 | 0.13 | 512 | 3.423 | 2.351 | 2.373 | 1.44× |
| A100 | 299 | 0.13 | 8,192 | 22.021 | 9.984 | 6.129 | 3.59× |
| A100 | 299 | 0.13 | 32,768 | 88.856 | 41.248 | 24.817 | 3.58× |
| A100 | 1000 | 0.21 | 1,024 | 11.354 | 5.244 | 3.817 | 2.98× |
| A100 | 1000 | 0.21 | 8,192 | 68.106 | 29.799 | 15.701 | 4.34× |
| A100 | 1000 | 0.21 | 16,384 | 134.868 | 58.916 | 30.651 | 4.40× |

The test compares every device with the original GPU solver. It also rebuilds the first three disorder realizations of each wire in stock Kwant 1.5.0. Each batch size takes a prefix of the same random array, so the three stock checks repeat across sizes. The largest absolute fused differences were 3.42e-10 against the original and 5.63e-12 against the sampled stock calculations. The acceptance threshold was 1e-8. The runs recorded 12 per-device retries across the reported fused checks.

The standalone checks cover general complex non-Hermitian bonds, even and odd lengths, row swaps, small, singular and nonfinite pivots, partial chunks, selected sites, noncontiguous shifts, matrix-term changes and fallback to separate assembly. For each verification and wider-device series, the only GPU process seen immediately before and after timing was the benchmark. The shared dispatcher recorded an A100 companion exiting during startup of the width test, before its timed series. Other cards on a node may still share host resources. H100 timings for the 300-site, 32,768-device case showed large outliers (12.7 to 76.7 ms fused). All 11 measurements are retained. The 299-site large batch was more stable. The retry counts matched the original in every case.

## Wider chains

Exploratory search over CUDA block sizes and two ways of indexing the pivot updates. Each row uses seven repetitions per variant with the same stock checks. The fastest of eight candidates is subject to selection bias, especially near 1×. The default wider solver is unchanged. The Aharonov–Bohm ring selected the quadtree on both cards. Its measurements are retained in the raw logs and excluded from this comparison because the tested kernel never ran.

| GPU | Device | Devices | Original (ms) | Fastest candidate | Candidate (ms) | Ratio |
|---|---|---:|---:|---|---:|---:|
| H100 | rtd | 512 | 3.861 | split-64 | 3.670 | 1.05× |
| H100 | rtd | 128 | 2.855 | split-128 | 2.816 | 1.01× |
| H100 | graphene | 512 | 6.629 | split-128 | 6.329 | 1.05× |
| H100 | graphene | 128 | 3.541 | split-128 | 3.376 | 1.05× |
| A100 | rtd | 512 | 7.049 | split-64 | 6.557 | 1.08× |
| A100 | rtd | 128 | 4.716 | split-128 | 4.528 | 1.04× |
| A100 | graphene | 512 | 13.665 | split-128 | 10.949 | 1.25× |
| A100 | graphene | 128 | 5.945 | split-128 | 5.465 | 1.09× |

`orig-N` uses the existing kernel with N threads. `split-N` separates the constant-stride right-hand side and trailing matrix updates.

## Small contact matrices

`contact-h100.jsonl` uses a separate random seed and 13 calls per variant. The dense option combines the two equal lead sectors in each product. All results agreed with the default to 1.1e-14 and the first three devices with stock Kwant to 1.3e-13. All variants had the same retry counts. The graphene batches of 2,048 and 4,096 included one and two repeated solves, respectively. The main figures keep the default contact method.

| Device | Batch | Default (ms) | Dense (ms) | Default / dense |
|---|---:|---:|---:|---:|
| Double barrier | 128 | 2.833 | 2.251 | 1.26× |
| Double barrier | 512 | 3.848 | 3.367 | 1.14× |
| Double barrier | 4,096 | 14.001 | 13.517 | 1.04× |
| Graphene | 128 | 3.507 | 2.927 | 1.20× |
| Graphene | 512 | 6.589 | 6.093 | 1.08× |
| Graphene | 4,096 | 57.791 | 57.161 | 1.01× |

## Direct disorder injection and fused contact sums

The two changes below work together. `KWANTGPU_MERGE=direct` checks the shared interior Hamiltonian once per working point. If it is exactly real, it adds scalar site disorder while reading the first level, keeps only real doubles between levels, and uses complex FP64 at the contacts. Each elimination uses partial pivoting. `KWANTGPU_CONTACT=fused` computes all sector probabilities and reflection deficits in one CUDA launch following two dense products. These optional paths leave the default solver unchanged.

The independent test used 16 synchronized calls per method in alternating order after warm-up, with the same GPU-resident input and output and automatic retries enabled. Each ratio divides the default median by the new median on the same card. The size search and the independent test used different cards and random seeds. The H100 and A100 each ran the same disorder arrays. The archived files are `wideaudit-h100.jsonl` (job 24994394) and `wideaudit-a100.jsonl` (job 24994442). All process checks immediately before and after the timed loops saw only the benchmark. The dispatcher reported no companion logs but did not take independent samples during these two short runs. These checks cannot establish continuous exclusivity.

| GPU | Device | Copies | Default (ms) | Direct + fused (ms) | Gain | Retries per call |
|---|---|---:|---:|---:|---:|---:|
| H100 | Graphene | 128 | 3.540 | 1.904 | 1.86× | 0 |
| H100 | Graphene | 512 | 6.626 | 3.279 | 2.02× | 0 |
| H100 | Graphene | 2,048 | 19.063 | 8.885 | 2.15× | 0 |
| H100 | Graphene | 4,096 | 58.018 | 38.099 | 1.52× | 1 |
| H100 | Double barrier | 128 | 2.863 | 1.726 | 1.66× | 0 |
| H100 | Double barrier | 512 | 3.914 | 2.316 | 1.69× | 0 |
| H100 | Double barrier | 2,048 | 8.263 | 5.160 | 1.60× | 0 |
| H100 | Double barrier | 4,096 | 14.030 | 9.001 | 1.56× | 0 |
| A100 | Graphene | 128 | 6.745 | 3.443 | 1.96× | 0 |
| A100 | Graphene | 512 | 14.497 | 6.459 | 2.24× | 0 |
| A100 | Graphene | 2,048 | 38.013 | 15.675 | 2.42× | 0 |
| A100 | Graphene | 4,096 | 113.255 | 69.463 | 1.63× | 1 |
| A100 | Double barrier | 128 | 4.914 | 2.765 | 1.78× | 0 |
| A100 | Double barrier | 512 | 7.564 | 4.329 | 1.75× | 0 |
| A100 | Double barrier | 2,048 | 15.453 | 8.844 | 1.75× | 0 |
| A100 | Double barrier | 4,096 | 26.585 | 15.687 | 1.69× | 0 |

The first 128, 512 and 2,048 copies are prefixes of the 4,096-copy input. For each device on each GPU, a second elimination from the two leads checked all 4,096 results. Stock Kwant checked the eight largest disagreements and 16 random rows. The maximum absolute error against stock was below 3.1e-11 for graphene and 1.8e-12 for the double barrier. The maximum difference from the default solver was below 9.1e-11. At 4,096 graphene copies both methods retried one device on each GPU by eliminating from the leads. The 2,048-copy batches had none. The retry contributes to the sharp increase in time between these sizes.

The pilot (`directchain-*.jsonl`, seed 129082) tested 64, 128 and 256 threads per CUDA block. The selected launch uses 64 for the double barrier (width 16) and 128 for graphene (width 20). The H100 dispatcher sampled only the benchmark on job 24994324. The A100 pilot lacked an independent mid-run sample. The earlier `realchain-*.jsonl` prototype tested for imaginary entries after assembling the entire batch, which was slower than the original method. That variant stays in the benchmark only. `contactrep-*.jsonl` replicates the dense-only experiment with seed 814207. `checks-h100.jsonl` covers general matrix entries, row swaps, rejected pivots, padding, odd lengths, partial chunks, changing inputs and fallback to complex arithmetic.

For graphene the extra retry experiment (`gretry-h100.jsonl`) tested two shifted eliminations before the usual lead-inward retry. The 2,048-copy time dropped from 29.32 to 12.20 ms for seed 814207. Six of the nine comparisons instead took longer because at least one shifted check failed and the original retry was still needed. The solver keeps its usual retry order.

## Two and four contact sectors

For batches of 32 devices the change to the contact calculation alone is enough to reduce total time. The following are the medians of 16 warm calls with the default chain solver and `KWANTGPU_CONTACT=fused` on the same GPU. The tests in `smallaudit-*.jsonl` used different disorder from the search in `sectors2-*.jsonl`. The check compared each full batch with cuDSS. Stock Kwant checked the eight largest disagreements and 16 random devices, with some overlap. All timings include the usual correctness checks and no device needed a retry.

| GPU | Device | Sectors | Default (ms) | Fused (ms) | Gain | Distinct stock checks | Max stock error |
|---|---|---:|---:|---:|---:|---:|---:|
| H100 | Rashba strip | 4 | 8.849 | 5.681 | 1.56× | 20 | 6.7e-11 |
| H100 | Planar Josephson junction | 4 | 11.266 | 8.045 | 1.40× | 21 | 5.09e-12 |
| H100 | Aharonov–Bohm ring | 2 | 2.189 | 1.936 | 1.13× | 20 | 1.53e-13 |
| A100 | Rashba strip | 4 | 16.509 | 10.609 | 1.56× | 20 | 8.86e-11 |
| A100 | Planar Josephson junction | 4 | 18.516 | 12.483 | 1.48× | 21 | 4.62e-12 |
| A100 | Aharonov–Bohm ring | 2 | 3.576 | 3.146 | 1.14× | 21 | 1.1e-13 |

At 128 and 256 devices all three geometries used a prepared quadtree that bypasses this kernel. The Hall bar and quantum point contact bypassed it at all three tested sizes. The raw files retain these negative controls. Earlier sector tests stopped because the benchmark interpreted the contact option as a request for a four-orbital wire kernel. The corrected benchmark only checks that dispatch on the wire.

## Prepared quadtree

The first test (`treesizes-*.jsonl`) varied the maximum number of orbitals in a tile from 12 to 64 for 128 copies. Each setting used its own prepared Scan, 12 timed calls in rotated order and the same disorder. For the planar Josephson junction, increasing the limit from 24 to 64 removed two levels of the tree. The H100 median fell from 14.862 to 13.632 ms and the A100 median from 26.789 to 24.559 ms. In the quantum point contact the same change increased the medians from 15.881 to 24.434 ms and from 27.695 to 42.559 ms. The best setting for the Hall bar and quantum point contact was within 2% of the default. The large apparent improvement for the H100 ring did not repeat. The default sizes are unchanged.

The H100 confirmation (`leafcheck-h100.jsonl`, seed 319253) used the public `KWANTGPU_TREE_LEAF=64` setting and new disorder. The test switched a single Scan from 24 to 64 and back to 24 to check that each change rebuilt its tree. Timing used two warmed Scans and 16 alternating calls per setting. The default median of 14.815 ms fell to 13.578 ms (1.09×) for 128 junctions. No retries were needed. The largest absolute difference was below 6.4e-12 for all 128 comparisons to cuDSS and for 23 distinct checks in stock Kwant.

The exploratory H100 run in `crosstree-h100.jsonl` forced a prepared tree at 32, 64, 128, 256 and 512 copies. It used a 64-orbital limit for the junction and 48 for the Rashba strip and ring. The comparison used the normal solver selection with fused contact sums enabled. At 32 and 64 copies, the tree was 1.20–1.25× faster for the junction and 1.23–1.28× faster for the strip. At 512 junctions it took 44.08 ms compared with 37.29 ms for the normal selection. The ring showed no consistent gain. These trials used temporary overrides inside the benchmark, including the cost of overriding the route in the timed call. Each 512-copy result was checked in cuDSS, with 22 to 24 checks per geometry in stock Kwant.

### Switching to the quadtree at smaller batches

The confirmation in `earlycheck-*.jsonl` used a new seed (191232) and different GPUs from the tile search. We timed the default, the default with fused contacts, and the prepared quadtree on the same input, reversing the order on alternate calls. Each entry is the median of 16 synchronized calls after setup. The gain divides the default time by the tree time. The tree uses `KWANTGPU_EARLY_TREE=1` together with `KWANTGPU_TREE_LEAF=64` for the planar Josephson junction and `KWANTGPU_TREE_LEAF=48` for the Rashba strip. It bypasses the separate fused contact kernel.

| GPU | Device | Copies | Default (ms) | Fused contacts (ms) | Tree (ms) | Gain | Distinct stock checks |
|---|---|---:|---:|---:|---:|---:|---:|
| H100 | Planar Josephson junction | 32 | 11.323 | 8.123 | 6.804 | 1.66× | 20 |
| H100 | Planar Josephson junction | 64 | 14.571 | 11.405 | 9.045 | 1.61× | 21 |
| H100 | Rashba strip | 32 | 8.898 | 5.725 | 4.693 | 1.90× | 19 |
| H100 | Rashba strip | 64 | 10.984 | 7.691 | 6.036 | 1.82× | 23 |
| A100 | Planar Josephson junction | 32 | 18.792 | 12.576 | 10.506 | 1.79× | 20 |
| A100 | Planar Josephson junction | 64 | 25.309 | 19.145 | 15.163 | 1.67× | 20 |
| A100 | Rashba strip | 32 | 15.670 | 10.279 | 8.305 | 1.89× | 19 |
| A100 | Rashba strip | 64 | 18.980 | 12.799 | 9.778 | 1.94× | 23 |

The 32-copy batch is a prefix of the 64-copy batch. Both sizes were checked separately. Across all eight cases the absolute difference was below 6.2e-12 for every device compared with cuDSS and below 5.7e-12 for the stock Kwant checks. No retries were needed. The checks just before and after each timed loop saw only the benchmark process. They do not establish continuous exclusive use.

## Reproduction

On an otherwise idle card with Kwant, CuPy and the repository installed, run the following commands from the repository root.

```bash
export KWANTGPU_BACKEND=cuda OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset KWANTGPU_TREE_LEAF KWANTGPU_EARLY_TREE KWANTGPU_CONTACT KWANTGPU_MERGE TRIAL_SEED
python -m benchmarks.chain_trials
python -m benchmarks.chain_width_trials
python -m benchmarks.paper_wire_fused
python -m benchmarks.wire_launch_trials
python -m benchmarks.wire_two_rounds
WIRE_VARIANT=paired python -m benchmarks.paper_wire_fused
python -m benchmarks.paper_wire_matched
python -m benchmarks.chain_contact_trials
TRIAL_SEED=814207 python -m benchmarks.chain_contact_trials
python -m benchmarks.check_contacts
python -m benchmarks.real_chain_trials
python -m benchmarks.direct_chain_trials
python -m benchmarks.graphene_retries
DEVICES='rashba_spin hall6 ab_ring planar_jj qpc' python -m benchmarks.contact_sectors
AUDIT_CASES='graphene:fused+direct:128,512,2048,4096 rtd:fused+direct:128,512,2048,4096' python -m benchmarks.contact_audit
AUDIT_CASES='rashba_spin:fused:32 planar_jj:fused:32 ab_ring:fused:32' python -m benchmarks.contact_audit
python -m benchmarks.tree_sizes
python -m benchmarks.tree_crossover
python -m benchmarks.tree_leaf_check
TRIAL_SEED=191232 AUDIT_CASES='planar_jj:early-64:32 planar_jj:early-64:64 rashba_spin:early-48:32 rashba_spin:early-48:64' python -m benchmarks.contact_audit
```

The paper rerun requires cuDSS and reads the archived reference transmissions and random generator states in `wire-inputs.json`. Each JSONL file contains the GPU, source identifier, timing samples and error checks. The revision field gives the Git baseline plus the staged trial identifier and archive digest. The tables above use the final verification, paper rerun and wider-device measurements. The profile files retain the initial baseline measurements. Earlier wire trials and two exploratory runs that ended in a CuPy assertion API error are excluded. The final validation uses NumPy on the returned arrays for the nonfinite-value assertion.
