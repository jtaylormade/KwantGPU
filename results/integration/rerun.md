# Reproducing the comparisons

## Paper workloads

The two GPU jobs use solver commit `9e4297fe695b6595deff797984fd15641cd5499a`.
The solver files in published commit `5c437351e3091fd6b2c5bee919ccc91aa9d6c7d4`
are identical. The benchmark drivers are separate. The staging command
extracts the solver from Git objects, takes current benchmark drivers
and copies only the JSON inputs from `results/paper-h100-final` and
`results/quadtree-h100`. The driver rejects a different solver hash,
a mismatched import path, a GPU of the wrong type or an output folder
from another revision. Each invocation logs the SHA-256 of every driver
and solver module, the job ID, package path, GPU and CPU.

From the repository root, prepare a new directory for transfer.

```bash
HASH=9e4297fe695b6595deff797984fd15641cd5499a
python3 -B benchmarks/paper_v2_stage.py "$HASH" .local/release
```

Transfer the contents of `.local/release/`, including hidden files, into
a fresh directory immediately below the cluster environment's `$D`.
The submitted jobs used `$D/paper-v2-9e4297fe-20261224`. From that
directory on the login node, the exact submission commands are

```bash
sbatch --parsable benchmarks/paper_v2_h100.sh 9e4297fe695b6595deff797984fd15641cd5499a
sbatch --parsable benchmarks/paper_v2_a100.sh 9e4297fe695b6595deff797984fd15641cd5499a
```

Each allocation has a one-hour limit, eight CPU cores, 64 GiB of host
memory and a full GPU. Initial estimates were 35–55 minutes on H100
(84–132 SU) and 55–85 minutes on A100 (44–68 SU) including an allowance
for a second allocation. These are planning estimates. The original
estimates included more FP32 workloads than the final specification.
The script never resubmits itself. Re-running the same command in the
same directory resumes completed stages and completed disorder devices.
The two jobs have independent cache and output directories.

The driver uses the common archived single-core Xeon Platinum 8468 times
in both speedup denominators. It separately re-evaluates the nine clean
sweeps in stock Kwant, records the node's median for the first disordered
devices, and probes the cubes. The historical size-scaling guard above
3,000 sites applies only to the four-orbital 3D Majorana model. The
separate scalar cubes run through 32³. The two disorder studies double
the batch from the smaller of the nominal size and 512 to at most 65,536.
They stop after two consecutive increases below 5% in FP64 device
throughput, after reaching 512. A completed end point is not necessarily
the fastest measured point. Each paper batch, 512 and the final batch
have a second-order comparison over all devices plus stock checks on
the eight largest disagreements, 16 random samples and every disagreement
above 1e−8 or nonfinite result.

The full sweep and disorder runs, 21 size-scaling entries including three
cost guards, four batch-scaling targets, 524,288 Majorana points and the
strip and cube comparisons use FP64. The randomized 10,000-point validation
uses both FP64 and FP32 and checks 90 full scattering matrices in FP64.
The H100 alone repeats the checked FP32 24³–32³ cube test. The unchecked
historical experiment remains in the earlier archive. The mixed-precision
table concerns the L4 and T4. An optional mixed control runs on the nine
devices only if enough allocation time remains. Unrequested FP32 times
are absent or null. The old archives remain unchanged.

Peak memory is the maximum sampled device-wide usage every 20 ms per
benchmark invocation, including setup. Nested records from a single
invocation share that estimate. Short transients can go unobserved.
The sampler adds a host thread. `chunk_budget` gives the solver policy
where the solver does not publish an exact `chunk_bytes` value.
The driver checks stock errors against 1e−8 for selected FP64 and mixed
results. Randomized FP32 validation uses 1e−3.

## Development work

The synchronized controls used CuPy 13.6 and Kwant 1.5. Each device
gets one fixed scalar energy and parameter set and deterministic onsite
shifts. CuPy arrays enter and leave the timed API. Forced cuDSS internally
stages the CSR assembly and results through host memory. The graph pool
cap includes intermediates. Scan's byte cap applies to formed blocks.
The comparisons include normal checks, output ownership and synchronization
for the selected route. Each median usually covers three repetitions after
one warm call. Small comparisons below B=64 use eleven repetitions.
Repeated B=1 and B=2 calls cover all three stock references. Ordinary
sweeps alternate old and new for eleven measured pairs. Graph-only
ablation tests compare identical arithmetic before and after capture.
The experimental BdG graph control now forms orbital shifts on the replay
stream. Historical screenings formed them on the producer stream and
checked the answers against the stock samples. The ordinary path uses a
single stream throughout.

On a dedicated CUDA worker, from the source root with the package first
on `PYTHONPATH`, the component commands are

```bash
export KWANTGPU_BACKEND=cuda OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.integration refs
python -m benchmarks.integration screen --endpoints --out screen.jsonl
python -m benchmarks.integration compare --endpoints --only old new matched matched10 prepared old8 new8 --out compare.jsonl
python -m benchmarks.integration_profile
python -m benchmarks.integration_blocks
python -m benchmarks.integration_widths
python -m benchmarks.integration_contact
python -m benchmarks.integration_sweeps
python -m benchmarks.integration_check
python -m benchmarks.integration_check --names wire100 film_wide strip10 strip30 strip100 cube12 cube16 cube20
```

`benchmarks/integration_h100.sh` provides individual Slurm entry points.
The A6000 runs used short, exclusive `flock /tmp/kwantgpu-gpu.lock`
sections after checking GPU usage. The temporary A6000 tree was removed
after checking the SHA-256 of all copied logs and unlinking both environment
symlinks. H100 endpoints for the nine devices come from the original
batch-saturation measurements. For strips and cubes the old-throughput
search stopped on two gains below 5%, a 1.5 s call, or 32 times the
initial size. This hit the time limit on the largest strip and the two
largest cubes. A6000 screenings used nominal sizes and 512 for the nine,
with dedicated larger checks on selected cases. There was no complete
A6000 saturation search.

`python3 -B benchmarks/integration_report.py` regenerates all five tables
from the archived JSONL, preferring later matched and corrected trials.
The logs retain development failures. Early clean quadtree controls failed
on an unset delta map. Corrected timings replace them. Graph chain setup
was unsupported on the largest strip and the two largest cubes. An early
graphene block-control run failed its LU check and the dissipative wire
could not use the two-ended fold. Neither failed case is used as a
selected timing. Earlier drafts of the numerical guard and retry
strategy remain in the raw logs for provenance.

### Tests and usage

Both GPU suites gave 954 passes and 74 skips. Matching the skip positions
in each test run to the complete 1,028-test collection gave these counts.

| Missing optional dependency | Skips |
| --- | ---: |
| libaffine_rust.so | 56 |
| pymetis, six fronts and four order tests | 10 |
| libcpu_schur.so | 4 |
| onsite_kernel | 2 |
| affine_kernel | 1 |
| wire_lapack | 1 |

A6000 ran two groups (411 and 543 passes) and the final 77 targeted tests
afterwards. H100 ran the full suite on the final solver. The earlier
two H100 failures were the MUMPS CPU and GPU flag tests with an absent
or ABI-incompatible bridge. Building that bridge on the compute node
against the local sequential MUMPS library resolved those tests. The
GPU flag test does not establish MUMPS offload. Local CPU tests yielded
535 passes and 433 skips after excluding `test_mixed_fp64.py`, which
imports a benchmark that requires CuPy at collection.

| Job | GPU | Seconds | Purpose | Status |
| --- | --- | ---: | --- | --- |
| 24957668 | H100 | 415 | baseline tests | two bridge failures |
| 24957685 | H100 | 87 | screening pilot | complete |
| 24957689 | H100 | 1,259 | extended screening | complete |
| 24957711 | A100 | 464 | crossover, routing and setup | complete |
| 24957752 | H100 | 560 | block controls | complete |
| 24957791 | H100 | 164 | initial audits | complete |
| 24957795 | H100 | 802 | comparison, profile and widths | complete |
| 24957815 | H100 | 497 | checks, widths and tests | two bridge failures |
| 24957873 | H100 | 329 | large strip and cube audits | complete |
| 24957900 | H100 | 164 | paired 8 GiB controls and tests | complete |
| 24957918 | H100 | 38 | contact and guard costs | complete |
| 24957924 | H100 | 274 | full suite and remaining audits | complete |
| 24957938 | H100 | 23 | ordinary clean sweeps | complete |

The 4,612 H100 seconds cost 184.48 SU at 144 per hour. The A100 cost
6.19 SU at 48 per hour. These totals include failed development jobs
and exclude the paper reruns and independent kernel campaign.

### Library references

- [CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) and [CuPy stream capture](https://docs.cupy.dev/en/stable/reference/generated/cupy.cuda.Stream.html) describe capture restrictions, stream ordering and replay.
- [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html) documents the batched LU status arrays, pivots and stream binding.
- [cuDSS types](https://docs.nvidia.com/cuda/cudss/latest/types.html), [functions](https://docs.nvidia.com/cuda/cudss/latest/functions.html) and [general guidance](https://docs.nvidia.com/cuda/cudss/latest/general.html) describe factorization, numerical diagnostics, data types and batch support.
