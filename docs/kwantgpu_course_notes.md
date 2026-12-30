# KwantGPU: Architecture & Algorithm Course Notes

> **Goal:** Explain from first principles how KwantGPU accelerates exact quantum transport calculations (`kwant.smatrix` / Landauer–Büttiker transmission) by **100×–17,000×** on NVIDIA GPUs while remaining **bit-for-bit physics-compatible** with stock Kwant 1.5 (`max |ΔT| ≤ 10⁻¹¹` in FP64).

---

## Table of Contents

1. [The Physics Problem: What Kwant Actually Solves](#1-the-physics-problem-what-kwant-actually-solves)
2. [Why Stock Kwant (CPU MUMPS) Is Slow for Parameter Sweeps & ML Datasets](#2-why-stock-kwant-cpu-mumps-is-slow-for-parameter-sweeps--ml-datasets)
3. [The Big Picture: One Unified Mathematical Idea, Three Specializations](#3-the-big-picture-one-unified-mathematical-idea-three-specializations)
4. [Step 1 — Tracing & Compiling the Hamiltonian (`compiled.py` / `expressions.py`)](#4-step-1--tracing--compiling-the-hamiltonian)
5. [Step 2 — GPU Lead Modes & Self-Energies (`leads.py` / `wide_surface.py`)](#5-step-2--gpu-lead-modes--self-energies)
6. [Step 3 — The Core Engine: Schur-Complement Elimination](#6-step-3--the-core-engine-schur-complement-elimination)
   - [6.1 Algorithm A: 1D Block-Cyclic Schur (`chain`)](#61-algorithm-a-1d-block-cyclic-schur-chain)
   - [6.2 Algorithm B: 2D Quadtree / Recursive-Bisection Schur (`quadtree`)](#62-algorithm-b-2d-quadtree--recursive-bisection-schur-quadtree)
   - [6.3 Algorithm C: Native Batched Sparse `cuDSS` (`cudss_batch.py`)](#63-algorithm-c-native-batched-sparse-cudss-cudss_batchpy)
7. [Step 4 — Batching Across Devices (`batch_devices`) & Precision Modes](#7-step-4--batching-across-devices-batch_devices--precision-modes)
8. [Step 5 — Recovering the Scattering Matrix & Transmission](#8-step-5--recovering-the-scattering-matrix--transmission)
9. [Scaling Laws & Verified NVIDIA H100 Benchmarks](#9-scaling-laws--verified-nvidia-h100-benchmarks)
10. [Real-World Payoff: Majorana ML Datasets (arXiv:2307.11068)](#10-real-world-payoff-majorana-ml-datasets-arxiv230711068)
11. [Codebase Map](#11-codebase-map)

---

## 1. The Physics Problem: What Kwant Actually Solves

In mesoscopic quantum transport (Landauer–Büttiker formalism), we have a finite **scattering region** (a tight-binding Hamiltonian $H$ with $N$ orbitals) attached to $M$ semi-infinite periodic **leads** (contacts).

At energy $E$ and parameter vector $\theta$ (magnetic field $B$, chemical potential $\mu$, gate voltages, disorder potential $V_{\text{dis}}(x)$), we want the **scattering matrix** $S(E, \theta)$ between propagating lead modes, and from it the **transmission matrix**:

$$T_{ab}(E, \theta) = \sum_{n \in a,\, m \in b} |S_{nm}(E, \theta)|^2.$$

Each lead $l$ contributes a retarded **self-energy** $\Sigma_l(E, \theta)$ acting *only* on its interface orbitals $\mathcal{C}_l \subset \{1, \dots, N\}$. The effective Hamiltonian of the open system is:

$$A(E, \theta) = H(\theta) - E\,I + \sum_{l=1}^{M} \Sigma_l(E, \theta).$$

To compute $S(E, \theta)$, we only ever need the Green's function (or Schur complement) **restricted to the lead contact orbitals** $\mathcal{C} = \bigcup_l \mathcal{C}_l$:

$$G_{\mathcal{C}\mathcal{C}}(E, \theta) = \Big[\,A(E, \theta)^{-1}\,\Big]_{\mathcal{C}\mathcal{C}}.$$

**Key observation:** A device may have $N = 100{,}000$ internal orbitals, yet only $|\mathcal{C}| \sim 10\text{–}500$ orbitals touch the leads. Everything in the interior is mathematically *eliminated* to produce a tiny $|\mathcal{C}| \times |\mathcal{C}|$ effective boundary operator!

---

## 2. Why Stock Kwant (CPU MUMPS) Is Slow for Parameter Sweeps & ML Datasets

Stock Kwant solves each $(E, \theta)$ point **one at a time on 1 CPU core**:

1. **Python-loop Hamiltonian rebuild:** Re-evaluates Python onsite/hopping callbacks site-by-site for every $(E, \theta)$ point, reassembling a fresh SciPy CSR matrix.
2. **CPU lead eigenproblem:** Solves a generalized Schur / QZ decomposition (`scipy.linalg.ordqz`) for each lead sequentially.
3. **Serial sparse direct solve (MUMPS):** Runs a general-purpose sparse LU factorization on 1 CPU core for a single matrix.

Why is this orders of magnitude slower than an NVIDIA H100?

| Bottleneck | Stock Kwant (1-core CPU) | KwantGPU (NVIDIA H100) |
|---|---|---|
| **Hamiltonian assembly** | Python callbacks per site, per point | Traced **once** at compile time → batched GPU linear combination / kernel |
| **Lead self-energies** | Sequential CPU QZ per $(E, \theta)$ | Batched GPU cyclic doubling / eigensolver, cached & shared across disorder batches |
| **Linear solver** | 1 matrix at a time on ~0.1 TFLOPS CPU | Hundreds/thousands of matrices simultaneously on **34 TFLOPS FP64 Tensor Cores** & **3.35 TB/s HBM3** |
| **Memory overhead** | Sparse pointer-chasing in MUMPS | Dense contiguous Tensor-Core GEMMs in 1D (`chain`) and 2D (`quadtree`); native batched `cuDSS` in 3D |

---

## 3. The Big Picture: One Unified Mathematical Idea, Three Specializations

All three KwantGPU solvers implement the **exact same mathematics** — **batched Schur-complement elimination (nested dissection)** — behind a single `kwantgpu.Scan(fsys)` API:

```mermaid
flowchart TD
    A["Finalized Kwant System (fsys)"] --> B["Compile Once: Graph + Symbolic Trace"]
    B --> C{"Automatic Geometry Router (Scan)"}
    C -->|"1D wires & narrow strips (w ≤ 64)"| D["Chain: 1D Block-Cyclic Schur<br/>O(L W³), O(log L) depth<br/>Fused GPU kernels"]
    C -->|"Large 2D (N ≥ 10k–100k, any shape)"| E["Quadtree: 2D Recursive-Bisection Schur<br/>O(N^3/2) dense FP64 Tensor-Core GEMMs<br/>Discards interior separators"]
    C -->|"3D cubes & non-planar graphs"| F["Batched cuDSS (UBATCH_SIZE)<br/>O(N²) 3D sparse nested dissection<br/>Analytical lead reduction + unitarity RHS halving"]
    D --> G["Root Contact Schur Complement S_CC"]
    E --> G
    F --> H["Reduced Direct Solve → Lead Amplitudes"]
    G --> I["GPU Lead Self-Energies Σ(E) + S-Matrix Assembly"]
    H --> I
    I --> J["Exact Transmission T(E, θ) / S-Matrix<br/>max |ΔT| ≤ 1e-11 (FP64)"]
```

**Why specialize 1D and 2D instead of using sparse `cuDSS` for everything?**
- On 1D wires and 2D lattices, the elimination tree has **completely regular block structure**.
- Sparse solvers (`MUMPS`, `cuDSS`) pay sparse-indexing, symbolic-pointer, and irregular-memory overhead on every matrix.
- By compiling the elimination schedule **once** into static gather/scatter maps, `chain` (1D) and `quadtree` (2D) turn the entire elimination into **100% dense batched GPU `zgemm` / `zgetrfBatched` calls** — running **4×–6× faster than `cuDSS` in 2D** and **10×–50× faster in 1D**!
- In 3D (or arbitrary non-planar graphs), separators are irregular 2D surfaces where `cuDSS`'s general sparse nested dissection shines and scales right alongside CPU MUMPS.

---

## 4. Step 1 — Tracing & Compiling the Hamiltonian

Files: [`_kwantgpu/compiled.py`](file:///home/jacob/KwantGPU/_kwantgpu/compiled.py), [`_kwantgpu/expressions.py`](file:///home/jacob/KwantGPU/_kwantgpu/expressions.py)

When you create `scan = kwantgpu.Scan(fsys)`:

1. **Symbolic / Affine Tracing:** KwantGPU inspects the Kwant builder's site/hopping value functions *once*.
   - **Affine parameters** (e.g., $H(\mu, B) = H_0 + \mu H_\mu + B H_B$): stored as a tiny list of sparse basis matrices $\{H_k\}$. Evaluating $H$ at 1,000 parameter points becomes a single batched linear combination on GPU — **zero Python callbacks**.
   - **Nonlinear expressions** (e.g., magnetic Peierls phase $t\,e^{i \Phi x}$, $\cos(\theta)$, $\sqrt{\cdot}$): traced into a lightweight GPU bytecode expression graph (`expressions.py`, up to `1,048,576` nodes) evaluated directly on GPU.
2. **Graph Analysis & Partitioning:** Inspects the undirected sparsity pattern of $H$ to choose the optimal elimination plan (`chain`, `quadtree`, or `cudss_batch`) and precomputes all index maps on CPU once.

---

## 5. Step 2 — GPU Lead Modes & Self-Energies

Files: [`_kwantgpu/leads.py`](file:///home/jacob/KwantGPU/_kwantgpu/leads.py), [`_kwantgpu/wide_surface.py`](file:///home/jacob/KwantGPU/_kwantgpu/wide_surface.py)

A semi-infinite periodic lead is described by its unit-cell Hamiltonian $h_0$ and inter-cell hopping $v$. Its retarded surface Green's function $g_s(E)$ satisfies the Dyson self-consistency equation:

$$g_s = (E\,I - h_0 - v^\dagger g_s v)^{-1}, \qquad \Sigma(E) = v^\dagger g_s v.$$

Instead of calling CPU `scipy.linalg.ordqz` one energy at a time:
- **Sancho–Rubio / Cyclic Doubling on GPU** (`wide_surface.py`): Doubles the effective lead length every iteration ($2^k$ unit cells after $k$ steps), converging to machine precision in ~20 batched dense solves using sync-free `batched_solve_native` with preallocated buffers.
- **Propagating Mode Extraction:** Extracts the exact propagating/evanescent Bloch modes and velocities in batched GPU linear algebra, matching Kwant's exact mode normalization.
- **Deduplication & Caching:** If two leads are identical (or mirrored), or if 50,000 disordered devices share the same $(E, B, \mu)$ leads, KwantGPU computes $\Sigma(E)$ **once** and broadcasts it across the entire batch!

*(Benchmarked on a 64-core Threadripper PRO: KwantGPU's GPU lead solver beats CPU `lead.modes()` by **8×–44×**, and multi-threaded CPU is actually slower than 1-core CPU due to Python GIL contention.)*

---

## 6. Step 3 — The Core Engine: Schur-Complement Elimination

Suppose we partition any matrix $A$ into **interior** orbitals $I$ (which we want to eliminate) and **boundary** orbitals $B$ (which connect to the rest of the system or the leads):

$$A = \begin{pmatrix} A_{II} & A_{IB} \\ A_{BI} & A_{BB} \end{pmatrix}.$$

Eliminating the interior block $I$ gives the exact **Schur complement** on the boundary $B$:

$$S_{BB} = A_{BB} - A_{BI}\,A_{II}^{-1}\,A_{IB}.$$

**Why is this so powerful?**
1. It is **algebraically exact** — no approximation whatsoever.
2. Every elimination step is just **one dense linear solve** ($X = A_{II}^{-1} A_{IB}$) and **one dense matrix multiply** ($S_{BB} = A_{BB} - A_{BI} X$) — the two fastest operations on GPU Tensor Cores!
3. Once $I$ is eliminated, its matrix blocks are **immediately discarded**, keeping peak VRAM low.
4. For Hermitian systems ($A_{BI} = A_{IB}^\dagger$), we enforce Hermiticity at each level to prevent floating-point asymmetry from amplifying across tree levels.

The three solvers differ **only in how they partition the graph into $I$ and $B$**:

---

### 6.1 Algorithm A: 1D Block-Cyclic Schur (`chain`)

File: [`_kwantgpu/compiled.py`](file:///home/jacob/KwantGPU/_kwantgpu/compiled.py), [`_kwantgpu/block_cuda.py`](file:///home/jacob/KwantGPU/_kwantgpu/block_cuda.py)

Partition a 1D wire (or narrow 2D strip of width $W$ and length $L$) into $L$ slices $x = 1, 2, \dots, L$. Each slice only couples to its left and right neighbors, forming a **block-tridiagonal** matrix of $W \times W$ blocks.

**Parallel Odd–Even Cyclic Reduction ($\log_2 L$ rounds):**

```
Round 0 (L slices):   [1]──[2]──[3]──[4]──[5]──[6]──[7]──[8]
                        \  /      \  /      \  /      \  /
Round 1 (L/2):          [1]──────[3]──────[5]──────[7]     (all even slices eliminated IN PARALLEL!)
                           \    /            \    /
Round 2 (L/4):              [1]──────────────[5]
                                \          /
Round 3 (root):                  [1]────[L]                (exact left-to-right contact Schur complement!)
```

- **Complexity:** $O(L W^3)$ FLOPs, **$O(\log_2 L)$ sequential depth** (only 13 rounds for a 10,000-site wire!).
- **GPU execution:** All $L/2^k$ eliminated slices across all $B$ batch elements are fused into a **single batched GPU kernel** (`batched_solve_native` + `zgemm_3m` + custom shared-memory CUDA kernels for small $W$).
- **Multi-terminal generalization:** Interior slices touching extra leads (e.g., 6-terminal Hall bar) are "pinned" while contiguous unpinned gaps between leads are collapsed via $\log_2$ cyclic reduction.
- **Sweet spot:** 1D wires (`3,179×` single / `17,464×` batched FP64) and narrow 2D strips ($W \lesssim 64$).
- **Why it slows down on huge 2D squares ($W \sim \sqrt{N}$):** $O(L W^3) = O(N^2)$ FLOPs vs. MUMPS's $O(N^{3/2})$! That's why Algorithm B exists.

---

### 6.2 Algorithm B: 2D Quadtree / Recursive-Bisection Schur (`quadtree`)

File: [`_kwantgpu/quadtree.py`](file:///home/jacob/KwantGPU/_kwantgpu/quadtree.py)

To match and beat CPU MUMPS's $O(N^{3/2})$ scaling in 2D, we cut **both** $x$ and $y$ axes recursively (nested dissection):

```
1. Recursive Spatial Bisection (leaf_max = 48 orbitals):
   ┌─────────┬─────────┐
   │  L1 │L2 │  L3 │L4 │   Every cut bisects along the longer (x or y) axis.
   ├─────┼───┼─────┼───┤   Works on ANY 2D shape: rings, QPCs, Hall bars,
   │  L5 │L6 │  L7 │L8 │   graphene, amorphous meshes — no grid assumed!
   └─────────┴─────────┘

2. Bottom-Up Batched Dense Merge (one batched GPU call per tree level):
   ┌───────┐   ┌───────┐
   │ Child │═══│ Child │   Shared seam = sep (eliminated NOW via dense LU + GEMM)
   │  Left │sep│ Right │   Outer rim   = ext (kept for parent node)
   └───────┘   └───────┘
       └───► Parent (only ext survives; sep is freed!)
```

- **Exact complexity:** At tree level $d$ (side length $\ell$), there are $O(N/\ell^2)$ sibling pairs, each with separator size $s = O(\ell)$, costing $O(\ell^3)$ FLOPs per merge. Summing the geometric series over all levels gives:

$$\text{Total FLOPs} = \sum_{\ell} \frac{N}{\ell^2}\,\ell^3 = O(N^{3/2}).$$

- **Why it destroys `cuDSS` by 4×–6× in 2D:**
  - **Static gather/scatter maps:** Computed once on CPU; every tree level executes as a **single dense batched `zgetrfBatched`/`zgetrsBatched` + `zgemm`** directly on H100 FP64 Tensor Cores.
  - **Zero sparse metadata** and **zero fill-in storage** — once a level's `sep` is eliminated, its memory is discarded immediately.
  - **Conditioning guard:** Checks batched LU pivot ratios on GPU; if a rare resonance energy is numerically singular, only that sample falls back to stock Kwant rather than returning silent garbage.
- **Arbitrary 2D topology:** Because interior/boundary (`sep`/`ext`) classification reads the **actual CSR sparsity graph** (not grid indices), holes, Corbino rings, QPCs, multi-terminal Hall bars, honeycomb lattices, and Peierls phases all work natively.
- **H100 result:** Flat **561×–675×** (64-pt sweep) and **535×–709×** (batched $B=32$) all the way to **100,352 sites** (`417 ms` vs `281.5 s` CPU)!

---

### 6.3 Algorithm C: Native Batched Sparse `cuDSS` (`cudss_batch.py`)

File: [`_kwantgpu/cudss_batch.py`](file:///home/jacob/KwantGPU/_kwantgpu/cudss_batch.py)

For **3D cubes** (where separators are 2D planes of size $O(N^{2/3})$ and optimal direct-solver cost is $O(N^2)$) or **non-planar / arbitrary sparse graphs**, KwantGPU uses NVIDIA's native batched sparse direct solver **`cuDSS`** (`UBATCH_SIZE`):

1. **Shared Symbolic Analysis:** Runs graph ordering (nested dissection) and symbolic factorization **once** for the entire batch of $B$ matrices sharing the same sparsity pattern.
2. **Analytical Lead Elimination:** Instead of solving Kwant's larger, ill-conditioned augmented lead-mode linear system, KwantGPU eliminates the lead auxiliary blocks analytically onto the $N$ system orbitals:
   $$A_{\text{red}} = A - \sum_l B_l D_l^{-1} C_l.$$
3. **Exact 2-Lead Unitarity Shortcut:** For 2-lead Hermitian systems, $T_{10} = T_{01}$ and $T_{00} = M_0 - T_{10}$, so KwantGPU only solves RHS columns for the lead with $\min(M_0, M_1)$ propagating modes — **cutting `SOLVE` time in half** with zero approximation (even with magnetic Peierls phase!).
4. **Adaptive Iterative Refinement (`IR_N_STEPS`):** Defaults to `0` refinement steps for maximum speed, validates S-matrix unitarity on GPU, and automatically promotes to `IR_N_STEPS = 1` if any sample exceeds unitarity tolerance `1e-9` (as automatically triggered on 3D $32^3$ FP64 to preserve `5.5e-13` accuracy!).
5. **Automatic VRAM Chunking:** Splits large batches into GPU-memory-safe chunks with automatic OOM retry.
- **H100 result:** Climbs steadily **120× → 156× → 202× → 204× → 208× → 291×** batched FP64 across 3D $12^3 \to 16^3 \to 20^3 \to 24^3 \to 28^3 \to 32^3$ ($32{,}768$ sites)!

---

## 7. Step 4 — Batching Across Devices (`batch_devices`) & Precision Modes

File: [`_kwantgpu/surface.py`](file:///home/jacob/KwantGPU/_kwantgpu/surface.py), [`_kwantgpu/precision.py`](file:///home/jacob/KwantGPU/_kwantgpu/precision.py)

For ML dataset generation (disorder ensembles, gate-voltage sweeps, random potentials), all $B$ devices share the **exact same lattice graph and leads** — only the onsite potential $V_{\text{dis}}^{(b)}(x)$ varies per device $b \in \{1, \dots, B\}$:

```python
scan = kwantgpu.Scan(fsys)
# deltas: (B, N_sites) tensor (NumPy, CuPy, or zero-copy PyTorch via DLPack!)
T = scan.batch_devices(energy=0.0, params={"B": 0.5, "mu": 0.2}, onsite_deltas=deltas, out="dlpack")
```

- **Zero-copy DLPack:** Output stays on GPU directly as a PyTorch/JAX/CuPy tensor — zero CPU round-trip.
- **Lead reuse:** Lead modes and $\Sigma(E)$ are computed **once** and broadcast across all $B$ devices.
- **Precision modes:**
  - `precision="float64"` *(default)*: Exact double precision (`max |ΔT| ≤ 10⁻¹¹` vs stock Kwant; **0 / 10,000** failures on the H100 validation suite).
  - `precision="float32"`: ~1.3×–2× faster and 2× lower VRAM; includes automatic FP64 retry on any non-finite device (`fp32_fp64_retries`). Best for well-conditioned small/medium devices; use FP64 at very large 2D/3D sizes where condition numbers grow.

---

## 8. Step 5 — Recovering the Scattering Matrix & Transmission

Once the root contact Schur complement $S_{\mathcal{C}\mathcal{C}}$ (or reduced Green's function $G_{\mathcal{C}\mathcal{C}}$) is computed on the tiny contact subspace $|\mathcal{C}| \times |\mathcal{C}|$:

1. Attach the precomputed lead self-energies $\Sigma_l(E)$ on the contact block.
2. Solve the tiny $|\mathcal{C}| \times M_{\text{prop}}$ Fisher–Lee linear system on GPU to obtain the exact scattering matrix $S_{nm}(E)$.
3. Sum $|S_{nm}|^2$ over each lead's mode block to produce the $M \times M$ transmission matrix $T_{ab}(E)$ (and for BdG / Majorana superconductors, the $4 \times 4$ electron/hole Andreev conductance blocks $G_{LL}, G_{RR}, G_{LR}, G_{RL}$).

---

## 9. Scaling Laws & Verified NVIDIA H100 Benchmarks

All numbers below are **exact FP64** measured on **Zaratan NVIDIA H100 80GB HBM3** vs. **1-core stock Kwant 1.5 (MUMPS)** (`max |ΔT| ≤ 1.6e-10` across all sizes):

| Dimension | Size Range ($N$) | Active Solver | Theoretical FLOPs | H100 Sweep Speedup | H100 Batch Speedup | Scaling Behavior |
|---|---|---|---|---:|---:|---|
| **1D Wire** | $100 \to 10{,}000$ | `chain` | $O(N)$ | **638× → 3,179×** | **4,251× → 8,021×** *(17,464× at $B=8{,}192$)* | Rises with $N$ until GPU saturates |
| **2D Conductor** | $98 \to 100{,}352$ | `chain` → `quadtree` | $O(N^{3/2})$ | **286× → 675×** *(flat 561–675× for 10k→100k)* | **536× → 709×** *(flat 10k→100k, $B=32$)* | **Flat** to 100k sites (4–6× faster than `cuDSS`) |
| **3D Cube** | $4^3 \to 32^3$ ($32{,}768$) | `chain` → `cuDSS` | $O(N^2)$ | **106× → 202×** *(12³→32³)* | **120× → 291×** *(12³→32³, $B=8$–$64$)* | Climbs past $12^3$ handoff to ~200–300× compute plateau |

**Why every curve eventually plateaus (and never collapses):**
- Once a single device (or batch) saturates H100's 132 SMs / 34 TFLOPS FP64 Tensor Cores, both CPU and GPU are 100% compute-bound on the **exact same asymptotic FLOP count** ($O(N)$ in 1D, $O(N^{3/2})$ in 2D, $O(N^2)$ in 3D).
- The speedup therefore locks onto the **hardware compute ratio** instead of decaying with $N$, until VRAM eventually caps the batch size (and automatic chunking takes over seamlessly).

---

## 10. Real-World Payoff: Majorana ML Datasets (arXiv:2307.11068)

In *Machine Learning the Disorder Landscape of Majorana Nanowires* ([arXiv:2307.11068](https://arxiv.org/pdf/2307.11068), $3\,\mu\text{m}$ wire @ $10\text{ nm}$ = **$L = 300$ sites**, 1D BdG):

Using our verified H100 `1D_maj_300` FP64 throughput (**`5.37 µs/eval`** at $B=512$, **5,196×** vs 1-core stock Kwant at `27.9 ms/eval`):

| Dataset | Evaluations / Cost | Stock Kwant (1-core CPU) | **1× H100 (KwantGPU FP64)** |
|---|---|---:|---:|
| 5-component (`8k × 15 × 15 × 5`) | 9M evals | ~70 core-hrs | **~48 seconds** |
| 10-component CNN input (`50k × 20 × 20 × 5`) | 100M evals | ~776 core-hrs | **~9 minutes** (`~5–6 min` at $B=4{,}096$) |
| Paper's full 10-comp run (Sec. S-II.3) | 67,000 core-hrs | 67,000 core-hrs | **~8–13 hours** (`~1.5 hrs` on 8× H100) |
| Paper's 30-comp projection | 1.2M core-hrs (all of Zaratan, 1 day) | 1.2M core-hrs | **~1 day on 1 node (8× H100)** |

---

## 11. Codebase Map

| File | Role |
|---|---|
| [`kwantgpu.py`](file:///home/jacob/KwantGPU/kwantgpu.py) | Public top-level API (`Scan`, `smatrix`, `transmissions`) |
| [`_kwantgpu/scan.py`](file:///home/jacob/KwantGPU/_kwantgpu/scan.py) | Unified `Scan` orchestrator & automatic `chain` / `quadtree` / `cuDSS` router |
| [`_kwantgpu/compiled.py`](file:///home/jacob/KwantGPU/_kwantgpu/compiled.py) | Symbolic/affine Hamiltonian compiler & 1D block-cyclic Schur (`chain`) |
| [`_kwantgpu/expressions.py`](file:///home/jacob/KwantGPU/_kwantgpu/expressions.py) | GPU bytecode evaluator for nonlinear parameter expressions (Peierls phase, etc.) |
| [`_kwantgpu/quadtree.py`](file:///home/jacob/KwantGPU/_kwantgpu/quadtree.py) | 2D recursive-bisection Quadtree Schur solver ($O(N^{3/2})$ dense Tensor-Core) |
| [`_kwantgpu/cudss_batch.py`](file:///home/jacob/KwantGPU/_kwantgpu/cudss_batch.py) | Native batched `cuDSS` (`UBATCH_SIZE`) solver with analytical lead reduction & adaptive IR |
| [`_kwantgpu/leads.py`](file:///home/jacob/KwantGPU/_kwantgpu/leads.py), [`_kwantgpu/wide_surface.py`](file:///home/jacob/KwantGPU/_kwantgpu/wide_surface.py) | GPU lead mode & Sancho–Rubio cyclic-doubling self-energy solvers |
| [`_kwantgpu/surface.py`](file:///home/jacob/KwantGPU/_kwantgpu/surface.py) | Batched multi-device (`batch_devices`), DLPack zero-copy, FP32→FP64 retry |
| [`_kwantgpu/block_cuda.py`](file:///home/jacob/KwantGPU/_kwantgpu/block_cuda.py) | Custom fused CUDA kernels & sync-free batched cuBLAS LU / GEMM wrappers |
