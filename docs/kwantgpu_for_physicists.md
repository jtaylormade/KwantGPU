# KwantGPU Explained for Condensed-Matter & Tensor-Network Physicists

A self-contained, intuition-first guide to how Kwant and KwantGPU work — written in the language of **Green's functions, Löwdin downfolding, transfer matrices, and tensor networks (MPS / PEPS / TRG / TTN)**.

---

## 0. First: Clearing Up the "Two Schurs"

Two completely different objects named after Issai Schur show up in quantum transport, and it's easy to mix them up:

1. **Schur *Complement*** (used to solve the **scattering region**):
   $$S_{BB} = A_{BB} - A_{BI}\,A_{II}^{-1}\,A_{IB}$$
   This is **exact Gaussian integration / Löwdin downfolding / real-space RG decimation**. You integrate out interior degrees of freedom $I$ to get an exact effective action on the boundary $B$.
   - *Tensor-network translation:* **Exact contraction of an internal bond** in a Gaussian (free-fermion) tensor network.

2. **Schur *Decomposition*** — and **Generalized Schur (QZ) Decomposition** (used in stock Kwant's **lead solver**):
   - Ordinary Schur decomposition: any square matrix $M$ can be unitarily transformed into upper-triangular form,
     $$M = Q\,T\,Q^\dagger \quad (Q \text{ unitary},\; T \text{ upper triangular}),$$
     with eigenvalues on the diagonal of $T$.
   - Generalized Schur (QZ) decomposition: for a matrix pencil $(A, B)$ (solving $A v = \lambda B v$), unitary matrices $Q, Z$ simultaneously upper-triangularize both:
     $$A = Q\,S\,Z^\dagger, \qquad B = Q\,T\,Z^\dagger, \qquad \lambda_i = S_{ii} / T_{ii}.$$
   - **Why Kwant uses QZ instead of `eig` for leads:** A lead's **transfer matrix** is non-Hermitian and can be defective (Jordan blocks, singular hopping $v$, evanescent modes with $\lambda = 0$ or $\infty$). `eig` blows up when eigenvectors aren't orthogonal, whereas QZ uses only **unitary** transformations to cleanly split the invariant subspace into **decaying/outgoing ($|\lambda| \le 1$)** vs. **growing/incoming ($|\lambda| > 1$)** Bloch waves.
   - *Tensor-network translation:* Finding the **fixed-point boundary environment** (left/right dominant invariant subspace) of a non-Hermitian **1D transfer operator**, without ever inverting a singular hopping matrix!

---

## 1. The Transport Problem as a Gaussian Tensor Network

In Landauer–Büttiker transport, you have a quadratic (free-fermion / BdG) Hamiltonian $H$ on $N$ orbitals coupled to semi-infinite periodic leads. At energy $E$, the open-system inverse retarded Green's function is:

$$A(E) = H - E\,I + \sum_l \Sigma_l(E).$$

To compute the scattering matrix $S(E)$ (and conductances $G_{LL}, G_{RR}, G_{LR}, G_{RL}$), you **do not** need the full $N \times N$ Green's function $G = A^{-1}$. You only need the tiny block $G_{\mathcal{C}\mathcal{C}} = [A^{-1}]_{\mathcal{C}\mathcal{C}}$ on the **lead contact orbitals** $\mathcal{C}$.

Because incoming waves enter only through the leads, the scattering equation $A\psi = s$ has zero source in the interior $I$:

$$\begin{pmatrix} A_{II} & A_{I\mathcal{C}} \\ A_{\mathcal{C}I} & A_{\mathcal{C}\mathcal{C}} \end{pmatrix} \begin{pmatrix} \psi_I \\ \psi_{\mathcal{C}} \end{pmatrix} = \begin{pmatrix} 0 \\ s_{\mathcal{C}} \end{pmatrix}.$$

Solve the top row for $\psi_I = -A_{II}^{-1} A_{I\mathcal{C}} \psi_{\mathcal{C}}$ and plug it into the bottom row:

$$\Big(A_{\mathcal{C}\mathcal{C}} - A_{\mathcal{C}I}\,A_{II}^{-1}\,A_{I\mathcal{C}}\Big)\,\psi_{\mathcal{C}} = s_{\mathcal{C}}.$$

That's literally the entire **Schur complement** — two lines of block Gaussian elimination (also known in condensed matter as **Löwdin downfolding**)!

In tensor-network terms:
- Your lattice is a **local tensor network** (1D chain, 2D PEPS-like grid, or 3D lattice).
- The **contact orbitals $\mathcal{C}$** are the only **open physical legs** you care about.
- Every bulk site is an **internal bond** to be contracted away.
- Because the system is **Gaussian (non-interacting)**, contracting a region doesn't blow up the bond dimension exponentially like an interacting PEPS — the effective boundary matrix only scales with the **geometric area-law perimeter** of the region! No SVD truncation, **100% exact**.

---

## 2. How Stock Kwant Solves It vs. How KwantGPU Solves It

### Stock Kwant (`kwant.smatrix`) — Serial CPU
For **every single** $(E, B, \mu, V_{\text{dis}})$ point:
1. Loops over sites/hoppings in Python to rebuild sparse $H$.
2. Runs CPU QZ (`scipy.linalg.ordqz`) on each lead sequentially.
3. Appends auxiliary lead-mode rows/columns onto $H - E\,I$ and solves **one** sparse linear system on **1 CPU core** via **MUMPS** (sparse nested-dissection LU).
4. Throws everything away and repeats from scratch for the next point.

### KwantGPU (`kwantgpu.Scan`) — Compiled Once, Batched on GPU
1. **Compile once:** Traces your Kwant builder into sparse affine basis matrices $H_0 + \sum_k c_k H_k$ (or a GPU expression graph for Peierls phases) and precomputes the contraction schedule once. Zero Python loops during sweeps.
2. **Batched GPU leads + reuse:** Computes lead self-energies $\Sigma_l(E)$ in parallel on GPU via **Sancho–Rubio cyclic doubling** — which is literally **1D real-space RG doubling** ($2^k$ unit cells in $k$ steps) converging straight to the fixed-point boundary environment of the semi-infinite lead! Across a 50,000-device disorder batch sharing $(E, B, \mu)$, $\Sigma_l(E)$ is computed **once** and reused.
3. **Batched GPU contraction:** Contracts the bulk across hundreds/thousands of $(E, \theta)$ or disorder realizations **simultaneously** (like batched `einsum` / `vmap` on H100's 34 TFLOPS FP64 Tensor Cores), using one of **three contraction orders** matched to the dimension of your system.

---

## 3. The Three Algorithms = Three Tensor-Network Contraction Orders

All three compute the **exact same Schur complement**. They only differ in the **contraction tree** used to eliminate interior orbitals $I$ while keeping boundary perimeters $B$ small:

### Algorithm 1: `chain` — 1D Block-Cyclic Schur (1D Binary TRG / MPS Transfer Matrix)
- **Geometry:** 1D nanowires & narrow 2D strips ($W \lesssim 64$).
- **Tensor-network picture:** Slice the device into $L$ slices of width $W$ (a 1D chain of $W \times W$ transfer blocks, just like an **MPS** on a cylinder of circumference $W$).
- **Contraction order:** Instead of sweeping left-to-right in $O(L)$ sequential steps (like standard recursive Green's function / left-canonical MPS), eliminate **all even slices simultaneously** in Round 1, then half of the remaining slices in Round 2, etc.
  - Only **$\log_2 L$ parallel rounds** (13 rounds for a 10,000-site wire!).
  - Every round is a single fused batched GPU kernel over all active slices *and* all batch elements.
- **Cost:** $O(L W^3)$ FLOPs, $O(\log L)$ depth.
- **Why it hits a wall on big 2D squares:** Just like using an **MPS for a 2D system**, when width $W \sim \sqrt{N}$, the "bond dimension" $W$ makes every step cost $W^3 \sim N^{3/2}$, so $L$ slices cost $O(L W^3) = O(N^2)$ — worse than 2D nested dissection!
- **H100 FP64 result:** **638× → 3,179×** (single sweep) and **4,251× → 17,464×** (batched).

---

### Algorithm 2: `quadtree` — 2D Recursive-Bisection Schur (2D Tree Tensor Network / Exact TRG)
- **Geometry:** Large 2D systems ($N \gtrsim 10\text{k–}100\text{k}$) of **any shape** (squares, Corbino rings, QPCs, Hall bars, graphene, amorphous meshes).
- **Tensor-network picture:** Instead of an MPS sweep, contract the 2D lattice with a **2D hierarchical Tree Tensor Network (TTN) / real-space RG** order!
  1. Recursively bisect sites along the longer spatial axis ($x$, then $y$, then $x$, ...) until each leaf tile has $\le 48$ orbitals.
  2. Inside each leaf, integrate out the interior sites so only its **perimeter** survives.
  3. Merge neighboring sibling tiles bottom-up: the **shared seam** (`sep`) is the internal bond being contracted (eliminated via dense LU + `zgemm`), and only the **outer perimeter** (`ext`) survives to the parent!
- **Why it works on strange 2D topologies:** Which orbitals belong to `sep` vs. `ext` is read directly from the **actual Hamiltonian CSR graph**, not grid neighbors — so holes, rings, multi-terminal leads, and non-square lattices work automatically.
- **Cost:** At scale $\ell$, there are $N/\ell^2$ tiles, each with perimeter $O(\ell)$, costing $O(\ell^3)$ per merge:
  $$\sum_{\ell} \frac{N}{\ell^2}\,\ell^3 = O(N^{3/2}).$$
  Exact same optimal exponent as CPU MUMPS, but **100% dense batched FP64 Tensor-Core GEMMs** with zero sparse-index overhead — **4×–6× faster than `cuDSS`**!
- **H100 FP64 result:** **Flat 561×–675×** (sweep) and **536×–709×** (batched) all the way to **100,352 sites** (`417 ms` vs `281.5 s` CPU).

---

### Algorithm 3: Batched `cuDSS` — 3D / Arbitrary-Graph Nested Dissection
- **Geometry:** 3D cubes ($L \times L \times L$) and arbitrary non-planar sparse graphs.
- **Tensor-network picture:** In 3D, cutting a volume in half exposes a **2D surface** of $L^2 = N^{2/3}$ boundary legs. Contracting two half-cubes across an $L^2$ seam costs $(L^2)^3 = L^6 = O(N^2)$ — the fundamental 3D area-law cost for exact direct solvers (both CPU MUMPS and GPU `cuDSS`).
- **How KwantGPU accelerates it:**
  1. **Analytical lead elimination:** Folds Kwant's auxiliary lead blocks into $A_{\text{red}} = A - \sum B D^{-1} C$ so `cuDSS` only factors the well-conditioned $N \times N$ device matrix.
  2. **Shared symbolic nested dissection (`UBATCH_SIZE`):** Computes the 3D elimination tree *once* for the whole batch, then factors and solves all $B$ matrices simultaneously on GPU.
  3. **2-lead unitarity RHS halving + adaptive IR:** Exploits exact 2-lead Hermitian unitarity to cut the solve phase in half, checks S-matrix unitarity on GPU, and automatically enables 1 iterative-refinement step (`ir=1`) if conditioning demands it (keeping $32^3$ exact to `5.5e-13`).
- **H100 FP64 result:** Climbs steadily past the $12^3$ `chain → cuDSS` handoff to **202×** (sweep) / **291×** (batched) at **$32^3 = 32{,}768$ sites** (`920 ms` for 8 devices vs `267.7 s` CPU).

---

## 4. Why All Three Speedup Curves Plateau (Instead of Collapsing)

Think of the speedup ratio as:

$$\text{Speedup}(N) = \frac{T_{\text{CPU}}(N)}{T_{\text{GPU}}(N)}.$$

- **Small $N$:** GPU is under-filled (launch latency / small matrices don't saturate H100's 132 SMs), so larger $N$ or larger batch $B$ **increases** speedup.
- **Wrong contraction order (e.g., 1D `chain` on a big 2D square):** CPU MUMPS scales as $O(N^{3/2})$ while `chain` scales as $O(N^2)$, so speedup **collapses** as $1/\sqrt{N}$.
- **Right contraction order (`chain` in 1D, `quadtree` in 2D, `cuDSS` in 3D):** Both CPU and GPU execute the **exact same asymptotic FLOP count** ($O(N)$, $O(N^{3/2})$, $O(N^2)$). Once a single device (or small batch) saturates H100's 34 TFLOPS FP64 Tensor Cores, both sides are 100% compute-bound on the same FLOPs — so the ratio **locks onto a flat hardware ceiling** until VRAM limits batch size (where automatic chunking kicks in without hurting throughput!).

---

## 5. Quick Cheat Sheet

| Concept in KwantGPU | Physics / Tensor-Network Equivalent |
|---|---|
| Matrix $A = H - E I + \Sigma(E)$ | Inverse retarded Green's function $G^{-1}$ (Gaussian action precision matrix) |
| **Schur complement** $A_{BB} - A_{BI} A_{II}^{-1} A_{IB}$ | Löwdin downfolding / exact Gaussian integration / internal bond contraction |
| **Generalized Schur (QZ)** (`ordqz` in Kwant) | Unitary separation of non-Hermitian transfer-matrix invariant subspaces |
| **Sancho–Rubio cyclic doubling** (GPU leads) | 1D real-space RG doubling ($2^k$ cells) to the semi-infinite boundary fixed point |
| **`chain`** (1D block-cyclic Schur) | 1D binary TRG / MPS transfer-matrix contraction ($\log_2 L$ depth) |
| **`quadtree`** (2D recursive-bisection Schur) | 2D Tree Tensor Network (TTN) / exact Gaussian TRG ($O(N^{3/2})$) |
| **Batched `cuDSS`** (3D nested dissection) | 3D hierarchical surface-separator contraction ($O(N^2)$) |
| **`batch_devices` + DLPack** | Batched `vmap` / `einsum` over disorder realizations, zero-copy into PyTorch/JAX |
