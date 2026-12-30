"""Tests for exact-FP64 optimization paths (deferred batched_solve, tridiag_diag_join,
schur_pair_fp64, zgemm_3m, 2x2 block transmissions, and fast local_matrices).
"""
import os

import kwant
import numpy as np
import pytest

import kwantgpu as kg
import standard_models as sm
from _kwantgpu import compiled, surface

CUDA = os.environ.get("KWANT_GPU_TESTS") == "1"
needs_cuda = pytest.mark.skipif(not CUDA, reason="Set KWANT_GPU_TESTS=1 to run CUDA tests")


@needs_cuda
def test_batched_solve_accuracy_and_deferred_singular():
    import cupy as cp
    from _kwantgpu.block_cuda import batched_solve, check_bad_flag

    rng = np.random.default_rng(42)
    for dtype, tol in [(cp.complex128, 1e-12), (cp.complex64, 1e-4)]:
        a_np = rng.standard_normal((8, 16, 16)) + 1j * rng.standard_normal((8, 16, 16))
        a_np += 10.0 * np.eye(16)
        b_np = rng.standard_normal((8, 16, 20)) + 1j * rng.standard_normal((8, 16, 20))
        a = cp.asarray(a_np, dtype=dtype)
        b = cp.asarray(b_np, dtype=dtype)
        bf = cp.zeros((1,), dtype=np.int32)
        x = batched_solve(a, b, bad_flag=bf)
        check_bad_flag(bf)
        ref = np.linalg.solve(a_np.astype(np.complex128), b_np.astype(np.complex128))
        assert np.max(np.abs(cp.asnumpy(x) - ref)) < tol

    # Deferred singularity detection: one singular matrix in a batch must raise.
    a_sing = a_np.astype(np.complex128).copy()
    a_sing[3] = 0.0
    bf = cp.zeros((1,), dtype=np.int32)
    _ = batched_solve(cp.asarray(a_sing), cp.asarray(b_np.astype(np.complex128)), bad_flag=bf)
    with pytest.raises(np.linalg.LinAlgError):
        check_bad_flag(bf)

    # Immediate check when bad_flag is None.
    with pytest.raises(np.linalg.LinAlgError):
        batched_solve(cp.asarray(a_sing), cp.asarray(b_np.astype(np.complex128)))


@needs_cuda
@pytest.mark.parametrize("n_edges,w", [(5, 8), (6, 16), (7, 24)])
def test_tridiag_diagonal_join_matches_dense_and_fallback(n_edges, w):
    import cupy as cp
    from _kwantgpu.block_cuda import diagonal_join

    rng = np.random.default_rng(100 + n_edges * w)
    batch = 4
    diag = np.zeros((batch, n_edges + 1, w, w), dtype=np.complex128)
    idx = np.arange(w)
    diag[:, :, idx, idx] = 10.0 + rng.standard_normal((batch, n_edges + 1, w))
    diag[:, :, idx[:-1], idx[1:]] = -1.0 + 0.1j * rng.standard_normal((batch, n_edges + 1, w - 1))
    diag[:, :, idx[1:], idx[:-1]] = -1.0 - 0.1j * rng.standard_normal((batch, n_edges + 1, w - 1))
    fwd = -1.0 + 0.1 * rng.standard_normal((batch, n_edges, w))
    rev = fwd.conj()
    packed = cp.asarray(np.concatenate(
        (diag.reshape(batch, -1), fwd.reshape(batch, -1), rev.reshape(batch, -1)), axis=1))

    ref = diagonal_join(packed, n_edges, w, tridiag=False)
    got = diagonal_join(packed, n_edges, w, tridiag=True)
    assert np.max(np.abs(cp.asnumpy(got - ref))) < 1e-12

    # Force a near-singular pivot (should trigger dense fallback and remain exact).
    diag_fb = diag.copy()
    diag_fb[1, 1] = np.eye(w) * 1e-6
    diag_fb[1, 1, 0, 0] = 10.0
    diag_fb[1, 1, 1, 1] = 1e-10
    packed_fb = cp.asarray(np.concatenate(
        (diag_fb.reshape(batch, -1), fwd.reshape(batch, -1), rev.reshape(batch, -1)), axis=1))
    ref_fb = diagonal_join(packed_fb, n_edges, w, tridiag=False)
    got_fb = diagonal_join(packed_fb, n_edges, w, tridiag=True)
    assert np.max(np.abs(cp.asnumpy(got_fb - ref_fb))) < 1e-11

    # Truly singular slice must raise LinAlgError via fallback.
    diag_bad = diag.copy()
    diag_bad[2, 1] = 0.0
    packed_bad = cp.asarray(np.concatenate(
        (diag_bad.reshape(batch, -1), fwd.reshape(batch, -1), rev.reshape(batch, -1)), axis=1))
    with pytest.raises(np.linalg.LinAlgError):
        diagonal_join(packed_bad, n_edges, w, tridiag=True)


@needs_cuda
@pytest.mark.parametrize("w,n_edges,hermitian", [
    (5, 6, False),
    (11, 7, True),
    (16, 8, True),
    (16, 7, False),
    (24, 5, True),
    (32, 4, True),
])
def test_schur_pair_fp64_matches_numpy_and_handles_fallback(w, n_edges, hermitian):
    import cupy as cp
    from _kwantgpu.block_cuda import check_bad_flag, schur_pair_fp64

    rng = np.random.default_rng(200 + w * 13 + n_edges)
    batch = 3
    a = rng.standard_normal((batch, n_edges, 4, w, w)) + 1j * rng.standard_normal((batch, n_edges, 4, w, w))
    if hermitian:
        a[:, :, 0] = 0.5 * (a[:, :, 0] + a[:, :, 0].swapaxes(-1, -2).conj()) + 20.0 * np.eye(w)
        a[:, :, 3] = 0.5 * (a[:, :, 3] + a[:, :, 3].swapaxes(-1, -2).conj()) + 20.0 * np.eye(w)
        a[:, :, 2] = a[:, :, 1].swapaxes(-1, -2).conj()
    else:
        a[:, :, 0] += 20.0 * np.eye(w)
        a[:, :, 3] += 20.0 * np.eye(w)

    bf = cp.zeros((1,), dtype=np.int32)
    got = schur_pair_fp64(cp.asarray(a), hermitian=hermitian, bad_flag=bf)
    check_bad_flag(bf)

    # One-level NumPy reference
    n = n_edges // 2
    ref = np.empty((batch, (n_edges + 1) // 2, 4, w, w), dtype=np.complex128)
    left, right = a[:, :2 * n:2], a[:, 1::2]
    piv = left[:, :, 3] + right[:, :, 0]
    both = np.concatenate((left[:, :, 2], right[:, :, 1]), axis=-1)
    sol = np.linalg.solve(piv, both)
    x, y = sol[..., :w], sol[..., w:]
    ref[:, :n, 0] = left[:, :, 0] - left[:, :, 1] @ x
    ref[:, :n, 1] = -(left[:, :, 1] @ y)
    ref[:, :n, 2] = -(right[:, :, 2] @ x)
    ref[:, :n, 3] = right[:, :, 3] - right[:, :, 2] @ y
    if n_edges % 2:
        ref[:, -1] = a[:, -1]
    assert np.max(np.abs(cp.asnumpy(got) - ref)) < 1e-12

    # Singular pivot must fall back and raise LinAlgError.
    a_sing = a.copy()
    a_sing[0, 0, 3] = 0.0
    a_sing[0, 1, 0] = 0.0
    bf2 = cp.zeros((1,), dtype=np.int32)
    schur_pair_fp64(cp.asarray(a_sing), hermitian=hermitian, bad_flag=bf2)
    with pytest.raises(np.linalg.LinAlgError):
        check_bad_flag(bf2)


@needs_cuda
def test_zgemm_3m_matches_cublas():
    import cupy as cp
    from _kwantgpu.block_cuda import zgemm_3m

    rng = np.random.default_rng(7)
    for b, m, k, n in [(4, 96, 96, 192), (3, 128, 80, 96)]:
        a = rng.standard_normal((b, m, k)) + 1j * rng.standard_normal((b, m, k))
        c = rng.standard_normal((b, k, n)) + 1j * rng.standard_normal((b, k, n))
        ag, cg = cp.asarray(a), cp.asarray(c)
        got = zgemm_3m(ag, cg)
        ref = ag @ cg
        rel = float(cp.max(cp.abs(got - ref)) / cp.max(cp.abs(ref)))
        assert rel < 1e-13


@needs_cuda
def test_transmissions_block2_fallback_when_top_left_singular():
    import cupy as cp

    # Construct a 2x2 block matrix where A (top-left) is singular,
    # while the full 128x128 matrix [[A, B], [C, D]] is well-conditioned.
    s = 64
    ends_np = np.zeros((2, 2 * s, 2 * s), dtype=np.complex128)
    ends_np[:, :s, s:] = -np.eye(s)
    ends_np[:, s:, :s] = -np.eye(s)
    ends_np[:, s:, s:] = -2.0 * np.eye(s)
    sigma_np = np.zeros((2, 2 * s, 2 * s), dtype=np.complex128)
    sigma_np[:, s:, s:] = -1j * np.eye(s)
    got = surface.transmissions(cp.asarray(ends_np), cp.asarray(sigma_np), [s, s], cp)
    ref = surface.transmissions(ends_np, sigma_np, [s, s], np)
    assert np.all(np.isfinite(cp.asnumpy(got)))
    assert np.max(np.abs(cp.asnumpy(got) - ref)) < 1e-12


@needs_cuda
def test_fast_local_matrices_matches_submatrix_and_checks_hermiticity():
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()

    def ons(site, gate):
        if gate > 10.0:
            return 4.0 + 0.5j
        return 4.0 + gate * (1.0 + 0.1 * site.tag[0])

    def hop(s1, s2, bond):
        return -1.0 - 0.1 * bond + 0.05j

    for x in range(12):
        for y in range(4):
            syst[lat(x, y)] = 4.0
    syst[lat.neighbors()] = -1.0
    syst[lat(5, 1)] = ons
    syst[lat(6, 1)] = ons
    syst[lat(5, 1), lat(6, 1)] = hop
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(4))] = 4.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    fsyst = syst.finalized()

    scan = kg.Scan(fsyst, affine=False, compile=False, precision="float64")
    pts = [dict(gate=g, bond=b) for g, b in [(0.1, 0.2), (-0.3, 0.5), (0.4, -0.1)]]
    got = scan.transmissions(1.5, params=pts)
    ref = np.array([
        [[kwant.smatrix(fsyst, 1.5, params=p).transmission(i, j)
          for j in range(2)] for i in range(2)]
        for p in pts
    ])
    for k in range(len(pts)):
        assert np.allclose(got[k, 1, 0], ref[k, 1, 0], atol=1e-10, rtol=0)
        assert np.allclose(got[k, 0, 1], ref[k, 0, 1], atol=1e-10, rtol=0)

    # Non-Hermitian local update must still raise ValueError.
    with pytest.raises(ValueError, match="Hermitian"):
        scan.transmissions(1.5, params=[dict(gate=12.0, bond=0.0)])
