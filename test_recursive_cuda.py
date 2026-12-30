"""GPU-only tests of block pivoting, retry and flags."""

import os
from collections import Counter

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.getenv("KWANT_GPU_TESTS") != "1", reason="needs CUDA")


@pytest.mark.parametrize("w", [4, 16, 20, 33, 48, 64, 68, 100, 121, 200, 257])
def test_recursive_solve(w):
    import cupy as cp

    from _kwantgpu.recursive_cuda import batched_solve

    rng = np.random.default_rng(4)

    def rand(r):
        return cp.asarray(rng.standard_normal((2, 3, r, w, 2)).view(complex)[..., 0]).swapaxes(
            -1, -2
        )

    a = rand(w) + np.sqrt(8 * w) * cp.eye(w)
    b = rand(w + 8)
    flag = cp.zeros(1, cp.int32)
    a0, b0 = a.copy(), b.copy()
    x = batched_solve(a, b, flag)
    assert not flag.item()
    cp.testing.assert_array_equal(a, a0)
    cp.testing.assert_array_equal(b, b0)
    cp.testing.assert_allclose(a @ x, b, rtol=1e-11, atol=1e-11)


def test_nonlocal_pivots():
    import cupy as cp

    from _kwantgpu.recursive_cuda import checked_inverse

    # Three invertible systems. One has singular diagonal quadrants, and
    # another has a singular first 25x25 leaf but a nonsingular quadrant.
    eye = cp.eye(100, dtype=complex)
    a = cp.stack((eye, cp.roll(eye, 50, axis=0), eye))
    a[2, [0, 25]] = a[2, [25, 0]]
    stats = Counter()
    flag = cp.zeros(1, cp.int32)
    inv = checked_inverse(a, flag, stats)
    assert stats["retries"] == 2 and flag.item() == 0
    cp.testing.assert_array_equal(inv, a)


def test_singular():
    import cupy as cp

    from _kwantgpu.recursive_cuda import batched_solve

    b = cp.repeat(cp.eye(100, dtype=complex)[None], 2, axis=0)
    a = b.copy()
    a[1, :, 75] = 0
    with pytest.raises(np.linalg.LinAlgError):
        batched_solve(a, b)
    flag = cp.zeros(1, cp.int32)
    x = batched_solve(a, b, flag)
    cp.testing.assert_array_equal(x[0], b[0])
    batched_solve(b, b, flag)
    assert flag.item() == 1


@pytest.mark.parametrize(
    "w,bs,n_edges", [(16, 1, 6), (48, 2, 5), (68, 4, 4), (64, 8, 3), (100, 2, 5)]
)
def test_sparse_fold(w, bs, n_edges):
    import cupy as cp

    from _kwantgpu.oneway_fused import fold

    rng = np.random.default_rng(15)
    batch = 3
    k = 5

    def sample(*dims):
        return cp.asarray((rng.standard_normal(dims) + 1j * rng.standard_normal(dims)) / np.sqrt(w))

    edges = sample(batch, n_edges, 4, w, w)
    idx = cp.arange(w) // bs
    edges[:, :, 1:3] *= idx[:, None] == idx
    edges[:, :, 0] += 5 * cp.eye(w)
    d = sample(2, batch, w, w) + 5 * cp.eye(w)
    c = sample(2, batch, w, k)
    r = sample(2, batch, k, w)
    acc = sample(2, batch, k, k)
    flag = cp.zeros(1, cp.int32)
    got = fold(edges, d.copy(), c.copy(), r.copy(), acc.copy(), flag, bs)
    for i in range(n_edges // 2):
        left, right = edges[:, i], edges[:, n_edges - 1 - i]
        upper = cp.stack((left[:, 1], right[:, 2]))
        lower = cp.stack((left[:, 2], right[:, 1]))
        diag = cp.stack((edges[:, i + 1, 0], right[:, 0]))
        x = cp.linalg.solve(d, cp.concatenate((upper, c), axis=-1))
        ux = lower @ x
        rx = r @ x
        d, c, r, acc = diag - ux[..., :w], -ux[..., w:], -rx[..., :w], acc - rx[..., w:]
    assert not flag.item()
    for actual, expected in zip(got, (d, c, r, acc)):
        cp.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-11)
