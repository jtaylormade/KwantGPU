"""Run with KWANT_GPU_TESTS=1 pytest -q test_blocked_cuda.py."""

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.getenv("KWANT_GPU_TESTS") != "1", reason="needs CUDA")


@pytest.mark.parametrize("n,r", [(1, 3), (15, 1), (32, 32), (65, 81), (100, 200), (200, 100)])
def test_blocked(n, r):
    import cupy as cp

    from _kwantgpu.blocked_cuda import batched_solve

    rng = np.random.default_rng(17)

    def matrix(cols):
        return cp.asarray(rng.standard_normal((2, 3, cols, n, 2)).view(complex)[..., 0]).swapaxes(
            -1, -2
        )

    a, b = matrix(n), matrix(r)
    a0, b0 = a.copy(), b.copy()
    flag = cp.zeros(1, cp.int32)
    x = batched_solve(a, b, flag)
    assert not flag.item()
    cp.testing.assert_array_equal(a, a0)
    cp.testing.assert_array_equal(b, b0)
    cp.testing.assert_allclose(a @ x, b, rtol=1e-11, atol=1e-11)


def test_singular():
    import cupy as cp

    from _kwantgpu.blocked_cuda import batched_solve

    eye = cp.eye(33, dtype=complex)[None]
    a = cp.repeat(eye, 2, axis=0)
    b = a.copy()
    a[1, -1, :] = 0
    with pytest.raises(np.linalg.LinAlgError):
        batched_solve(a, b)
    flag = cp.zeros(1, cp.int32)
    x = batched_solve(a, b, flag)
    cp.testing.assert_array_equal(x[0], eye[0])
    batched_solve(b, b, flag)
    assert flag.item() == 1
