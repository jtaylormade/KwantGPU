"""Host CSR assembly is invariant to serialization, precision and overlaps."""
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from _kwantgpu import cudss_batch as cb


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
@pytest.mark.parametrize("reload", [False, True])
def test_shared_positions(dtype, reload):
    # Unsorted orbitals, a lead with no modes, overlapping contacts,
    # repeated orbitals within a block and a consecutive position range.
    iface = [np.array(a, int) for a in ([2, 0], [], [0, 1], [2, 2], [3])]
    geom = SimpleNamespace(_sorted_iface=[np.sort(a) for a in iface])
    keys = [(4*a[:, None]+a).ravel() for a in iface if len(a)]
    rng = np.random.default_rng(731)

    def values(n):
        return rng.normal(size=n)+1j*rng.normal(size=n)

    def point(a):
        p = dict(A_keys=np.array(a), A_data=values(len(a)),
                 sigma_parts=[(k, values(len(k))) for k in keys])
        return pickle.loads(pickle.dumps(p)) if reload else p

    union = np.arange(16)
    points = [point([0, 1, 5, 10, 15]), point([0, 1, 5, 10, 15]),
              point([0, 4, 5, 10, 15]), point([0, 5])]
    assembly = cb._ReducedAssembly(points[0], union, geom)
    dst = np.empty(len(union), dtype=dtype)
    for i, p in enumerate(points):
        expected = np.zeros_like(dst)
        expected[p["A_keys"]] = p["A_data"].astype(dtype)
        for k, v in p["sigma_parts"]:
            np.subtract.at(expected, k, v.astype(dtype))
        assembly.fill(dst, p, shared=i < 2)
        np.testing.assert_array_equal(dst.view(np.uint8), expected.view(np.uint8))
