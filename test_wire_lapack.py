"""Contact solve accuracy, input ownership and conditioning diagnostics."""
import numpy as np
import pytest

import wire_split


@pytest.mark.parametrize("native", [False, True])
def test_dense_contact(monkeypatch, native):
    if not native:
        monkeypatch.setattr(wire_split, "_native_solve", None)
    elif wire_split._native_solve is None:
        pytest.skip("Build the optional wire_lapack Cython module first")
    rng = np.random.default_rng(42)
    a = np.asfortranarray(rng.normal(size=(13, 13)) + 1j*rng.normal(size=(13, 13)))
    b = np.asfortranarray(rng.normal(size=(13, 6)) + 1j*rng.normal(size=(13, 6)))
    orig_a, orig_b = a.copy(), b.copy()
    b.flags.writeable = False
    ans = wire_split.solve_contact(a, b)
    np.testing.assert_allclose(ans, np.linalg.solve(orig_a, orig_b), rtol=1e-12, atol=1e-13)
    np.testing.assert_array_equal(a, orig_a)
    np.testing.assert_array_equal(b, orig_b)
    assert wire_split.solve_contact(a, b[:, :0]).shape == (13, 0)
    with pytest.raises(np.linalg.LinAlgError):
        wire_split.solve_contact(np.zeros_like(a), b)
    a = np.eye(13, dtype=complex)
    a[0, 0] = 1e-11
    with pytest.warns(wire_split.WireConditionWarning, match="rcond"):
        wire_split.solve_contact(a, b)
