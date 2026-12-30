"""Tests for affine_rust; kernel execution tests skip if libaffine_rust.so is absent."""
import sys

import numpy as np
import pytest

import affine_rust

requires_rust = pytest.mark.skipif(
    not affine_rust.is_available(),
    reason="libaffine_rust.so not compiled",
)


def _sample(nparams=5, nnz=16, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(nnz) + 1j * rng.standard_normal(nnz)
    coeffs = rng.standard_normal((nparams, nnz)) + 1j * rng.standard_normal((nparams, nnz))
    delta = rng.standard_normal(nparams)
    out = np.empty(nnz, dtype=np.complex128)
    return base, coeffs, delta, out


def _unaligned(shape, dtype):
    dtype = np.dtype(dtype)
    nbytes = int(np.prod(shape)) * dtype.itemsize
    raw = np.zeros(nbytes + 16, dtype=np.uint8)
    offset = 1
    while (raw.ctypes.data + offset) % 8 == 0:
        offset += 1
    return np.ndarray(shape, dtype=dtype, buffer=raw, offset=offset)


def test_validation_types_dtypes_and_byteorder():
    base, coeffs, delta, out = _sample()

    with pytest.raises(TypeError):
        affine_rust.assemble(base.tolist(), coeffs, delta, out)
    with pytest.raises(TypeError):
        affine_rust.assemble(base, coeffs, delta.tolist(), out)

    with pytest.raises(ValueError, match="dtype"):
        affine_rust.assemble(base.astype(np.complex64), coeffs, delta, out)
    with pytest.raises(ValueError, match="dtype"):
        affine_rust.assemble(base, coeffs.real.copy(), delta, out)
    with pytest.raises(ValueError, match="dtype"):
        affine_rust.assemble(base, coeffs, delta.astype(np.float32), out)
    with pytest.raises(ValueError, match="dtype"):
        affine_rust.assemble(base, coeffs, delta.astype(np.complex128), out)
    with pytest.raises(ValueError, match="dtype"):
        affine_rust.assemble(base, coeffs, delta, out.astype(np.complex64))

    swapped_c16 = np.dtype(np.complex128).newbyteorder()
    swapped_f8 = np.dtype(np.float64).newbyteorder()
    with pytest.raises(ValueError, match="dtype"):
        affine_rust.assemble(base.astype(swapped_c16), coeffs, delta, out)
    with pytest.raises(ValueError, match="dtype"):
        affine_rust.assemble(base, coeffs, delta.astype(swapped_f8), out)


def test_validation_ndim_shape_and_contiguity():
    base, coeffs, delta, out = _sample(nparams=3, nnz=8)

    with pytest.raises(ValueError, match="1D"):
        affine_rust.assemble(base[None, :], coeffs, delta, out)
    with pytest.raises(ValueError, match="2D"):
        affine_rust.assemble(base, coeffs.ravel(), delta, out)
    with pytest.raises(ValueError, match="1D"):
        affine_rust.assemble(base, coeffs, delta[:, None], out)
    with pytest.raises(ValueError, match="1D"):
        affine_rust.assemble(base, coeffs, delta, out[None, :])

    with pytest.raises(ValueError, match="coeffs shape"):
        affine_rust.assemble(base, np.zeros((3, 7), dtype=np.complex128), delta, out)
    with pytest.raises(ValueError, match="delta length"):
        affine_rust.assemble(base, coeffs, np.zeros(4, dtype=np.float64), out)
    with pytest.raises(ValueError, match="out length"):
        affine_rust.assemble(base, coeffs, delta, np.zeros(7, dtype=np.complex128))

    with pytest.raises(ValueError, match="C-contiguous"):
        affine_rust.assemble(np.zeros(16, dtype=np.complex128)[::2], coeffs, delta, out)
    with pytest.raises(ValueError, match="C-contiguous"):
        affine_rust.assemble(base, np.asfortranarray(coeffs), delta, out)
    with pytest.raises(ValueError, match="C-contiguous"):
        affine_rust.assemble(base, coeffs, np.zeros(6, dtype=np.float64)[::2], out)
    with pytest.raises(ValueError, match="C-contiguous"):
        affine_rust.assemble(base, coeffs, delta, np.zeros(16, dtype=np.complex128)[::2])


def test_validation_alignment_writability_and_overlap():
    base, coeffs, delta, out = _sample(nparams=3, nnz=8)

    with pytest.raises(ValueError, match="aligned"):
        affine_rust.assemble(_unaligned((8,), np.complex128), coeffs, delta, out)
    with pytest.raises(ValueError, match="aligned"):
        affine_rust.assemble(base, _unaligned((3, 8), np.complex128), delta, out)
    with pytest.raises(ValueError, match="aligned"):
        affine_rust.assemble(base, coeffs, _unaligned((3,), np.float64), out)
    with pytest.raises(ValueError, match="aligned"):
        affine_rust.assemble(base, coeffs, delta, _unaligned((8,), np.complex128))

    ro_out = out.copy()
    ro_out.flags.writeable = False
    with pytest.raises(ValueError, match="writable"):
        affine_rust.assemble(base, coeffs, delta, ro_out)

    with pytest.raises(ValueError, match="overlap"):
        affine_rust.assemble(base, coeffs, delta, base)
    buf = np.zeros(12, dtype=np.complex128)
    with pytest.raises(ValueError, match="overlap"):
        affine_rust.assemble(buf[:8], coeffs, delta, buf[4:12])
    with pytest.raises(ValueError, match="overlap"):
        affine_rust.assemble(base, coeffs, delta, coeffs[1])
    with pytest.raises(ValueError, match="overlap"):
        affine_rust.assemble(base, coeffs, out.view(np.float64)[:3], out)


def test_wrapper_error_mapping_and_missing_library(monkeypatch):
    base, coeffs, delta, out = _sample(nparams=2, nnz=4)

    if not affine_rust.is_available():
        with pytest.raises(FileNotFoundError, match="libaffine_rust.so"):
            affine_rust.assemble(base, coeffs, delta, out)

    recorded = []

    def fake_fn(*args):
        recorded.append(args)
        return 0

    monkeypatch.setattr(affine_rust, "_load", lambda: fake_fn)
    assert affine_rust.assemble(base, coeffs, delta, out) is None
    assert recorded == [(
        base.ctypes.data,
        coeffs.ctypes.data,
        delta.ctypes.data,
        out.ctypes.data,
        2,
        4,
    )]

    monkeypatch.setattr(affine_rust, "_load", lambda: (lambda *args: 4))
    with pytest.raises(RuntimeError, match="overlap"):
        affine_rust.assemble(base, coeffs, delta, out)


@requires_rust
@pytest.mark.parametrize("nparams", [0, 1, 2, 3, 4, 5, 7, 8, 9])
@pytest.mark.parametrize("nnz", [0, 1, 7, 1024, 1025, 4097])
def test_assemble_matches_numpy(nparams, nnz):
    base, coeffs, delta, out = _sample(nparams=nparams, nnz=nnz, seed=100 * nparams + nnz)
    out.fill(complex(np.nan, np.inf))

    result = affine_rust.assemble(base, coeffs, delta, out)
    assert result is None

    expected = base + delta @ coeffs if nparams else base.copy()
    np.testing.assert_allclose(out, expected, rtol=1e-13, atol=1e-13)


@requires_rust
def test_assemble_readonly_inputs_and_disjoint_slices():
    buf = np.arange(32, dtype=np.complex128) + 1j * np.arange(32, 0, -1, dtype=np.complex128)
    base = buf[:16]
    out = buf[16:]
    coeffs = np.vstack([base, base * (2.0 - 0.5j), np.conj(base)])
    delta = np.array([0.25, -1.5, 0.75], dtype=np.float64)

    for arr in (coeffs, delta):
        arr.flags.writeable = False
    base_ro = base.copy()
    base_ro.flags.writeable = False

    affine_rust.assemble(base_ro, coeffs, delta, out)
    np.testing.assert_allclose(out, base_ro + delta @ coeffs, rtol=1e-13, atol=1e-13)

    # Disjoint slice of the same parent buffer as `base` is allowed.
    affine_rust.assemble(base, coeffs, delta, out)
    np.testing.assert_allclose(out, base + delta @ coeffs, rtol=1e-13, atol=1e-13)

    # Overlapping read-only inputs (`base` aliasing `coeffs[0]`) are allowed.
    affine_rust.assemble(coeffs[0], coeffs, delta, out)
    np.testing.assert_allclose(out, coeffs[0] + delta @ coeffs, rtol=1e-13, atol=1e-13)


@requires_rust
def test_rust_ffi_boundary_guards():
    fn = affine_rust._load()
    base, coeffs, delta, out = _sample(nparams=2, nnz=8)

    assert fn(0, coeffs.ctypes.data, delta.ctypes.data, out.ctypes.data, 2, 8) == 1
    assert fn(base.ctypes.data + 1, coeffs.ctypes.data, delta.ctypes.data, out.ctypes.data, 2, 8) == 2
    assert fn(base.ctypes.data, coeffs.ctypes.data, delta.ctypes.data, out.ctypes.data, 2, sys.maxsize) == 3
    assert fn(base.ctypes.data, coeffs.ctypes.data, delta.ctypes.data, base.ctypes.data, 2, 8) == 4
    assert fn(base.ctypes.data, coeffs.ctypes.data, delta.ctypes.data, coeffs.ctypes.data, 2, 8) == 4
    assert fn(base.ctypes.data, coeffs.ctypes.data, out.ctypes.data, out.ctypes.data, 2, 8) == 4
    assert fn(0, 0, delta.ctypes.data, 0, 2, 0) == 0
