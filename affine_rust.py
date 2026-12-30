"""Optional ctypes wrapper for the Rust affine sparse-value assembly kernel.

Build the shared library alongside this file with:
    rustc --edition=2021 --crate-type cdylib -O affine_rust.rs -o libaffine_rust.so
"""
from ctypes import CDLL, c_int32, c_size_t, c_void_p
from pathlib import Path
import sys

import numpy as np

LIB_PATH = Path(__file__).with_name("libaffine_rust.so")
_BUILD_CMD = "rustc --edition=2021 --crate-type cdylib -O affine_rust.rs -o libaffine_rust.so"
_COMPLEX128 = np.dtype(np.complex128)
_FLOAT64 = np.dtype(np.float64)
_F64_ALIGN = _FLOAT64.alignment
_STATUS_ERRORS = {
    1: "null buffer pointer",
    2: "unaligned buffer pointer",
    3: "buffer size overflow",
    4: "output buffer overlaps an input buffer",
    5: "unexpected panic in Rust kernel",
}

_lib = None
_fn = None


def _load():
    """Lazily load and cache the C-ABI kernel via ctypes.CDLL (releases GIL)."""
    global _lib, _fn
    if _fn is not None:
        return _fn
    if not LIB_PATH.is_file():
        raise FileNotFoundError(f"{LIB_PATH} not found; build with: {_BUILD_CMD}")
    lib = CDLL(str(LIB_PATH))
    fn = lib.affine_assemble_complex128
    fn.argtypes = (c_void_p, c_void_p, c_void_p, c_void_p, c_size_t, c_size_t)
    fn.restype = c_int32
    _lib = lib
    _fn = fn
    return fn


def is_available() -> bool:
    """Return True if libaffine_rust.so exists and loads cleanly."""
    try:
        _load()
    except OSError:
        return False
    return True


def _check_array(arr, name: str, dtype: np.dtype, ndim: int, *, writeable: bool = False) -> None:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(arr).__name__}")
    if arr.dtype != dtype:
        raise ValueError(f"{name} must have native dtype {dtype}, got {arr.dtype}")
    if arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got {arr.ndim}D")
    if not arr.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    if not arr.flags.aligned or (arr.nbytes and arr.ctypes.data % _F64_ALIGN != 0):
        raise ValueError(f"{name} must be {_F64_ALIGN}-byte aligned")
    if arr.nbytes and arr.ctypes.data == 0:
        raise ValueError(f"{name} has a null data pointer")
    if writeable and not arr.flags.writeable:
        raise ValueError(f"{name} must be writable")


def assemble(base: np.ndarray, coeffs: np.ndarray, delta: np.ndarray, out: np.ndarray) -> None:
    """Fill C-contiguous complex128 ``out[nnz]`` with ``base + delta @ coeffs``."""
    _check_array(base, "base", _COMPLEX128, 1)
    _check_array(coeffs, "coeffs", _COMPLEX128, 2)
    _check_array(delta, "delta", _FLOAT64, 1)
    _check_array(out, "out", _COMPLEX128, 1, writeable=True)

    nnz = base.shape[0]
    nparams, coeffs_nnz = coeffs.shape
    if coeffs_nnz != nnz:
        raise ValueError(f"coeffs shape {coeffs.shape} does not match base length {nnz}")
    if delta.shape[0] != nparams:
        raise ValueError(f"delta length {delta.shape[0]} does not match coeffs rows {nparams}")
    if out.shape[0] != nnz:
        raise ValueError(f"out length {out.shape[0]} does not match base length {nnz}")

    if (
        base.nbytes != nnz * 16
        or coeffs.nbytes != nparams * nnz * 16
        or delta.nbytes != nparams * 8
        or out.nbytes != nnz * 16
        or max(base.nbytes, coeffs.nbytes, delta.nbytes, out.nbytes) > sys.maxsize
    ):
        raise ValueError("invalid or oversized array byte length")

    if out.nbytes:
        out_lo = out.ctypes.data
        out_hi = out_lo + out.nbytes
        for name, arr in (("base", base), ("coeffs", coeffs), ("delta", delta)):
            if arr.nbytes:
                lo = arr.ctypes.data
                if out_lo < lo + arr.nbytes and lo < out_hi:
                    raise ValueError(f"out must not overlap with {name}")

    fn = _load()
    status = fn(
        base.ctypes.data if base.nbytes else 0,
        coeffs.ctypes.data if coeffs.nbytes else 0,
        delta.ctypes.data if delta.nbytes else 0,
        out.ctypes.data if out.nbytes else 0,
        nparams,
        nnz,
    )
    if status != 0:
        detail = _STATUS_ERRORS.get(status, f"unknown error code {status}")
        raise RuntimeError(f"affine_assemble_complex128 failed: {detail}")
