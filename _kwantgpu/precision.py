"""Precision specifiers shared by Scan, TransmissionBatch and the CUDA kernels.

``"float64"`` (the default) is native FP64. ``"float32"`` opts into FP32 /
complex64 device work. ``"mixed"`` keeps FP64 accuracy on GPUs with a weak FP64
rate by routing wide complex128 solves and GEMMs through FP32 LU with Ozaki
INT8 iterative refinement (native FP64 below the measured crossover widths and
for any slice that does not converge). ``"auto_fp64"`` selects ``"mixed"`` on
consumer / workstation GPUs (FP64:FP32 = 1:64) and ``"float64"`` elsewhere.
"""
import numpy as np

PRECISIONS = ("float64", "float32", "mixed")
_ALIASES = {
    "float64": "float64", "fp64": "float64", "double": "float64",
    "float32": "float32", "fp32": "float32", "single": "float32",
    "mixed": "mixed", "fp64_fp32": "mixed", "fp64_emulated": "mixed",
    "emulated": "mixed", "fp64_via_fp32": "mixed",
}
# CUDA compute capabilities. Consumer / workstation parts run FP64 at 1:64 (or
# 1:32) of FP32; the datacenter parts below run it at 1:2.
LOW_FP64_CC = frozenset({"75", "86", "87", "89", "120", "121"})
DATACENTER_CC = frozenset({"70", "72", "80", "90", "100"})


def is_low_fp64_gpu(device=None):
    """True if the current CUDA device has a weak FP64 rate (CC 7.5/8.6/8.9/12.0)."""
    try:
        import cupy as cp
        dev = cp.cuda.Device() if device is None else cp.cuda.Device(device)
        cc = str(dev.compute_capability)
    except Exception:  # no CUDA / CuPy: nothing to accelerate
        return False
    if cc in DATACENTER_CC:
        return False
    return cc in LOW_FP64_CC


def normalize_precision(precision):
    """Return ``"float64"``, ``"float32"`` or ``"mixed"``."""
    if isinstance(precision, str):
        key = precision.lower()
        if key == "auto_fp64":
            return "mixed" if is_low_fp64_gpu() else "float64"
        if key in _ALIASES:
            return _ALIASES[key]
    elif isinstance(precision, np.dtype):
        if precision == np.dtype(np.float64):
            return "float64"
        if precision == np.dtype(np.float32):
            return "float32"
    elif precision is np.float64:
        return "float64"
    elif precision is np.float32:
        return "float32"
    raise ValueError(
        f"Unsupported precision {precision!r}; expected 'float64', 'float32', "
        "'mixed' (aliases 'fp64_fp32', 'fp64_emulated', 'emulated') or 'auto_fp64'")
