"""FP64 transport choices. Set KWANTGPU_LEGACY=1 to reproduce the old solver."""
import os
import warnings
from contextlib import contextmanager
from contextvars import ContextVar

from .precision import is_low_fp64_gpu


# Calibrated jointly on full FP64 Schur blocks. A small pivot can be
# dangerous even at modest growth. See benchmarks/tree_calibration.py.
PIVOT_LIMIT = 5.e-7
GROWTH_LIMIT = 5.e5

_legacy = ContextVar("kwantgpu_legacy", default=False)


@contextmanager
def legacy():
    """Run selective retries through the previous route in this context only."""
    token = _legacy.set(True)
    try:
        yield
    finally:
        _legacy.reset(token)


def enabled():
    return not _legacy.get() and os.environ.get("KWANTGPU_LEGACY") != "1"


# Call-local so nested solver layers cannot leak the diagnostic setting
# to a cached plan, the next call or another thread.
_unrepaired = ContextVar("kwantgpu_unrepaired", default=None)


@contextmanager
def no_retry():
    flags = set()
    token = _unrepaired.set(flags)
    try:
        yield flags
    finally:
        _unrepaired.reset(token)


@contextmanager
def subset(device, point, copies=1):
    """Restore the caller's indices after solving a slice of the batch."""
    outer = _unrepaired.get()
    if outer is None:
        yield
    else:
        with no_retry() as flags:
            yield
        outer.update((device+i+k, point+j) for i, j in flags for k in range(copies))


def retry_enabled():
    return _unrepaired.get() is None


def allow_fallback(error):
    """Keep capability dispatch, suppress numerical repeats in diagnostic mode."""
    flags = _unrepaired.get()
    if flags is None:
        return True
    import numpy as np
    # LinAlgError can also be a ValueError. Check it before discarding
    # flags from an unsupported route.
    if isinstance(error, (ArithmeticError, np.linalg.LinAlgError)):
        return False
    flags.clear()
    return True


def record_flags(mask):
    """Accept a point vector or a device-by-point array on either backend."""
    import numpy as np
    if hasattr(mask, "get"):
        mask = mask.get()
    flags = _unrepaired.get()
    flags.update((int(i), int(j)) for i, j in np.argwhere(np.atleast_2d(mask)))


def report_flags(flags, stats):
    if stats is not None:
        stats.update(flagged_indices=sorted(flags), flagged_points=len(flags))
    if flags:
        warnings.warn(f"{len(flags)} flagged point(s) left unrepaired (retry=False). "
                      "Their transmissions can be inaccurate.", RuntimeWarning, stacklevel=3)


def chain_budget(free, precision):
    # The budget is for formed edges. Products, pivots, solutions and the
    # memory pool also need headroom. Explicit caller budgets take precedence.
    if precision == "float64" and enabled():
        return min(8 * 2**30, free // 6)
    return min(2 * 2**30, free // 6)


def use_three_products():
    # Native complex GEMM wins on high-FP64 GPUs. Preserve mixed arithmetic.
    from .block_cuda import mixed_active
    return mixed_active() or not enabled() or is_low_fp64_gpu()


def real_tree(plan, precision, cuda):
    return (cuda and precision == "float64" and plan.hermitian and
            plan.n_sites >= 8000 and enabled() and plan.real_basis)


def _hopper():
    import cupy as cp
    return cp.cuda.Device().compute_capability == "90"


def early_tree_sweep(system, precision, npoints):
    """Hopper FP64 crossover, timed only on H100. Also require a real Hermitian basis."""
    return (precision == "float64" and npoints >= 8 and enabled()
            and len(system.sites) >= 8000 and len(system.leads) == 2
            and min(map(len, system.lead_interfaces)) >= 56
            and system.sites[0].family.norbs == 1 and _hopper())


_skip_tree = ContextVar("kwantgpu_skip_tree", default=False)


@contextmanager
def skip_tree():
    token = _skip_tree.set(True)
    try:
        yield
    finally:
        _skip_tree.reset(token)


def fixed_tree(system, batch):
    """Pick a fixed-point reduction before constructing a second geometry."""
    if batch < 32 or len(system.leads) < 2 or _skip_tree.get():
        return None
    size = len(system.sites)
    contacts = sum(map(len, system.lead_interfaces))
    if len(system.leads) >= 3 and contacts >= 128 and contacts * 10 >= size:
        return "apf"
    ndim = len(getattr(system.sites[0], "pos", ()))
    if (ndim == 3 and len(system.leads) == 2 and 256 <= contacts <= 800
            and system.sites[0].family.norbs == 1):
        return "real" if is_low_fp64_gpu() else "apf"
    if ndim != 2:
        return None
    if size >= 8000:
        return "real"
    if len(system.leads) >= 3 and size >= 3000:
        return "fused"
    if len(system.leads) == 2 and size >= 512:
        if batch < 128 and os.environ.get("KWANTGPU_EARLY_TREE") != "1":
            return None
        norb = system.sites[0].family.norbs
        if batch < 128:
            if (norb == 1 and contacts <= 16 and not hasattr(system, "_entry_map")
                    and os.environ.get("KWANTGPU_TREE_TILES") == "1"):
                return "fused"
            return "fused" if norb and norb * contacts >= 80 else None
        if norb == 1 and contacts <= 16:
            return "fused"
        if norb and norb * contacts >= 80 and (is_low_fp64_gpu() or batch < 512):
            return "fused"
    return None


def fold_kernel(width, batch, bond, low_fp64):
    if not low_fp64 and 48 <= width <= 160 and batch >= 64 and bond <= 4:
        return "fused"
    return "native"
