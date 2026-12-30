"""Kwant 1.5 real-space observables, including sweeps and device batches."""
from collections.abc import Iterator, Mapping
import os
from weakref import WeakKeyDictionary

import kwant
from kwant._common import deprecate_args, ensure_isinstance
from kwant.solvers.common import GreensFunction, WaveFunction
import numpy as np
from scipy import sparse

from . import cudss_batch
from .cuda_lane import active
from .precision import normalize_precision
from .surface import _is_hermitian_batch, _to_backend_array


# The scalar API does not own the user's finalized system. Retain a single
# gather plan and at most the last validated contact block per constant lead.
_geometry = WeakKeyDictionary()
_constant_leads = WeakKeyDictionary()


def wave_function(sys, energy=0, args=(), check_hermiticity=True, *, params=None):
    """Incoming waves in Kwant mode order, or a list of callables for a sweep."""
    return evaluate(sys, "wave_function", energy, args, check_hermiticity, params=params)


def ldos(sys, energy=0, args=(), check_hermiticity=True, *, params=None):
    """Local density per orbital, or a list of orbital arrays for a sweep."""
    return evaluate(sys, "ldos", energy, args, check_hermiticity, params=params)


def greens_function(sys, energy=0, args=(), out_leads=None, in_leads=None,
                    check_hermiticity=True, *, params=None):
    """Kwant retarded GreensFunction, or a list of them for a sweep."""
    return evaluate(sys, "greens_function", energy, args, check_hermiticity,
                    params=params, in_leads=in_leads, out_leads=out_leads)


class _Waves(WaveFunction):
    """Kwant's callable interface with eager, shared-factorization solves."""

    def __init__(self, data, leads, counts):
        self.modes_leads = leads
        self.num_orb = data.shape[1]
        self._data = data
        self._starts = np.r_[0, np.cumsum(counts)]

    def __call__(self, lead):
        if lead not in self.modes_leads:
            raise ValueError("Scattering wave functions for leads with only "
                             "self-energy are undefined.")
        return self._data[self._starts[lead]:self._starts[lead + 1]].copy()


def _points(energy, args, params):
    many = isinstance(params, (list, tuple, Iterator))
    vector = (isinstance(energy, (list, tuple, range, Iterator))
              or isinstance(energy, np.ndarray) and energy.ndim > 0)
    if not (many or vector):
        return [(energy, params)], False
    if args:
        raise TypeError("Use params instead of positional args for a sweep")
    if isinstance(energy, np.ndarray) and energy.ndim != 1:
        raise ValueError("Expected a one-dimensional energy sweep")
    if vector:
        energy = list(energy)
    if many:
        params = list(params)
    else:
        params = [{} if params is None else params] * len(energy)
    if not vector:
        energy = [energy] * len(params)
    if len(energy) != len(params):
        raise ValueError("Expected one energy per parameter dictionary")
    if not all(isinstance(p, Mapping) for p in params):
        raise TypeError("Every sweep point must be a parameter mapping")
    return [(e, dict(p)) for e, p in zip(energy, params)], True


def _leads(system, kind, check, incoming, outgoing):
    ensure_isinstance(system, kwant.system.System)
    if kind == "greens_function":
        all_leads = list(range(len(system.lead_interfaces)))
        incoming = all_leads if incoming is None else list(incoming)
        outgoing = all_leads if outgoing is None else list(outgoing)
        if np.any(np.diff(incoming) <= 0) or np.any(np.diff(outgoing) <= 0):
            raise ValueError("Lead lists must be sorted and with unique entries.")
        if not incoming or not outgoing:
            raise ValueError("No output is requested.")
        return incoming, outgoing
    modes = [i for i, lead in enumerate(system.leads)
             if not kwant.system.is_selfenergy_lead(lead)]
    if kind == "ldos":
        if not check:
            raise NotImplementedError("ldos for non-Hermitian Hamiltonians "
                                      "is not implemented yet.")
        if len(modes) != len(system.leads):
            raise NotImplementedError("ldos for leads with only "
                                      "self-energy is not implemented yet.")
    return modes, None


def _layout(system):
    ranges = getattr(system, "site_ranges", None)
    if not ranges:
        return None
    return np.repeat([r[1] for r in ranges[:-1]], np.diff([r[0] for r in ranges]))


class _Deltas:
    """One sparse injection map shared by the full and reduced equations."""

    def __init__(self, xp, norb, values, sites, term, check, finite):
        self.values = None
        self.count = 1
        self.rows = self.cols = self.src = np.empty(0, np.int64)
        self.coef = None
        if values is None:
            return
        if norb is None:
            raise ValueError("Set norbs on the lattice for onsite_deltas")
        v = _to_backend_array(values, xp)
        if v.ndim not in (2, 4) or v.dtype.kind not in "fiuc" or len(v) < 1:
            raise ValueError("Expected a nonempty 2D or 4D numeric onsite_deltas")
        if finite and not bool(xp.isfinite(v).all()):
            raise ValueError("Nonfinite onsite_deltas")
        sel = np.arange(len(norb)) if sites is None else np.asarray(sites, np.intp)
        if (sel.ndim != 1 or np.any(sel < 0) or np.any(sel >= len(norb))
                or len(np.unique(sel)) != len(sel)):
            raise ValueError("sites must be a 1D array of unique valid site indices")
        offsets = np.r_[0, np.cumsum(norb)]
        if v.ndim == 4:
            mode = "matrix_site"
            if (not len(sel) or v.shape[1:] != (len(sel), norb[sel[0]], norb[sel[0]])
                    or np.any(norb[sel] != v.shape[2])):
                raise ValueError("Matrix onsite_deltas must match selected site orbitals")
            if check and not _is_hermitian_batch(v, xp):
                raise ValueError("onsite_deltas is not Hermitian")
        else:
            if v.shape[1] == len(sel):
                mode = "scalar_site"
            elif sites is None and v.shape[1] == offsets[-1]:
                mode = "diag_orb"
            else:
                raise ValueError("Expected one shift per selected site or per orbital")
            if check and v.dtype.kind == "c" and v.size and not bool(
                    xp.abs(v.imag).max() <= 1e-13 * xp.abs(v).max() + 1e-300):
                raise ValueError("onsite_deltas is not Hermitian")
        if term is not None:
            term = np.asarray(term, dtype=complex)
            if (mode != "scalar_site" or term.ndim != 2 or term.shape[0] != term.shape[1]
                    or np.any(norb[sel] != term.shape[0]) or not np.isfinite(term).all()):
                raise ValueError("matrix_term requires matching scalar site shifts")
            if check and not _is_hermitian_batch(term, np):
                raise ValueError("matrix_term is not Hermitian")
        if mode == "scalar_site" and sites is None and term is None:
            # Avoid a Python loop and a tiny index array per site on every
            # repeated batch. This is the identity shift on each site.
            self.rows = self.cols = np.arange(offsets[-1])
            self.src = np.repeat(sel, norb)
            self.coef = 1.
        else:
            self.rows, self.cols, self.src, self.coef = cudss_batch._prepare_delta_entries(
                mode, sel, offsets, norb, offsets[-1], term, v.shape[-1])
        self.count = len(v)
        self.values = v.reshape(len(v), -1)

    def add(self, lhs, i):
        if self.values is None:
            return lhs
        row = _to_backend_array(self.values[i], np)
        return lhs + sparse.csr_matrix((row[self.src] * self.coef,
                                        (self.rows, self.cols)), shape=lhs.shape)


class _Point:
    """One open system, with optional elimination of the lead amplitudes."""

    scattering = original = None

    def __init__(self, system, energy, args, params, check, incoming, outgoing, *, contact=None):
        if contact is not None:
            self.lhs, self.rhs, self.counts, self.scattering = contact
            self.n = self.lhs.shape[0]
            self.keep = np.arange(self.n)
            self.propagating = None
            self.original = (system, energy, args, params, check, incoming, outgoing)
            return
        green = outgoing is not None
        eq, self.info = cudss_batch._get_builder()._make_linear_sys(
            system, incoming, energy, args, check, green, params=params)
        self.lhs = cudss_batch._as_csr_matrix(eq.lhs).astype(complex, copy=False)
        self.n = int(eq.num_orb)
        self.counts = [a.shape[1] for a in eq.rhs]
        # If no requested lead matches, let GreensFunction perform Kwant's
        # own indexing checks with a zero-column result.
        self.rhs = (sparse.hstack([sparse.csc_matrix(a) for a in eq.rhs],
                                  format="csc", dtype=complex) if eq.rhs else
                    sparse.csc_matrix((self.lhs.shape[0], 0), dtype=complex))
        self.rhs.sum_duplicates()
        if green:
            self.keep = np.concatenate([idx for i, idx in enumerate(eq.indices)
                                        if i in outgoing])
        else:
            self.keep = np.arange(self.n)
        self.propagating = None
        if not green and check and len(incoming) == len(system.leads):
            self.propagating = np.concatenate(eq.indices) if eq.indices else np.empty(0, int)

    def shape(self, kind):
        if kind == "ldos":
            return (self.n,)
        if kind == "wave_function":
            return (self.rhs.shape[1], self.n)
        return (len(self.keep), self.rhs.shape[1])

    def stock(self, kind, delta, device):
        """Use Kwant's default factorization on the same (possibly shifted) CSR."""
        if self.original is not None:
            return _Point(*self.original).stock(kind, delta, device)
        solver = kwant.solvers.default.hidden_instance
        if not self.rhs.shape[1]:
            return np.zeros(self.shape(kind), float if kind == "ldos" else complex)
        a = delta.add(self.lhs, device)
        lu = solver._factorized(a.asformat(solver.lhsformat))
        if kind == "ldos":
            result = np.zeros(self.n)
            for j in range(0, self.rhs.shape[1], solver.nrhs):
                psi = solver._solve_linear_sys(lu, self.rhs[:, j:j + solver.nrhs],
                                               slice(self.n))
                result += (np.abs(psi)**2).sum(axis=1)
            return result / (2 * np.pi)
        data = solver._solve_linear_sys(lu, self.rhs, self.keep)
        return data.T if kind == "wave_function" else data


def _cache_key(points, check, incoming, outgoing, delta, device):
    # Only Scan declares the system immutable. Avoid caching mutable inputs.
    params = []
    for e, p in points:
        if not np.isscalar(e) or any(not np.isscalar(v) for v in (p or {}).values()):
            return None
        params.append((type(e), e, tuple((k, type(v), v) for k, v in (p or {}).items())))
    return (device, tuple(params), check, tuple(incoming),
            None if outgoing is None else tuple(outgoing),
            delta.rows.tobytes(), delta.cols.tobytes())


def _use_gpu(system, count, out):
    import kwantgpu

    if (os.environ.get("KWANTGPU_BACKEND", "auto") == "auto" and out == "numpy"
            and kwant.solvers.default.smodule.__name__ == "kwant.solvers.mumps"):
        ranges = getattr(system, "site_ranges", None)
        # Single-energy H100 controls (including fresh Kwant assembly)
        # lose at 128 orbitals, break even at 512 and win at 2048.
        if ranges and count == 1 and ranges[-1][2] <= 512:
            return False
    return kwantgpu._use_gpu(system, count, specialized=True)


def evaluate(sys, kind, energy=0, args=(), check_hermiticity=None, *, params=None,
             in_leads=None, out_leads=None, onsite_deltas=None, sites=None,
             matrix_term=None, out="numpy", check_finite=True, chunk_bytes=None,
             precision=None):
    from .scan import Scan

    scan = sys if isinstance(sys, Scan) else None
    system = scan.system if scan else sys
    if scan and check_hermiticity is None:
        check_hermiticity = scan.check
    check = check_hermiticity
    prec = normalize_precision(precision if precision is not None else
                               scan.precision if scan else "float64")
    if prec != "float64":
        raise ValueError(f"{kind} supports only precision='float64'")
    if out not in ("numpy", "cupy", "dlpack"):
        raise ValueError("out must be 'numpy', 'cupy', or 'dlpack'")
    if chunk_bytes is not None and chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    points, many = _points(energy, args, params)
    if not points:
        return []
    if onsite_deltas is None and (sites is not None or matrix_term is not None):
        raise ValueError("sites and matrix_term require onsite_deltas")
    array = onsite_deltas is not None or out != "numpy"
    size = getattr(onsite_deltas, "shape", (1,))
    gpu = _use_gpu(system, len(points) * (size[0] if size else 1), out)
    if out == "cupy" and not gpu:
        raise RuntimeError("out='cupy' requires a CUDA backend")
    incoming, outgoing = _leads(system, kind, check, in_leads, out_leads)
    stats = dict(method="cpu", backend="cpu", precision=prec, points=len(points),
                 retries=0, residual_retries=0, cudss_refinements=0,
                 cpu_retries=0, residual=0., initial_residual=0.)
    if scan:
        scan.stats = stats
    if not gpu and not array:
        options = dict(args=args, check_hermiticity=check)
        if outgoing is not None:
            options.update(in_leads=incoming, out_leads=outgoing)
        results = [getattr(kwant, kind)(system, e, params=p, **options) for e, p in points]
        return results if many else results[0]
    if args:
        deprecate_args()
    xp = np
    if gpu:
        import cupy as xp
    norb = _layout(system)
    delta = _Deltas(xp, norb, onsite_deltas, sites, matrix_term, check, check_finite)
    stats.update(devices=delta.count, points=len(points) * delta.count)
    cache = scan._observable_cache if scan and gpu and not args else {}
    key = (_cache_key(points, check, incoming, outgoing, delta, xp.cuda.Device().id)
           if scan and gpu and not args else None)
    if key is not None:
        key = kind, key
    lead_cache = scan._observable_leads if key is not None else None

    def assemble(e, p):
        contact = None
        if gpu and outgoing is None and not args and norb is not None:
            from .interior_contacts import compact
            contact = compact(system, e, p, check, incoming, norb, kind == "ldos", lead_cache)
        return _Point(system, e, args, p, check, incoming, outgoing, contact=contact)

    # Bound host assembly and the GPU copies of the sparse input separately
    # from solve workspace. Keep at most one such window in the Scan.
    window = len(points)
    if norb is not None and window > 1:
        contacts = sum(norb[iface].sum() for iface in system.lead_interfaces)
        estimate = 32 * (8 * int(norb.sum()) + 4 * int(contacts)**2)
        window = max(1, min(window, 512 * 2**20 // max(1, estimate)))
    if gpu and not active.acquire(blocking=False):
        raise RuntimeError("A transport solver is already active in this process")
    results = []
    try:
        for start in range(0, len(points), window):
            if key is None or cache.get("key") != key or window < len(points):
                cache.clear()
                equations = [assemble(e, p) for e, p in points[start:start + window]]
                cache.update(key=key, equations=equations)
            equations = cache["equations"]
            if gpu:
                from .interior import solve
                chunk = solve(system, norb, equations, kind, delta, out, chunk_bytes,
                              cache, stats, bool(scan))
            else:
                chunk = [np.stack([eq.stock(kind, delta, i) for i in range(delta.count)])
                         for eq in equations]
            for eq, data in zip(equations, chunk):
                if array:
                    results.append(data)
                elif kind == "greens_function":
                    results.append(GreensFunction(data[0], eq.info, outgoing, incoming, check))
                elif kind == "wave_function":
                    results.append(_Waves(data[0], incoming, eq.counts))
                else:
                    results.append(data[0])
    finally:
        if gpu:
            active.release()
    if array:
        if not many:
            return results[0]
        if all(x.shape == results[0].shape for x in results):
            return (np if isinstance(results[0], np.ndarray) else xp).stack(results, axis=1)
        # A channel can open or close within a wave-function sweep.
        return results
    return results if many else results[0]
