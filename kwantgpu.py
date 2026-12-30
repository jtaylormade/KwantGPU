"""Kwant 1.5 smatrix compatibility layer. Use 'import kwantgpu as kwant'.

Ordinary calls use Kwant's standard assembly with cuDSS when available.
The opt-in affine_wire context prepares the faster restricted wire model.
This module never modifies the installed Kwant package.
"""
import atexit
import os
from collections.abc import Mapping, Iterator
from contextlib import contextmanager
import runpy
import sys as _sys
from pathlib import Path
from threading import current_thread, main_thread, RLock
from contextvars import ContextVar
from importlib.util import find_spec

import kwant as _kwant
import numpy as np

from _kwantgpu.scan import Scan
from _kwantgpu.observables import greens_function, ldos, wave_function
from _kwantgpu.compiled import CompiledSweep, compile_sweep
from _kwantgpu.cuda_lane import active
from _kwantgpu.reuse import ReusingSolver, _equations, refinement_steps
from _kwantgpu.pipeline import TransportPipeline
from _kwantgpu.wire_contacts import WireContacts
from _kwantgpu.wire_grid import WireGrid, _real
from _kwantgpu.wire_sweep import WireSession

_stock_smatrix = _kwant.smatrix
_cached = None
_cache_device = None
_activation = RLock()
__all__ = [*_kwant.__all__, "smatrix_batch", "compile_sweep", "Scan", "WireGrid", "affine_wire", "cuda_available",
           "clear_cache", "activated"]
_current = ContextVar("kwantgpu_prepared_wire", default=None)


def __getattr__(name):
    """Pass Builder, lattice, plot and the rest of Kwant's API through."""
    return getattr(_kwant, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_kwant)))


def cuda_available():
    """Check the optional CUDA stack without requiring it for CPU users."""
    if any(find_spec(name) is None for name in ("cupy", "cuda", "nvmath")):
        return False
    try:
        from cuda.bindings import runtime
        from nvmath.bindings import cudss
        status, count = runtime.cudaGetDeviceCount()
        return not status and count > 0
    except (ImportError, OSError, RuntimeError):
        return False


def _use_gpu(system, points=1, *, specialized=False):
    """Avoid CUDA startup on small, short sweeps with stock MUMPS available."""
    backend = os.environ.get("KWANTGPU_BACKEND", "auto")
    if backend not in ("auto", "cpu", "cuda"):
        raise ValueError("KWANTGPU_BACKEND must be auto, cpu or cuda")
    if backend == "cpu":
        return False
    if (backend == "auto" and not specialized and points <= 6
            and _kwant.solvers.default.smodule.__name__ == "kwant.solvers.mumps"):
        ranges = getattr(system, "site_ranges", None)
        if ranges is not None and len(ranges) and ranges[-1][2] <= 4608:
            return False
    available = cuda_available()
    if backend == "cuda" and not available:
        raise RuntimeError("KWANTGPU_BACKEND=cuda requested but CUDA is unavailable")
    return available


def smatrix(sys, energy=0, args=(), out_leads=None, in_leads=None,
            check_hermiticity=True, *, params=None):
    """Same call signature and return type as kwant.smatrix.

    One scalar energy and one mapping return a single SMatrix. A list of
    parameter mappings or a vector of energies requests a batch and returns
    an ordered list. Arrays inside a mapping remain Hamiltonian parameters.

    Stock Kwant handles small models with MUMPS, CPU-only installs and
    calls outside an active affine_wire contract. Set KWANTGPU_BACKEND to
    cuda or cpu to override automatic selection. Solver failures propagate.
    """
    many_params = isinstance(params, (list, tuple, Iterator))
    many_energies = (isinstance(energy, (list, tuple, range, Iterator))
                     or isinstance(energy, np.ndarray) and energy.ndim > 0)
    grid = isinstance(sys, WireGrid)
    if many_params or many_energies or grid or isinstance(sys, (CompiledSweep, Scan)):
        if args:
            raise TypeError("Use params instead of positional args for a sweep")
        if many_energies:
            if isinstance(energy, np.ndarray) and energy.ndim != 1:
                raise ValueError("Expected a one-dimensional energy sweep")
            energy = list(energy)
        if not many_params:
            params = [params if params is not None else {}] * (len(energy) if many_energies else 1)
        results = smatrix_batch(sys, energy, params=params, in_leads=in_leads,
                                out_leads=out_leads, check_hermiticity=check_hermiticity)
        return results if many_params or many_energies else results[0]
    run = _current.get()
    if (run is not None and sys is run.system and energy == run.energy
            and not args and out_leads is None and in_leads is None
            and check_hermiticity is True and isinstance(params, dict)
            and params.keys() == {"gate", "bond"}):
        return run.sweep([(params["gate"], params["bond"])])[0]
    options = dict(args=args, out_leads=out_leads, in_leads=in_leads,
                   check_hermiticity=check_hermiticity, params=params)
    if run is not None or not _use_gpu(sys):
        return _stock_smatrix(sys, energy, **options)
    if not active.acquire(blocking=False):
        raise RuntimeError("A transport solver is already active in this process")
    try:
        # Keep at most one analyzed pattern. CUDA objects stay on the thread
        # and device that created them. Never cache numeric results or callbacks.
        global _cached, _cache_device
        from cuda.bindings import runtime
        status, device = runtime.cudaGetDevice()
        if status:
            raise RuntimeError(f"Cannot determine CUDA device ({status})")
        if current_thread() is not main_thread() or (
                _cached is not None and device != _cache_device):
            with ReusingSolver() as solver:
                solver.refinement = refinement_steps(sys)
                return solver.smatrix(sys, energy, **options)
        if _cached is None:
            _cached, _cache_device = ReusingSolver(), device
            atexit.register(clear_cache)
        _cached.refinement = refinement_steps(sys)
        return _cached.smatrix(sys, energy, **options)
    finally:
        active.release()


def clear_cache():
    """Release scalar solver analyses and cached lead blocks on the main thread."""
    from _kwantgpu.observables import _geometry, _constant_leads
    global _cached, _cache_device
    if _cached is None and not _geometry and not _constant_leads:
        return
    if current_thread() is not main_thread() or not active.acquire(blocking=False):
        raise RuntimeError("Clear the cache on the idle main thread")
    try:
        _geometry.clear()
        _constant_leads.clear()
        if _cached is None:
            return
        import cupy as cp
        with cp.cuda.Device(_cache_device):
            _cached.close()
        _cached = _cache_device = None
        atexit.unregister(clear_cache)
    finally:
        active.release()


def _grid_system(grid):
    """Build an equivalent stock Kwant device on a CPU-only installation."""
    from _kwantgpu.model import wire
    base = grid.onsite
    slope = grid.envelope.reshape(base.shape)

    def onsite(site, gate):
        x, y = site.tag
        return base[x, y] + gate * slope[x, y]

    def barrier(a, b, bond):
        return -1 + bond * grid.profile[a.tag[1]]

    return wire(grid.width, grid.length, onsite=onsite, barrier=barrier)


def smatrix_batch(sys, energy=None, *, params, in_leads=None, out_leads=None,
                  check_hermiticity=True, affine=False):
    """Return a list of Kwant SMatrix objects, one per parameter dictionary.

    Supply a finalized system and either a scalar energy (default 0) or an
    energy per point. Ordinary calls accept arbitrary Kwant callbacks. Do not
    mutate values held inside params while the batch is running.

    For a fixed-energy rectangular wire use WireGrid (energy defaults to the
    grid energy), or declare affine=True on a finalized system subject to
    the affine_wire contract. Supply gate and bond at each point. This path
    automatically groups equal gates and schedules the split solves.
    WireGrid and affine=True use cuDSS only for factorization. The FP64
    residual test does not cover them. Cross-check important results with
    an ordinary call on the finalized system outside any wire session.
    """
    if isinstance(params, Mapping):
        raise TypeError("Pass an iterable of parameter dictionaries")
    points = []
    for point in params:
        if not isinstance(point, Mapping):
            raise TypeError("Every sweep point must be a parameter mapping")
        points.append(dict(point))
    grid = isinstance(sys, WireGrid)
    if energy is None:
        energy = sys.energy if grid else 0
    if isinstance(energy, np.ndarray) and energy.ndim == 0:
        energy = energy.item()
    scalar = np.isscalar(energy)
    energies = [energy] * len(points) if scalar else list(energy)
    if len(energies) != len(points):
        raise ValueError("Expected one energy per parameter dictionary")
    if not points:
        return []
    if isinstance(sys, Scan):
        if affine:
            raise ValueError("Set affine on the Scan itself")
        return sys._run(points, energies, check_hermiticity, in_leads, out_leads)
    if isinstance(sys, CompiledSweep):
        if affine:
            raise ValueError("The sweep is already compiled")
        # On small compressed matrices a CPU solve is cheaper than CUDA startup.
        cpu_local = (sys.method == "local" and sys.size <= 64 and
                     os.environ.get("KWANTGPU_BACKEND", "auto") == "auto")
        gpu = not cpu_local and _use_gpu(sys.system, len(points), specialized=True)
        return sys.solve(points, energies, gpu=gpu,
                         check=check_hermiticity, in_leads=in_leads, out_leads=out_leads)
    run = _current.get()
    if (run is not None and sys is run.system and all(e == run.energy for e in energies)
            and in_leads is None and out_leads is None and check_hermiticity is True
            and all(p.keys() == {"gate", "bond"} for p in points)):
        return list(run.sweep([(p["gate"], p["bond"]) for p in points]))
    if grid or affine:
        if (in_leads is not None or out_leads is not None or check_hermiticity is not True
                or not scalar or (grid and energy != sys.energy)):
            raise ValueError("Wire batches require all leads and one fixed energy")
        if any(p.keys() != {"gate", "bond"} for p in points):
            raise ValueError("Wire batches require gate and bond at each point")
        pairs = [(_real("gate", p["gate"]), _real("bond", p["bond"])) for p in points]
        if _use_gpu(sys, len(points), specialized=True):
            if grid:
                with WireSession(sys) as session:
                    return list(session.sweep(pairs)[0])
            with affine_wire(sys, energy, cache_gates=0) as prepared:
                return list(prepared.sweep(pairs))
        if grid:
            sys = _grid_system(sys).precalculate(energy, what="modes")
    options = dict(in_leads=None if in_leads is None else list(in_leads),
                   out_leads=None if out_leads is None else list(out_leads),
                   check_hermiticity=check_hermiticity)
    if grid or affine or run is not None or not _use_gpu(sys, len(points)):
        return [_stock_smatrix(sys, e, params=p, **options)
                for e, p in zip(energies, points)]
    from cuda.bindings import runtime
    status, device = runtime.cudaGetDevice()
    if status:
        raise RuntimeError(f"Cannot determine CUDA device ({status})")
    with TransportPipeline(sys, device=device) as pipeline:
        futures = [pipeline.submit(e, params=p, **options) for e, p in zip(energies, points)]
        return [future.result() for future in futures]


@contextmanager
def activated():
    """Temporarily route new kwant.smatrix lookups to this module process-wide."""
    default = _kwant.solvers.default
    with _activation:
        previous = _kwant.smatrix, default.smatrix
        _kwant.smatrix = default.smatrix = smatrix
        try:
            yield
        finally:
            _kwant.smatrix, default.smatrix = previous


def main():
    """Run a script or module unchanged with opt-in process-wide dispatch."""
    argv = _sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help") or argv == ["-m"]:
        print("usage: python -m kwantgpu (script.py | -m module) [args ...]")
        return 0 if argv and argv[0] != "-m" else 2
    before = _sys.argv, _sys.path[:]
    try:
        with activated():
            if argv[0] == "-m":
                _sys.argv = argv[1:]
                runpy.run_module(argv[1], run_name="__main__", alter_sys=True)
            else:
                _sys.argv = argv
                _sys.path.insert(0, str(Path(argv[0]).resolve().parent))
                runpy.run_path(argv[0], run_name="__main__")
    finally:
        _sys.argv, _sys.path[:] = before


def _probe(system, energy, gate, bond):
    matrix = system.hamiltonian_submatrix(
        sparse=True, params=dict(gate=gate, bond=bond)).tocsr()
    matrix.setdiag(matrix.diagonal() - energy)
    return matrix


def _separate_shifts(system, width, n):
    """Can we skip constant matrix entries on both unit-shift probes?

    This optimization is specific to Kwant 1.5's finalized Builder layout.
    All other layouts use ordinary Hamiltonian probes. At zero the full
    matrix has already been evaluated. Verify which entries can change.
    """
    if (type(system) is not _kwant.builder.FiniteSystem
            or any(key in vars(system) for key in ("hamiltonian", "hamiltonian_submatrix"))
            or system.site_ranges != [(0, 1, 0), (n, 0, n)]):
        return False
    if any(names not in (None, (), ("gate",)) for _, names in system.onsites):
        return False
    first = (n // width // 2 - 1) * width
    for edge, (value, names) in enumerate(system.hoppings):
        if names in (None, ()):
            continue
        if names != ("bond",):
            return False
        a, b = sorted((system.graph.tail(edge), system.graph.head(edge)))
        if not first <= a < first + width or b != a + width:
            return False
    return True


def _extract(system, energy):
    """Check the declared wire at zero, both unit shifts and a mixed point."""
    if (len(system.leads) != 2 or system.parameters != {"gate", "bond"}
            or any(lead.parameters or _kwant.system.is_selfenergy_lead(lead)
                   for lead in system.leads)):
        raise ValueError("Expected a gate/bond device with two fixed leads")
    width = len(system.lead_interfaces[0])
    n = system.graph.num_nodes
    if (width < 1 or n % width or n < 6*width
            or not np.array_equal(system.lead_interfaces[0], np.arange(width))
            or not np.array_equal(system.lead_interfaces[1], np.arange(n-width, n))):
        raise ValueError("Expected left and right lead interfaces in wire order")
    length = n // width
    # Fixed leads need to be assembled and eliminated only once. Do not
    # allocate full-length affine coefficients for the two sparse changes.
    lhs, rhs, keep, size, info = _equations(
        ReusingSolver(), system, [0, 1], energy, dict(gate=0., bond=0.))
    if size != n:
        raise ValueError("Expected one orbital per site")
    contacts = WireContacts.from_equations(width, energy, lhs, rhs, keep, n, info)
    base = lhs[:n, :n]
    start = (length // 2 - 1) * width
    shape = (length, width)
    tests = [(base, 0., 0.)]
    if _separate_shifts(system, width, n):
        g, b = dict(gate=1., bond=0.), dict(gate=0., bond=1.)
        onsite = np.fromiter((system.hamiltonian(i, i, params=g) for i in range(n)),
                             dtype=complex, count=n)
        if np.any(onsite.imag) or not np.isfinite(onsite).all():
            raise ValueError("Expected finite real affine onsite energies")
        slope = onsite.real - (base.diagonal().real + energy)
        profile = 1 + np.array([system.hamiltonian(i, i + width, params=b)
                                for i in range(start, start + width)])
    else:
        gate = _probe(system, energy, 1., 0.)
        bond = _probe(system, energy, 0., 1.)
        tests.extend([(gate, 1., 0.), (bond, 0., 1.)])
        slope = (gate.diagonal() - base.diagonal()).real
        profile = bond.diagonal(width)[start:start+width] + 1
    grid = WireGrid((base.diagonal().real + energy).reshape(shape),
                    slope.reshape(shape), profile, energy)
    # Finite probes can reject incompatible callbacks, never prove affinity.
    tests.append((_probe(system, energy, 0.31, -0.23), 0.31, -0.23))
    for actual, g, b in tests:
        diff = actual - grid.matrix(g, b)
        if not np.max(abs(diff.data), initial=0.) <= 1e-13:
            raise ValueError("Hamiltonian does not match the declared affine rectangular wire")
    return grid, contacts


class _Prepared:
    def __init__(self, system, energy, session):
        self.system, self.energy, self.session = system, energy, session
        self.stats = None

    def sweep(self, points):
        """Batch (gate, bond) pairs and return ordered Kwant SMatrix objects."""
        results, self.stats = self.session.sweep(points)
        return results


@contextmanager
def affine_wire(sys, energy, *, cache_gates=1, streams=2, dense_workers=6):
    """Declare the fixed affine wire contract and prepare a CUDA session.

    Use only with one orbital per site, x-major rectangular order, fixed
    independent leads on the ends and fixed energy. The gate changes only
    real onsite terms, linearly. All hoppings are -1 except across the
    central cut, where bond adds a fixed complex profile linearly. The
    caller guarantees these properties for the entire parameter domain.
    Probes cannot detect all nonlinear callbacks. Keep the system immutable.
    This factor-only cuDSS path has no full-solution residual test.
    Cross-check important results with an ordinary smatrix call outside
    this context.
    """
    energy = _real("energy", energy)
    grid, contacts = _extract(sys, energy)
    with WireSession(grid, streams=streams, dense_workers=dense_workers,
                     cache_gates=cache_gates, _contacts_override=contacts) as session:
        run = _Prepared(sys, energy, session)
        token = _current.set(run)
        try:
            yield run
        finally:
            _current.reset(token)


if __name__ == "__main__":
    import kwantgpu
    raise SystemExit(kwantgpu.main())
