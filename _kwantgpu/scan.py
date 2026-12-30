"""Stateful scans over immutable Kwant systems with pure parameter callbacks."""
import functools
from collections import OrderedDict, defaultdict
from collections.abc import Mapping
from itertools import product

import kwant
import numpy as np

from .compiled import CompiledSweep, NoReduction
from .block_cuda import mixed_fp64
from .expressions import Unsupported, lead_key, point_key, real_input, same_point, same_value
from .precision import normalize_precision
from .wire_grid import _real
from . import cudss_batch, routing

# Batched cuDSS beats the 1D chain reduction for wide, cube-like cross-sections
# once enough points share the sparse pattern.  Empirically on the RTX A6000
# the B=64 crossover sits between the 10^3 (w=100, chain faster) and 12^3
# (w=144, cuDSS faster) cubic conductors; elongated wires and narrow/medium
# 2D strips stay on the chain path.
_CUDSS_MIN_WIDTH_BATCH = 128
_CUDSS_MIN_WIDTH_SWEEP = 160
_CUDSS_MIN_POINTS = 8
_CUDSS_MAX_EDGE_RATIO = 2.0

# Automatic 2D nested-dissection path for large 2D conductors.  Below these
# sizes the compact 1D chain / local plans are still faster on FP64; the
# quadtree is the asymptotic O(N^3/2) dense-GPU path for large 2D devices.
_QUADTREE_MIN_SWEEP_SITES = 20000
_QUADTREE_MIN_BATCH_SITES = 8000

# Distinct energies a local plan keeps interior factorizations for.
_LOCAL_INTERIOR_CACHE = 8


def _normalize_precision(precision):
    """Normalize a precision specifier to 'float64', 'float32' or 'mixed'."""
    return normalize_precision(precision)


def _mixed_scope(method):
    """Run a Scan method with the mixed-FP64 kernels enabled iff its precision is "mixed"."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        prec = kwargs.get("precision")
        prec = self.precision if prec is None else _normalize_precision(prec)
        with mixed_fp64(prec == "mixed"):
            if kwargs.get("retry", True):
                return method(self, *args, **kwargs)
            self.stats = {}
            with routing.no_retry() as flags:
                try:
                    return method(self, *args, **kwargs)
                finally:
                    routing.report_flags(flags, self.stats)
    return wrapper


class Scan:
    """Reuse one immutable finalized Builder across batches.

    The default finds local changes from Kwant's parameter metadata, even
    for nonlinear callbacks. Other devices reuse lead modes when possible.
    Set affine=True to declare a device affine in all real scalar inputs and
    enable the block-chain compiler. Alternatively, compile=True traces pure
    arithmetic and NumPy expressions on real scalar parameters and on
    indexed arrays in batch_devices(device_params=...). Shared Kwant objects
    are held constant during a call. Varying Python objects, branches and
    unsupported expressions use ordinary callbacks. Lead parameters may vary.
    Set precision="float32" (default "float64") to opt into FP32/complex64
    device reductions and transmission solves (lead self-energies stay FP64).
    precision="mixed" (aliases "fp64_fp32", "fp64_emulated", "emulated") keeps
    FP64 accuracy on 1:64 FP64 GPUs by running wide complex128 solves and GEMMs
    through FP32 LU + Ozaki INT8 refinement, with native FP64 fallback;
    "auto_fp64" picks "mixed" on such GPUs and "float64" otherwise.
    No scattering results are memoized. Treat returned lead metadata as
    read-only. Use a separate Scan per concurrent caller.
    """

    def __init__(self, system, *, affine=False, compile=False,
                 check_hermiticity=True, precision="float64"):
        if not isinstance(system, kwant.builder.FiniteSystem):
            raise TypeError("Scan expects a finalized Kwant Builder")
        if compile and affine:
            raise ValueError("Choose compile=True or affine=True")
        self.system = system
        self.affine = affine
        self.compile = compile
        self.check = check_hermiticity
        self.precision = _normalize_precision(precision)
        self.clear()

    def cuda_graph(self, energy, *, batch_size, params=None, tune=False, algorithm=None):
        """Prepare an experimental FP64 GPU plan for fixed-energy disorder.

        Call the returned context manager with real NumPy onsite shifts of
        shape (batch_size, n_sites). Each shift multiplies the site's identity.
        Returns the same NumPy sector probabilities as batch_devices.
        Choose algorithm="chain" for two-terminal wires or "tree" for general devices.
        Four experiments require an explicit choice. "real" uses real FP64 for
        a real device, "fused" packs tree blocks directly for cuBLAS, "oneway"
        uses one incident lead for two leads with one sector each, and "apf"
        eliminates sites while retaining propagating channels. Unsupported
        plans and failed numerical checks fall back to cuDSS.
        With no explicit choice the default is tree, or both where supported
        with tune=True. Tuning also times Scan and forced cuDSS on the first
        batch and keeps the fastest agreeing route. Close to free GPU resources.
        """
        from .cuda_graph import CudaGraphBatch
        return CudaGraphBatch(self, energy, batch_size, params, tune, algorithm)

    def clear(self):
        """Discard coefficients, mode caches, and Schur complements."""
        self._close_cudss_cache()
        self._observable_cache = {}
        self._observable_leads = {}
        self._cudss_cache = OrderedDict()
        self._cudss_points = OrderedDict()
        self.plan = self._transport = None
        self._device_plan = self._device_transport = None
        self._fixed_plan = None
        self._leads = OrderedDict()
        self._prepared = False
        self._constants = ()
        self._bound = {}
        self._device_batch = None
        self._reason = None
        self._promote_failed = False
        self._batch_chain_miss = None
        self._quadtree_plan_obj = None
        self._prepared_tree = None
        self._quadtree_failed = False
        self._quadtree_2d = None
        self._general_transmission_stats = {}
        self._general_smatrix_stats = {}
        self.stats = {}

    def _close_cudss_cache(self):
        cache = getattr(self, "_cudss_cache", None)
        if cache:
            for solver in list(cache.values()):
                try:
                    solver.close()
                except Exception:
                    pass
            cache.clear()

    def _cudss_general_ready(self, gpu):
        if not gpu or not cudss_batch.cudss_available():
            return False
        from kwant import system as kwant_system
        return not any(kwant_system.is_selfenergy_lead(lead)
                       for lead in self.system.leads)

    def _route_to_cudss(self, plan, n_points, *, batch=False):
        """Whether a compact chain plan should use batched cuDSS instead."""
        if plan is None:
            return True
        if plan.method != "chain":
            return False
        width = int(getattr(plan, "_chain_width", 0))
        edges = int(getattr(plan, "_chain_edges", 0))
        min_width = _CUDSS_MIN_WIDTH_BATCH if batch else _CUDSS_MIN_WIDTH_SWEEP
        if width < min_width:
            return False
        # Quasi-1D wires and long 2D strips have many chain edges compared
        # with sqrt(width) and stay much faster on the binary-powered chain.
        max_edges = max(12.0, _CUDSS_MAX_EDGE_RATIO * float(np.sqrt(width)))
        if edges > max_edges:
            return False
        return int(n_points) >= _CUDSS_MIN_POINTS

    def _general_smatrix_batch(self, energies, points, check, in_leads, out_leads):
        extra_stats = {}
        mats, _ = cudss_batch.scatter_batch_systems(
            self.system, energies, points,
            check_hermiticity=check, in_leads=in_leads, out_leads=out_leads,
            precision=self.precision, cache=self._cudss_cache,
            point_cache=self._cudss_points, stats=extra_stats)
        self._general_smatrix_stats = extra_stats
        return mats

    def _general_transmissions(self, energy, points):
        es = np.broadcast_to(np.asarray(energy, float), (len(points),))
        if not np.isfinite(es).all():
            raise ValueError("Expected finite energies")
        extra_stats = {}
        mats, _ = cudss_batch.scatter_batch_systems(
            self.system, es, points,
            check_hermiticity=self.check, in_leads=None, out_leads=None,
            precision=self.precision, cache=self._cudss_cache,
            point_cache=self._cudss_points, transmission_only=True,
            stats=extra_stats)
        self._general_transmission_stats = extra_stats
        rdtype = np.float32 if self.precision == "float32" else np.float64
        return np.stack([np.asarray(m, dtype=rdtype) for m in mats])

    def clear_leads(self):
        """Release cached modes and self-energies, keeping the device plan."""
        self._device_batch = None
        self._observable_cache.clear()
        self._observable_leads.clear()
        self._cudss_points.clear()
        self._leads.clear()
        self._prepared_tree = None
        for plan in (self.plan, self._device_plan, self._fixed_plan):
            if plan is not None:
                plan._modes.clear()
                plan._mode_bytes = 0
        for transport in (self._transport, self._device_transport):
            if transport is not None:
                transport._last_surfaces = None
        qt = getattr(self, "_quadtree_plan_obj", None)
        if qt is not None:
            qt._retry_points.clear()
            for eng in getattr(qt, "_lead_engines", {}).values():
                eng.tb._last_surfaces = None
            if qt._lead_engine is not None:
                qt._lead_engine.tb._last_surfaces = None

    @_mixed_scope
    def _prepare_chain(self, reference):
        if not self._prepared:
            self._prepare(reference)
        if self.plan is not None and self.plan.method == "chain":
            return self.plan
        if self._device_plan is not None:
            return self._device_plan
        reason = self._reason
        if self.compile:
            try:
                self._device_plan = CompiledSweep(
                    self.system, reference, self.check,
                    affine=False, expressions=True, force_chain=True)
                return self._device_plan
            except (Unsupported, NoReduction) as exc:
                reason = str(exc)
        use_affine = self.affine or not self.system.parameters
        if use_affine:
            try:
                self._device_plan = CompiledSweep(
                    self.system, reference, self.check,
                    affine=True, force_chain=True)
                return self._device_plan
            except NoReduction as exc:
                reason = str(exc)
        else:
            reason = reason or (
                f"Got method={self.plan.method if self.plan else 'general'!r}; "
                "compile with Scan(system, affine=True) or Scan(system, compile=True)")
        raise NotImplementedError(
            f"Scan.batch_devices requires a supported chain reduction ({reason})")

    def _shared(self, points):
        """Keep the plan while the non-scalar parameters stay constant."""
        if all(real_input(v) for p in points for v in p.values()):
            if self._constants != ():
                self.clear()
            return True
        ref = points[0]
        shared = all(p.keys() == ref.keys() and all(
            (real_input(v) and real_input(ref[k])) or same_value(v, ref[k])
            for k, v in p.items()) for p in points[1:])
        key = point_key({k: v for k, v in ref.items() if not real_input(v)}) if shared else None
        if key is None or key != self._constants:
            self.clear()
            self._constants = key
            # Use the snapshot itself as storage for plans and lead callbacks.
            self._bound = {k: np.ndarray(*v) if t is np.ndarray else v for k, t, v in key or ()}
        if key:
            for i, p in enumerate(points):
                points[i] = dict(p, **self._bound)
        return shared

    def _fixed_chain(self, points):
        """One constant device basis for a single, possibly repeated point."""
        if not self.system.parameters or any(not same_point(p, points[0]) for p in points[1:]):
            return None
        if self._fixed_plan is None or not same_point(self._fixed_plan.reference, points[0]):
            try:
                self._fixed_plan = CompiledSweep(
                    self.system, points[0], self.check, affine=False,
                    force_chain=True, fixed=True)
            except NoReduction:
                return None
        return self._fixed_plan

    def wave_function(self, energy=0, *, params=None, **options):
        """Kwant wave functions, or (B, modes, orbitals) with onsite_deltas."""
        from .observables import evaluate
        return evaluate(self, "wave_function", energy, params=params, **options)

    def ldos(self, energy=0, *, params=None, **options):
        """Orbital LDOS, or (B, orbitals) with onsite_deltas."""
        from .observables import evaluate
        return evaluate(self, "ldos", energy, params=params, **options)

    def greens_function(self, energy=0, *, params=None, in_leads=None,
                        out_leads=None, **options):
        """Kwant GreensFunction, or (B, rows, columns) with onsite_deltas."""
        from .observables import evaluate
        return evaluate(self, "greens_function", energy, params=params,
                        in_leads=in_leads, out_leads=out_leads, **options)

    def site_map(self, *, params=None):
        """Return site-to-chain mapping dict (level, slot, offsets, norb, width, edges)."""
        points = [{} if params is None else params]
        self._shared(points)
        plan = self._prepare_chain(points[0])
        return plan.site_map()

    def _quadtree_2d_ok(self):
        if self._quadtree_2d is not None:
            return self._quadtree_2d
        ok = False
        try:
            if self.system.leads and len(self.system.sites):
                pos0 = np.asarray(self.system.sites[0].pos, dtype=float).ravel()
                if pos0.size == 2:
                    from kwant import system as kwant_system
                    ok = not any(kwant_system.is_selfenergy_lead(lead)
                                 for lead in self.system.leads)
        except Exception:
            ok = False
        self._quadtree_2d = bool(ok)
        return self._quadtree_2d

    def _get_quadtree_plan(self, reference):
        if self._quadtree_failed:
            return None
        if self._quadtree_plan_obj is None:
            try:
                from .quadtree import QuadTreePlan
                self._quadtree_plan_obj = QuadTreePlan.from_system(
                    self.system, reference, leaf_max=48,
                    affine=True if self.affine else None,
                    _traced_basis=self.plan.traced_basis if self.plan else None,
                    check_hermiticity=self.check)
            except Exception:
                self._quadtree_failed = True
                return None
        return self._quadtree_plan_obj

    def _try_quadtree_transmissions(self, energy, points, gpu, min_sites):
        if (not gpu or self.precision not in ("float64", "float32", "mixed")
                or len(self.system.leads) < 2 or not self._quadtree_2d_ok()):
            return None
        early = len(self.system.sites) < min_sites
        if early:
            if not self.check or not routing.early_tree_sweep(
                    self.system, self.precision, len(points)):
                return None
            # A fixed-energy local sweep can reuse its interior factorization.
            if (getattr(self.plan, "method", None) == "local"
                    and np.unique(energy).size == 1):
                return None
        plan = self._get_quadtree_plan(points[0])
        if plan is None or (early and not routing.real_tree(plan, self.precision, gpu)):
            return None
        try:
            values = plan.transmissions(
                energy, params=points, precision=self.precision)
        except (ArithmeticError, np.linalg.LinAlgError, ValueError, NotImplementedError) as exc:
            if not routing.allow_fallback(exc):
                raise
            return None
        self.stats = dict(plan.stats, **self._compilation_stats(),
                          method="quadtree", reduction="quadtree",
                          backend="cuda", precision=self.precision)
        return values

    def _try_quadtree_batch_devices(self, energy, params_norm, reference,
                                    onsite_deltas, sites, matrix_term, out,
                                    check_hermiticity, check_finite, prec,
                                    chunk_bytes, gpu):
        if (not gpu or prec not in ("float64", "float32", "mixed")
                or len(self.system.sites) < _QUADTREE_MIN_BATCH_SITES
                or len(self.system.leads) < 2 or not self._quadtree_2d_ok()):
            return None
        plan = self._get_quadtree_plan(reference)
        if plan is None:
            return None
        try:
            if (onsite_deltas is None and matrix_term is None and sites is None
                    and prec == "float64" and self.check and check_hermiticity is None
                    and (isinstance(energy, list) or isinstance(params_norm, list))
                    and routing.enabled()):
                values = plan.transmissions(
                    energy, params=params_norm, precision=prec, out=out,
                    check_finite=check_finite, chunk_bytes=chunk_bytes)
                self.stats = dict(plan.stats, **self._compilation_stats(),
                                  devices=1, param_points=len(values), delta_mode=None)
                return values[None]
            values = plan.batch_devices(
                energy, params=params_norm, onsite_deltas=onsite_deltas,
                sites=sites, matrix_term=matrix_term, out=out,
                check_hermiticity=check_hermiticity, check_finite=check_finite,
                precision=prec, chunk_bytes=chunk_bytes)
        except (ArithmeticError, np.linalg.LinAlgError, ValueError, NotImplementedError) as exc:
            if not routing.allow_fallback(exc):
                raise
            return None
        self.stats = dict(plan.stats, **self._compilation_stats(),
                          method="quadtree", reduction="quadtree",
                          backend="cuda", precision=prec)
        return values

    @_mixed_scope
    def batch_devices(self, energy=0.0, *, params=None, device_params=None, onsite_deltas=None,
                      sites=None, matrix_term=None, out="numpy",
                      check_hermiticity=None, check_finite=True, chunk_bytes=None,
                      precision=None, retry=True):
        """Return sector transmissions for B devices at each shared point.

        Device b receives the shared mapping plus each device_params value
        indexed by b. Add onsite_deltas[b] to that Hamiltonian if supplied.
        Each energy or parameter point is evaluated on all B devices.

        Parameters
        ----------
        retry : bool
            With False, keep the checks and report failed (device, point)
            pairs in stats["flagged_indices"] without re-solving them.
            A flagged solve continues through small nonzero pivots and
            returns the raw value. Only pairs without a finite result
            return NaN. Input checks still apply.
        energy : float or 1D sequence/array of floats
            Scalar energy (returns shape ``(B, n_sec, n_sec)``) or vector of
            ``E`` energies broadcast across all ``B`` devices (returns shape
            ``(B, E, n_sec, n_sec)``).
        params : dict or sequence of dicts or None
            Fixed parameter mapping broadcast across all ``B`` devices, or a
            sequence of ``M`` parameter mappings broadcast across all ``B``
            devices (returns shape ``(B, M, n_sec, n_sec)``).
        device_params : mapping, optional
            Each value is a NumPy, CuPy or DLPack array with first dimension
            B, or a length-B list or tuple of arbitrary Kwant values. A (B,)
            array supplies one scalar per device. Parameter names must be
            disjoint from params. With compile=True, numeric device inputs
            support fixed indices, slices, arithmetic and NumPy functions.
            Python branches and varying lead parameters can be slower.
        onsite_deltas : NumPy, CuPy, or DLPack tensor, optional
            Per-device onsite perturbations of shape ``(B, N_sites)`` (scaled
            by ``matrix_term`` or ``I_norb``), ``(B, N_orbitals)`` diagonal, or
            ``(B, N_sites, norb, norb)`` matrix blocks.
        sites : 1D sequence/array of ints, optional
            Subset of site indices in ``system.sites`` corresponding to axis 1
            of ``onsite_deltas`` (default: all sites).
        matrix_term : (norb, norb) array, optional
            Fixed matrix multiplier for scalar per-site ``onsite_deltas``
            (e.g. ``majorana.TAU_Z``).
        out : {"numpy", "cupy", "dlpack"}
            Output container format. ``"cupy"`` and ``"dlpack"`` stay zero-copy
            on GPU when running on the CUDA backend.
        check_hermiticity : bool or None
            Override Hermiticity checking on ``onsite_deltas`` (defaults to
            the Scan's ``check_hermiticity`` setting). Pass ``False`` for
            non-Hermitian absorbing onsite perturbations.
        check_finite : bool
            Verify finiteness of inputs and, when retrying, outputs
            (default ``True``).
        chunk_bytes : int or None
            Optional GPU temporary buffer budget override in bytes.
        precision : {"float64", "float32", "mixed", "auto_fp64"} or None
            Optional precision override (defaults to ``self.precision``).
        """
        import kwantgpu

        if out not in ("numpy", "cupy", "dlpack"):
            raise ValueError("out must be 'numpy', 'cupy', or 'dlpack'")
        prec = self.precision if precision is None else _normalize_precision(precision)

        # Parse energy.
        if isinstance(energy, np.ndarray) and energy.ndim == 0:
            energy = energy.item()
        if np.isscalar(energy):
            es = [float(energy)]
            energy_is_vec = False
        else:
            e_arr = np.asarray(energy, dtype=float)
            if e_arr.ndim != 1 or len(e_arr) == 0:
                raise ValueError("energy must be a scalar or nonempty 1D sequence")
            es = e_arr.tolist()
            energy_is_vec = True

        # Parse params.
        if params is None:
            points = [{}] * len(es)
            params_is_vec = False
        elif isinstance(params, Mapping):
            p0 = dict(params)
            points = [p0] * len(es)
            params_is_vec = False
        else:
            points = [dict(p) for p in params]
            if not points:
                raise ValueError("Provide at least one parameter mapping")
            params_is_vec = True
            if energy_is_vec:
                if len(es) != len(points):
                    raise ValueError("Expected one energy per parameter mapping")
            else:
                es = es * len(points)

        if device_params is not None:
            from .device_params import batch
            values = batch(self, es, points, device_params, onsite_deltas, sites, matrix_term,
                           out, check_hermiticity, check_finite, chunk_bytes, prec)
            return values if energy_is_vec or params_is_vec else values[:, 0]

        if not self._shared(points):
            values = []
            for m, (e, p) in enumerate(zip(es, points)):
                with routing.subset(0, m):
                    values.append(self.batch_devices(
                        e, params=p, onsite_deltas=onsite_deltas, sites=sites,
                        matrix_term=matrix_term, out=out, check_hermiticity=check_hermiticity,
                        check_finite=check_finite, chunk_bytes=chunk_bytes, precision=prec))
            self.stats.update(param_points=len(points), points=len(values[0])*len(points))
            return np.stack(values, axis=1)

        b_est = int(onsite_deltas.shape[0]) if (onsite_deltas is not None and getattr(onsite_deltas, "ndim", 0) >= 1) else 1
        gpu = kwantgpu._use_gpu(self.system, b_est * len(points), specialized=True)
        if out == "cupy" and not gpu:
            raise RuntimeError("out='cupy' requires a CUDA backend")
        if (gpu and prec == "float64" and self.check and (check_hermiticity is None or check_hermiticity)
                and check_finite and sites is None and not (energy_is_vec or params_is_vec)
                and b_est >= 32 and routing.enabled()):
            from .prepared import try_batch
            import cupy as cp
            try:
                result = try_batch(self, es[0], points[0], onsite_deltas, matrix_term, out, chunk_bytes)
            except (MemoryError, cp.cuda.memory.OutOfMemoryError):
                self._prepared_tree = None
                result = None
            if result is not None:
                return result
        qt_energy = es if energy_is_vec else es[0]
        qt_params = (None if params is None
                     else (points if params_is_vec else points[0]))
        qt_values = self._try_quadtree_batch_devices(
            qt_energy, qt_params, points[0], onsite_deltas, sites, matrix_term,
            out, check_hermiticity, check_finite, prec, chunk_bytes, gpu)
        if qt_values is not None:
            return qt_values

        self._prepare(points[0])
        plan = None
        # Only cache a failed single-point reduction. Energy and device
        # perturbations never enter either chain builder. cuDSS still
        # validates them on every call, including cache hits.
        general_fallback = (
            self._batch_chain_miss is not None and len(points) == 1
            and self._device_plan is None and gpu and self._cudss_general_ready(gpu)
            and self._batch_chain_miss == (self.affine, self.compile, self.check, points[0]))
        if (not general_fallback and not self.affine
                and (self.plan is None or self.plan.program is None)):
            plan = self._fixed_chain(points)
        try:
            if plan is None and not general_fallback:
                plan = self._prepare_chain(points[0])
        except NotImplementedError:
            if (gpu and len(self.system.leads) >= 2
                    and self._cudss_general_ready(gpu)):
                plan = None
                general_fallback = True
            elif self._constants != () or hasattr(self.system, "_entry_map"):
                from .device_params import stock_batch
                check = self.check if check_hermiticity is None else bool(check_hermiticity)
                values = stock_batch(self, es, points, onsite_deltas, sites, matrix_term,
                                     check, check_finite)
                if gpu and out != "numpy":
                    import cupy as cp
                    values = cp.asarray(values)
                return values if energy_is_vec or params_is_vec else values[:, 0]
            else:
                raise
        if plan is not None:
            points = [plan._point(p) for p in points]
            if (gpu and self._cudss_general_ready(gpu)
                    and self._route_to_cudss(plan, b_est * len(points), batch=True)):
                general_fallback = True
                # A wide multiorbital wire can have a short chain even when
                # its sparse inter-slice bonds make two-ended folding cheap.
                if (prec == "float64" and routing.enabled() and self.check
                        and (check_hermiticity is None or check_hermiticity)
                        and b_est >= 64 and len(points) == 1 and plan is not None
                        and plan.method == "chain" and plan._chain_edges >= 16):
                    import cupy as cp
                    transport = self._device_transport_for(plan, gpu, prec)
                    limit = chunk_bytes or routing.chain_budget(cp.cuda.runtime.memGetInfo()[0], prec)
                    if (transport.chain_order == "auto"
                            and transport._auto_order(b_est, limit) == "oneway"
                            and bool(cp.any(cp.asarray(onsite_deltas)))):
                        general_fallback = False

        if general_fallback:
            check_h = self.check if check_hermiticity is None else bool(check_hermiticity)
            values, general_stats = cudss_batch.batch_devices_cudss(
                self.system, es, points,
                onsite_deltas=onsite_deltas, sites=sites,
                matrix_term=matrix_term, check_hermiticity=check_h,
                check_finite=check_finite, precision=prec,
                cache=self._cudss_cache, chunk_bytes=chunk_bytes,
                point_cache=self._cudss_points)
            if plan is None and len(points) == 1:
                self._batch_chain_miss = self.affine, self.compile, self.check, points[0]
            self.stats = dict(general_stats, **self._compilation_stats(),
                              backend="cuda", precision=prec)
            if out == "numpy":
                values = np.asarray(values)
            else:
                import cupy as cp
                values = cp.asarray(values)
            if not (energy_is_vec or params_is_vec):
                return values[:, 0]
            return values

        transport = self._device_transport_for(plan, gpu, prec)
        values = transport.batch_devices(
            es, points, onsite_deltas=onsite_deltas, sites=sites,
            matrix_term=matrix_term, out=out,
            check_hermiticity=check_hermiticity, check_finite=check_finite,
            chunk_bytes=chunk_bytes,
        )
        self.stats = dict(
            transport.stats, method="surface", **self._compilation_stats(),
            backend="cuda" if gpu else "cpu", precision=prec,
        )
        if not (energy_is_vec or params_is_vec):
            return values[:, 0]
        return values

    def _prepare(self, reference):
        if self._prepared:
            return
        if self.compile:
            try:
                keep_basis = (len(self.system.sites) >= _QUADTREE_MIN_BATCH_SITES
                              and self._quadtree_2d_ok())
                self.plan = CompiledSweep(
                    self.system, reference, self.check, affine=False,
                    expressions=True, retain_trace=keep_basis)
            except (Unsupported, NoReduction) as exc:
                self._reason = str(exc)
        if self.plan is None:
            try:
                self.plan = CompiledSweep(self.system, reference, self.check, affine=self.affine)
            except NoReduction as exc:
                if not self._reason:
                    self._reason = str(exc)
        self._prepared = True

    def _compilation_stats(self):
        if not self.compile:
            return {}
        if self.plan is None or self.plan.program is None:
            return dict(compiled=False, compile_reason=self._reason)
        return dict(compiled=True, coefficient_count=len(self.plan.program.columns))

    @_mixed_scope
    def _ordinary_transmissions(self, energy, points):
        """Extract the same sector observables when no compact plan exists."""
        es = np.broadcast_to(np.asarray(energy, float), (len(points),))
        if not np.isfinite(es).all():
            raise ValueError("Expected finite energies")
        results = self(es, params=points)
        values = []
        for s in results:
            sectors = [(i, j) for i, sizes in enumerate(s.leads_block_sizes)
                       for j in range(len(sizes))]
            t = np.array([[s.transmission(a, b) for b in sectors] for a in sectors])
            idx = np.diag_indices(len(sectors))
            t[idx] = np.concatenate(s.leads_block_sizes) - t[idx]
            values.append(t)
        return np.stack(values)

    @_mixed_scope
    def __call__(self, energy=0, *, params=None, in_leads=None, out_leads=None):
        """Return a single SMatrix or an ordered list, as with kwantgpu.smatrix."""
        import kwantgpu
        return kwantgpu.smatrix(self, energy, params=params, in_leads=in_leads,
                                out_leads=out_leads, check_hermiticity=self.check)

    @_mixed_scope
    def grid(self, energy=0, *, fixed=None, **axes):
        """Cartesian sweep of named parameters. The last axis varies fastest."""
        fixed = {} if fixed is None else dict(fixed)
        if fixed.keys() & axes.keys():
            raise ValueError("A parameter cannot be both fixed and swept")
        points = (dict(fixed, **dict(zip(axes, values))) for values in product(*axes.values()))
        return self(energy, params=points)

    @_mixed_scope
    def surface_smatrix(self, energy=0, *, params=None):
        """Return complex scattering in each sector's broadening eigenbasis.

        Accept a scalar or a vector of energies and one parameter mapping
        or a sequence. A sweep returns a list in input order. Each result
        supports data, submatrix, num_propagating and transmission. Call the
        Scan directly instead when Kwant's Bloch modes or phases are needed.
        Requires a contact reduction with disjoint periodic leads.
        """
        import kwantgpu
        from .quadtree import QuadTreePlan
        es, points, scalar, many_params = QuadTreePlan._normalize_points(energy, params)
        if not np.isfinite(es).all():
            raise ValueError("Expected finite energies")
        if not self._shared(points):
            return [self.surface_smatrix(e, params=p) for e, p in zip(es, points)]
        self._prepare(points[0])
        gpu = kwantgpu._use_gpu(self.system, len(points), specialized=True)
        tree = None
        if (self.plan is None or (gpu and len(self.system.sites) >= _QUADTREE_MIN_SWEEP_SITES
                                  and len(points) >= 8)) and self._quadtree_2d_ok():
            tree = self._get_quadtree_plan(points[0])
        if tree is not None:
            values = tree._surface_smatrix(es, points, gpu, self.precision)
            stats = tree.stats
        else:
            if self.plan is None:
                plan = self._fixed_chain(points)
            else:
                plan = self._energy_sweep_chain(es, points) or self.plan
            if plan is None and self._constants != () and len(points) > 1:
                return [self.surface_smatrix(e, params=p) for e, p in zip(es, points)]
            if plan is None:
                raise NotImplementedError(
                    "surface_smatrix requires a chain, local or quadtree reduction. "
                    "Try Scan(..., compile=True) or call the Scan directly for Kwant modes.")
            transport = self._device_transport_for(plan, gpu)
            values = transport(es, points, amplitudes=True)
            stats = transport.stats
        self.stats = dict(stats, method="surface_smatrix", **self._compilation_stats(),
                          backend="cuda" if gpu else "cpu", precision=self.precision)
        return values[0] if scalar and not many_params else values

    @_mixed_scope
    def transmissions(self, energy=0, *, params, retry=True):
        """Return sector transmissions, with N_i - R_ii on the diagonal.

        Supply a Kwant mapping or an ordered sequence of mappings, and
        one energy or an energy per point. Shared objects can be reused
        within the call. For fast per-device arrays use batch_devices.
        Each row is an outgoing sector and each column an incoming sector.
        Set retry=False to return raw transmissions, even after a previous
        call repaired the same points. A flagged point returns NaN only if
        no finite value exists. See stats["flagged_indices"] for (0, point)
        pairs.
        """
        import kwantgpu
        points = [params] if isinstance(params, Mapping) else list(params)
        if not points:
            raise ValueError("Provide at least one parameter mapping")
        if not self._shared(points):
            return self._ordinary_transmissions(energy, points)
        self._prepare(points[0])
        gpu = kwantgpu._use_gpu(self.system, len(points), specialized=True)
        qt_min = (_QUADTREE_MIN_SWEEP_SITES
                  if (self.plan is None or len(points) >= 8) else 10**18)
        qt_values = self._try_quadtree_transmissions(energy, points, gpu, qt_min)
        if qt_values is not None:
            return qt_values
        if self.plan is None:
            if self._cudss_general_ready(gpu):
                try:
                    values = self._general_transmissions(energy, points)
                except (ArithmeticError, np.linalg.LinAlgError, ValueError, NotImplementedError) as exc:
                    if not routing.allow_fallback(exc):
                        raise
                else:
                    self.stats = dict(
                        method="general", reduction="general", points=len(points),
                        mode_misses=0, batched=True, batched_solver="cudss",
                        solver="cudss_batch", backend="cuda",
                        precision=self.precision,
                        **getattr(self, "_general_transmission_stats", {}),
                        **self._compilation_stats())
                    return values
            return self._ordinary_transmissions(energy, points)
        if (self._cudss_general_ready(gpu)
                and self._route_to_cudss(self.plan, len(points))):
            try:
                values = self._general_transmissions(energy, points)
            except (ArithmeticError, np.linalg.LinAlgError, ValueError, NotImplementedError) as exc:
                if not routing.allow_fallback(exc):
                    raise
            else:
                self.stats = dict(
                    method="general", reduction="general", points=len(points),
                    mode_misses=0, batched=True, batched_solver="cudss",
                    solver="cudss_batch", backend="cuda",
                    precision=self.precision,
                    **getattr(self, "_general_transmission_stats", {}),
                    **self._compilation_stats())
                return values
        chain = self._energy_sweep_chain(energy, points)
        if chain is not None:
            try:
                transport = self._device_transport_for(chain, gpu)
                values = transport(energy, points)
            except (ArithmeticError, np.linalg.LinAlgError, ValueError, NotImplementedError) as exc:
                if not routing.allow_fallback(exc):
                    raise
                # Keep the local reduction as the exact fallback.
                self._promote_failed = True
                self._device_transport = None
            else:
                self.stats = dict(transport.stats, method="surface", **self._compilation_stats(),
                                  backend="cuda" if gpu else "cpu", precision=self.precision)
                return values
        transport = self._device_transport_for(self.plan, gpu)
        values = transport(energy, points)
        self.stats = dict(transport.stats, method="surface", **self._compilation_stats(),
                          backend="cuda" if gpu else "cpu", precision=self.precision)
        return values

    def _device_transport_for(self, plan, gpu, precision=None):
        from .surface import TransmissionBatch
        precision = self.precision if precision is None else precision
        # Reuse the same basis and lead cache across probabilities and amplitudes.
        slot = "_transport" if plan is self.plan else "_device_transport"
        t = getattr(self, slot)
        if (t is None or t.plan is not plan or (t.xp is np) == gpu
                or t.precision != precision):
            t = TransmissionBatch(plan, cuda=gpu, precision=precision)
            setattr(self, slot, t)
        return t

    @_mixed_scope
    def _energy_sweep_chain(self, energy, points):
        """Return a chain plan for a local plan facing many distinct energies.

        A local plan factorizes the invariant interior with a CPU sparse LU for
        every distinct energy, and caches only a few. A compact chain
        reduction needs no per-energy factorization, so promote to it when a
        sweep exceeds the interior cache. Fixed-energy sweeps stay local.
        """
        plan = self.plan
        if plan.method != "local" or self._promote_failed:
            return None
        try:
            es = np.broadcast_to(np.asarray(energy, float), (len(points),))
        except ValueError:
            return None
        if not np.isfinite(es).all() or len(np.unique(es)) <= _LOCAL_INTERIOR_CACHE:
            return None
        try:
            return self._prepare_chain(points[0])
        except NotImplementedError:
            self._promote_failed = True
            return None

    def _run(self, points, energies, check, in_leads, out_leads):
        import kwantgpu
        if check != self.check:
            raise ValueError("Use the same check_hermiticity as the Scan")
        options = dict(in_leads=in_leads, out_leads=out_leads, check_hermiticity=check)
        if self._shared(points):
            self._prepare(points[0])
        else:
            self._reason = "varying Python parameters"
        gpu = kwantgpu._use_gpu(self.system, len(points), specialized=True)
        route_general = (self.plan is None
                         and self._cudss_general_ready(gpu))
        route_chain = (self.plan is not None
                       and self.plan.method == "chain"
                       and self._cudss_general_ready(gpu)
                       and self._route_to_cudss(self.plan, len(points)))
        if route_general or route_chain:
            matrices = None
            try:
                matrices = self._general_smatrix_batch(
                    energies, points, check, in_leads, out_leads)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                # Keep the established general/chain fallback on unsupported
                # lead/callback combinations.
                matrices = None
            if matrices is not None:
                self.stats = dict(
                    method="general", points=len(points), mode_misses=0,
                    reduction="general", batched=True, batched_solver="cudss",
                    solver="cudss_batch", backend="cuda",
                    precision=self.precision,
                    **getattr(self, "_general_smatrix_stats", {}),
                    **self._compilation_stats())
                return matrices
        if self.plan is not None:
            matrices = kwantgpu.smatrix_batch(self.plan, energies, params=points, **options)
            self.stats = dict(self.plan.stats, **self._compilation_stats())
            return matrices

        # General sparse fallback. Do not cache user-defined mode providers
        # without a finalized Builder's parameter dependency metadata.
        self.stats = dict(method="general", points=len(points), mode_misses=0,
                          **self._compilation_stats())
        if not all(isinstance(x, kwant.builder.InfiniteSystem) for x in self.system.leads):
            return kwantgpu.smatrix_batch(self.system, energies, params=points, **options)
        names = sorted(set().union(*(x.parameters for x in self.system.leads)))
        groups = defaultdict(list)
        for i, (e, p) in enumerate(zip(energies, points)):
            groups[_real("energy", e), lead_key(p, names)].append(i)
        self.stats["lead_groups"] = len(groups)
        # A distinct pipeline for every singleton would dominate an energy scan.
        if len(groups) == len(points) and len(groups) > 1 and not self._leads:
            self.stats["mode_misses"] = len(groups)
            return kwantgpu.smatrix_batch(self.system, energies, params=points, **options)
        out = [None] * len(points)
        for key, ids in groups.items():
            if key not in self._leads:
                self._leads[key] = self.system.precalculate(
                    key[0], params=points[ids[0]], what="modes")
                self.stats["mode_misses"] += 1
                if len(self._leads) > 32:
                    self._leads.popitem(last=False)
            self._leads.move_to_end(key)
            batch = kwantgpu.smatrix_batch(self._leads[key], key[0],
                                            params=[points[i] for i in ids], **options)
            for i, s in zip(ids, batch):
                out[i] = s
        return out
