"""Opt-in fixed-energy, fixed-shape FP64 transport on a CUDA Graph."""
from importlib import import_module
from operator import index
from time import perf_counter

import numpy as np

from . import quadtree as qt
from .cudss_batch import batch_devices_cudss
from .graph_plan import plan_tree
from .surface_scattering import _couplings


EXPERIMENTAL = ("real", "oneway", "fused", "apf")


def _shift_columns(plan):
    """One shift per site by default, or one per orbital for diagonal terms."""
    if getattr(plan, "_orbital_shifts", False):
        return np.arange(plan.n_orbitals, dtype=np.int64)
    return np.repeat(np.arange(plan.n_sites, dtype=np.int64), plan.norb)


def _shift_width(plan):
    return plan.n_orbitals if getattr(plan, "_orbital_shifts", False) else plan.n_sites


def _delta_indices(plan):
    # leaf_diag_idx lists orbitals in packed order. Input columns use site order.
    ids = plan.pre_globals[-1].ravel()
    sites = _shift_columns(plan)
    return sites[ids[ids >= 0]]


class _Replay:
    def __init__(self, plan, energy, batch, budget, *, capture=True):
        import cupy as cp
        from .graph_blas import GraphBlas

        from . import routing
        self.growth_limit = qt._ILL_GROWTH_LIMIT if capture else routing.GROWTH_LIMIT
        self.pivot_limit = qt._ILL_PIV_LIMIT_FP64 if capture else routing.PIVOT_LIMIT
        self.plan = plan
        sigma, w, counts, sizes, n_sites = self._prepare(plan, energy, batch, cp)
        if not w.shape[-1]:
            raise NotImplementedError("No propagating channels")
        # Map each open channel to its lead and conservation-law sector.
        self.channel_counts = tuple(map(int, counts[0]))
        labels = np.repeat(np.arange(len(sizes)), counts[0])
        membership = np.eye(len(sizes), dtype=complex)[labels]
        self.membership = cp.broadcast_to(cp.asarray(membership), (batch, *membership.shape))
        self.w = cp.broadcast_to(w, (batch, *w.shape[1:]))
        self.sigma = sigma
        if not capture:
            # Eager Scan calls need no capture, warm-up, private stream or pool.
            # Keep just the static operators and materialize views per chunk.
            self.stream = cp.cuda.get_current_stream()
            self.blas = GraphBlas(self.stream)
            return
        self.es = cp.full(batch, energy, dtype=complex)
        self.flag = cp.empty(1, dtype=cp.int32)
        self.delta = cp.zeros((batch, n_sites), dtype=cp.float64)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.blas = GraphBlas(self.stream)
        # The captured kernels refer to workspace addresses after Python frees
        # the temporary arrays. Keep this pool private and alive until close.
        self.pool = cp.cuda.MemoryPool()
        self.pool.set_limit(size=budget)
        cp.cuda.get_current_stream().synchronize()
        with self.stream, cp.cuda.using_allocator(self.pool.malloc):
            for _ in range(2):
                self._compute(cp)
            self.stream.synchronize()
            self.stream.begin_capture()
            try:
                self.output = self._compute(cp)
            finally:
                self.graph = self.stream.end_capture()

    def _prepare(self, plan, energy, batch, cp):
        eng = plan._transport(cuda=True, precision="float64")
        sigma, _ = eng.leads([plan.reference], np.array([energy]))
        w, counts = _couplings(sigma, eng.sizes, plan.n_contacts, cp)
        self.cache = plan._arrays(cp, np.complex128)
        self.sites = cp.asarray(_delta_indices(plan))
        return sigma, w, counts, eng.sizes, _shift_width(plan)

    def _reduce(self, cp):
        ends, growth, pivot, _ = self.plan._reduce_chunk(
            cp, np.dtype(complex), self.cache, self.es, None, [True],
            self.delta, self.cache["leaf_diag_idx"], self.sites, None,
            len(self.es), True, self.flag, track_health=True, eliminate=self.blas.eliminate)
        bad = ((growth > qt._ILL_GROWTH_LIMIT) | (pivot < qt._ILL_PIV_LIMIT_FP64)
               | ~cp.isfinite(growth) | ~cp.isfinite(pivot)).any()
        return ends, bad

    def _compute(self, cp):
        self.flag.fill(0)
        ends, bad = self._reduce(cp)
        return self._finish(cp, ends, bad)

    def _finish(self, cp, ends, bad):
        # A = W^dagger G W, S = I - i A. Sum |S|^2 over each pair of sectors.
        # Scan uses N - R on the diagonal, so subtract the identity contribution
        # before summing and negate the diagonal of the sector matrix.
        solve = self.blas.solve(-ends - self.sigma, self.w, self.flag)
        gemm = self.blas.gemm
        a = gemm(self.w.conj().transpose(0, 2, 1), solve)
        return self._sector_probabilities(cp, a, bad)

    def _sector_probabilities(self, cp, a, bad):
        if getattr(self, "fuse_channels", False):
            from .contact_cuda import contract
            # A = W†GW in sector order. The same contraction with x=y=A
            # sums |A|² and -2 Im tr(A) - ||A||² on the diagonal.
            t = contract(a, a, self.channel_counts)
            return t, bad | (self.flag != 0)
        gemm = self.blas.gemm
        power = cp.abs(a)**2
        i = cp.arange(a.shape[1])
        power[:, i, i] += 2 * a[:, i, i].imag
        m = self.membership
        t = gemm(gemm(m.transpose(0, 2, 1), power.astype(complex)), m).real
        j = cp.arange(t.shape[-1])
        t[:, j, j] *= -1
        return t, bad | (self.flag != 0)

    def evaluate(self, delta):
        """Run one uncaptured fixed-H chunk on the caller's current stream."""
        import cupy as cp
        w, m = self.w, self.membership
        self.delta = delta
        self.w = cp.broadcast_to(w, (len(delta), *w.shape[1:]))
        self.membership = cp.broadcast_to(m, (len(delta), *m.shape[1:]))
        self.flag = cp.empty(len(delta), dtype=cp.int32)
        try:
            return self._compute(cp)
        finally:
            self.w, self.membership = w, m
            self.delta = self.flag = None

    def run(self, delta, *, replay=True):
        import cupy as cp
        with self.stream:
            self.delta.set(delta)
            if replay:
                self.graph.launch(self.stream)
                t, bad = self.output
            else:
                # Benchmark control with identical arithmetic and transfers.
                t, bad = self._compute(cp)
            values = t.get()
            if (bool(bad) or not np.isfinite(values).all()
                    or np.max(qt._conservation_errors(values)) > 1e-8):
                raise ArithmeticError("Unstable captured reduction")
            return values

    def close(self):
        self.stream.synchronize()
        self.graph = None
        self.blas.close()


class _ChainReplay(_Replay):
    """Capture the standard two-terminal cyclic reduction, including its first join."""

    def _prepare(self, plan, energy, batch, cp):
        from .surface import TransmissionBatch

        if plan.side_info is not None or len(plan.interfaces) != 2:
            raise NotImplementedError("Chain replay requires two end leads")
        eng = TransmissionBatch(plan, cuda=True, precision="float64")
        points, es = [plan.reference], np.array([energy])
        weights = cp.asarray(plan.weights(points, cp, es))
        if not plan._hermitian or bool(cp.any(weights.imag)):
            raise NotImplementedError("Chain replay requires a Hermitian basis")
        basis, (_, self.table) = plan.build_delta_plan(eng.basis, cp, mode="scalar_site")
        self.bs = 0
        if isinstance(basis, tuple):
            basis, self.bs = basis[-2:]
        self.diagonal = not self.bs and basis.ndim == 2
        self.base = cp.ascontiguousarray(weights @ basis.reshape(len(basis), -1))

        # The endpoint slices can include orbitals outside the leads. Keep them
        # in the solve, placing the self-energy only on the actual contacts.
        sigma, _ = eng._leads(points, es)
        w, counts = _couplings(sigma, eng.sizes, plan.size, cp)
        padded = cp.zeros((1, plan.size, plan.size), complex)
        padded[:, :eng.contacts, :eng.contacts] = sigma
        if eng.order is not None:
            inverse = cp.argsort(eng.order)
            padded = padded[:, inverse][:, :, inverse]
            w = w[:, inverse]
        return padded, w, counts, eng.sizes, len(plan._norb)

    def _reduce(self, cp):
        from .block_cuda import block_tridiag_join, diagonal_join
        from .compiled import _reduce

        plan = self.plan
        n, w = plan._chain_edges, plan._chain_width
        formed = plan._inject_segment(self.base, self.delta, self.table, len(self.delta), 1, cp)
        if self.bs:
            edges, ok = block_tridiag_join(formed, n, w, self.bs)
            self.flag[:] = (ok != 1).any()
        elif self.diagonal:
            edges = diagonal_join(formed, n, w, tridiag=plan._diag_tridiag,
                                  bad_flag=self.flag, graph_blas=self.blas)
        else:
            edges = formed.reshape(-1, n, 4, w, w)
        blocks = _reduce(edges, cp, hermitian=True, _bad_flag=self.flag, graph_blas=self.blas)
        ends = blocks.reshape(-1, 2, 2, w, w).swapaxes(2, 3).reshape(-1, 2*w, 2*w)
        return ends, False


class CudaGraphBatch:
    """Single-caller, fixed-size GPU plan. Call with (batch, n_sites) real shifts."""

    def __init__(self, scan, energy, batch_size, params, tune, algorithm=None):
        import kwantgpu
        from .scan import Scan

        if algorithm not in (None, "chain", "tree", *EXPERIMENTAL):
            raise ValueError("Expected chain, tree, or one of " + ", ".join(EXPERIMENTAL))
        self.batch_size = index(batch_size)
        self.energy = float(energy)
        if isinstance(batch_size, (bool, np.bool_)) or self.batch_size < 1:
            raise ValueError("Expected a positive batch size")
        if not np.isfinite(self.energy):
            raise ValueError("Expected a finite energy")
        if not scan.check or scan.precision != "float64":
            raise ValueError("CUDA Graphs require Hermiticity checks and float64")
        if not kwantgpu._use_gpu(scan.system, self.batch_size, specialized=True):
            raise RuntimeError("A CUDA backend is required for graph replay")
        import cupy as cp
        self.device = cp.cuda.Device().id
        self.params = dict(params or {})
        self.scan = Scan(scan.system, compile=scan.compile, affine=scan.affine)
        self.stats = dict(method='cuda_graph', backend='cuda', fallbacks=0, replays=0)
        self.tune = tune
        self.replay = None
        self.closed = False
        self._graphs = {}
        algorithms = [algorithm or "tree"]
        if algorithm is None and tune and len(scan.system.leads) == 2:
            algorithms.append("chain")
        for kind in algorithms:
            # Reserve headroom for the CUDA context, contact data and sparse fallback.
            budget = min(8 * 2**30, cp.cuda.runtime.memGetInfo()[0] // 2)
            try:
                if kind == "chain":
                    plan = self.scan._prepare_chain(self.params)
                    graph = _ChainReplay(plan, self.energy, self.batch_size, budget)
                else:
                    plan, key, scores = plan_tree(scan.system, self.params, self.batch_size, budget)
                    self.stats.update(partition=key, candidates=scores)
                    factory = (_Replay if kind == "tree" else
                               import_module(".replay_" + kind, __package__).make)
                    graph = factory(plan, self.energy, self.batch_size, budget)
                self._graphs[kind] = graph
            except (ArithmeticError, ValueError, NotImplementedError, MemoryError,
                    np.linalg.LinAlgError, cp.cuda.memory.OutOfMemoryError) as exc:
                self.stats.setdefault("unavailable", {})[kind] = str(exc)
        if self._graphs:
            self._activate(next(iter(self._graphs)))
        else:
            self._fallback(self.stats["unavailable"])

    def _activate(self, kind):
        self.replay = self._graphs[kind]
        self.stats.update(algorithm=kind, workspace_bytes=self.replay.pool.total_bytes())

    def _release_graph(self, keep=None):
        for kind in list(self._graphs):
            if kind != keep:
                self._graphs.pop(kind).close()
        if keep is None:
            self.replay = None

    def _fallback(self, error):
        self._release_graph()
        self.stats.pop("algorithm", None)
        self.stats.pop("workspace_bytes", None)
        self.stats.update(method='cudss', reason=str(error),
                          fallbacks=self.stats['fallbacks'] + 1)
        self.tune = False

    def _solve(self, method, delta):
        if method == 'cuda_graph':
            result = self.replay.run(delta)
            self.stats['replays'] += 1
            return result
        if method == 'auto':
            return self.scan.batch_devices(self.energy, params=self.params, onsite_deltas=delta)
        values, _ = batch_devices_cudss(
            self.scan.system, [self.energy], [self.params], onsite_deltas=delta,
            cache=self.scan._cudss_cache, point_cache=self.scan._cudss_points)
        return values[:, 0]

    def _select(self, delta):
        # All routes return NumPy arrays, synchronizing before timing ends.
        results, times = {}, {}
        reference = self._solve('cudss', delta)
        candidates = {kind + "_replay": kind for kind in self._graphs}
        for method in ('cudss', 'auto', *candidates):
            if method in candidates:
                self._activate(candidates[method])
                route = "cuda_graph"
            else:
                route = method
            try:
                if method != 'cudss':
                    self._solve(route, delta)
                samples = []
                for _ in range(3):
                    start = perf_counter()
                    result = self._solve(route, delta)
                    samples.append(1000 * (perf_counter() - start))
                if result.shape == reference.shape and np.allclose(
                        result, reference, atol=1e-8, rtol=0):
                    times[method] = float(np.median(samples))
                    results[method] = result
                elif method == 'cudss':
                    raise ArithmeticError("cuDSS calibration did not reproduce its reference")
            except (NotImplementedError, ArithmeticError, ValueError, np.linalg.LinAlgError):
                if method == 'cudss':
                    raise
        winner = min(times, key=times.get)
        self.tune = False
        self.stats.update(method=winner, calibration_ms=times)
        self._release_graph(keep=candidates.get(winner))
        if winner in candidates:
            self._activate(candidates[winner])
            self.stats.update(method="cuda_graph")
            self.scan.clear()
        else:
            self.stats.pop("algorithm", None)
            self.stats.pop("workspace_bytes", None)
        return results[winner]

    def __call__(self, onsite_deltas):
        import cupy as cp
        if self.closed:
            raise RuntimeError("CUDA Graph plan is closed")
        if cp.cuda.Device().id != self.device:
            raise RuntimeError("Use the CUDA device that created this graph")
        values = np.asarray(onsite_deltas)
        shape = (self.batch_size, len(self.scan.system.sites))
        if values.shape != shape or values.dtype.kind not in 'iuf':
            raise ValueError(f"Expected real site shifts of shape {shape}")
        delta = np.ascontiguousarray(values, dtype=np.float64)
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite onsite shifts")
        if self.tune:
            return self._select(delta)
        try:
            return self._solve(self.stats['method'], delta)
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            if self.stats['method'] == 'cudss':
                raise
            self._fallback(exc)
            return self._solve('cudss', delta)

    def close(self):
        if not self.closed:
            import cupy as cp
            with cp.cuda.Device(self.device):
                self._release_graph()
                self.scan.clear()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
