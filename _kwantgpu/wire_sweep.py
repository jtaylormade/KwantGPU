"""Full two-terminal Kwant scattering matrices for rectangular WireGrid sweeps."""
from collections import OrderedDict, deque
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
import multiprocessing as mp
import sys
from threading import get_ident
from time import perf_counter as clock

import numpy as np

from .cuda_lane import active
from .wire_contacts import wire_contacts
from .wire_cuda import WireLane
from .wire_grid import WireGrid, _real
from .wire_order import wire_order
from .wire_split import SplitJoin


def _contacts(width, energy):
    start = clock()
    contacts = wire_contacts(width, energy)
    return contacts, clock() - start


def _init_worker(grid, shared):
    global _grid, _out
    _grid = grid
    _out = shared


def _cpu_batch(points, start):
    # Sequential MUMPS is not safe in concurrent threads. Each process owns
    # its factorization, writing a disjoint slice of shared host memory.
    times = []
    from cpu_schur import CpuSchur  # optional research backend in the source tree
    with CpuSchur(_grid) as solver:
        for i, (gate, bond) in points:
            _out[i] = solver.schur(gate, bond)
            times.append(clock() - start)
    return times


def _prepare(contacts, schur):
    return SplitJoin(contacts.result()[0], schur)


def _finish(contacts, schur, start, hopping=None, prepared=None):
    t = clock()
    c, _ = contacts.result()
    if hopping is None:
        if not np.isfinite(schur).all():
            raise ArithmeticError("Nonfinite device Schur complement")
        data = c.solve(schur)
    else:
        joined = prepared if prepared is not None else SplitJoin(c, schur)
        data = joined.solve(hopping)
    result = c.smatrix(data)
    error = abs(data.conj().T @ data - np.eye(len(data))).max(initial=0.)
    if not error < 1e-8:
        raise ArithmeticError(f"Unitarity error {error}, retry with the full solver")
    transmission = result.transmission(1, 0)
    return result, transmission, float(error), t - start, clock() - start


def _groups(points, first, split):
    # The real interior depends only on the exact gate value. For a complex
    # factorization each new central bond must instead be factored as well.
    groups = {}
    for i in range(first, len(points)):
        key = points[i][0] if split else i
        groups.setdefault(key, []).append(i)
    return list(groups.values())


class WireSession:
    """Reusable fixed-grid solver. Submit batches from the context owner thread.

    First use initializes CUDA and the leads. Keep the grid and all its arrays
    unchanged while the session is live. cache_gates bounds the number of
    reduced contact problems retained between calls, never final S matrices.
    """

    def __init__(self, grid, *, streams=2, dense_workers=6, levels=10, leaf=8,
                 split=True, fork_setup=False, cpu_workers=0, cpu_batch=2,
                 reuse_gates=True, cache_gates=0, _contacts_override=None):
        if not isinstance(grid, WireGrid):
            raise TypeError("Expected a WireGrid")
        if (not 1 <= streams <= 4 or cpu_workers < 0 or cpu_batch < 1 or dense_workers < 1
                or grid.length < (6 if split else 3) or leaf < 1
                or (levels is not None and not 8 <= levels <= 11)):
            raise ValueError("Invalid wire size, worker count or tree depth")
        if cpu_workers and not fork_setup:
            raise ValueError("CPU sparse workers require fork_setup")
        if cache_gates < 0 or (cache_gates and not (split and reuse_gates)):
            raise ValueError("Gate cache requires split mode and gate reuse")
        self.grid = grid
        self.streams, self.dense_workers = streams, dense_workers
        self.levels, self.leaf, self.split = levels, leaf, split
        self.cpu_workers, self.cpu_batch = cpu_workers, cpu_batch
        self.reuse_gates, self.fork_setup = reuse_gates, fork_setup
        self._contacts_override = _contacts_override
        self.cache_gates = cache_gates
        self._cache = OrderedDict()
        self._stack = self._owner = None
        self._lanes = []
        self._pool = self._threads = self._shared = self._contacts = self._order = None

    def __enter__(self):
        if self._owner is not None:
            raise RuntimeError("WireSession is already open or closed")
        self._stack, self._owner = ExitStack(), get_ident()
        return self

    def __exit__(self, *exc):
        if get_ident() != self._owner:
            raise RuntimeError("Close WireSession from its owner thread")
        if self._stack is not None:
            stack, self._stack = self._stack, None
            try:
                stack.__exit__(*exc)
            finally:
                self._lanes.clear()
                self._cache.clear()
                self._pool = self._threads = self._shared = self._contacts = self._order = None

    def _start(self):
        grid, stack = self.grid, self._stack
        if not active.acquire(blocking=False):
            raise RuntimeError("A transport solver is already active in this process")
        stack.callback(active.release)
        if self.fork_setup:
            ctx = mp.get_context("fork")
            shape = (self.cpu_workers * self.cpu_batch, 2 * grid.width, 2 * grid.width)
            raw = ctx.RawArray("d", int(2 * np.prod(shape)))
            self._shared = np.frombuffer(raw, complex).reshape(shape)
            self._pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=self.cpu_workers + 1, mp_context=ctx, initializer=_init_worker,
                initargs=(grid, self._shared)))
        else:
            self._pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        if self._contacts_override is None:
            self._contacts = self._pool.submit(_contacts, grid.width, grid.energy)
        else:
            self._contacts = Future()
            self._contacts.set_result((self._contacts_override, 0.))
        self._threads = stack.enter_context(ThreadPoolExecutor(max_workers=self.dense_workers))

    def sweep(self, points):
        """Compute an ordered batch. Statistics refer only to this call."""
        if self._stack is None or self._owner != get_ident():
            raise RuntimeError("Use an open WireSession from its owner thread")
        start = clock()
        points = [(_real("gate", gate), _real("bond", bond)) for gate, bond in points]
        if len(points) <= self.cpu_workers * self.cpu_batch:
            raise ValueError("Expected at least one GPU point")
        try:
            return self._run(points, start)
        except BaseException:
            # A lane may still be in flight. Drain before releasing native buffers
            # and never reuse the solver state after an incomplete batch.
            self.__exit__(*sys.exc_info())
            raise

    def _run(self, points, start):
        grid, split, dense_workers = self.grid, self.split, self.dense_workers
        width = grid.width
        cpu_batch = self.cpu_batch
        cpu_count = self.cpu_workers * cpu_batch
        cold = self._pool is None
        if cold:
            self._start()
        contacts, threads, shared = self._contacts, self._threads, self._shared
        pending = {}
        for i in range(0, cpu_count, cpu_batch):
            batch = list(enumerate(points[i:i + cpu_batch], i))
            pending[i] = self._pool.submit(_cpu_batch, batch, start)
        launched = clock()
        groups, hits = [], []
        for group in _groups(points, cpu_count, split and self.reuse_gates):
            gate = points[group[0]][0]
            if gate in self._cache:
                hits.append((group, self._cache[gate]))
                self._cache.move_to_end(gate)
            else:
                groups.append(group)
        streams = min(self.streams, len(groups))
        dense = [None] * len(points)
        cpu_times, gpu_times = [], []
        backlog = deque()

        def finish(i, schur, link=None, prepared=None):
            # Bound queued Schur blocks if the host falls behind the device.
            if len(backlog) >= 2 * dense_workers:
                backlog.popleft().result()
            dense[i] = threads.submit(_finish, contacts, schur, start, link, prepared)
            backlog.append(dense[i])

        def collect_cpu(wait=False):
            for first, job in list(pending.items()):
                if wait or job.done():
                    cpu_times.append(job.result())
                    del pending[first]
                    for j in range(first, first + cpu_batch):
                        finish(j, shared[j])

        # Queue several gate eliminations before consuming bond-specific
        # solves. This keeps dense workers free to prepare the next gate.
        prepared_groups = deque()

        def finish_group():
            group, prepared = prepared_groups.popleft()
            prepared = prepared.result()
            if self.cache_gates:
                self._cache[points[group[0]][0]] = prepared
                if len(self._cache) > self.cache_gates:
                    self._cache.popitem(last=False)
            for i in group:
                finish(i, None, -1 + points[i][1] * grid.profile, prepared)

        if cold and self.levels:
            self._order = wire_order(grid.length, width, self.levels, self.leaf, split)
        lanes = self._lanes
        previous = len(lanes)
        while len(lanes) < streams:
            lanes.append(WireLane(grid, self._stack, self._order, split))
        ready = clock()
        for lane, group in zip(lanes, groups):
            lane.submit(*points[group[0]])
        for group, joined in hits:
            for i in group:
                finish(i, None, -1 + points[i][1] * grid.profile, joined)
        for k, group in enumerate(groups):
            lane = lanes[k % streams]
            schur = lane.read()
            gpu_times.append(clock() - start)
            if k + streams < len(groups):
                lane.submit(*points[groups[k + streams][0]])
            if len(group) > 1 or self.cache_gates:
                prepared_groups.append((group, threads.submit(_prepare, contacts, schur)))
                if len(prepared_groups) >= dense_workers:
                    finish_group()
            else:
                i = group[0]
                link = -1 + points[i][1] * grid.profile if split else None
                finish(i, schur, link)
            collect_cpu()
        while prepared_groups:
            finish_group()
        collect_cpu(wait=True)
        results, transmissions, errors, begin, end = zip(*(f.result() for f in dense))
        _, leads = contacts.result()
        computed = clock()
        stats = dict(width=width, length=grid.length, energy=grid.energy, points=len(points),
                     levels=self.levels, leaf=self.leaf, split=split, modes=len(results[0].data),
                     streams=streams, cpu_workers=self.cpu_workers, cpu_points=cpu_count,
                     dense_workers=dense_workers, fork_setup=self.fork_setup,
                     reuse_gates=self.reuse_gates, cached_gates=len(hits),
                     launch_s=launched-start, leads_s=leads if cold else 0.,
                     gpu_factors=len(groups), analysis_s=[x.analysis_s for x in lanes[previous:]],
                     gpu_ready_s=ready-start, gpu_read_s=gpu_times, cpu_read_s=cpu_times,
                     dense_complete_s=end, dense_median_s=float(np.median(np.subtract(end, begin))),
                     computed_s=computed-start, total_s=clock()-start, max_unitarity_error=max(errors),
                     transmissions=transmissions)
        return results, stats


def wire_sweep(grid, points, *, streams=2, dense_workers=6, levels=10, leaf=8,
               split=True, fork_setup=False, cpu_workers=0, cpu_batch=2, reuse_gates=True):
    """Return (ordered Kwant SMatrix results, timing statistics).

    Supply a WireGrid and an iterable of real (gate, bond) pairs. The leads
    are clean square-lattice wires with onsite 4 and hopping -1 at grid.energy.
    Split mode requires at least six columns. Use split=False to retain only
    end contacts. Neither reduction is guaranteed stable at interior poles.

    The default uses threads for lead setup and dense solves. Only enable
    fork_setup in a fresh single-threaded Linux process before CUDA use.
    Optional CPU sparse workers require fork_setup and libcpu_schur.so.
    """
    start = clock()
    with WireSession(grid, streams=streams, dense_workers=dense_workers, levels=levels,
                     leaf=leaf, split=split, fork_setup=fork_setup, cpu_workers=cpu_workers,
                     cpu_batch=cpu_batch, reuse_gates=reuse_gates) as session:
        results, stats = session.sweep(points)
    stats["total_s"] = clock() - start
    return results, stats
