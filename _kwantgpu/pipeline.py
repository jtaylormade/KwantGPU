"""Overlap Kwant scattering-equation assembly with cuDSS or CPU solves."""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from queue import Empty, Queue
from threading import Lock
from time import perf_counter, sleep

import numpy as np

from .cuda_lane import SparseLane, active, select_device
from .reuse import ReusingSolver, refinement_steps


class _Assembly(ReusingSolver):
    """Use Kwant's own smatrix validation, mode selection and result metadata.

    Kwant 1.5 wraps the solver output in an SMatrix without reading its values.
    Reserve that output here. Only publish the SMatrix once it has been filled.
    """

    linear = (None, None, None)  # Kwant skips the solve for closed channels.

    def _solve_linear_sys(self, lhs, rhs, keep):
        rhs.sum_duplicates()
        self.linear = lhs, rhs, keep
        return np.empty((len(keep), rhs.shape[1]), dtype=np.complex128)


@dataclass
class _Point:
    lhs: object
    rhs: object
    keep: object
    result: object
    future: Future
    started: float
    assembled: float
    solving: float = 0.


class _MatrixLane(SparseLane):
    def factor(self, point):
        with self.stream:
            self.lhs.data.set(point.lhs.data, stream=self.stream)
            # Only a prepared plan shares a read-only RHS across points.
            if point.rhs is not self.fixed_rhs:
                self.upload_rhs(point.rhs)
            self.info = self.solver.factorize()


def _same_structure(pattern, point):
    if pattern is None:
        return False
    indptr, indices, shape, keep = pattern
    return (shape == point.rhs.shape and np.array_equal(keep, point.keep)
            and np.array_equal(indptr, point.lhs.indptr)
            and np.array_equal(indices, point.lhs.indices))


class TransportPipeline:
    """Queue complete scattering calls, or pass plan=AffinePlan(...) for fixed leads.

    The assembly thread invokes ordinary Kwant callbacks. One solver thread
    owns all backend calls. Only one fully built matrix can wait between them.
    For an AffinePlan with invertible lead and interior blocks, schur=True
    requests contact-only solves and checks unitarity at every point.
    This factor-only cuDSS path has no full-solution residual test.
    Cross-check important results with an ordinary call using schur=False.
    Submit small parameter dictionaries and keep their values immutable until
    the corresponding futures complete. Exit drains all work.
    """

    def __init__(self, system=None, *, plan=None, backend="cudss", streams=1,
                 device=0, trace=False, schur=False, nd_levels=None):
        if (system is None) == (plan is None):
            raise ValueError("Pass either a finalized Kwant system or a prepared plan")
        if backend not in ("mumps", "cudss") or streams not in (1, 2, 3, 4):
            raise ValueError("Expected mumps or cudss and one to four streams")
        if backend == "mumps" and (streams != 1 or schur or nd_levels is not None):
            raise ValueError("MUMPS does not support the cuDSS options")
        if nd_levels is not None and nd_levels not in (8, 9, 10, 11):
            raise ValueError("Use a tested nested dissection depth from 8 through 11")
        if schur and plan is None:
            raise ValueError("Schur mode requires a fixed-energy affine plan")
        self.schur = schur
        self.nd_levels = nd_levels
        self.system = system
        self.plan = plan
        self.backend = backend
        self.streams = streams
        self.device = device
        self.timings = [] if trace else None
        self.analysis_count = 0
        self._state = Lock()
        self._cpu = None

    def __enter__(self):
        if not active.acquire(blocking=False):
            raise RuntimeError("Only one transport queue can be active in this process")
        try:
            with self._state:
                self._ready = Queue(maxsize=1)
                self._failure = None
                self._closing = False
                self.analysis_count = 0
                if self.timings is not None:
                    self.timings.clear()
                cpu = ThreadPoolExecutor(1, thread_name_prefix="Kwant")
                self._solver = ThreadPoolExecutor(1, thread_name_prefix=self.backend)
                self._worker = self._solver.submit(self._consume)
                self._cpu = cpu
        except BaseException:
            active.release()
            raise
        return self

    def submit(self, energy=None, *, params=None, in_leads=None, out_leads=None,
               check_hermiticity=True):
        """Schedule one point and return a concurrent.futures.Future[SMatrix]."""
        params = {} if params is None else dict(params)
        if self.plan is not None:
            if (energy is not None or in_leads is not None or out_leads is not None
                    or not check_hermiticity):
                raise ValueError("A prepared plan fixes energy, all leads and Hermiticity")
            options = dict(params=params)
        else:
            options = dict(energy=0 if energy is None else energy, params=params,
                           in_leads=None if in_leads is None else list(in_leads),
                           out_leads=None if out_leads is None else list(out_leads),
                           check_hermiticity=check_hermiticity)
        future = Future()
        with self._state:
            if self._cpu is None:
                raise RuntimeError("Use TransportPipeline as a context manager")
            self._cpu.submit(self._assemble, options, future)
        return future

    def _assemble(self, options, future):
        if not future.set_running_or_notify_cancel():
            return
        if self._failure is not None:
            future.set_exception(self._failure)
            return
        try:
            start = perf_counter()
            if self.plan is None:
                builder = _Assembly()
                matrix = builder.smatrix(self.system, **options)
                lhs, rhs, keep = builder.linear
            else:
                lhs, rhs, keep, matrix = self.plan.assemble(**options)
            point = _Point(lhs, rhs, keep, matrix, future, start, perf_counter())
            if not matrix.data.size:
                point.solving = point.assembled
                self._finish(point)
            else:
                self._ready.put(point)
        except BaseException as exc:
            future.set_exception(exc)

    def _finish(self, point):
        if self.timings is not None:
            self.timings.append((point.started, point.assembled, point.solving, perf_counter()))
        point.future.set_result(point.result)

    def _consume(self):
        # Keep draining after a fatal backend error so the bounded handoff
        # cannot strand either the producer or previously accepted futures.
        inflight = []
        try:
            if self.backend == "cudss":
                self._cuda(inflight)
            else:
                with ReusingSolver("mumps") as solver:
                    while (point := self._ready.get()) is not None:
                        inflight.append(point.future)
                        point.solving = perf_counter()
                        point.result.data[:] = solver._solve_linear_sys(
                            point.lhs, point.rhs, point.keep)
                        self.analysis_count = solver.analysis_count
                        self._finish(point)
                        inflight.clear()
                        del point
                    self._closing = True
        except BaseException as exc:
            self._failure = exc
            for future in inflight:
                if not future.done():
                    future.set_exception(exc)
            while not self._closing:
                point = self._ready.get()
                if point is None:
                    break
                point.future.set_exception(exc)
            raise

    def _cuda(self, inflight):
        pattern = waiting = None
        free, running = [], []
        with ExitStack() as stack:
            while not self._closing or running:
                if waiting is None and not self._closing and (free or not running):
                    try:
                        waiting = self._ready.get(block=not running)
                    except Empty:
                        pass
                    else:
                        if waiting is None:
                            self._closing = True
                            continue
                        inflight.append(waiting.future)
                        waiting.solving = perf_counter()
                        replan = not _same_structure(pattern, waiting)

                # cuDSS analysis is synchronous. Drain old streams before
                # changing the sparsity, number of modes, or selected rows.
                if waiting is not None and (not replan or not running):
                    if replan:
                        stack.close()
                        free.clear()
                        if pattern is None:
                            select_device(self.device)
                        a, b, keep = waiting.lhs, waiting.rhs, waiting.keep
                        pattern = a.indptr, a.indices, b.shape, keep
                        if self.schur:
                            from .schur import SchurLane, SchurPlan
                            reduced = SchurPlan(a, b, keep, self.plan.num_orb)
                        for _ in range(self.streams):
                            if self.schur:
                                lane = SchurLane(reduced, stack, self.nd_levels)
                            else:
                                lane = _MatrixLane(a, b, keep, stack, self.nd_levels)
                                if self.plan is None:
                                    lane.refinement = refinement_steps(self.system)
                                lane.fixed_rhs = b if self.plan is not None else None
                            free.append(lane)
                            self.analysis_count += 1
                        del a, b, keep
                    lane = free.pop()
                    lane.factor(waiting)
                    running.append((lane, waiting, False))
                    waiting = None
                    continue

                for i, (lane, point, solving) in enumerate(running):
                    if not lane.ready():
                        continue
                    running.pop(i)
                    if not solving:
                        lane.solve()
                        running.append((lane, point, True))
                    else:
                        point.result.data[:] = lane.read()
                        self._finish(point)
                        inflight.remove(point.future)
                        free.append(lane)
                    break
                else:
                    sleep(0.0002)

    def __exit__(self, *exc):
        with self._state:
            cpu, self._cpu = self._cpu, None
            worker = self._worker
        try:
            cpu.shutdown(wait=True)
            self._ready.put(None)
            self._solver.shutdown(wait=True)
        finally:
            active.release()
        if exc[0] is None:
            worker.result()
