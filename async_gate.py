"""Nonblocking queue for the fixed-energy uniform gate model."""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from math import isfinite
from queue import Empty, Queue
from threading import Lock
from time import sleep

from kwant.solvers.common import SMatrix

from cuda_lane import SparseLane, active as _active, select_device
from gate import UniformGate
from reuse import ReusingSolver


class _Lane(SparseLane):
    def __init__(self, plan, stack):
        import cupy as cp

        super().__init__(plan.shift.a, plan.rhs, plan.keep, stack)
        with self.stream:
            self.base = cp.asarray(plan.shift.original)
            self.slots = cp.asarray(plan.shift.slots)

    def factor(self, gate):
        with self.stream:
            self.lhs.data[self.slots] = self.base + gate
            self.info = self.solver.factorize()

    def collect(self, plan):
        return SMatrix(self.read().copy(), plan.info, plan.leads, plan.leads, True)


class AsyncGate:
    """Use one active queue per process. Submit scalars and receive Future[SMatrix].

    The caller prepares the fixed Kwant equations once. All cuDSS work,
    including status checks and cleanup, stays on a single host thread.
    Use streams=2 to try overlapping two independent matrices on one GPU.
    """

    def __init__(self, system, energy, *, params=None, device=0, streams=1):
        if streams not in (1, 2):
            raise ValueError("Expected one or two streams")
        self.plan = UniformGate(ReusingSolver(), system, energy, params=params)
        self.device = device
        self.streams = streams
        self._pool = None
        self._state = Lock()

    def __enter__(self):
        if not _active.acquire(blocking=False):
            raise RuntimeError("Only one cuDSS queue can be active in this process")
        try:
            with self._state:
                self._jobs = Queue()
                pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cuDSS")
                self._worker = pool.submit(self._run)
                self._pool = pool
        except BaseException:
            _active.release()
            raise
        return self

    def submit(self, gate):
        """Queue a real shift relative to the reference and return a Future[SMatrix]."""
        gate = float(gate)
        if not isfinite(gate):
            raise ValueError("Expected a finite gate shift")
        future = Future()
        # A concurrent producer must never enqueue after the shutdown marker.
        with self._state:
            if self._pool is None:
                raise RuntimeError("Use AsyncGate as a context manager")
            self._jobs.put((gate, future))
        return future

    def _run(self):
        # After a device failure, fail pending work until the caller closes
        # the queue. Reusing a failed factorization could yield bad amplitudes.
        closing = False
        pending = []
        current = None
        try:
            with ExitStack() as stack:
                if not len(self.plan.keep):
                    while (job := self._jobs.get()) is not None:
                        gate, current = job
                        if current.set_running_or_notify_cancel():
                            current.set_result(self.plan.smatrix(gate))
                    return
                available = self._prepare(stack)
                while not closing or pending:
                    if available and not closing:
                        try:
                            job = self._jobs.get(block=not pending)
                        except Empty:
                            pass
                        else:
                            if job is None:
                                closing = True
                                continue
                            gate, current = job
                            if current.set_running_or_notify_cancel():
                                lane = available.pop()
                                lane.factor(gate)
                                pending.append((lane, current, False))
                            continue
                    # Advance whichever stream is ready. A slow factorization
                    # must not delay another point's solve or result delivery.
                    index = next((i for i, (lane, _, _) in enumerate(pending)
                                  if lane.ready()), None)
                    if index is None:
                        sleep(0.0002)  # Yield the CPU between completion checks.
                        continue
                    lane, current, solving = pending.pop(index)
                    if not solving:
                        lane.solve()
                        pending.append((lane, current, True))
                    else:
                        current.set_result(lane.collect(self.plan))
                        available.append(lane)
        except BaseException as exc:
            for f in [current, *(item[1] for item in pending)]:
                if f is not None and not f.done():
                    f.set_exception(exc)
            if not closing:
                while (job := self._jobs.get()) is not None:
                    if job[1].set_running_or_notify_cancel():
                        job[1].set_exception(exc)
            raise

    def _prepare(self, stack):
        select_device(self.device)
        self.plan.rhs.sum_duplicates()
        return [_Lane(self.plan, stack) for _ in range(self.streams)]

    def __exit__(self, *exc):
        with self._state:
            pool, self._pool = self._pool, None
            worker = self._worker
            self._jobs.put(None)
        try:
            pool.shutdown(wait=True)
        finally:
            _active.release()
        if exc[0] is None:
            worker.result()
