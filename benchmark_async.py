"""Compare warm serial and queued full scattering solves on one CUDA device."""
import json
from time import perf_counter

import numpy as np

from async_gate import AsyncGate
from end_to_end import device
from gate import UniformGate
from reuse import ReusingSolver


def overlap(worker, sample, gates, expected, builds):
    """Time host work and the wait left when the caller needs all results."""
    start = perf_counter()
    pending = [worker.submit(g) for g in gates]
    cpu_start = perf_counter()
    for g in gates[:builds]:
        sample.hamiltonian_submatrix(sparse=True, params={"gate": g})
    cpu_end = perf_counter()
    finished = sum(f.done() for f in pending)
    actual = [f.result() for f in pending]
    end = perf_counter()
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(result.data, reference.data, atol=1e-8, rtol=0)
    return dict(builds=builds, cpu_work_s=cpu_end-cpu_start,
                completed_during_cpu_work=finished, collect_s=end-cpu_end,
                concurrent_s=end-start)


def compare(width=256, points=12):
    energy = 0.37
    sample = device(width).precalculate(energy)
    gates = np.linspace(-0.04, 0.04, points)
    params = {"gate": 0.0}

    with ReusingSolver("cudss") as solver:
        plan = UniformGate(solver, sample, energy, params=params)
        plan.smatrix(0.0)
        start = perf_counter()
        expected = [plan.smatrix(g) for g in gates]
        serial = perf_counter() - start

    results = {}
    for count in (1, 2):
        with AsyncGate(sample, energy, params=params, streams=count) as worker:
            warmup = [worker.submit(0.0) for _ in range(count)]
            for future in warmup:
                future.result()
            start = perf_counter()
            pending = [worker.submit(g) for g in gates]
            submitted = perf_counter() - start
            done = sum(f.done() for f in pending)
            observed = [f.result() for f in pending]
            elapsed = perf_counter() - start
            error = max(abs(a.data-b.data).max(initial=0)
                        for a, b in zip(expected, observed, strict=True))
            if not error < 1e-8:
                raise ArithmeticError("Asynchronous results differ")
            checks = [overlap(worker, sample, gates, expected, n)
                      for n in (1, min(6, points))]
            results[count] = dict(submit_s=submitted, completed_at_submit=done,
                                  full_s=elapsed, max_error=error, overlap=checks)
    return dict(width=width, points=points, serial_s=serial, streams=results)


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
