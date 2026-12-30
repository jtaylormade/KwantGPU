"""Compare stock Kwant and a prepared uniform gate from model to conductance."""
import argparse
import json
from time import perf_counter

import numpy as np
from kwant.solvers import mumps

from benchmark import wire
from gate import UniformGate
from reuse import ReusingSolver


def device(width):
    base = 4 + 0.4 * (np.random.default_rng(42).random((2 * width, width)) - 0.5)

    def onsite(site, gate):
        x, y = site.tag
        return base[x, y] + gate

    return wire(width, 2 * width, onsite=onsite)


def measure(sample, energy, gates, accelerated):
    start = perf_counter()
    ready = sample.precalculate(energy, what="modes")
    leads = perf_counter()
    results = []
    if accelerated:
        solver = ReusingSolver()
        plan = UniformGate(solver, ready, energy, params={"gate": 0.0})
        evaluate = plan.smatrix
    else:
        def evaluate(gate):
            return mumps.smatrix(ready, energy, params={"gate": gate})
    prepared = perf_counter()
    steps = []
    phases = []
    try:
        for gate in gates:
            t = perf_counter()
            matrix = evaluate(gate)
            results.append((matrix, matrix.transmission(1, 0)))
            steps.append(perf_counter() - t)
            if accelerated:
                phases.append(solver.last_cuda_times)
    finally:
        if accelerated:
            solver.close()
    end = perf_counter()
    return dict(total_s=end-start, lead_s=leads-start, prepare_s=prepared-leads,
                point_s=steps, cleanup_s=end-prepared-sum(steps),
                analyses=solver.analysis_count if accelerated else len(gates),
                cuda_phases=phases), results


def measure_queued(sample, energy, gates, streams):
    from async_gate import AsyncGate

    start = perf_counter()
    ready = sample.precalculate(energy, what="modes")
    leads = perf_counter()
    results = []
    with AsyncGate(ready, energy, params={"gate": 0.0}, streams=streams) as queue:
        prepared = perf_counter()
        pending = [queue.submit(gate) for gate in gates]
        submitted = perf_counter()
        for job in pending:
            matrix = job.result()
            results.append((matrix, matrix.transmission(1, 0)))
            if len(results) == 1:
                first = perf_counter()
        collected = perf_counter()
    end = perf_counter()
    return dict(total_s=end-start, lead_s=leads-start, prepare_s=prepared-leads,
                streams=streams, submit_s=submitted-prepared,
                first_in_order_s=first-start, cleanup_s=end-collected), results


def compare(width, points, energy, streams=None):
    if points < 1:
        raise ValueError("Expected at least one gate value")
    gates = np.linspace(-0.04, 0.04, points)
    t = perf_counter()
    system = device(width)
    build = perf_counter() - t
    stock, ref = measure(system, energy, gates, False)
    if streams is None:
        gpu, fast = measure(system, energy, gates, True)
    else:
        gpu, fast = measure_queued(system, energy, gates, streams)
    checks = []
    for gate, (a, ta), (b, tb) in zip(gates, ref, fast, strict=True):
        np.testing.assert_allclose(b.data, a.data, atol=1e-8, rtol=0)
        np.testing.assert_allclose(tb, ta, atol=1e-8, rtol=0)
        unity = abs(b.data.conj().T @ b.data - np.eye(len(b.data))).max(initial=0)
        if not unity < 1e-8:
            raise ArithmeticError(f"Unitarity error {unity}")
        checks.append(dict(gate=gate, transmission=tb, error_t=abs(tb-ta),
                           error_s=abs(a.data-b.data).max(initial=0), unitarity=unity))
    return dict(width=width, length=2*width, energy=energy, points=points, build_s=build,
                stock=stock, cudss=gpu, finalized_speedup=stock["total_s"]/gpu["total_s"],
                from_scratch_speedup=(build+stock["total_s"])/(build+gpu["total_s"]),
                checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--points", type=int, default=16)
    parser.add_argument("--energy", type=float, default=0.37)
    parser.add_argument("--streams", type=int, choices=(1, 2),
                        help="Use the queued cuDSS backend with this many streams")
    args = parser.parse_args()
    print(json.dumps(compare(args.width, args.points, args.energy, args.streams),
                     indent=2, allow_nan=False))
