"""Time original Kwant call syntax, batched extraction and persistent gate reuse."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import kwantgpu as kwant
from benchmark_pipeline import device, sweep_points
from wire_grid import benchmark_grid
from wire_sweep import WireSession


def compare(method, reference, *, width=256, points=48, bonds_per_gate=1, cache_gates=0):
    gates, bonds = sweep_points(points, bonds_per_gate)
    # Each batch brings one previously unseen bond per gate. Reorder for
    # validation only after timing. No S matrix can be reused between calls.
    batches = [list(range(i, points, bonds_per_gate)) for i in range(bonds_per_gate)]
    params = [dict(gate=float(g), bond=float(b)) for g, b in zip(gates, bonds)]
    values = [None] * points
    timings, factors, hits, analyses = [], [], [], []
    start = perf_counter()
    with ExitStack() as stack:
        if method == "array":
            grid = benchmark_grid(width)
            built = perf_counter()
            solver = stack.enter_context(WireSession(grid, cache_gates=cache_gates, fork_setup=True))
        else:
            system = device(width)
            built = perf_counter()
            solver = stack.enter_context(kwant.affine_wire(system, .37, cache_gates=cache_gates))
        prepared = perf_counter()
        for batch in batches:
            t = perf_counter()
            stats = []
            if method == "calls":
                for i in batch:
                    values[i] = kwant.smatrix(system, .37, params=params[i])
                    stats.append(solver.stats)
            else:
                pairs = [(gates[i], bonds[i]) for i in batch]
                if method == "array":
                    matrices, s = solver.sweep(pairs)
                else:
                    matrices = solver.sweep(pairs)
                    s = solver.stats
                stats.append(s)
                for i, matrix in zip(batch, matrices):
                    values[i] = matrix
            timings.append(perf_counter() - t)
            factors.append(sum(s["gpu_factors"] for s in stats))
            hits.append(sum(s["cached_gates"] for s in stats))
            analyses.append(sum(len(s["analysis_s"]) for s in stats))
    total = perf_counter() - start
    data = np.stack([v.data for v in values])
    transmission = np.array([v.transmission(1, 0) for v in values])
    errors = {}
    with np.load(reference) as ref:
        for name, actual in (("width", width), ("gates", gates), ("bonds", bonds)):
            np.testing.assert_array_equal(actual, ref[name])
        for key, actual, name in (("s", data, "matrices"), ("t", transmission, "transmissions")):
            np.testing.assert_allclose(actual, ref[name], atol=1e-8, rtol=0, equal_nan=False)
            errors["max_error_" + key] = float(np.max(abs(actual - ref[name])))
    return dict(method=method, width=width, points=points, bonds_per_gate=bonds_per_gate,
                cache_gates=cache_gates, build_s=built-start, preparation_s=prepared-built,
                batch_times_s=timings, gpu_factors=factors, cache_hits=hits,
                analyses=analyses, total_s=total, transmissions=transmission.tolist(), **errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("calls", "prepared", "array"))
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--points", type=int, default=48)
    parser.add_argument("--bonds-per-gate", type=int, default=1)
    parser.add_argument("--cache-gates", type=int, default=0)
    parser.add_argument("--reference", type=Path, required=True)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, allow_nan=False))
