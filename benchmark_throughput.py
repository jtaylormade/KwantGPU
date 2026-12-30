"""Measure warm affine transport throughput against a stock pipeline reference."""
import argparse
import json
from time import perf_counter

import cupy as cp
import numpy as np

from affine import AffinePlan
from benchmark_pipeline import device
from pipeline import TransportPipeline


def run(queue, sweep):
    start = perf_counter()
    jobs = [queue.submit(params=p) for p in sweep]
    results = [job.result() for job in jobs]
    transmissions = [result.transmission(1, 0) for result in results]
    elapsed = perf_counter() - start
    return elapsed, [result.data for result in results], transmissions


def error(values, expected):
    values = np.asarray(values)
    if values.shape != expected.shape:
        raise ValueError(f"Got {values.shape}, expected {expected.shape}")
    maximum = float(np.max(np.abs(values - expected)))
    if not np.isfinite(maximum) or maximum > 1e-8:
        raise ArithmeticError(f"Maximum absolute error against stock: {maximum}")
    return maximum


def measure(plan, count, sweep, matrices, transmissions, args):
    warm = np.arange(count) % len(sweep)
    times = []
    free_before = cp.cuda.runtime.memGetInfo()[0]
    with TransportPipeline(plan=plan, streams=count, schur=args.schur,
                           nd_levels=args.nd_levels) as queue:
        _, data, ts = run(queue, [sweep[i] for i in warm])
        min_free = cp.cuda.runtime.memGetInfo()[0]
        max_s = error(data, matrices[warm])
        max_t = error(ts, transmissions[warm])
        for _ in range(args.repeats):
            elapsed, data, ts = run(queue, sweep)
            min_free = min(min_free, cp.cuda.runtime.memGetInfo()[0])
            times.append(elapsed)
            max_s = max(max_s, error(data, matrices))
            max_t = max(max_t, error(ts, transmissions))
    return dict(streams=count, sweep_s=times,
                median_ms_per_point=float(np.median(times)) * 1000 / len(sweep),
                max_error_s=max_s, max_error_t=max_t,
                free_before_bytes=free_before, min_free_after_batches_bytes=min_free)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="pipeline-reference.npz")
    parser.add_argument("--streams", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--points", type=int, default=12)
    parser.add_argument("--schur", action="store_true")
    parser.add_argument("--nd-levels", type=int)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if min(args.streams) < 1 or args.repeats < 1:
        parser.error("streams and repeats must be positive")
    with np.load(args.reference) as ref:
        width = int(ref["width"])
        gates, bonds = ref["gates"], ref["bonds"]
        if not 2 <= args.points <= len(gates):
            parser.error(f"points must be between 2 and {len(gates)}")
        indices = np.linspace(0, len(gates) - 1, args.points).round().astype(int)
        sweep = [dict(gate=float(gates[i]), bond=float(bonds[i])) for i in indices]
        matrices = ref["matrices"][indices]
        transmissions = ref["transmissions"][indices]

    system = device(width).precalculate(0.37)
    plan = AffinePlan(system, 0.37, params=dict(gate=0., bond=0.),
                      names=("gate", "bond"), kernel="rust")
    results = [measure(plan, n, sweep, matrices, transmissions, args) for n in args.streams]
    print(json.dumps(dict(vars(args), width=width, indices=indices.tolist(), results=results),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
