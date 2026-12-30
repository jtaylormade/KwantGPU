"""Six independent sequential MUMPS workers on Linux, before CUDA or any threads."""
import argparse
import json
import multiprocessing as mp
from time import perf_counter

import numpy as np
import kwant
from benchmark_pipeline import device, sweep_points


def solve(pair):
    gate, bond = pair
    m = kwant.smatrix(_system, .37, params=dict(gate=gate, bond=bond))
    return m.data, m.transmission(1, 0)


def compare(width, points, workers, reference):
    global _system
    gates, bonds = sweep_points(points)
    pairs = [(float(g), float(b)) for g,b in zip(gates,bonds)]
    start = perf_counter()
    _system = device(width).precalculate(.37, what="modes")
    ready = perf_counter()
    with mp.get_context("fork").Pool(workers) as pool:
        results = pool.map(solve, pairs, chunksize=1)
    end = perf_counter()
    data, t = (np.asarray(a) for a in zip(*results))
    with np.load(reference) as ref:
        for name, actual in (("width",width), ("gates",gates), ("bonds",bonds)):
            np.testing.assert_array_equal(ref[name], actual)
        err = {}
        for k, actual, field in (("s",data,"matrices"),("t",t,"transmissions")):
            np.testing.assert_allclose(actual, ref[field], atol=1.e-8, rtol=0, equal_nan=False)
            err["max_error_"+k] = float(abs(actual-ref[field]).max())
    return dict(workers=workers, width=width, points=points, setup_s=ready-start,
                sweep_s=end-ready, total_s=end-start, transmissions=t.tolist(), **err)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--points", type=int, default=48)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--reference", default="pipeline-reference.npz")
    print(json.dumps(compare(**vars(p.parse_args())), indent=2, allow_nan=False))
