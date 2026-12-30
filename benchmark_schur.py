"""Attribute single-stream contact solve costs using synchronized boundaries."""
import argparse
from contextlib import ExitStack
import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from affine import AffinePlan
from benchmark_pipeline import device
from cuda_lane import select_device
from schur import SchurLane, SchurPlan


def measure(reference):
    with np.load(reference) as ref:
        width = int(ref["width"])
        gates, bonds, expected = ref["gates"], ref["bonds"], ref["matrices"]
    system = device(width).precalculate(0.37)
    plan = AffinePlan(system, 0.37, params=dict(gate=0., bond=0.),
                      names=("gate", "bond"), kernel="rust")
    a, b, keep, _ = plan.assemble({})
    reduced = SchurPlan(a, b, keep, plan.num_orb)
    indices = np.linspace(0, len(gates) - 1, 12).round().astype(int)
    timings = []
    select_device(0)
    with ExitStack() as stack:
        lane = SchurLane(reduced, stack, None)
        lane.stream.synchronize()
        for i in [len(gates)//2, *indices]:
            t0 = perf_counter()
            lhs, _, _, matrix = plan.assemble(dict(gate=gates[i], bond=bonds[i]))
            t1 = perf_counter()
            lane.factor(SimpleNamespace(lhs=lhs))
            lane.stream.synchronize()
            t2 = perf_counter()
            lane.solve()
            lane.stream.synchronize()
            t3 = perf_counter()
            matrix.data[:] = lane.read()
            matrix.transmission(1, 0)
            t4 = perf_counter()
            np.testing.assert_allclose(matrix.data, expected[i], rtol=0, atol=1e-8)
            timings.append(dict(index=int(i), assembly=t1-t0, upload_factor=t2-t1,
                                export_solve_readback=t3-t2, check_transmission=t4-t3,
                                total=t4-t0))
    warmup = timings.pop(0)
    medians = {key: float(np.median([t[key] for t in timings]))
               for key in warmup if key != "index"}
    return dict(width=width, unknowns=a.shape[0], contacts=len(reduced.contacts.indices),
                modes=len(keep), median_s=medians, warmup_s=warmup, timings_s=timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="pipeline-reference.npz")
    print(json.dumps(measure(parser.parse_args().reference), indent=2, allow_nan=False))
