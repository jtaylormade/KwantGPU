"""Compare a gate-defined constriction against fresh stock Kwant MUMPS."""
import argparse
import json
from time import perf_counter

import numpy as np
from kwant.solvers import mumps

from qpc import qpc_grid, qpc_points, qpc_system
from wire_sweep import wire_sweep


def compare(width=64, energy=.37, points=17):
    pairs = qpc_points(width, energy, points=points)
    start = perf_counter()
    system = qpc_system(width).precalculate(energy, what="modes")
    reference = [mumps.smatrix(system, energy, params=dict(gate=g, bond=b))
                 for g, b in pairs]
    ref_t = [s.transmission(1, 0) for s in reference]
    stock = perf_counter()-start
    start = perf_counter()
    grid = qpc_grid(width, energy)
    matrices, stats = wire_sweep(grid, pairs, fork_setup=True)
    elapsed = perf_counter()-start
    true_s = np.stack([s.data for s in reference])
    data = np.stack([s.data for s in matrices])
    np.testing.assert_allclose(data, true_s, atol=1e-8, rtol=0, equal_nan=False)
    np.testing.assert_allclose(stats["transmissions"], ref_t, atol=1e-8, rtol=0, equal_nan=False)
    return dict(width=width, length=grid.length, energy=energy, points=points,
                gates=[g for g, _ in pairs], stock_s=stock, total_s=elapsed,
                modes=stats["modes"], max_unitarity_error=stats["max_unitarity_error"],
                max_error_s=float(abs(data-true_s).max()),
                max_error_t=float(abs(np.subtract(ref_t, stats["transmissions"])).max()),
                transmissions=stats["transmissions"], reference_transmissions=ref_t)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=17)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--energy", type=float, default=.37)
    print(json.dumps(compare(**vars(parser.parse_args())), allow_nan=False, indent=2))
