"""Cold rectangular-wire sweep. Launch in a fresh Linux process before any GPU use."""
import argparse
import json
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from benchmark_pipeline import sweep_points
from wire_grid import benchmark_grid
from wire_sweep import wire_sweep


def compare(width, points, reference, bonds_per_gate=1, **options):
    gates, bonds = sweep_points(points, bonds_per_gate)
    if width < 6 or points < 2:
        raise ValueError("Use width >= 6 and at least two points")
    params = list(zip(gates, bonds))
    start = clock()
    grid = benchmark_grid(width)
    built = clock()
    results, stats = wire_sweep(grid, params, fork_setup=True, **options)
    total = clock() - start
    stats.update(bonds_per_gate=bonds_per_gate, build_s=built-start,
                 sweep_s=stats["total_s"], total_s=total)
    matrices = np.stack([result.data for result in results])
    with np.load(reference) as ref:
        for key, value in (("width", width), ("gates", gates), ("bonds", bonds)):
            np.testing.assert_array_equal(ref[key], value)
        for name, actual, key in (("matrices", matrices, "s"),
                                  ("transmissions", stats["transmissions"], "t")):
            expected = ref[name]
            np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0, equal_nan=False)
            stats[f"max_error_{key}"] = float(np.max(abs(actual - expected)))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--points", type=int, default=48)
    parser.add_argument("--bonds-per-gate", type=int, default=1)
    parser.add_argument("--no-reuse", dest="reuse_gates", action="store_false")
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--levels", type=int)
    parser.add_argument("--leaf", type=int, default=8)
    parser.add_argument("--streams", type=int, default=1)
    parser.add_argument("--cpu-workers", type=int, default=0)
    parser.add_argument("--cpu-batch", type=int, default=2)
    parser.add_argument("--dense-workers", type=int, default=4)
    parser.add_argument("--reference", type=Path, required=True)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, allow_nan=False))
