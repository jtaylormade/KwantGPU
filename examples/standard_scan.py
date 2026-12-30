"""Compare a public Scan with ordinary Kwant for one of the benchmark devices.

From the configured host, run PYTHONPATH=. ./run.sh examples/standard_scan.py etched
or substitute qpc, energy, cavity, graphene, rashba12, rashba or hall.
Use rashba12_map or rashba_map with --points 768 for the 96 by 8 gate maps.
"""
import argparse

import numpy as np
import kwant as stock
import kwantgpu as kwant

from benchmark_standard import problem, ROUTES


def sweep(name, count=96):
    system, calls = problem(name, count)
    energies = [call["energy"] for call in calls]
    points = [call["params"] for call in calls]
    # These flags follow from the device definitions, not timing measurements.
    affine, probabilities_only = ROUTES[name]
    scan = (kwant.Scan(system, compile=True) if name.startswith("rashba")
            else kwant.Scan(system, affine=affine))
    if probabilities_only:
        # T[point, output, input]. All leads here have one sector each.
        T = scan.transmissions(energies, params=points)
        result = T[:, 1:, 0]
    else:
        selection = dict(in_leads=[0], out_leads=[1, 2]) if name == "hall" else {}
        matrices = scan(energies, params=points, **selection)
        result = np.array([[s.transmission(j, 0) for j in range(1, len(system.leads))]
                           for s in matrices])
    # Independent reference at three points, outside any transport context.
    for i in sorted({0, count // 2, count - 1}):
        s = stock.smatrix(system, **calls[i])
        expected = [s.transmission(j, 0) for j in range(1, len(system.leads))]
        np.testing.assert_allclose(result[i], expected, rtol=0., atol=1.e-8)
    return result, scan.stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=ROUTES)
    parser.add_argument("--points", type=int, default=96)
    args = parser.parse_args()
    if args.points < 2:
        parser.error("Use at least two points")
    result, info = sweep(args.name, args.points)
    print(info)
    print("Transmission from lead 0, one column per other lead")
    print(result)
