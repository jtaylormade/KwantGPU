"""Fresh Kwant scattering matrices for a spinless disordered quantum wire."""
import argparse
import json
from time import perf_counter

from _kwantgpu.model import wire
import numpy as np
from kwant.solvers import mumps

from solvers import TransportSolver


def compare(syst, energy, repeats):
    reference = mumps.smatrix(syst, energy)
    modes = reference.num_propagating(0)
    if not modes:
        raise ValueError("Select an energy with propagating modes")
    solvers = [TransportSolver(name) for name in ("mumps-cpu", "mumps-gpu", "cudss")]
    for rep in range(-1, repeats):
        for solver in solvers:
            start = perf_counter()
            result = solver.smatrix(syst, energy)
            total = perf_counter() - start
            diff = abs(result.data - reference.data).max()
            unity = abs(result.data.conj().T @ result.data - np.eye(len(result.data))).max()
            trans = result.transmission(1, 0)
            np.testing.assert_allclose(result.data, reference.data, atol=1e-8, rtol=1e-8)
            np.testing.assert_allclose(trans, reference.transmission(1, 0), atol=1e-8, rtol=1e-8)
            if not unity < 1e-8:
                raise ArithmeticError(f"Unitarity error {unity}")
            print(json.dumps(dict(backend=solver.backend, repeat=rep, total_s=total,
                                  energy=energy, transmission=trans, max_error=diff,
                                  unitarity=unity, **solver.stats), allow_nan=False), flush=True)
        solvers = solvers[1:] + solvers[:1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=[24, 64, 128])
    parser.add_argument("--energy", type=float, default=0.37)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    for width in args.widths:
        compare(wire(width, 2 * width), args.energy, args.repeats)
