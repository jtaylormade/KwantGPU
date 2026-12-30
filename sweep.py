"""Time only the sparse solver on a sequence of Kwant mode-matching systems."""
import argparse
import json
from time import perf_counter

import numpy as np
from scipy import sparse
from kwant.solvers import mumps

from benchmark import wire
from reuse import ReusingSolver
from solvers import TransportSolver


def systems(width, points, energy):
    # One orbital per site. A uniform onsite shift changes the whole sample
    # diagonal, leaving the mode-matching rows and both ideal leads fixed.
    system = wire(width, 2 * width)
    assembler = ReusingSolver("mumps")
    ls, _ = assembler._make_linear_sys(system, [0, 1], energy)
    a = ls.lhs.tocsr()
    rhs = sparse.hstack(ls.rhs, format="csc")
    keep = np.concatenate(ls.indices)
    if not len(keep):
        raise ValueError("No propagating modes")
    diagonal = a.diagonal()
    for gate in np.linspace(-0.04, 0.04, points):
        shifted = diagonal.copy()
        shifted[:ls.num_orb] += gate
        a.setdiag(shifted)
        yield gate, a, rhs, keep, len(ls.indices[0])


def run(width, points, energy):
    stock = mumps.Solver()
    fresh = TransportSolver("mumps-cpu")
    with ReusingSolver("mumps") as cpu, ReusingSolver("cudss") as gpu:
        solvers = [("stock", stock), ("fresh", fresh), ("reuse_cpu", cpu), ("reuse_gpu", gpu)]
        for index, (gate, a, rhs, keep, n_in) in enumerate(systems(width, points, energy)):
            times = {}
            data = {}
            for name, solver in solvers:
                lhs = a.tocoo() if name == "stock" else a
                start = perf_counter()
                data[name] = solver._solve_linear_sys(solver._factorized(lhs), rhs, keep)
                times[name] = perf_counter() - start
            solvers = solvers[1:] + solvers[:1]
            ref = data["stock"]
            errors = {}
            for name, s in data.items():
                np.testing.assert_allclose(s, ref, rtol=1e-8, atol=1e-8)
                np.testing.assert_allclose(s.conj().T @ s, np.eye(len(s)), atol=1e-8, rtol=0)
                errors[name] = abs(s - ref).max()
            print(json.dumps(dict(index=index, n=a.shape[0], rhs=rhs.shape[1], gate=gate,
                                  seconds=times, analysis_count=gpu.analysis_count,
                                  max_error=errors, transmission=np.linalg.norm(ref[n_in:, :n_in])**2),
                             allow_nan=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--points", type=int, default=16)
    ap.add_argument("--energy", type=float, default=0.37)
    args = ap.parse_args()
    run(args.width, args.points, args.energy)
