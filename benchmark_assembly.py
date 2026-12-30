"""Measure CPU Hamiltonian construction and optional cuDSS transport timings."""
import argparse
import json
from time import perf_counter

import numpy as np

from benchmark import wire
from gate import DiagonalShift, UniformGate
from onsite_kernel import make_onsite
from reuse import ReusingSolver


def benchmark(width, points, transport):
    energy = 0.37
    base = 4 + 0.4 * (np.random.default_rng(42).random((2 * width, width)) - 0.5)

    def onsite(site, gate):
        x, y = site.tag
        return base[x, y] + gate

    py = wire(width, 2 * width, onsite=onsite)
    cy = wire(width, 2 * width, onsite=make_onsite(base))
    gates = np.linspace(-0.04, 0.04, points)

    def build(system, gate):
        return system.hamiltonian_submatrix(sparse=True, params={"gate": gate}).tocsr()

    start = perf_counter()
    template = build(py, 0.0)
    numpy_shift = DiagonalShift(template, len(py.sites))
    setup = perf_counter() - start
    cython_shift = DiagonalShift(template, len(py.sites), cython=True)
    methods = [("python_callback", lambda g: build(py, g)),
               ("cython_callback", lambda g: build(cy, g)),
               ("numpy_update", numpy_shift.update), ("cython_update", cython_shift.update)]
    for index, g in enumerate(np.r_[0.0, gates]):
        times, matrices = {}, {}
        for name, func in methods:
            start = perf_counter()
            matrices[name] = func(g)
            times[name] = perf_counter() - start
        methods = methods[1:] + methods[:1]
        for matrix in matrices.values():
            if (matrix != matrices["python_callback"]).nnz:
                raise ArithmeticError("Hamiltonian mismatch")
        print(json.dumps(dict(test="assembly", gate=g, index=index, seconds=times,
                              setup_s=setup, width=width)), flush=True)
        del matrices, matrix

    if not transport:
        return
    system = py.precalculate(energy)
    with ReusingSolver("cudss") as solver:
        start = perf_counter()
        prepared = UniformGate(solver, system, energy, params={"gate": 0.})
        setup = perf_counter() - start
        methods = [("kwant", lambda g: solver.smatrix(system, energy, params={"gate": g})),
                   ("numpy_update", prepared.smatrix)]
        for index, g in enumerate(np.r_[0.0, gates]):
            times, smatrices = {}, {}
            for name, func in methods:
                start = perf_counter()
                smatrices[name] = func(g)
                transmission = smatrices[name].transmission(1, 0)
                times[name] = perf_counter() - start
            methods.reverse()
            error = abs(smatrices["kwant"].data - smatrices["numpy_update"].data).max()
            if not error < 1e-8:
                raise ArithmeticError("Scattering matrix mismatch")
            print(json.dumps(dict(test="transport", gate=g, index=index, seconds=times,
                                  setup_s=setup, width=width, max_error=error,
                                  transmission=transmission, plans=solver.analysis_count)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--points", type=int, default=8)
    parser.add_argument("--transport", action="store_true")
    args = parser.parse_args()
    benchmark(args.width, args.points, args.transport)
