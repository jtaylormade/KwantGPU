"""Compare identical spatial gate and complex hopping sweeps in fresh processes."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kwant.solvers import mumps

from affine import AffinePlan
from benchmark import wire
from pipeline import TransportPipeline


def device(width):
    shape = (2 * width, width)
    base = 4 + 0.4 * (np.random.default_rng(42).random(shape) - 0.5)
    x, y = np.ogrid[-1:1:complex(2 * width), -1:1:complex(width)]
    envelope = np.exp(-6 * x**2 - 2 * y**2)

    def onsite(site, gate):
        i, j = site.tag
        return base[i, j] + gate * envelope[i, j]

    def barrier(a, b, bond):
        return -1 + bond * (1 + 0.5j * (2 * a.tag[1] / width - 1))

    return wire(width, 2 * width, onsite=onsite, barrier=barrier)


def sweep_points(points, bonds_per_gate=1):
    """Original path or a Cartesian grid at the same gate and bond limits."""
    if bonds_per_gate < 1 or points % bonds_per_gate:
        raise ValueError("bonds_per_gate must be positive and divide points")
    if bonds_per_gate == 1:
        return (np.linspace(-0.04, 0.04, points),
                0.08 * np.cos(np.linspace(0., 2 * np.pi, points)))
    gates = np.linspace(-0.04, 0.04, points // bonds_per_gate)
    bonds = np.linspace(-0.08, 0.08, bonds_per_gate)
    return np.repeat(gates, len(bonds)), np.tile(bonds, len(gates))


def compare(method, width, points, reference, streams, schur=False, nd_levels=None,
            bonds_per_gate=1):
    if points < 2 or width < 6:
        raise ValueError("Use at least 2 points and width 6")
    energy = 0.37
    gates, bonds = sweep_points(points, bonds_per_gate)
    sweep = [dict(gate=float(g), bond=float(b)) for g, b in zip(gates, bonds)]
    start = perf_counter()
    system = device(width)
    built = perf_counter()
    system = system.precalculate(energy, what="modes")
    ready = perf_counter()
    plan = None
    if method in ("numpy", "cython", "rust"):
        plan = AffinePlan(system, energy, params={"gate": 0., "bond": 0.},
                          names=("gate", "bond"), kernel=method)
    prepared = perf_counter()
    matrices, transmissions = [], []

    def save(result):
        matrices.append(result.data)
        transmissions.append(result.transmission(1, 0))

    if method == "stock":
        for params in sweep:
            save(mumps.smatrix(system, energy, params=params))
    else:
        queue = TransportPipeline(system if plan is None else None, plan=plan,
                                  streams=streams, trace=True, schur=schur,
                                  nd_levels=nd_levels)
        with queue:
            if method == "serial":
                for params in sweep:
                    save(queue.submit(energy, params=params).result())
            else:
                jobs = [queue.submit(energy if plan is None else None, params=p) for p in sweep]
                submitted = perf_counter()
                for job in jobs:
                    save(job.result())
    end = perf_counter()
    data = dict(method=method, width=width, length=2*width, energy=energy, points=points,
                bonds_per_gate=bonds_per_gate, build_s=built-start, leads_s=ready-built, preparation_s=prepared-ready,
                sweep_s=end-prepared, total_s=end-start, modes=len(matrices[0]))
    matrices = np.asarray(matrices)
    if method == "stock":
        np.savez(reference, width=width, gates=gates, bonds=bonds,
                 matrices=matrices, transmissions=transmissions)
    else:
        with np.load(reference) as ref:
            for name, value in (("width", width), ("gates", gates), ("bonds", bonds)):
                np.testing.assert_array_equal(ref[name], value)
            np.testing.assert_allclose(matrices, ref["matrices"], atol=1e-8, rtol=0)
            np.testing.assert_allclose(transmissions, ref["transmissions"], atol=1e-8, rtol=0)
            data.update(max_error_s=float(np.max(abs(matrices-ref["matrices"]))),
                        max_error_t=float(np.max(abs(transmissions-ref["transmissions"]))))
        times = np.array(sorted(queue.timings)) - prepared
        a, b, c, d = times.T
        data.update(streams=streams, analyses=queue.analysis_count,
                    schur=schur, nd_levels=nd_levels,
                    assembly_median_s=float(np.median(b-a)),
                    solution_median_s=float(np.median(d[streams:]-c[streams:])),
                    first_s=float(d[0]), timeline_s=times.tolist())
        if method != "serial":
            data.update(submit_s=submitted-prepared)
        if streams == 1:
            # Each stage is serial here. Intersect the measured host intervals.
            overlap = np.minimum(b[:, None], d) - np.maximum(a[:, None], c)
            data.update(overlap_s=float(np.maximum(overlap, 0).sum()))
    unity = abs(matrices.conj().transpose(0, 2, 1) @ matrices - np.eye(data["modes"])).max()
    if not unity < 1e-8:
        raise ArithmeticError(f"Nonunitary result, maximum error {unity}")
    data.update(max_unitarity_error=float(unity), transmissions=transmissions)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("stock", "serial", "pipeline", "numpy", "cython", "rust"))
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--points", type=int, default=48)
    p.add_argument("--bonds-per-gate", type=int, default=1)
    p.add_argument("--streams", type=int, choices=(1, 2, 3, 4), default=1)
    p.add_argument("--schur", action="store_true")
    p.add_argument("--nd-levels", type=int, choices=(8, 9, 10, 11))
    p.add_argument("--reference", type=Path, required=True)
    args = p.parse_args()
    if args.method in ("stock", "serial") and args.streams != 1:
        p.error("Use one stream for the serial comparison")
    if args.schur and args.method not in ("numpy", "cython", "rust"):
        p.error("Schur mode requires a prepared kernel")
    if args.method == "stock" and args.nd_levels is not None:
        p.error("Nested dissection depth applies to cuDSS")
    if args.points <= args.streams:
        p.error("Use more points than streams")
    print(json.dumps(compare(**vars(args)), allow_nan=False, indent=2))
