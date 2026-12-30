"""One fresh-process measurement of the public API. Verify only after timing."""
import argparse
import json
import os
from time import perf_counter as clock
from pathlib import Path

import numpy as np
import kwant as stock
import kwantgpu as kwant
from benchmark_pipeline import device, sweep_points
from wire_grid import benchmark_grid


def compare(method, reference, *, width=256, points=48, bonds_per_gate=1, case="wire"):
    api = stock if method == "stock" else kwant
    if method != "stock":
        os.environ["KWANTGPU_BACKEND"] = "auto" if method.startswith("auto") else "cuda"
    if case == "wire":
        gates, bonds = sweep_points(points, bonds_per_gate)
        params = [dict(gate=float(g), bond=float(b)) for g, b in zip(gates, bonds)]
        energy = .37
        options = {}
        start = clock()
        system = benchmark_grid(width) if method in ("grid", "auto-grid") else device(width)
        built = clock()
        if method in ("stock", "alias", "batch", "auto"):
            system = system.precalculate(energy, what="modes")
    else:
        if method not in ("stock", "alias", "batch"):
            raise ValueError("This model requires the general solver")
        from paper_cases import make_case
        start = clock()
        system, calls = make_case(case, width, points)
        built = clock()
        params = [c.pop("params") for c in calls]
        energy = [c.pop("energy") for c in calls]
        options = calls[0]
        assert all(c == options for c in calls)
    ready = clock()
    stamps = []
    if method in ("stock", "alias"):
        energies = [energy]*points if np.isscalar(energy) else energy
        matrices = []
        for e, p in zip(energies, params):
            matrices.append(api.smatrix(system, e, params=p, **options))
            stamps.append(clock()-ready)
    elif method.startswith("auto"):
        matrices = api.smatrix(system, energy, params=params, **options)
    else:
        matrices = api.smatrix_batch(system, energy, params=params, affine=method == "affine", **options)
    transmissions = np.array([m.transmission(1, 0) for m in matrices])
    analyses = None
    if method == "alias":
        analyses = kwant._cached.analysis_count if kwant._cached is not None else 0
        kwant.clear_cache()
    end = clock()
    if method != "stock" and not kwant.cuda_available():
        raise RuntimeError("GPU benchmarks require CUDA")
    assert len(matrices) == points
    data = dict(case=case, method=method, width=width, points=points, energy=energy,
                bonds_per_gate=bonds_per_gate, options=options, build_s=built-start,
                leads_s=ready-built, sweep_s=end-ready, total_s=end-start, analyses=analyses,
                elapsed_s=stamps, shapes=[m.data.shape for m in matrices],
                transmissions=transmissions.tolist())
    if case == "wire":
        with np.load(reference) as ref:
            for k, v in (("width", width), ("gates", gates), ("bonds", bonds)):
                np.testing.assert_array_equal(v, ref[k])
            values, t = ref["matrices"], ref["transmissions"]
    elif method == "stock":
        np.savez(reference, transmissions=transmissions, energy=energy,
                 params=json.dumps(params, sort_keys=True), **{f"m{i}": m.data for i, m in enumerate(matrices)})
        values, t = [m.data for m in matrices], transmissions
    else:
        with np.load(reference) as ref:
            np.testing.assert_array_equal(energy, ref["energy"])
            assert ref["params"].item() == json.dumps(params, sort_keys=True)
            values, t = [ref[f"m{i}"] for i in range(points)], ref["transmissions"]
    err = 0.
    for mat, expected in zip(matrices, values):
        assert isinstance(mat, stock.solvers.common.SMatrix)
        np.testing.assert_allclose(mat.data, expected, atol=1e-8, rtol=0, equal_nan=False)
        err = max(err, float(abs(mat.data - expected).max(initial=0.)))
    np.testing.assert_allclose(transmissions, t, atol=1e-8, rtol=0, equal_nan=False)
    data.update(max_error_s=err, max_error_t=float(abs(transmissions-t).max()))
    if not options:
        unity = max(abs(m.data.conj().T @ m.data - np.eye(len(m.data))).max(initial=0.)
                    for m in matrices)
        if not unity < 1e-8:
            raise ArithmeticError(f"Unitarity error {unity}")
        data["max_unitarity_error"] = float(unity)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["stock", "alias", "batch", "affine", "grid", "auto", "auto-grid"])
    parser.add_argument("--case", default="wire")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--points", type=int, default=48)
    parser.add_argument("--bonds-per-gate", type=int, default=1)
    parser.add_argument("--reference", type=Path, required=True)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, allow_nan=False))
