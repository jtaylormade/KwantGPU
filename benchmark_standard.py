"""Public Scan vs serial Kwant for the same conductance traces.

Run each (device, method, repeat) in its own process. Stock writes the
reference before any other method is measured. All comparisons are absolute.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import kwant
import numpy as np

import kwantgpu as kg
from benchmark_compiled import cavity
from benchmark_strip_gpu import strip
from qpc import qpc_points, qpc_system
from standard_models import make_case, rashba_system


# The route is fixed by geometry, callbacks and requested observables.
# Each tuple gives (affine declaration, direct sector probabilities).
ROUTES = {
    "qpc": (True, True),
    "etched": (True, True),
    "energy": (True, True),
    "cavity": (False, True),
    "rashba12": (True, True),
    "rashba": (True, True),    # 96 orbitals per slice
    "rashba12_map": (True, True),
    "rashba_map": (True, True),
    "hall": (False, False),    # nonlinear Peierls phases, selected leads
    "graphene": (True, True),  # project rectangular leads with Kwant
}


def problem(name, n):
    if name in ("rashba12_map", "rashba_map"):
        if n < 8 or n % 8:
            raise ValueError("The Rashba maps require eight gate values per alpha")
        system, calls = problem(name[:-4], n // 8)
        return system, [dict(energy=c["energy"], params=dict(c["params"], vg=vg))
                        for c in calls for vg in np.linspace(.5, 4., 8)]
    if name in ("hall", "rashba", "etched"):
        return make_case(name, 24, n)
    if name == "rashba12":
        return rashba_system(12), [
            dict(energy=-2.6399, params=dict(alpha=a, vg=2.))
            for a in np.linspace(.2, .9, n)]
    if name == "qpc":
        return qpc_system(24), [
            dict(energy=.37, params=dict(gate=g, bond=b))
            for g, b in qpc_points(24, points=n)]
    if name == "energy":
        return strip(16, 129), [
            dict(energy=e, params=dict(shift=.1, gate=.07, bond=.03))
            for e in np.linspace(.91, 3.23, n)]
    if name == "cavity":
        return cavity(), [
            dict(energy=1.2, params=dict(gate=g, bond=.6*np.cos(4*g)))
            for g in np.linspace(-.5, 1.5, n)]
    if name == "graphene":
        from graphene_case import make_graphene
        return make_graphene(points=n)
    raise ValueError(name)


def run(name, method, n, trial, dest, *, fresh_leads=False, prime_gate=False):
    """Time build through observable extraction, excluding validation and I/O."""
    dest.mkdir(parents=True, exist_ok=True)
    ref = dest / f"{name}-{n}.npz"
    affine, direct = ROUTES[name]
    direct = direct and method in ("scan", "compile")
    compiled = method in ("compile", "compile-full")
    if name == "hall" and method == "compile":
        direct = True
    if prime_gate and (not name.startswith("rashba") or not compiled or fresh_leads):
        raise ValueError("Gate priming requires a compiled Rashba sweep with lead reuse")
    if compiled:
        affine = False
    if method != "stock" and not ref.exists():
        raise FileNotFoundError("Run stock before this comparison")
    start = perf_counter()
    system, calls = problem(name, n)
    targets = list(range(1, len(system.leads)))
    if method != "stock":
        energies = [k["energy"] for k in calls]
        params = [k["params"] for k in calls]
        options = {k: v for k, v in calls[0].items() if k not in ("energy", "params")}
        assert all(k == dict(energy=e, params=p, **options)
                   for k, e, p in zip(calls, energies, params))
        scan = kg.Scan(system, affine=affine, compile=compiled)
    setup = perf_counter() - start
    report = dict(case=name, points=n, sites=len(system.sites),
                  orbitals=int(system.site_ranges[-1][2]), method=method,
                  trial=trial, setup_s=setup, runs=[])
    if method != "stock":
        report.update(affine=affine, direct=direct)
    if prime_gate:
        # Prepare the contacts using a different device at every point.
        priming = [dict(p, vg=p["vg"]-.25) for p in params]
        begin = perf_counter()
        if direct:
            scan.transmissions(energies, params=priming)
        else:
            scan(energies, params=priming)
        report.update(prime_s=perf_counter()-begin, gate_offset=-.25)
    if fresh_leads:
        report["fresh_leads"] = True
    for i in range(1 if method == "stock" else 3):
        sm = None
        if i and fresh_leads:
            scan.clear_leads()
        t = perf_counter()
        if method == "stock":
            sm = [kwant.smatrix(system, **c) for c in calls]
        elif direct:
            if name == "hall":
                assert options == {"in_leads": [0], "out_leads": targets}
            else:
                assert not options
            g = scan.transmissions(energies, params=params)[:, targets, 0]
        else:
            sm = scan(energies, params=params, **options)
        if sm is not None:
            g = np.array([[s.transmission(j, 0) for j in targets] for s in sm])
        elapsed = perf_counter() - t
        rec = dict(wall_s=elapsed, total_s=elapsed+(setup if i == 0 and not prime_gate else 0.))
        if method != "stock":
            rec.update(scan.stats)
        assert g.shape == (n, len(targets)) and np.isfinite(g).all()
        rec.update(min_t=g.min(axis=0).tolist(), max_t=g.max(axis=0).tolist())
        # Compare even the phases for all routes returning Kwant SMatrix objects.
        if sm is not None:
            shapes = np.array([s.data.shape for s in sm])
            data = np.concatenate([s.data.ravel() for s in sm])
            assert np.isfinite(data).all()
            if method == "stock" and trial == 1:
                np.savez(ref, g=g, data=data, shapes=shapes)
        with np.load(ref) as expected:
            rec["max_abs_t"] = float(np.max(abs(g-expected["g"])))
            np.testing.assert_allclose(g, expected["g"], rtol=0, atol=1.e-8)
            if sm is not None:
                np.testing.assert_array_equal(shapes, expected["shapes"])
                rec["max_abs_s"] = float(np.max(abs(data-expected["data"]), initial=0.))
                np.testing.assert_allclose(data, expected["data"], rtol=0, atol=1.e-8)
        report["runs"].append(rec)
        print(name, method, trial, i, round(rec["total_s"], 5),
              rec.get("reduction", rec.get("method")), rec["max_abs_t"], flush=True)
    suffix = "-newgate" if prime_gate else ""
    out = dest / f"{name}-{n}-{method}{suffix}-{trial}.json"
    out.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case", choices=ROUTES)
    ap.add_argument("method", choices=("stock", "scan", "compile", "full", "compile-full"))
    ap.add_argument("--points", type=int, default=96)
    ap.add_argument("--trial", type=int, default=1)
    ap.add_argument("--fresh-leads", action="store_true",
                    help="Recompute all contacts on every warm pass")
    ap.add_argument("--prime-gate", action="store_true",
                    help="Measure a new Rashba gate sweep after a different untimed device grid")
    ap.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--dest", type=Path, default=Path("results/standard"))
    a = ap.parse_args()
    os.environ["KWANTGPU_BACKEND"] = a.backend
    run(a.case, a.method, a.points, a.trial, a.dest,
        fresh_leads=a.fresh_leads, prime_gate=a.prime_gate)
