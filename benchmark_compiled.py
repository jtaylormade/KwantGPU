"""Matched transport sweeps. Run stock first to save the independent reference."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import kwant
import numpy as np
import kwantgpu as gpu
from majorana import conductance, paper_point, paper_wire


def cavity():
    """Three asymmetric leads, an antidot and a local gate and complex link."""
    lat = kwant.lattice.square(norbs=1)
    sys = kwant.Builder()
    rng = np.random.default_rng(671)
    for x in range(96):
        for y in range(48):
            if (x-60)**2 + (y-21)**2 > 6**2:
                sys[lat(x, y)] = 4 + rng.uniform(-.18, .18)
    sys[lat.neighbors()] = -1

    def local(site, gate):
        x, y = site.tag
        return 4 + (1+.15*(y-22))*gate

    def bridge(a, b, bond):
        return -1 + (.7+.4j)*bond

    sys[(lat(x, y) for x in range(45, 48) for y in range(22, 24))] = local
    sys[lat(47, 23), lat(48, 23)] = bridge
    for step, sites in [((-1, 0), [lat(0, y) for y in range(18, 26)]),
                        ((1, 0), [lat(0, y) for y in range(23, 31)]),
                        ((0, 1), [lat(x, 0) for x in range(30, 36)])]:
        lead = kwant.Builder(kwant.TranslationalSymmetry(step))
        lead[sites] = 4
        lead[lat.neighbors()] = -1
        sys.attach_lead(lead)
    return sys.finalized()


def case(name, side):
    if name == "cavity":
        points = [dict(gate=g, bond=b) for g in np.linspace(-.5, 1.5, side)
                  for b in np.linspace(-.2, .7, side)]
        return cavity(), 1.2, [points]
    if name == "field":
        return paper_wire(), 0., [[paper_point(.3, b) for b in np.linspace(0, .8, side)]]
    if name == "bias":
        energies = np.linspace(-.04, .04, side)
        return paper_wire(), energies, [[paper_point(.3, .42, e) for e in energies]]
    points = [[dict(paper_point(mu, b), disorder_mix=d)
               for b in np.linspace(0, .8, side)
               for mu in np.linspace(0, .6, side)] for d in (0., 1.)]
    return paper_wire(second_seed=43), 0., points


def run(name, method, side, dest, repeat):
    t = perf_counter()
    system, energy, maps = case(name, side)
    built = perf_counter()
    plan = None
    cached = {}
    if method.startswith("compiled"):
        os.environ["KWANTGPU_BACKEND"] = method.split("-")[1]
        plan = gpu.compile_sweep(system, params=maps[0][0])
    elif method == "scan":
        plan = gpu.Scan(system, affine=name != "cavity")
    elif method == "batch":
        os.environ["KWANTGPU_BACKEND"] = "cuda"
    ready = perf_counter()
    report = dict(case=name, method=method, side=side, repeat=repeat,
                  build_s=built-t, compile_s=ready-built, maps=[])
    for index, points in enumerate(maps):
        start = perf_counter()
        if method == "stock":
            matrices = [kwant.smatrix(system, float(e), params=p)
                        for e, p in zip(np.broadcast_to(energy, len(points)), points)]
        elif method == "precalculated":
            matrices = []
            for e, p in zip(np.broadcast_to(energy, len(points)), points):
                key = (float(e), p.get("vz"))
                if key not in cached:
                    cached[key] = system.precalculate(float(e), params=p, what="modes")
                matrices.append(kwant.smatrix(cached[key], float(e), params=p))
        elif method == "scan":
            matrices = plan(energy, params=points)
        elif method == "batch":
            matrices = gpu.smatrix(system, energy, params=points)
        else:
            matrices = gpu.smatrix(plan, energy, params=points)
        end = perf_counter()
        data = np.stack([s.data for s in matrices])
        if name == "cavity":
            g = np.array([[s.transmission(i, 0) for i in (1, 2)] for s in matrices])
        else:
            g = np.stack([conductance(s) for s in matrices])
        measured = perf_counter()
        rec = dict(n=len(points), solve_s=end-start, observable_s=measured-end,
                   matrix_total_s=end-start+(ready-t if index == 0 else 0),
                   g_min=g.min(axis=0).tolist(), g_max=g.max(axis=0).tolist())
        rec["total_s"] = rec["matrix_total_s"] + rec["observable_s"]
        if plan is not None:
            rec.update(plan.stats)
        ref = dest / f"{name}-{side}-{index}.npz"
        if method == "stock" and repeat == 1:
            np.savez(ref, data=data, g=g)
        with np.load(ref) as r:
            rec["max_abs_s"] = float(np.max(abs(data-r["data"])))
            rec["max_abs_g"] = float(np.max(abs(g-r["g"])))
            np.testing.assert_allclose(data, r["data"], rtol=0., atol=1e-8)
            np.testing.assert_allclose(g, r["g"], rtol=0., atol=1e-8)
        report["maps"].append(rec)
        print(name, method, repeat, index, rec, flush=True)
    output = dest / f"{name}-{side}-{method}-{repeat}.json"
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["majorana", "field", "bias", "cavity"])
    p.add_argument("method", choices=["stock", "batch", "scan", "precalculated", "compiled-cpu", "compiled-cuda"])
    p.add_argument("--side", type=int, default=20)
    p.add_argument("--dest", type=Path, default=Path("results/compiled"))
    p.add_argument("--repeat", type=int, default=1)
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    run(a.case, a.method, a.side, a.dest, a.repeat)
