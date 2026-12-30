"""Compare ordinary and compiled Kwant, then a model-specific observable control."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import kwant
import kwantgpu as kg
from scipy import constants

from majorana import conductance, make_wire, point
from majorana_gpu import MajoranaConductance


def run(method, repeat, mu_count=9):
    start = perf_counter()
    energies = np.array([-.24, -.15, -.01, 0., .01, .15, .24])
    fields = np.linspace(0., 2.9, 9)
    mus = np.linspace(.0, .6, mu_count)
    bias, field, mu = np.meshgrid(energies, fields, mus, indexing="ij")
    count = bias.size
    if method == "observable":
        wire = MajoranaConductance(model="self_energy")
    elif method in ("nonlinear", "nonlinear-full"):
        wire = make_wire(physical=True)
        points = [dict(mu=m, field=b, bias=e) for e,b,m in zip(bias.flat, field.flat, mu.flat)]
        scan = kg.Scan(wire, compile=True, check_hermiticity=False)
    else:
        wire = make_wire()
        scale = .5 * 25 * constants.physical_constants["Bohr magneton in eV/T"][0] * 1000
        points = [point(m, b*scale, e) for e,b,m in zip(bias.flat, field.flat, mu.flat)]
        if method in ("scan", "surface", "surface-cpu"):
            scan = kg.Scan(wire, affine=True, check_hermiticity=False)
    report = dict(method=method, repeat=repeat, shape=list(bias.shape), n=count,
                  bias_meV=energies.tolist(), field_T=fields.tolist(), mu_meV=mus.tolist(),
                  setup_s=perf_counter()-start, trials=[])
    dest = Path("results/compiled")
    dest.mkdir(parents=True, exist_ok=True)
    name = "three-axes" if mu_count == 9 else f"three-axes-mu{mu_count}"
    ref = dest / (name + ".npz")
    for i in range(1 if method in ("stock", "batch", "precalculated") else 3):
        t = perf_counter()
        data = None
        if method in ("surface", "surface-cpu", "nonlinear"):
            tr = scan.transmissions(bias.ravel(), params=points)
            g = np.stack([tr[:,0,0]+tr[:,1,0], tr[:,2,0]-tr[:,3,0],
                          tr[:,2,2]+tr[:,3,2], tr[:,0,2]-tr[:,1,2]], axis=1)
        elif method == "observable":
            g = wire(mu, field, bias).reshape(-1, 4)
        else:
            if method == "stock":
                matrices = [kwant.smatrix(wire, e, params=p, check_hermiticity=False)
                            for e,p in zip(bias.flat, points)]
            elif method == "precalculated":
                matrices, modes = [], {}
                for e, p in zip(bias.flat, points):
                    key = (e, p["vz"])
                    if key not in modes:
                        modes[key] = wire.precalculate(e, params=p, what="modes")
                    matrices.append(kwant.smatrix(modes[key], e, params=p,
                                                   check_hermiticity=False))
            elif method == "batch":
                matrices = kg.smatrix(wire, bias.ravel(), params=points, check_hermiticity=False)
            else:
                matrices = scan(bias.ravel(), params=points)
            data = np.stack([s.data for s in matrices])
            g = np.stack([conductance(s) for s in matrices])
        elapsed = perf_counter()-t
        rec = dict(wall_s=elapsed, total_s=elapsed+(report["setup_s"] if i == 0 else 0.))
        if method in ("scan", "surface", "surface-cpu", "nonlinear", "nonlinear-full"):
            rec.update(scan.stats)
            if method.startswith("nonlinear"):
                assert scan.stats["compiled"] and scan.stats["backend"] == "cuda"
                assert not (scan.stats.get("fallbacks") or scan.stats.get("lead_fallbacks"))
        elif method == "precalculated":
            rec.update(lead_groups=len(modes))
        if method == "stock" and repeat == 1:
            np.savez(ref, data=data, g=g)
        with np.load(ref) as r:
            if data is not None:
                rec["max_abs_s"] = float(np.max(abs(data-r["data"])))
                np.testing.assert_allclose(data, r["data"], atol=1e-8, rtol=0.)
            rec["max_abs_g"] = float(np.max(abs(g-r["g"])))
            np.testing.assert_allclose(g, r["g"], atol=1e-8, rtol=0.)
        report["trials"].append(rec)
        print(method, repeat, rec, flush=True)
    (dest / f"{name}-{method}-{repeat}.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("stock", "precalculated", "batch", "scan",
                                           "observable", "surface", "surface-cpu",
                                           "nonlinear", "nonlinear-full"))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--mu-count", type=int, default=9)
    args = parser.parse_args()
    if args.method in ("surface-cpu", "surface", "nonlinear", "nonlinear-full"):
        os.environ["KWANTGPU_BACKEND"] = "cpu" if args.method == "surface-cpu" else "cuda"
    run(args.method, args.repeat, args.mu_count)
