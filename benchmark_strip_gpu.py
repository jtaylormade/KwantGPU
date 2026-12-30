"""Disordered 2D strip with a Peierls phase, nonlinear leads and affine device."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import kwant
from kwantgpu import compile_sweep
from _kwantgpu.surface import TransmissionBatch


def strip(width=4, length=193):
    lat = kwant.lattice.square(norbs=1)
    sys = kwant.Builder()
    disorder = np.random.default_rng(127).uniform(-.22, .22, (length, width))

    def onsite(site, gate):
        x, y = site.tag
        return 4 + disorder[x,y] + gate*np.exp(-((x/length-.48)/.22)**2)

    def hop(a, b, bond):
        x, y = a.tag
        return -np.exp(1j*.085*y) * (1. + bond*(.2+.1j)*(x == length//2))

    def contact(site, shift):
        return 4 + .16*np.sin(shift)

    sys[(lat(x, y) for x in range(length) for y in range(width))] = onsite
    sys[kwant.builder.HoppingKind((1, 0), lat)] = hop
    sys[kwant.builder.HoppingKind((0, 1), lat)] = -1
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1,0)))
    lead[(lat(0,y) for y in range(width))] = contact
    lead[lat.neighbors()] = -1
    sys.attach_lead(lead)
    sys.attach_lead(lead.reversed())
    return sys.finalized()


def sweep():
    points = [(e, dict(shift=s, gate=g, bond=.3*np.sin(5*g)))
              for e in np.linspace(.91, 3.23, 13) for s in (.1, .35, .65)
              for g in np.linspace(-.3,.5,12)]
    e, p = zip(*points)
    return np.array(e), p


def run(method, repeat):
    t = perf_counter()
    sys = strip()
    e, p = sweep()
    if method == "surface":
        engine = TransmissionBatch(compile_sweep(sys, params=p[0]))
    report = dict(n=len(p), setup_s=perf_counter()-t, method=method, trials=[])
    dest = Path("results/compiled")
    dest.mkdir(parents=True, exist_ok=True)
    ref = dest / "strip.npz"
    for i in range(1 if method == "stock" else 3):
        t = perf_counter()
        if method == "stock":
            out = np.array([kwant.smatrix(sys, z, params=x).transmission(1,0)
                            for z,x in zip(e,p)])
        else:
            out = engine(e,p)[:,1,0]
        elapsed = perf_counter()-t
        rec = dict(wall_s=elapsed, total_s=elapsed+(report["setup_s"] if i==0 else 0.))
        if method == "surface":
            rec.update(engine.stats)
        if method == "stock" and repeat == 1:
            np.savez(ref, data=out)
        with np.load(ref) as r:
            rec["max_abs_g"] = float(np.max(abs(out-r["data"])))
            np.testing.assert_allclose(out,r["data"],atol=1e-8,rtol=0.)
        print(method, repeat, rec, flush=True)
        report["trials"].append(rec)
    (dest / f"strip-{method}-{repeat}.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("stock","surface"))
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    run(args.method, args.repeat)
