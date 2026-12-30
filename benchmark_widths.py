"""Matched width sweep using stock Kwant and the general transmission backend."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import kwant
import numpy as np
import kwantgpu as kg

from benchmark_strip_gpu import strip


def inputs(points):
    return [(energy, dict(shift=shift, gate=g, bond=.3*np.sin(5*g)))
            for energy in np.linspace(.91, 3.23, 8)
            for shift in (.1, .65)
            for g in np.linspace(-.3, .5, points)]


def measure(width, args):
    trial = args.trial
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    label = f"w{width}-l{args.length}-p{16*args.points}"
    reference = dest / (label + ".npz")
    start = perf_counter()
    system = strip(width, args.length)
    es, ps = zip(*inputs(args.points))
    if args.method == "precalculated":
        modes = {}
    elif args.method != "stock":
        solver = kg.Scan(system, affine=True)
    setup = perf_counter() - start
    report = dict(method=args.method, trial=trial, width=width, length=args.length,
                  points=len(es), setup_s=setup, runs=[])
    for j in range(1 if args.method in ("stock", "precalculated") else 3):
        t = perf_counter()
        if args.method == "stock":
            data = np.array([kwant.smatrix(system,e,params=p).transmission(1,0)
                             for e,p in zip(es,ps)])
        elif args.method == "precalculated":
            values = []
            for e, p in zip(es, ps):
                key = (e, p["shift"])
                if key not in modes:
                    modes[key] = system.precalculate(e, params=p, what="modes")
                values.append(kwant.smatrix(modes[key], e, params=p).transmission(1,0))
            data = np.asarray(values)
        else:
            data = solver.transmissions(es, params=ps)[:, 1, 0]
        seconds = perf_counter() - t
        rec = dict(wall_s=seconds, total_s=seconds + (0 if j else setup))
        if args.method == "precalculated":
            rec.update(lead_groups=len(modes))
        elif args.method != "stock":
            rec.update(solver.stats)
        elif trial == 1:
            np.savez(reference, data=data)
        with np.load(reference) as r:
            expected = r['data']
            rec['max_abs_error'] = float(np.max(abs(expected-data)))
            np.testing.assert_allclose(data, expected, rtol=0., atol=1.e-8)
        report["runs"].append(rec)
    (dest / f"{label}-{args.method}-{trial}.json").write_text(json.dumps(report, indent=2)+"\n")
    print(label, args.method, trial, [round(r["total_s"], 5) for r in report["runs"]],
          rec.get("lead_fallbacks"), rec["max_abs_error"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("stock", "precalculated", "cpu", "optimized"))
    parser.add_argument("--widths", type=int, nargs="+", default=[4,8,12,16,24,32])
    parser.add_argument("--length", type=int, default=129)
    parser.add_argument("--points", type=int, default=6, help="gate values per energy and shift")
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--dest", type=Path, default=Path("results/widths"))
    args = parser.parse_args()
    if args.method in ("cpu", "optimized"):
        os.environ["KWANTGPU_BACKEND"] = "cpu" if args.method == "cpu" else "cuda"
    for w in args.widths:
        measure(w, args)
