"""Synchronize at the lead boundary in separate, untimed-for-speedup solves."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cupy as cp
import numpy as np
import kwantgpu as kg
from benchmark_standard import problem, ROUTES
from _kwantgpu import wide_surface


def profile(name, dest, n=96, *, compile=False):
    affine, direct = ROUTES[name]
    assert direct
    system, calls = problem(name, n)
    es = [p["energy"] for p in calls]
    ps = [p["params"] for p in calls]
    with np.load(dest / f"{name}-{n}.npz") as reference:
        expected = reference["g"]
    scan = kg.Scan(system, compile=True) if compile else kg.Scan(system, affine=affine)
    scan.transmissions(es, params=ps)
    transport = scan._transport
    compute_leads = transport._leads
    synchronize = cp.cuda.get_current_stream().synchronize
    stages = []
    wide = wide_surface.wide_surface
    wide_times = []

    def timed_wide(*args):
        synchronize()
        start = perf_counter()
        result = wide(*args)
        synchronize()
        wide_times.append(perf_counter() - start)
        return result

    def timed_leads(points, energies):
        synchronize()
        start = perf_counter()
        sigma = compute_leads(points, energies)
        synchronize()
        stages.append(perf_counter() - start)
        return sigma

    runs = []
    with patch.object(transport, "_leads", timed_leads), patch.object(
            wide_surface, "wide_surface", timed_wide):
        for _ in range(3):
            wide_times.clear()
            scan.clear_leads()
            synchronize()
            start = perf_counter()
            data = scan.transmissions(es, params=ps)[:, 1:, 0]
            synchronize()
            wall = perf_counter() - start
            np.testing.assert_allclose(data, expected, atol=1.e-8, rtol=0)
            runs.append(dict(total_s=wall, lead_s=stages[-1], wide_s=sum(wide_times),
                             **scan.stats))
    (dest / f"{name}-{n}-profile.json").write_text(json.dumps(runs, indent=2)+"\n")
    print(name, np.median([r["lead_s"]/r["total_s"] for r in runs]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--points", type=int, default=96)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--dest", type=Path, default=Path("results/standard"))
    args = parser.parse_args()
    os.environ["KWANTGPU_BACKEND"] = "cuda"
    for name in args.cases or [k for k, (_, direct) in ROUTES.items()
                              if direct and not k.endswith("_map")]:
        profile(name, args.dest, args.points, compile=args.compile)
