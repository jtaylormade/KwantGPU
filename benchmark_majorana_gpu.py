"""GPU observables vs the stock reference files from benchmark_compiled.py."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from majorana_gpu import MajoranaConductance


def run(dest, repeat):
    field = np.linspace(0., .8, 20)[:, None]
    mu = np.linspace(0., .6, 20)[None, :]
    cases = [
        ("majorana-20-0", mu, field, 0., 0.),
        ("majorana-20-1", mu, field, 0., 1.),
        ("field-40-0", .3, np.linspace(0., .8, 40), 0., 0.),
        ("bias-151-0", .3, .42, np.linspace(-.04, .04, 151), 0.),
    ]
    start = perf_counter()
    model = MajoranaConductance()
    setup = perf_counter() - start
    report = dict(setup_s=setup, repeat=repeat, cases={})
    for name, mus, fields, e, d in cases:
        ref = np.load(dest / (name + ".npz"))["g"]
        ts = []
        for _ in range(4):
            t = perf_counter()
            g = model(mus, fields, e, disorder_mix=d).reshape(-1, 4)
            ts.append(perf_counter()-t)
            np.testing.assert_allclose(g, ref, rtol=0., atol=1e-8)
        report["cases"][name] = dict(times_s=ts, max_abs_g=float(np.max(abs(g-ref))))
    print(report, flush=True)
    (dest / f"gpu-conductance-{repeat}.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/compiled"))
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    run(args.dest, args.repeat)
