"""Independent checks of a frozen guard and randomly sampled calibration rows."""
import argparse
import json
from pathlib import Path

import kwant
import numpy as np

from _kwantgpu import routing
from .tree_calibration import (device, disorder, explicit, observe, _build, qt, SEEDS,
                               smatrix_transmission_matrix, STRIPS)


def inputs(name, study):
    f, center, p, b, kind = device(name)
    if study == "sample":
        return f, center, p, b, kind, SEEDS
    energies = ((1.373, 1.641) if name in STRIPS else
                (.338, .414) if name == "qpc" else (.843, 1.051))
    k = int(study)
    return f, energies[k], p, b, kind, range(901+8*k, 909+8*k)


def generate(name, study, folder):
    import cupy as cp
    from _kwantgpu.scan import Scan
    f, e, p, b, kind, seeds = inputs(name, study)
    _, eng, _ = _build(f, p, e, kind, False, 8*2**30)
    scan = Scan(f, compile=True)
    tree = eng.plan
    rng = np.random.default_rng(25037)
    excluded = set()
    if study == "sample":
        excluded = {(r["seed"], r["i"]) for r in
                    map(json.loads, (folder/(name+".jsonl")).open())
                    if r["kind"] == "random" and r["check"]}
    print(name, study, e, routing.GROWTH_LIMIT, routing.PIVOT_LIMIT)
    with (folder/f"{name}-{study}.probes").open("w") as out:
        for seed in seeds:
            rows = disorder(name, seed, len(f.sites), b)
            if study == "sample":
                index = int(rng.choice([i for i in range(b) if (seed, i) not in excluded]))
                rows = rows[index:index+1]
            shifts = cp.asarray(rows)
            select = {0} if study == "sample" else set(rng.choice(b, 2, replace=False))
            methods = {}
            for key, (t, g, pv, bad) in ((kind, observe(eng, shifts)),
                                         ("explicit", explicit(tree, e, shifts))):
                c = qt._conservation_errors(t)
                flags = bad | ~(g <= routing.GROWTH_LIMIT) | ~(pv >= routing.PIVOT_LIMIT) | ~(c <= 1.e-9)
                select.update(np.flatnonzero(flags))
                select.update([np.argmax(g), np.argmin(pv)])
                checked = t
                if flags.any():
                    solver = tree if key == "explicit" else scan
                    checked = solver.batch_devices(e, params=p, onsite_deltas=shifts)
                methods[key] = t, g, pv, c, flags, checked
            for i in sorted(select):
                item = dict(seed=seed, i=index if study == "sample" else int(i), e=e,
                            limit=routing.GROWTH_LIMIT, pivot=routing.PIVOT_LIMIT)
                for key, (t, g, pv, c, flags, checked) in methods.items():
                    item[key] = dict(g=float(g[i]), p=float(pv[i]), c=float(c[i]),
                                     flag=bool(flags[i]), value=t[i].tolist(),
                                     checked=checked[i].tolist())
                print(json.dumps(item), file=out, flush=True)


def compare(name, study, folder, shard, count):
    f, e, p, b, kind, _ = inputs(name, study)
    filename = folder/f"{name}-{study}.probes"
    dest = filename.with_suffix(f".refs-{shard}")
    complete = {(r["seed"], r["i"]) for r in map(json.loads, dest.open())} if dest.exists() else set()
    # Direct stock Kwant on the exact Builder for each checked shift.
    from .batch_large import _build_perturbed_ref
    with dest.open("a") as out:
        for j, rec in enumerate(map(json.loads, filename.open())):
            if j % count != shard or (rec["seed"], rec["i"]) in complete:
                continue
            x = disorder(name, rec["seed"], len(f.sites), b)[rec["i"]]
            sys = _build_perturbed_ref(f, p, x, None)
            ref = smatrix_transmission_matrix(kwant.smatrix(sys, e, params=p))
            for key in (kind, "explicit"):
                row = rec[key]
                row["error"] = float(np.max(abs(np.array(row.pop("value"))-ref)))
                row["checked_error"] = float(np.max(abs(np.array(row.pop("checked"))-ref)))
            print(json.dumps(rec), file=out, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("generate", "compare"))
    cli.add_argument("directory", type=Path)
    cli.add_argument("study", choices=("sample", "0", "1"))
    cli.add_argument("names", nargs="+")
    cli.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    args = cli.parse_args()
    for name in args.names:
        if args.mode == "generate":
            generate(name, args.study, args.directory)
        else:
            compare(name, args.study, args.directory, *args.shard)
