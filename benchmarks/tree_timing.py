"""Single-GPU FP64 controls for a frozen baseline and candidate checkout.

Use benchmarks/tree_timing.sh with the frozen package in ./old and the
stock reference files from benchmarks.tree_calibration under ./stock.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cupy as cp
import kwant
import numpy as np

import _kwantgpu
from _kwantgpu import routing
from _kwantgpu.scan import Scan
from _kwantgpu.quadtree import QuadTreePlan
from .tree_calibration import STRIPS, SEEDS, bulk, device, disorder, tune
from .devices import smatrix_transmission_matrix


def record(**kw):
    print(json.dumps(dict(limit=routing.GROWTH_LIMIT, **kw)), flush=True)


def timed(fn, reps=1):
    samples = []
    for _ in range(reps):
        cp.cuda.get_current_stream().synchronize()
        start = perf_counter()
        value = fn()
        cp.cuda.get_current_stream().synchronize()
        samples.append((perf_counter()-start)*1000)
    return samples, cp.asnumpy(value)


def counts(solver):
    return {k: solver.stats.get(k, 0) for k in (
        "fallbacks", "tree_retries", "cudss_retries", "stock_retries", "retry_build_s")}


def check(got, expected):
    err = float(np.max(abs(got-expected)))
    if not err <= 1.e-8:
        raise ArithmeticError(f"Stock error {err:.3g} exceeds tolerance")
    return err


def batches(name, label):
    f, e, p, b, _ = device(name)
    n = len(f.sites)
    refs = {(seed, tag, i): np.asarray(t) for seed, tag, i, t in
            map(json.loads, (Path("stock")/(name+".stock")).open())}
    for route in ("scan", "explicit"):
        solver = (Scan(f, compile=True) if route == "scan"
                  else QuadTreePlan.from_system(f, {}, leaf_max=48))
        def call():
            return solver.batch_devices(e, params=p, onsite_deltas=delta, out="cupy")
        # Warm up on a repeated healthy device. Charge first setup of either
        # selective fallback to the actual first seed that requests it.
        delta = cp.asarray(np.tile(disorder(name, 42, n, b)[0], (b, 1)))
        timed(call, 2)
        record(case=name, route=route, mode="warm", **counts(solver))
        for seed in SEEDS:
            delta = cp.asarray(disorder(name, seed, n, b))
            samples, out = timed(call)
            ids = [i for i in range(b) if (seed, "random", i) in refs]
            err = check(out[ids], np.array([refs[seed, "random", i] for i in ids]))
            record(case=name, route=route, mode="disorder", seed=seed,
                   ms=samples[0], ncheck=len(ids), err=err, **counts(solver))

        # A deterministic isolated leaf resonance in one row. Reusing the
        # geometry isolates incremental GPU time from the lazy setup above.
        if label == "new" and routing.GROWTH_LIMIT == 5.e5:
            tree = solver._prepared_tree[1][1].plan if route == "scan" else solver
            for bad in (False, True):
                host = np.tile(disorder(name, 42, n, b)[0], (b, 1))
                if bad:
                    host[1] = tune(tree, e, False, 17)[16]
                delta = cp.asarray(host)
                samples, out = timed(call, 5)
                err = check(out[1], refs[17, "leaf", 16] if bad else refs[42, "random", 0])
                record(case=name, route=route, mode="repeat" if bad else "control",
                       ms=samples, err=err, **counts(solver))
        del solver
        cp.get_default_memory_pool().free_all_blocks()


def sweep(f, es, params, shape):
    scan = Scan(f, compile=True)
    tree = QuadTreePlan.from_system(f, params[0], leaf_max=48)
    calls = {"chain": lambda: scan.transmissions(es, params=params),
             "tree": lambda: tree.transmissions(es, params=params)}
    ids = [0, len(es)//2, len(es)-1]
    ref = np.stack([smatrix_transmission_matrix(kwant.smatrix(f, es[i], params=params[i]))
                    for i in ids])
    with patch.object(Scan, "_try_quadtree_transmissions", lambda *a: None):
        for key, call in calls.items():
            cold, _ = timed(call)
            samples, out = timed(call, 5)
            solver = scan if key == "chain" else tree
            record(mode="sweep", case=shape, route=key, sites=len(f.sites),
                   points=len(es), cold=cold[0], ms=samples, err=check(out[ids], ref),
                   width=getattr(scan.plan, "_chain_width", None),
                   algorithm=solver.stats.get("algorithm", solver.stats.get("reduction")),
                   **counts(solver))


def fit():
    # Fit on geometries distinct from the original paper. Include long and
    # nearly square devices, then check the held-out strip and gated QPC.
    for w, length in [(48, 96), (56, 112), (62, 124), (64, 128), (68, 136),
                      (76, 152), (80, 160), (92, 184), (24, 420), (40, 252),
                      (56, 180), (90, 112), (104, 104), (71, 141)]:
        f = bulk(w, length, 2)
        for m in (8, 32, 64):
            sweep(f, np.linspace(.5, 2.5, m), [{}]*m, f"{w}x{length}")
        cp.get_default_memory_pool().free_all_blocks()
    from .devices import build_device
    f, spec = build_device("qpc", size="large")
    sweep(f, spec["energies"], spec["params"], "qpc")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("label", choices=("old", "new"))
    label = cli.parse_args().label
    package = Path(_kwantgpu.__file__).resolve()
    assert package.parent.parent == (Path.cwd()/"old" if label == "old" else Path.cwd())
    assert routing.enabled()
    record(mode="environment", label=label, package=str(package), job=os.getenv("SLURM_JOB_ID"),
           gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
           pivot=routing.PIVOT_LIMIT, growth=routing.GROWTH_LIMIT)
    if label == "new":
        fit()
    for name in STRIPS:
        for limit in ((1.e5, 2.e5, 5.e5) if label == "new" else (1.e5,)):
            with patch.object(routing, "GROWTH_LIMIT", limit):
                batches(name, label)


if __name__ == "__main__":
    main()
