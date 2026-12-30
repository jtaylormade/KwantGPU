"""Separate fixed-point preparation, final contact arithmetic and replay at B=64."""
import json
import os
from pathlib import Path
from unittest.mock import patch

import cupy as cp
import kwant
import numpy as np

import _kwantgpu
from _kwantgpu import routing, surface
from _kwantgpu.cuda_graph import _ChainReplay
from _kwantgpu.scan import Scan
from .batch_large import _build_perturbed_ref, smatrix_transmission_matrix
from .chain_replay import CASES, build, SEED
from .integration import timed, free, case, run_graph
from .integration_check import order


def measure(name, report, large=False):
    if large:
        sys, check, kw, sizes, shifts = case(name, True)
        b = sizes[-1]
        e, p = kw["energy"], kw["params"]
        target = np.asarray(json.loads(Path("results/integration/refs.json").read_text())[name]["disorder"])
    else:
        b = 64
        sys, e, p = build(name)
        if len(sys.leads) != 2:
            return
        kw, check = dict(energy=e, params=p), True
        rng = np.random.default_rng([SEED, CASES.index(name), b])
        if name in ("qpc", "rtd", "graphene"):
            key, lo, hi = {"qpc": ("vg",.1,1.8), "rtd": ("vb",.6,2.1),
                            "graphene": ("gate",.05,1.15)}[name]
            slope = np.array([sys.hamiltonian(i,i,params={key:1.}) -
                              sys.hamiltonian(i,i,params={key:0.}) for i in range(len(sys.sites))])
            shifts = (rng.uniform(lo, hi, (b,1))-p[key])*slope
        else:
            shifts = rng.normal(0.,.05,(b,len(sys.sites)))
        target = np.array([smatrix_transmission_matrix(kwant.smatrix(
            _build_perturbed_ref(sys, p, d, None), e, params=p)) for d in shifts[:3]])
    delta = cp.asarray(shifts)
    info = dict(name=name, b=b, gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                module=_kwantgpu.__file__, job=os.getenv("SLURM_JOB_ID"))
    with order("cyclic"), routing.skip_tree():
        scan = Scan(sys, compile=True, check_hermiticity=check)
        def solve():
            return scan.batch_devices(**kw, onsite_deltas=delta, out="cupy", chunk_bytes=8*2**30)
        def record(method, call=solve):
            row = dict(info, kind=method)
            try:
                row.update(timed(call, target, 3 if large else 11))
            except Exception as exc:
                row["failed"] = repr(exc)
            print(json.dumps(row), file=report, flush=True)
            print(name, b, method, row.get("ms", row.get("failed")), flush=True)
        with routing.legacy():
            record("old")
        scan.clear()
        with patch.object(surface.TransmissionBatch, "_retry_mask", lambda *_: None):
            record("unchecked")
        record("guarded")
        if large:
            return
        eng = scan._device_transport or scan._transport
        if eng is None:
            return

        def uncached():
            eng._batch_cache = None
            return solve()
        record("no_cache", uncached)

        plan = eng.plan
        g = _ChainReplay(plan, e, b, 8*2**30)
        try:
            inv = None if eng.order is None else cp.argsort(eng.order)
            def contact(ends, sigma, sizes, xp):
                if inv is not None:
                    ends = ends[:, inv][:, :, inv]
                # Same order and same guards. Change only the last solve
                # (number of columns and sector projection).
                with g.stream:
                    g.flag.fill(0)
                    t, failed = g._finish(cp, ends, False)
                    if bool(failed.any()):
                        raise ArithmeticError("contact solve")
                return t
            def open_channels():
                with g.stream:
                    t = solve()
                g.stream.synchronize()
                return t
            cp.cuda.get_current_stream().synchronize()
            with patch.object(surface, "transmissions", contact):
                record("modes", open_channels)
            record("eager", lambda: run_graph(g, delta, False))
            record("replay", lambda: run_graph(g, delta, True))
        finally:
            g.close()


if __name__ == "__main__":
    os.environ["KWANTGPU_BACKEND"] = "cuda"
    with open("contact.jsonl", "a") as report:
        for name in CASES:
            free()
            measure(name, report)
        for name in ("graphene", "rtd", "majorana_1d"):
            free()
            measure(name, report, large=True)
