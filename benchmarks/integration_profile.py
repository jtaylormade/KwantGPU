"""Separate warmed-library construction, arithmetic, cache and capture costs."""
from contextlib import nullcontext
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cupy as cp
import numpy as np

import _kwantgpu
from _kwantgpu import prepared, routing
from _kwantgpu.scan import Scan
from .integration import CASES, DEVICE_CONFIG, free, case, build_device


def timed(f):
    cp.cuda.get_current_stream().synchronize()
    start = perf_counter()
    y = f()
    cp.cuda.get_current_stream().synchronize()
    return y, 1000*(perf_counter()-start)


def run(name, db, report):
    sys, check, kw, sizes, shifts = case(name)
    b = DEVICE_CONFIG[name]["batch"] if name in DEVICE_CONFIG else sizes[0]
    if name == "wire100":
        b = 64
    delta = cp.asarray(shifts[:b])
    meta = dict(name=name, b=b, job=os.getenv("SLURM_JOB_ID"), module=_kwantgpu.__file__,
                gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode())
    def emit(kind, scan, **data):
        st = scan.stats
        row = dict(**meta, kind=kind, method=st.get("algorithm", st.get("reduction", st.get("method"))), **data)
        print(json.dumps(row), file=report, flush=True)
        print(name, b, kind, row["method"], row.get("ms"), row.get("first_ms"), flush=True)
    def make():
        return Scan(sys, compile=True, check_hermiticity=check)
    for kind in ("baseline", "selected"):
        free()
        with (routing.legacy() if kind == "baseline" else nullcontext()):
            scan = make()
            def solve():
                return scan.batch_devices(**kw, onsite_deltas=delta, out="cupy")
            _, first = timed(solve)
            # Runtime compilers, dynamic loading and algorithm caches are
            # populated. A fresh Scan still pays all geometry and lead setup.
            scan = make()
            times = {}
            original = prepared._build
            def build(*args):
                value, times["build_ms"] = timed(lambda: original(*args))
                return value
            with patch.object(prepared, "_build", build):
                y, cold = timed(solve)
            err = abs(y[:3].get() - np.array(db["disorder"])).max()
            vals = [timed(solve)[1] for _ in range(5)]
            emit(kind, scan, first_ms=first, cold_ms=cold, ms=float(np.median(vals)), raw=vals,
                 plan_ms=1000*scan.stats.get("build_s", 0.), error=float(err), **times)
            scan.clear()
    if name not in DEVICE_CONFIG and name != "wire100":
        return
    # Hold arithmetic, block kernel and memory budget constant while disabling
    # only the retained delta maps, formed base and weights.
    with routing.skip_tree(), patch.dict(os.environ, KWANTGPU_CHAIN_ORDER="cyclic"):
        scan = make()
        def measure():
            return scan.batch_devices(**kw, onsite_deltas=delta, out="cupy", chunk_bytes=2*2**30)
        measure()
        engine = scan._transport or scan._device_transport
        if engine is not None and engine._batch_cache is not None:
            for cache in (False, True):
                vals = []
                for i in range(9):
                    if not cache:
                        engine._batch_cache = None
                    _, elapsed = timed(measure)
                    vals.append(elapsed)
                emit("cache" if cache else "no_cache", scan, ms=float(np.median(vals)), raw=vals)
    if name in DEVICE_CONFIG:
        # Report routes for ordinary vector sweeps and tiny batches explicitly.
        _, spec = build_device(name, size="large")
        scan = make()
        for kind, call in [
                ("tiny", lambda: scan.batch_devices(**kw, onsite_deltas=delta[:1], out="cupy")),
                ("sweep", lambda: scan.transmissions(spec["energies"], params=spec["params"]))]:
            try:
                y, cold = timed(call)
                _, ms = timed(call)
                emit(kind, scan, ms=ms, cold_ms=cold)
            except Exception as exc:
                emit(kind, scan, failed=repr(exc))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=CASES)
    ap.add_argument("--out", type=Path, default=Path("profile.jsonl"))
    args = ap.parse_args()
    os.environ["KWANTGPU_BACKEND"] = "cuda"
    db = json.loads(Path("results/integration/refs.json").read_text())
    with args.out.open("a") as report:
        for name in args.names:
            try:
                run(name, db[name], report)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                print(json.dumps(dict(name=name, failed=repr(exc))), file=report, flush=True)
