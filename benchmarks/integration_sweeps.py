"""Interleave warm old/new calls to Scan.transmissions on the large preset."""
import json
import os
from time import perf_counter

import cupy as cp
import kwant
import numpy as np

import _kwantgpu
from _kwantgpu.scan import Scan
from .devices import build_device, smatrix_transmission_matrix
from .integration import DEVICE_CONFIG, free


def compare(name, report):
    system, spec = build_device(name, size="large")
    es, pts = spec["energies"], spec["params"]
    check = spec["check_hermiticity"]
    ids = [0, len(pts)//2, len(pts)-1]
    refs = [smatrix_transmission_matrix(kwant.smatrix(
        system, es[i], params=pts[i], check_hermiticity=check)) for i in ids]
    controls = [Scan(system, compile=True, check_hermiticity=check) for _ in range(2)]
    times = [[], []]
    for step in range(13):
        for k in ((0,1) if step%2 else (1,0)):
            os.environ["KWANTGPU_LEGACY"] = str(1-k)
            cp.cuda.get_current_stream().synchronize()
            start = perf_counter()
            actual = controls[k].transmissions(es, params=pts)
            cp.cuda.get_current_stream().synchronize()
            times[k].append(1000*(perf_counter()-start))
            if k:
                selected = actual
    scan = controls[1]
    row = dict(name=name, b=len(pts), gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
               job=os.getenv("SLURM_JOB_ID"), module=_kwantgpu.__file__,
               method=scan.stats.get("algorithm") or scan.stats.get("reduction"),
               retries=scan.stats.get("order_retries",0),
               error=float(np.max(abs(selected[ids]-refs))), raw=times,
               old_ms=float(np.median(times[0][2:])), ms=float(np.median(times[1][2:])))
    print(json.dumps(row), file=report, flush=True)
    print(name, row["method"], row["old_ms"], row["ms"], row["error"], flush=True)


if __name__ == "__main__":
    os.environ["KWANTGPU_BACKEND"] = "cuda"
    with open("sweeps.jsonl","a") as report:
        for name in DEVICE_CONFIG:
            free()
            compare(name, report)
