"""Fresh versus cached leads, Fig. 1(a), and longer devices at fixed width."""
import json
import os
import time
import traceback

import cupy as cp
import kwant
import numpy as np

import kwantgpu as kg
from _kwantgpu import routing
from benchmarks.devices import build_device, smatrix_transmission_matrix


def emit(**kw):
    print(json.dumps(kw, allow_nan=False), flush=True)


def run(name, length=None):
    system, spec = build_device(name, "large", **({"length": length} if length else {}))
    es, ps = spec["energies"], spec["params"]
    if name == "rashba_spin":
        assert ps[26]["alpha"] == 0.4952380952380952
        ps[26]["alpha"] += 0.0001
    check = spec["check_hermiticity"]
    scan = kg.Scan(system, compile=True, check_hermiticity=check)
    sync = cp.cuda.Device().synchronize
    samples = {"fresh": [], "cached": []}
    outputs = {}
    flagged = []
    for i in range(14):
        for mode in ("fresh", "cached"):
            if mode == "fresh":
                scan.clear_leads()
            with routing.no_retry() as flags:
                sync()
                start = time.perf_counter()
                val = scan.transmissions(es, params=ps)
                sync()
                ms = (time.perf_counter() - start) * 1000
            if flags:
                flagged.append(str(flags))
            if i >= 3:
                samples[mode].append(ms)
            if mode not in outputs:
                outputs[mode] = val.copy()
            assert np.isfinite(val).all() and np.max(abs(val - outputs[mode])) < 1.e-9
    idx = range(len(es)) if not length else [0, len(es)//2, len(es)-1]
    ref = np.stack([smatrix_transmission_matrix(kwant.smatrix(
        system, float(es[i]), params=ps[i], check_hermiticity=check)) for i in idx])
    emit(name=name, length=length, sites=spec["sites"], points=len(es), samples=samples,
         ms={k: float(np.median(v)) for k,v in samples.items()}, flags=flagged,
         method=scan.stats.get("reduction"), checked=len(idx),
         error={k: float(np.max(abs(v[list(idx)] - ref))) for k,v in outputs.items()})


if __name__ == "__main__":
    os.environ["KWANTGPU_UNIFORM_LEADS"] = "cpu"
    emit(job=os.getenv("SLURM_JOB_ID"), rev=os.getenv("REV"),
         gpu=str(cp.cuda.runtime.getDeviceProperties(0)["name"]), node=os.uname().nodename)
    for key in "rashba_spin rtd qpc ab_ring majorana_1d graphene hall6 planar_jj majorana_3d".split():
        try:
            run(key)
        except Exception:
            traceback.print_exc()
    for key, n in [("rtd", 320), ("qpc", 512), ("rtd", 1280)]:
        try:
            run(key, n)
        except Exception:
            traceback.print_exc()
    emit(complete=True)
