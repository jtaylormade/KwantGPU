"""FP64 cuDSS guard cost on matched warm-cache paper workloads."""
import gc
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

import _kwantgpu
from _kwantgpu import cudss_residual
from .cudss_guard import api, problem, warm_points, variant


def run_case(case, seed, modes, reps, folder):
    import cupy as cp
    data = problem(case, seed)
    # Lead modes can take many minutes serially on the largest cubes.
    # Build identical per-energy cache entries on 8 CPUs, outside timing.
    points = warm_points(case, seed, "both" if len(modes) == 2 else modes[0])
    for mode in modes:
        refs = {i: np.asarray(t) for f in folder.glob(f"{case}-{seed}-{mode}.ref*")
                for i, t in map(json.loads, f.open())}
        assert refs, (case, seed, mode)
        for label in ("old", "selective", "always"):
            with variant(label):
                call = api(*data, mode, points)
                times, errs, counts = [], [], []
                for repeat in range(reps+1):
                    cp.cuda.runtime.deviceSynchronize()
                    start = perf_counter()
                    result, stats = call()
                    cp.cuda.runtime.deviceSynchronize()
                    times.append(1000*(perf_counter()-start))
                    if not np.isfinite(result).all():
                        raise ArithmeticError("nonfinite transmissions")
                    errs.append(max(float(np.max(abs(result[i]-t))) for i,t in refs.items()))
                    counts.append([stats["ir_steps"], stats["residual_retries"],
                                   stats["stock_retries"]])
                print(json.dumps(dict(case=case, mode=mode, label=label, n=len(result),
                                      cold_ms=times[0], ms=times[1:], errors=errs,
                                      stock=len(refs), counts=counts)), flush=True)
                del call
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()


def main():
    import cupy as cp
    print(json.dumps(dict(package=_kwantgpu.__file__, limit=cudss_residual.LIMIT,
                          gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode())),
          flush=True)
    start = perf_counter()
    failures = 0
    # Put the known failed one-device repeat and expensive shapes first.
    for case in ("s65_one", "32", "s100", "28", "24", "20", "16", "12"):
        seed, modes = (32, ["batch"]) if case == "s65_one" else (42, ["batch", "sweep"])
        print(json.dumps(dict(start=case, seconds=perf_counter()-start)), flush=True)
        try:
            run_case(case, seed, modes, 3, Path("sparse"))
        except Exception:
            traceback.print_exc()
            failures += 1
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    print(json.dumps(dict(done=True, seconds=perf_counter()-start, failures=failures)), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
