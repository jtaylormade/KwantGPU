"""Warm matched FP64 trials including the usual device checks and retries.

TREE_CASES lists space-separated device:copies:mode[:mode...] entries.
Each explicit set of modes starts with a default reference. The final mode
gets cuDSS and stock checks. TREE_FIXED=1 times only the first disorder
batch, for replication of the supplementary table. Both batches are always
checked against the default to detect stale replay results.
"""

import gc
import os
from statistics import median
from time import perf_counter

import cupy as cp
import kwant
import numpy as np

from _kwantgpu.scan import Scan

from .chain_trials import emit, exclusive, smi
from .integration_check import audit
from .observables import case


def select(mode):
    parts = mode.split("+")
    os.environ.pop("KWANTGPU_TREE_LEAF", None)
    for part in parts:
        if part.startswith("leaf"):
            os.environ["KWANTGPU_TREE_LEAF"] = part[4:]
    os.environ["KWANTGPU_EARLY_TREE"] = "1" if "early" in parts else "0"
    os.environ["KWANTGPU_CONTACT"] = "fused" if mode == "fused" else "default"
    for key in ("channels", "packed", "graph", "tiles"):
        os.environ["KWANTGPU_TREE_" + key.upper()] = "1" if key in parts else "0"


def measure(name, batch, modes, seed, repeats, verify):
    sys, e, p, check, term, sigma = case(name)
    kw = {"energy": e, "params": p, "matrix_term": term}
    shifts = cp.asarray(np.random.default_rng(seed).normal(0, sigma, (2, batch, len(sys.sites))))
    sync = cp.cuda.Device().synchronize
    fixed = os.getenv("TREE_FIXED") == "1"
    times = {k: [] for k in modes}
    scans, stats = {}, {}

    def run(k, i):
        return scans[k].batch_devices(**kw, onsite_deltas=shifts[i], out="cupy")

    for k in modes:
        select(k)
        scan = scans[k] = Scan(sys, compile=True, precision="float64", check_hermiticity=check)
        sync()
        start = perf_counter()
        run(k, 0)
        sync()
        first_ms = 1000 * (perf_counter() - start)
        outputs = [run(k, i) for i in (0, 1)]
        if k == "default":
            ref = outputs
        st = scan.stats
        if k not in ("default", "fused") or st["method"] == "quadtree":
            assert st["method"] == "quadtree" and st["reused_preparation"], st
        if "channels" in k:
            assert st["fused_channels"]
        if "packed" in k:
            assert st["algorithm"] == "packed"
        if "tiles" in k:
            assert st["tree_tiles"]
        if "graph" in k:
            assert st["tree_graph_bytes"] > 0
        err = max(float(cp.max(abs(x - y))) for x, y in zip(outputs, ref))
        assert err < 1.0e-8
        stats[k] = {
            "first_ms": first_ms,
            "method": st["method"],
            "tiles": st.get("tree_tiles", False),
            "algorithm": st.get("algorithm"),
            "channels": st.get("fused_channels", False),
            "graph": st.get("tree_graph_bytes", 0),
            "error": err,
            "retries": st.get("order_retries", st.get("fallbacks")),
        }
    sync()
    exclusive()
    for rep in range(repeats):
        index = 0 if fixed else rep % 2
        j = 0 if fixed else rep // 2 % len(modes)
        order = modes[j:] + modes[:j]
        for k in order if rep % 2 == 0 else order[::-1]:
            select(k)
            sync()
            start = perf_counter()
            got = run(k, index)
            sync()
            times[k].append(1000 * (perf_counter() - start))
            assert bool(cp.allclose(got, ref[index], rtol=0, atol=1.0e-8))
    exclusive()
    emit(
        name=name,
        batch=batch,
        seed=seed,
        fixed=fixed,
        info=stats,
        samples_ms=times,
        median_ms={k: median(v) for k, v in times.items()},
    )
    if verify:
        select("default")
        index = 0 if fixed else 1
        a = audit(
            sys, check, kw, shifts[index], outputs[index], "quadtree", 8 * 2**30, random=16, worst=8
        )
        emit(name=name, batch=batch, mode=modes[-1], audit=a)
        assert np.all(np.asarray(a["stock_errors"]) < 1.0e-8)
        assert not a["disagreement"]["nonfinite"] and not a["disagreement"]["above_1e_minus_8"]
    for sc in scans.values():
        sc.clear()


if __name__ == "__main__":
    cp.cuda.Device().synchronize()
    emit(
        gpu=smi("gpu=name,uuid,driver_version"),
        job=os.getenv("SLURM_JOB_ID"),
        cupy=cp.__version__,
        kwant=kwant.__version__,
        revision=os.getenv("REV"),
    )
    cases = os.getenv(
        "TREE_CASES", "qpc:32 strip10:32 ab_ring:128 hall6:32 rashba_spin:128 planar_jj:128 qpc:128"
    )
    if "tiles" in cases:
        from .tree_tile_checks import check_tile

        check_tile()
        emit(validation="dense Schur complement and device flags passed")
    for entry in cases.split():
        name, size, *compare = entry.split(":")
        modes = ["default", "channels"]
        if name == "qpc" or name.startswith("strip"):
            modes.extend(["packed", "packed+channels"])
        if os.getenv("SCREEN_GRAPH") == "1":
            modes.append(modes[-1] + "+graph")
        if compare:
            modes = ["default", *compare]
        emit(starting=name, batch=int(size), modes=modes)
        measure(
            name,
            int(size),
            modes,
            int(os.getenv("TREE_SEED", "917299")),
            16 if compare else 12,
            bool(compare),
        )
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    if "tiles" in cases:
        from .tree_tile_checks import check_replay

        check_replay()
        emit(validation="single-device retry, fresh inputs, shape change and chunking passed")
    emit(complete=True)
