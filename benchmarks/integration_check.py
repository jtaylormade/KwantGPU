"""Audit the selected FP64 result using an independent order and stock Kwant.

The independent order is only a disagreement detector. It is never the
reference for the reported error of the selected solver.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from time import perf_counter

import kwant
import numpy as np

import _kwantgpu
from _kwantgpu import routing
from _kwantgpu.scan import Scan
from _kwantgpu.surface import TransmissionBatch
from .batch_large import _build_perturbed_ref
from .devices import smatrix_transmission_matrix
from .integration import case, free, SATURATED, DEVICE_CONFIG, ENDPOINT


def summary(errors):
    finite = errors[np.isfinite(errors)]
    return dict(count=len(errors), nonfinite=int(len(errors)-len(finite)),
                above_1e_minus_8=int((finite > 1.e-8).sum()),
                quantiles=dict(zip(("min", "p50", "p90", "p99", "p999", "max"),
                                   np.quantile(finite, [0, .5, .9, .99, .999, 1]).tolist()))
                if len(finite) else {})


@contextmanager
def order(choice):
    before = os.environ.get("KWANTGPU_CHAIN_ORDER")
    os.environ["KWANTGPU_CHAIN_ORDER"] = choice
    try:
        yield
    finally:
        if before is None:
            del os.environ["KWANTGPU_CHAIN_ORDER"]
        else:
            os.environ["KWANTGPU_CHAIN_ORDER"] = before


def alternative(sys, check, kw, delta, chosen, budget):
    import cupy as cp
    if chosen in ("chain", "hermitian_chain") and check and len(sys.leads) == 2:
        with order("oneway"):
            sc = Scan(sys, compile=True)
            eng = TransmissionBatch(sc._prepare_chain(kw["params"]), cuda=True)
            assert eng.chain_order == "oneway"
            return "oneway", eng.batch_devices(
                [kw["energy"]], [kw["params"]], onsite_deltas=delta, sites=kw.get("sites"),
                matrix_term=kw.get("matrix_term"), out="cupy", chunk_bytes=budget)[:, 0]
    if not check or chosen == "quadtree" or chosen in ("chain", "hermitian_chain"):
        from _kwantgpu.cudss_batch import batch_devices_cudss
        sc = Scan(sys, compile=True, check_hermiticity=check)
        values = []
        for i in range(0, len(delta), 512):
            y, _ = batch_devices_cudss(
                sys, [kw["energy"]], [kw["params"]], onsite_deltas=delta[i:i+512],
                matrix_term=kw.get("matrix_term"), sites=kw.get("sites"), check_hermiticity=check,
                cache=sc._cudss_cache, point_cache=sc._cudss_points)
            values.append(cp.asarray(y[:, 0]))
        return "cudss", cp.concatenate(values)
    with routing.legacy():
        sc = Scan(sys, compile=True, check_hermiticity=check)
        y = sc.batch_devices(**kw, onsite_deltas=delta, out="cupy", chunk_bytes=budget)
        return sc.stats.get("reduction", sc.stats.get("method")), y


def audit(sys, check, kw, delta, selected, method, budget, random=8, worst=5):
    import cupy as cp
    comparator, other = alternative(sys, check, kw, delta, method, budget)
    if selected.shape != other.shape:
        raise ValueError((selected.shape, other.shape))
    differences = cp.abs(selected - other).max(axis=(1, 2)).get()
    rng = np.random.default_rng(5721)
    top = np.argsort(np.nan_to_num(differences, nan=np.inf))[::-1][:worst]
    sample = rng.choice(len(delta), min(random, len(delta)), replace=False)
    indices = np.unique(np.r_[top, sample, np.flatnonzero(~(differences <= 1.e-8))])
    values = selected[indices].get()
    errors = []
    for i, d, value in zip(indices, delta[indices].get(), values):
        if kw.get("sites") is not None:
            full = np.zeros(len(sys.sites))
            full[kw["sites"]] = d
            d = full
        ref = _build_perturbed_ref(sys, kw["params"], d, kw.get("matrix_term"))
        sm = kwant.smatrix(ref, kw["energy"], params=kw["params"], check_hermiticity=check)
        err = float(np.max(abs(value - smatrix_transmission_matrix(sm))))
        errors.append(err)
    return dict(comparator=comparator, disagreement=summary(differences),
                worst=top.tolist(), random=sample.tolist(), stock_indices=indices.tolist(),
                stock_errors=errors, selected_errors=summary(np.array(errors)))


def run(name, report, paper=False):
    import cupy as cp
    sys, check, kw, sizes, shifts = case(name, not paper)
    b = max(SATURATED.get(name, ENDPOINT.get(name, len(shifts))),
            16384 if name in ("hall6", "qpc") else 0)
    if paper:
        b = max(sizes)
    if b > len(shifts):
        seed = 20261219 + sum(map(ord, name))*131
        shifts = np.random.default_rng(seed).normal(0, DEVICE_CONFIG[name]["disorder"],
                                                     (b, shifts.shape[1]))
    delta = cp.asarray(shifts[:b])
    del shifts
    budget = 8*2**30
    for forced in ([False, True] if not paper and name in ("graphene", "rashba_spin") else [False]):
        row = dict(name=name, b=b, job=os.getenv("SLURM_JOB_ID"), module=_kwantgpu.__file__,
                   gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                   budget=budget, cyclic_control=forced)
        try:
            free()
            scan = Scan(sys, compile=True, check_hermiticity=check)
            def solve():
                return scan.batch_devices(**kw, onsite_deltas=delta, out="cupy", chunk_bytes=budget)
            def measure():
                cp.cuda.get_current_stream().synchronize()
                start = perf_counter()
                values = solve()
                cp.cuda.get_current_stream().synchronize()
                return values, 1000*(perf_counter()-start)
            if forced:
                with order("cyclic"), routing.skip_tree():
                    y, _ = measure()
                    y, elapsed = measure()
                    row.update(ms=elapsed, retries=scan.stats["order_retries"])
                    with routing.legacy():
                        scan = Scan(sys, compile=True, check_hermiticity=check)
                        measure()
                        row["legacy_ms"] = measure()[1]
            else:
                _, cold = measure()
                y, elapsed = measure()
                st = scan.stats
                row.update(ms=elapsed, cold_ms=cold, method=st.get("algorithm", st.get("reduction")),
                           retries=st.get("order_retries", st.get("fallbacks", 0)))
                print(name, b, row["method"], elapsed, row["retries"], flush=True)
                row.update(audit(sys, check, kw, delta, y, row["method"], budget))
        except Exception as exc:
            import traceback
            traceback.print_exc()
            row["failed"] = repr(exc)
        print(json.dumps(row), file=report, flush=True)
        print(name, row.get("selected_errors", row.get("failed")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", default=["graphene", "rashba_spin", "hall6",
        "qpc", "rtd", "planar_jj", "majorana_3d", "majorana_1d", "ab_ring"])
    parser.add_argument("--paper", action="store_true", help="Use the largest nominal batch")
    parser.add_argument("--out", type=Path, default=Path("check.jsonl"))
    args = parser.parse_args()
    os.environ["KWANTGPU_BACKEND"] = "cuda"
    with args.out.open("a") as report:
        for name in args.names:
            run(name, report, args.paper)
