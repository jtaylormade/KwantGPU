"""Compare native and recursive FP64 solves at a common 8 GiB budget.

Each invocation uses the same three stock Kwant rows as integration.py.
The 'all' run includes narrow blocks in the lead and final contact solves.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
from unittest.mock import patch

import cupy as cp
import numpy as np

import _kwantgpu
from _kwantgpu import block_cuda as bc, recursive_cuda as rc, routing
from _kwantgpu.scan import Scan
from _kwantgpu.surface import TransmissionBatch
from .integration import case, free, timed, DEVICE_CONFIG


def run(name, report):
    sys, check, kw, sizes, shifts = case(name, name in ("qpc", "rashba_spin", "planar_jj", "majorana_3d"))
    if name == "hall6":
        sizes = [128, 192, 256, 320, 384, 448, 512, 2048]
        shifts = case(name, True)[-1]
    ref = np.asarray(json.loads(Path("results/integration/refs.json").read_text())[name]["disorder"])
    budget = 8 * 2**30
    original = rc.checked_inverse
    native = bc.batched_solve
    for b in sizes:
        delta = cp.asarray(shifts[:b])
        methods = ["native", "all", "width48", "auto"] if name == "hall6" else ["native", "all", "fold", "auto"]
        if name in ("qpc", "rashba_spin", "planar_jj", "majorana_3d"):
            methods += ["fused"]
        for method in methods:
            free()
            widths, counts = Counter(), Counter()
            def instrument(a, flag, stats=None, **opts):
                return original(a, flag, counts, **opts)
            def choose(a, rhs, bad_flag=None):
                w = a.shape[-1]
                widths[(w, int(np.prod(a.shape[:-2])))] += 1
                if method == "all" or (method == "width48" and w == 48):
                    return rc.batched_solve(a, rhs, bad_flag)
                return native(a, rhs, bad_flag)
            row = dict(name=name, b=b, kind=method, job=os.getenv("SLURM_JOB_ID"),
                       gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                       module=_kwantgpu.__file__, budget=budget)
            try:
                os.environ["KWANTGPU_CHAIN_ORDER"] = "oneway" if method == "fold" else "auto"
                scan = Scan(sys, compile=True, check_hermiticity=check)
                with ExitStack() as stack:
                    if method not in ("auto", "fused"):
                        stack.enter_context(patch.object(TransmissionBatch, "_retry_mask", lambda *_: None))
                        stack.enter_context(patch.object(routing, "fixed_tree", lambda *_: None))
                        if method != "fold":
                            os.environ["KWANTGPU_CHAIN_ORDER"] = "cyclic"
                        tb = TransmissionBatch(scan._prepare_chain(kw["params"]), cuda=True)
                        if method == "fold":
                            if tb.chain_order != "oneway":
                                raise NotImplementedError("No two-terminal Hermitian chain")
                            tb.oneway_kernel = "fused"
                        def fn():
                            return tb.batch_devices([kw["energy"]], [kw["params"]], onsite_deltas=delta,
                                                    matrix_term=kw["matrix_term"], out="cupy",
                                                    chunk_bytes=budget)[:, 0]
                    else:
                        if method == "fused":
                            stack.enter_context(patch.object(routing, "fixed_tree",
                                lambda *_: None if routing._skip_tree.get() else "fused"))
                        def fn():
                            return scan.batch_devices(**kw, onsite_deltas=delta, out="cupy", chunk_bytes=budget)
                    if method not in ("auto", "fused"):
                        stack.enter_context(patch.object(bc, "batched_solve", choose))
                    stack.enter_context(patch.object(rc, "checked_inverse", instrument))
                    row.update(timed(fn, ref, 3))
                    st = scan.stats if method in ("auto", "fused") else tb.stats
                    row.update(widths={str(pair): c for pair, c in widths.items()},
                               retries=counts["retries"], algorithm=st.get("algorithm", st.get("reduction")))
            except Exception as exc:
                row["failed"] = repr(exc)
            print(json.dumps(row), file=report, flush=True)
            print(name, b, method, row.get("ms", row.get("failed")), row.get("error"), row.get("retries"), flush=True)
            scan.clear()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=["hall6", *(n for n in DEVICE_CONFIG if n != "hall6")])
    ap.add_argument("--out", default="blocks.jsonl")
    args = ap.parse_args()
    with open(args.out, "a") as report:
        for device in args.names:
            run(device, report)
    # A100 has no separate profile allocation. Record the sweep and small
    # batch choices with the same source and GPU as the crossover study.
    if "A100" in cp.cuda.runtime.getDeviceProperties(0)["name"].decode():
        from .integration_profile import run as profile
        db = json.loads(Path("results/integration/refs.json").read_text())
        with open("a100-profile.jsonl", "a") as report:
            for device in args.names:
                try:
                    profile(device, db[device], report)
                except Exception as exc:
                    print(json.dumps(dict(name=device, failed=repr(exc))), file=report, flush=True)
