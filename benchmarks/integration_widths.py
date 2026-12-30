"""Out-of-sample test of dispatch on unfitted cross sections and lengths."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import cupy as cp
import kwant
import numpy as np

import _kwantgpu
from _kwantgpu import routing
from _kwantgpu.scan import Scan
from _kwantgpu.surface import TransmissionBatch
from .batch_large import DEVICE_CONFIG, _build_perturbed_ref
from .devices import TAU_Z, build_majorana_3d, smatrix_transmission_matrix
from .integration import timed, free
from .integration_check import order


CASES = [(3, 4, 31, 96), (3, 5, 26, 384), (4, 5, 51, 96),
         (4, 6, 30, 192), (5, 6, 31, 96), (6, 6, 24, 384),
         # Fresh validation set after extending the rule above width 100.
         (2, 7, 43, 320), (3, 6, 37, 160), (4, 7, 27, 128), (5, 7, 35, 224)]


def run(y, z, length, b, report):
    sys, spec = build_majorana_3d("large", width_y=y, width_z=z, length=length)
    i = len(spec["energies"])//2
    e, p = spec["energies"][i], spec["params"][i]
    host = np.random.default_rng(9051).normal(0, DEVICE_CONFIG["majorana_3d"]["disorder"],
                                               (b, len(sys.sites)))
    ref = np.asarray([smatrix_transmission_matrix(kwant.smatrix(
        _build_perturbed_ref(sys, p, d, TAU_Z), e, params=p)) for d in host[:3]])
    dev = cp.asarray(host)
    meta = dict(name=f"{y}x{z}x{length}", b=b, width=4*y*z, job=os.getenv("SLURM_JOB_ID"),
                module=_kwantgpu.__file__, gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode())
    free()
    budget = routing.chain_budget(cp.cuda.runtime.memGetInfo()[0], "float64")
    for k in ("cyclic", "oneway", "fold", "fused", "auto"):
        free()
        scan = Scan(sys, compile=True)
        row = dict(**meta, kind=k, budget=budget)
        with order("oneway" if k == "fold" else "auto" if k == "fused" else k):
            try:
                if k in ("cyclic", "oneway", "fold"):
                    tb = TransmissionBatch(scan._prepare_chain(p))
                    if k == "fold":
                        tb.oneway_kernel = "fused"
                    def call():
                        return tb.batch_devices([e], [p], onsite_deltas=dev, matrix_term=TAU_Z,
                                                chunk_bytes=budget, out="cupy")[:, 0]
                else:
                    def call():
                        return scan.batch_devices(e, params=p, onsite_deltas=dev,
                                                  matrix_term=TAU_Z, chunk_bytes=budget, out="cupy")
                if k == "fused":
                    with patch.object(routing, "fixed_tree",
                            lambda *_: None if routing._skip_tree.get() else "fused"):
                        row.update(timed(call, ref, 3))
                else:
                    row.update(timed(call, ref, 3))
                st = scan.stats if k in ("auto", "fused") else tb.stats
                row.update(route=st.get("algorithm", st.get("reduction")),
                           retries=st.get("order_retries", st.get("fallbacks", 0)))
            except Exception as exc:
                row["failed"] = repr(exc)
            print(json.dumps(row), file=report, flush=True)
            print(row["name"], b, k, row.get("route"), row.get("ms", row.get("failed")), flush=True)
            scan.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, nargs="+", default=list(range(len(CASES))))
    parser.add_argument("--out", type=Path, default=Path("widths.jsonl"))
    args = parser.parse_args()
    os.environ["KWANTGPU_BACKEND"] = "cuda"
    with args.out.open("a") as report:
        for i in args.index:
            run(*CASES[i], report)
