"""Reproduce two FP64 strip outliers and inspect actual cuDSS solves."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import kwant
import numpy as np
import _kwantgpu
from _kwantgpu import cudss_batch as cb, routing
from _kwantgpu.scan import Scan
from .tree_calibration import device, disorder, qt, observe, _build
from .batch_large import _build_perturbed_ref
from .devices import smatrix_transmission_matrix

CASES = {"s65": (1.5, 32, 10), "s100": (1.373, 901, 15)}


def stock(name, path, shard, count):
    from kwant.solvers import mumps
    f, _, p, b, _ = device(name)
    e, seed, target = CASES[name]
    d = disorder(name, seed, len(f.sites), b)
    order = [target] + [i for i in range(b) if i != target]
    with path.with_suffix(f".ref{shard}").open("w") as out:
        for i in order[shard::count]:
            sys = _build_perturbed_ref(f, p, d[i], None)
            row = dict(i=i)
            for method in (["metis", "amd"] if i == target else ["metis"]):
                mumps.options(ordering=method)
                t = smatrix_transmission_matrix(mumps.smatrix(sys, e, params=p))
                row[method] = t.tolist()
            print(json.dumps(row), file=out, flush=True)


def run(name, path, label):
    import cupy as cp
    f, _, p, b, _ = device(name)
    e, seed, target = CASES[name]
    d = cp.asarray(disorder(name, seed, len(f.sites), b))
    info = dict(package=_kwantgpu.__file__, i=target, seed=seed, e=e, calls={})
    print(info)
    logs = []
    init, solve, unit = cb._Session.__init__, cb._Session.run, cb._unitarity_error
    def store_pattern(self, cudss, cp, ia, ja, *args, **kwargs):
        init(self, cudss, cp, ia, ja, *args, **kwargs)
        self.test_csr = ia, ja

    def measure(self, count):
        a = self.vals[:count].copy()
        rhs = self.rhs[:count].copy()
        solve(self, count)
        res = cp.empty_like(rhs)
        cb._csr_residual(cp, a, *self.test_csr, self.x[:count], rhs, res, self.n, self.nrhs)
        norm = lambda v: cp.sqrt(cp.sum(cp.abs(v)**2, axis=(1, 2)))
        logs.append(dict(residual=(norm(res)/norm(rhs)).get().tolist(),
                         max_abs=float(cp.abs(res).max()), nrhs=self.nrhs, nnz=self.nnz,
                         n=self.n, bytes=rhs.nbytes))
    def observe_unitarity(s):
        value = unit(s)
        logs[-1].setdefault("unitarity", []).append(value)
        return value

    def record(k, value, st):
        data = cp.asnumpy(value).reshape(-1, 2, 2).tolist()
        rec = dict(t=data, diagnostics=list(logs), stats={key: st.get(key)
                   for key in ("tree_retries", "fallbacks", "stock_retries", "ir_steps")})
        info["calls"][k] = rec
        path.with_suffix(f".{label}").write_text(json.dumps(info))
        logs.clear()
        print(name, k, data[target if len(data) > 1 else 0], rec["diagnostics"])

    with patch.object(cb._Session, "__init__", store_pattern), patch.object(
            cb._Session, "run", measure), patch.object(cb, "_unitarity_error", observe_unitarity):
        scan = Scan(f, compile=True)
        t = scan.batch_devices(e, params=p, onsite_deltas=d)
        record("scan", t, scan.stats)
        engine = scan._prepared_tree[1][1]
        tree = engine.plan
        t, g, pv, bad = observe(engine, d)
        info["raw"] = dict(health=g.tolist(), pivot=pv.tolist(), bad=bad.tolist())
        record("before", t, {})
        t = tree.batch_devices(e, params=p, onsite_deltas=d)
        record("explicit", t, tree.stats)
        for ir in ["", "0", "1", "2", "3"]:
            with patch.dict(os.environ, KWANTGPU_CUDSS_IR_STEPS=ir):
                values, st = cb.batch_devices_cudss(
                    f, [e], [p], onsite_deltas=d[target:target+1])
            record("sparse"+ir, values, st)

    if label == "new":
        from _kwantgpu.surface import transmissions
        eng = tree._transport(True, "float64")
        sigma, _ = eng.leads([p], np.array([e]))
        sigma = cp.tile(sigma, (b, 1, 1))
        # Vary the two product choices independently at fixed batch size.
        for mode in ("three", "four", "real"):
            with patch.object(routing, "use_three_products", lambda: mode == "three"):
                ends = tree.reduce_hamiltonians([e], xp=cp, deltas=d, _real=mode=="real",
                                                 return_health=True)[0]
            for contact in ("three", "four"):
                with patch.object(routing, "use_three_products", lambda: contact == "three"):
                    record(mode+"_"+contact, transmissions(ends, sigma, eng.sizes, cp), {})


def summary(name, path):
    import itertools
    refs = {r["i"]: r for r in itertools.chain.from_iterable(
        map(json.loads, f.open()) for f in path.parent.glob(path.name+".ref*"))}
    i = CASES[name][2]
    if i not in refs:
        return
    print(name, "stock count", len(refs), "MUMPS", refs[i])
    print("AMD vs METIS", abs(np.asarray(refs[i]["amd"])-refs[i]["metis"]).max())
    for label in ("old", "new"):
        if not path.with_suffix("."+label).exists():
            continue
        r = json.loads(path.with_suffix("."+label).read_text())
        print(label, r["package"])
        if "raw" in r:
            print("raw", {k:v[i] for k,v in r["raw"].items()})
        for key, row in r["calls"].items():
            t = np.asarray(row["t"])
            errors = {j: np.max(abs(t[j if len(t)>1 else 0]-ref["metis"]))
                      for j,ref in refs.items() if j==i or len(t)>1}
            print(key, "target %.4g others %.4g"%(errors[i],max([v for k,v in errors.items() if k!=i],default=0)),
                  row["stats"], row["diagnostics"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("stock", "run", "summary"))
    cli.add_argument("directory", type=Path)
    cli.add_argument("name", choices=CASES)
    cli.add_argument("--label", choices=("old", "new"))
    cli.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    a = cli.parse_args()
    path = a.directory/(a.name+"-outlier")
    if a.mode == "stock":
        stock(a.name, path, *a.shard)
    if a.mode == "run":
        run(a.name, path, a.label)
    if a.mode == "summary":
        summary(a.name, path)
