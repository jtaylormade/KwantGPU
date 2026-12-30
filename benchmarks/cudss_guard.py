"""FP64 cuDSS calibration, high-residual stock checks and timing controls."""
import argparse
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
from unittest.mock import patch

import kwant
import numpy as np
from _kwantgpu import cudss_batch as cb
from .tree_calibration import device, bulk, disorder
from .batch_large import _build_perturbed_ref
from .devices import smatrix_transmission_matrix

# Width -> sweep size, disorder batch size, initial CPU probes in Fig. 6(c).
CUBES = {12: (64,64,4), 16: (64,64,4), 20: (64,32,4),
         24: (32,16,2), 28: (16,8,2), 32: (16,8,1)}


def problem(name, seed):
    if name.isdecimal():
        w = int(name)
        n, b, probe = CUBES[w]
        f, e, p = bulk(w, w, 3), np.linspace(.5, 2.5, 64)[32], {}
        es = np.linspace(.5, 2.5, n)
        es[:probe] = np.linspace(.5, 2.5, 64)[:probe]
        d = np.random.default_rng(seed).uniform(-.15, .15, (b, len(f.sites)))
    else:
        single = name.endswith("_one")
        name = name.removesuffix("_one")
        f, e, p, b, _ = device(name)
        es = np.linspace(.5, 2.5, 64) if name.startswith("s") else np.linspace(.73, 1.25, 32)
        d = disorder(name, seed, len(f.sites), b)
        if single:
            d = d[10:11]
    if seed >= 1000:
        es = np.random.default_rng(seed).uniform(.62, 1.88, min(16, len(es)))
        e = float(es[0])
    return f, e, p, d, es


def _worker(case, seed):
    global _data
    _data = problem(case, seed)


def _point(energy):
    f, _, p, _, _ = _data
    leads = list(range(len(f.leads)))
    key = cb._point_cache_key(energy, p, True)
    pt = cb._reduced_point(f, energy, p, check_hermiticity=True,
                           in_leads=leads, out_leads=leads, geometry=cb._get_geometry(f, p))
    return key, pt


def warm_points(case, seed, mode):
    """Prepare the ordinary CPU point cache outside timing and GPU locks."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    _, e, _, _, es = problem(case, seed)
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_worker, initargs=(case, seed)) as pool:
        return OrderedDict(pool.map(_point, np.r_[e, es] if mode == "both" else
                                    es if mode == "sweep" else [e]))


def api(f, e, p, d, es, mode, points=None):
    import cupy as cp
    cache = OrderedDict()
    if points is None:
        points = OrderedDict()
    device_data = cp.asarray(d)
    def call():
        if mode == "sweep":
            st = {}
            values, _ = cb.scatter_batch_systems(
                f, es, [p]*len(es), check_hermiticity=True,
                transmission_only=True, cache=cache, point_cache=points, stats=st)
            return np.stack(values), st
        values, st = cb.batch_devices_cudss(
            f, [e], [p], onsite_deltas=device_data, cache=cache, point_cache=points)
        return values[:, 0], st
    return call


@contextmanager
def variant(label):
    """Benchmark-only controls. Never disable the guard via a public setting."""
    with ExitStack() as stack:
        if label in ("0", "1", "old"):
            stack.enter_context(patch.object(cb.BatchedCUDSS, "_check_fp64", lambda *a: None))
        steps = {"always": "1", "selective": "", "old": ""}.get(label, label)
        stack.enter_context(patch.dict(os.environ, KWANTGPU_CUDSS_IR_STEPS=steps))
        yield


def diagnose(case, seed, path, mode, label):
    from _kwantgpu.cudss_residual import relative
    import pickle
    data = problem(case, seed)
    pre = path.parent/f"{case}-{seed}-{mode}.points"
    points = pickle.loads(pre.read_bytes()) if pre.exists() else None
    scores = []
    check = cb.BatchedCUDSS._check_fp64
    def measure(self, session, count, steps):
        if label in ("selective", "always"):
            with patch.object(cb.BatchedCUDSS, "_check_fp64", check):
                check(self, session, count, steps)
        scores.extend(relative(session.vals[:count], self._indptr_g, self._indices_g,
                               session.x[:count], session.rhs[:count]).get().tolist())
    with variant(label), patch.object(cb.BatchedCUDSS, "_check_fp64", measure):
        values, st = api(*data, mode, points)()
    if st["ir_steps"] and label in ("selective", "old"):
        scores = scores[-len(values):]
    assert len(scores) == len(values), (len(scores), len(values))
    print(path, len(scores), max(scores), np.argmax(scores), st, flush=True)
    path.write_text(json.dumps(dict(residual=scores, t=values.tolist(), stats=st)))


def reference(name, seed, folder, mode, shard, count):
    raw = json.loads((folder/f"{name}-{seed}-{mode}-0.json").read_text())
    scores = np.array(raw["residual"])
    order = np.argsort(-scores)
    # Include largest residuals outside the paper's first CPU probe rows.
    probe = CUBES[int(name)][2] if name.isdecimal() else 0
    ids = np.unique(np.r_[order[:5], order[order>=probe][:4], 0, len(scores)-1])
    ids = ids[shard::count]
    if not len(ids):
        return
    f, e, p, d, es = problem(name, seed)
    log = folder/f"{name}-{seed}-{mode}.ref{shard}"
    with log.open("w") as out:
        for i in ids:
            sys = f if mode=="sweep" else _build_perturbed_ref(f, p, d[i], None)
            energy = es[i] if mode=="sweep" else e
            ref = smatrix_transmission_matrix(kwant.smatrix(sys, energy, params=p))
            print(json.dumps([int(i),ref.tolist()]), file=out, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("diagnose", "stock", "prepare"))
    cli.add_argument("folder", type=Path)
    cli.add_argument("seed", type=int)
    cli.add_argument("cases", nargs="+")
    cli.add_argument("--modes", nargs="+", default=["batch", "sweep"])
    cli.add_argument("--steps", nargs="+", choices=["0","1","old","selective","always"], default=["0"])
    cli.add_argument("--shard", nargs=2, type=int, default=(0, 1))
    a = cli.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    for case in a.cases:
        for mode in a.modes:
            if a.action == "diagnose":
                for steps in a.steps:
                    filename = a.folder/f"{case}-{a.seed}-{mode}-{steps}.json"
                    if not filename.exists():
                        diagnose(case, a.seed, filename, mode, steps)
            elif a.action == "prepare":
                import pickle
                path = a.folder/f"{case}-{a.seed}-{mode}.points"
                if not path.exists():
                    points = warm_points(case, a.seed, mode)
                    with path.open("wb") as out:
                        pickle.dump(points, out)
                    print(path, len(points))
            else:
                reference(case, a.seed, a.folder, mode, *a.shard)
