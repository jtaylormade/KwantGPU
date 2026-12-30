"""Matched FP64 timings and independent Kwant references for Scan.batch_devices.

Run 'refs' once on CPU, then 'screen' and 'compare' on each GPU with the same
refs.json. Keep input arrays and outputs on device at the API boundary.
"""
import argparse
import gc
import json
import os
from pathlib import Path
from time import perf_counter

import kwant
import numpy as np

from _kwantgpu.scan import Scan
from .batch_large import (DEVICE_CONFIG, TAU_Z, _build_perturbed_ref,
                          build_device, smatrix_transmission_matrix)
from .paper_scaling import _build_batch_target

STRIPS = {"strip10": (71, 141, 128), "strip30": (122, 246, 32), "strip100": (224, 448, 32)}
CUBES = {"cube12": (12, 64), "cube16": (16, 64), "cube20": (20, 32)}
CASES = [*DEVICE_CONFIG, "wire100", *STRIPS, *CUBES, "film_wide"]
# Extended saturation endpoints from the 2026-12-23 H100 batch-size study.
SATURATED = dict(qpc=2048, rtd=65536, ab_ring=16384, graphene=65536, hall6=2048,
                 rashba_spin=16384, majorana_1d=65536, planar_jj=2048, majorana_3d=4096)
ENDPOINT = dict(strip10=1024, strip30=1024, strip100=512, cube12=256, cube16=512, cube20=256)
GATES = {"qpc": ("vg", .1, 1.8), "graphene": ("gate", .05, 1.15), "rtd": ("vb", .6, 2.1)}


def bulk(w, length, dim):
    from itertools import product
    lat = kwant.lattice.general(np.eye(dim), norbs=1)
    sys = kwant.Builder()
    face = list(product(range(w), repeat=dim-1))
    sys[(lat(x, *y) for x in range(length) for y in face)] = 2. * dim
    sys[lat.neighbors()] = -1.
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1,) + (0,)*(dim-1)))
    lead[(lat(0, *y) for y in face)] = 2. * dim
    lead[lat.neighbors()] = -1.
    sys.attach_lead(lead)
    sys.attach_lead(lead.reversed())
    return sys.finalized()


def case(name, extended=False):
    sites, term, check, sigma = None, None, True, .15
    if name in DEVICE_CONFIG:
        cfg = DEVICE_CONFIG[name]
        sys, spec = build_device(name, size="large")
        i = len(spec["params"]) // 2
        e, p = float(spec["energies"][i]), dict(spec["params"][i])
        sizes = sorted({cfg["batch"], 512})
        if extended:
            sizes += [SATURATED[name]]
            if name == "hall6":
                sizes.insert(-1, 1024)
        term = TAU_Z if cfg["bdg"] else None
        sigma, check = cfg["disorder"], spec["check_hermiticity"]
    elif name == "wire100":
        cfg = _build_batch_target("majorana_1d", compact=False)
        sys, e, p = cfg["system"], cfg["energy"], cfg["params"]
        term, sites, check, sigma = TAU_Z, cfg["sites"], False, cfg["sigma"]
        sizes = [2**i for i in range(14)]
    elif name == "film_wide":
        from .physical_replay import device
        sys, e, p = device(name)
        sigma, sizes = .05, [64, 512]
    else:
        if name in STRIPS:
            w, length, b = STRIPS[name]
            sys = bulk(w, length, 2)
        else:
            w, b = CUBES[name]
            sys = bulk(w, w, 3)
        sizes = [b]
        e, p = float(np.linspace(.5, 2.5, 64)[32]), {}
    if extended and (name in STRIPS or name in CUBES):
        sizes += [sizes[0] * i for i in (2, 4, 8, 16, 32)]
    n = len(sys.sites) if sites is None else len(sites)
    seed = 20261219 + sum(map(ord, name))*131
    rng = np.random.default_rng(seed)
    shape = (max(3, max(sizes)), n)
    shifts = (rng.uniform(-sigma, sigma, shape) if name in STRIPS or name in CUBES
              else sigma * rng.standard_normal(shape))
    return sys, check, dict(energy=e, params=p, sites=sites, matrix_term=term), sizes, shifts


def sweeps(name, kw):
    if name in STRIPS or name in CUBES or name in GATES:
        yield "energy", dict(kw, energy=np.linspace(.5, 2.5, 64))
    if name in GATES:
        key, lo, hi = GATES[name]
        yield "gate", dict(kw, params=[{key: float(x)} for x in np.linspace(lo, hi, 64)])


def reference(name):
    sys, check, kw, sizes, shifts = case(name)
    h = sys.hamiltonian_submatrix(sparse=True, params=kw["params"])
    row = dict(real=not np.any(h.data.imag), hermitian=check, sites=len(sys.sites),
               orbitals=h.shape[0], batches=sizes)
    print(name, row, flush=True)
    def stock(s, e, p):
        return smatrix_transmission_matrix(kwant.smatrix(
            s, e, params=p, check_hermiticity=check)).tolist()
    refs = []
    for delta in shifts[:3]:
        if kw["sites"] is not None:
            full = np.zeros(len(sys.sites))
            full[kw["sites"]] = delta
            delta = full
        ref = _build_perturbed_ref(sys, kw["params"], delta, kw["matrix_term"])
        refs.append(stock(ref, kw["energy"], kw["params"]))
    row["disorder"] = refs
    for mode, opts in sweeps(name, kw):
        energies = np.broadcast_to(opts["energy"], (64,))
        params = opts["params"] if mode == "gate" else [opts["params"]]*64
        row[mode] = [stock(sys, energies[i], params[i]) for i in (0, 31, 63)]
    return row


def refs(path, names):
    data = json.loads(path.read_text()) if path.exists() else {}
    for name in names:
        if name not in data:
            data[name] = reference(name)
            path.write_text(json.dumps(data, indent=2))
        gc.collect()


def graph_factory(kind, sys, kw, size, tree, budget):
    from _kwantgpu.cuda_graph import _ChainReplay, _Replay
    from _kwantgpu.fronts import FrontReplay
    from importlib import import_module
    e, p = kw["energy"], kw["params"]
    if kind == "chain":
        chain = Scan(sys, compile=True)._prepare_chain(p)
        if kw["matrix_term"] is not None:
            # Same injection as batch_devices. Reuse the original capture
            # implementation, substituting tau_z for scalar identity shifts.
            class MatrixChain(_ChainReplay):
                def _prepare(self, plan, energy, batch, cp):
                    from _kwantgpu.surface import TransmissionBatch
                    result = super()._prepare(plan, energy, batch, cp)
                    tb = TransmissionBatch(plan, cuda=True)
                    basis, (_, self.table) = plan.build_delta_plan(
                        tb.basis, cp, mode="scalar_site", matrix_term=kw["matrix_term"])
                    if basis is not tb.basis:
                        raise NotImplementedError("Changed layout")
                    return result
            return MatrixChain(chain, e, size, budget)
        return _ChainReplay(chain, e, size, budget)
    if kind in ("separator", "fill", "refine"):
        order = ("spatial" if kind == "separator" else
                 import_module("benchmarks.order_" + kind).splitter)
        return FrontReplay(tree, e, size, budget, order, 24)
    method = _Replay if kind == "tree" else import_module("_kwantgpu.replay_" + kind).make
    return method(tree, e, size, budget)


def run_graph(g, delta, replay):
    """Run the actual captured operations, using D2D input and an owned output."""
    import cupy as cp
    from _kwantgpu.surface import _sector_unitarity_bad
    chunks = []
    with g.stream:
        for start in range(0, len(delta), len(g.delta)):
            g.delta[...] = delta[start:start+len(g.delta)]
            if replay:
                g.graph.launch(g.stream)
                output = g.output
            else:
                output = g._compute(cp)
            if isinstance(output, tuple):
                t, bad = output
                if bool((bad | _sector_unitarity_bad(t, cp, 1.e-8)).any()):
                    raise ArithmeticError("Failed graph health check")
                chunks.append(t.copy())
            else:
                total = output[:, 1].sum(axis=1)
                err = output.sum(axis=1) - 1.
                if bool(((~cp.isfinite(err)) | (abs(err) > 1.e-8)).any()
                        | (abs(err.sum(axis=1)) > 1.e-8 * cp.maximum(1., total)).any()):
                    raise ArithmeticError("Nonconserving one-way result")
                chunks.append(cp.broadcast_to(total[:, None, None], (len(total), 2, 2)).copy())
        result = cp.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    g.stream.synchronize()
    return result


def timed(fn, target, reps):
    import cupy as cp
    sync = cp.cuda.get_current_stream().synchronize
    samples = []
    for _ in range(reps + 1):
        sync()
        start = perf_counter()
        y = fn()
        sync()
        samples.append(1000 * (perf_counter() - start))
    if not isinstance(y, cp.ndarray) or y.dtype != np.float64 or not bool(cp.isfinite(y).all()):
        raise ArithmeticError("Expected finite CuPy FP64 result")
    got = y[[0, 31, 63]] if len(y) == 64 and target.ndim == 4 else y[:len(target)]
    err = float(abs(got.get() - target.reshape(got.shape)).max())
    return dict(ms=float(np.median(samples[1:])), cold_ms=samples[0], raw=samples[1:], error=err)


def free():
    import cupy as cp
    gc.collect()
    cp.cuda.get_current_stream().synchronize()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def screen(name, cfg, db, emit, reps, only):
    import cupy as cp
    from _kwantgpu.cudss_batch import batch_devices_cudss
    from _kwantgpu.graph_plan import plan_tree
    from _kwantgpu.quadtree import QuadTreePlan
    sys, check, kw, sizes, shifts = cfg
    os.environ["KWANTGPU_LEGACY"] = "1"
    tree = None
    for b in sizes:
        delta = cp.asarray(shifts[:b])
        target = np.asarray(db["disorder"][:b])
        orbital = (cp.asarray(kw["matrix_term"].diagonal().real)
                   if kw["matrix_term"] is not None else None)
        methods = ["auto", "cudss"]
        if check and len(sys.leads) == 2:
            methods += ["chain"]
        if check:
            methods += ["tree", "fused", "separator", "fill", "refine", "apf"]
            if db["real"]:
                methods += ["real"]
            if len(sys.leads) == 2 and target.shape[-1] == 2:
                methods += ["oneway"]
        for k in methods:
            if only and k not in only:
                continue
            row = dict(name=name, b=b, kind=k)
            g = scan = None
            try:
                free()
                start = perf_counter()
                if k == "auto":
                    scan = Scan(sys, compile=True, check_hermiticity=check)
                    info = timed(lambda: scan.batch_devices(**kw, onsite_deltas=delta,
                                                          out="cupy"), target, reps)
                    row["route"] = scan.stats.get("reduction", scan.stats.get("method"))
                elif k == "cudss":
                    scan = Scan(sys, compile=True, check_hermiticity=check)
                    def sparse_part(part):
                        vals, _ = batch_devices_cudss(
                            sys, [kw["energy"]], [kw["params"]], onsite_deltas=part,
                            sites=kw["sites"], matrix_term=kw["matrix_term"],
                            check_hermiticity=check, cache=scan._cudss_cache,
                            point_cache=scan._cudss_points)
                        return cp.asarray(vals[:, 0])
                    # Bound the host CSR assembly as well as the GPU factorization.
                    limit = max(16, min(512, 2_000_000 // db["orbitals"]))
                    def sparse():
                        if b <= limit:
                            return sparse_part(delta)
                        return cp.concatenate([sparse_part(delta[i:i+limit]) for i in range(0,b,limit)])
                    row["outer_chunk"] = min(b, limit)
                    info = timed(sparse, target, reps)
                else:
                    budget = min(10 * 2**30, cp.cuda.runtime.memGetInfo()[0] // 3)
                    if tree is None and k != "chain":
                        if name in STRIPS:
                            tree = QuadTreePlan.from_system(sys, kw["params"], affine=False)
                        else:
                            tree, _, _ = plan_tree(sys, kw["params"], 1, budget)
                        tree._orbital_shifts = kw["matrix_term"] is not None
                        row["tree_setup_ms"] = 1000*(perf_counter()-start)
                    chunk = b
                    if k == "chain":
                        plan = Scan(sys, compile=True)._prepare_chain(kw["params"])
                        peak = plan._chain_edges * 4 * plan._chain_width**2 * 16 * 3
                    else:
                        peak = tree._per_sample_bytes(complex)
                    while chunk > 1 and chunk * peak > budget:
                        chunk //= 2
                    while True:
                        try:
                            g = graph_factory(k, sys, kw, chunk, tree, budget)
                            break
                        except (MemoryError, cp.cuda.memory.OutOfMemoryError, NotImplementedError) as exc:
                            if chunk == 1 or (isinstance(exc, NotImplementedError) and "workspace" not in str(exc)):
                                raise
                            chunk //= 2
                        free()
                    row.update(chunk=chunk, workspace=g.pool.total_bytes(),
                               setup_ms=1000*(perf_counter()-start), route=type(g).__name__)
                    def graph_input():
                        if k == "chain" or orbital is None:
                            return delta
                        # Keep the generated orbital shifts and their first D2D
                        # copy on the same nonblocking stream.
                        with g.stream:
                            return (delta[:, :, None] * orbital).reshape(len(delta), -1)
                    if k in ("tree", "chain", "real"):
                        info = timed(lambda: run_graph(g, graph_input(), False), target, reps)
                        emit(dict(row, kind=k+"_eager", **info))
                    info = timed(lambda: run_graph(g, graph_input(), True), target, reps)
                emit(dict(row, **info))
            except Exception as exc:
                emit(dict(row, failed=repr(exc)))
            finally:
                if g is not None:
                    g.close()
                scan = g = None
    tree = None
    free()


def plateau(name, cfg, db, emit):
    import cupy as cp
    os.environ["KWANTGPU_LEGACY"] = "1"
    sys, check, kw, sizes, shifts = cfg
    scan = Scan(sys, compile=True, check_hermiticity=check)
    prev, flat, endpoint = 0., 0, sizes[0]
    for b in sizes:
        delta = cp.asarray(shifts[:b])
        try:
            info = timed(lambda: scan.batch_devices(**kw, onsite_deltas=delta, out="cupy"),
                         np.asarray(db["disorder"]), 3)
            emit(dict(name=name, b=b, kind="plateau", **info))
        except Exception as exc:
            emit(dict(name=name, b=b, kind="plateau", failed=repr(exc)))
            break
        endpoint = b
        speed = b/info["ms"]
        flat = flat + 1 if speed < prev*1.05 else 0
        prev = speed
        if flat >= 2 or info["ms"] > 1500:
            break
    scan.clear()
    return sys, check, kw, sorted({sizes[0], endpoint}), shifts


def compare(name, cfg, db, emit, reps, only):
    import cupy as cp
    sys, check, kw, sizes, shifts = cfg
    for k in (only or ["old", "new", "matched", "prepared"]):
        os.environ["KWANTGPU_LEGACY"] = "1" if k in ("old", "matched", "matched10", "old8") else "0"
        os.environ["KWANTGPU_CHAIN_ORDER"] = "cyclic" if k == "prepared" else "auto"
        scan = Scan(sys, compile=True, check_hermiticity=check)
        if k == "prepared":
            # Hold the method fixed to separate preparation from reordering.
            from _kwantgpu import routing
            original = routing.fixed_tree
            routing.fixed_tree = lambda *args: None
        for b in sizes:
            if k in ("prepared", "matched") and (name in STRIPS or name in CUBES or name == "film_wide"):
                continue
            if k == "matched" and b < 512 and name != "majorana_3d":
                continue
            row = dict(name=name, b=b, kind=k)
            try:
                delta = cp.asarray(shifts[:b])
                budget = {"matched": 8*2**30, "matched10": 10*2**30, "prepared": 2*2**30,
                          "old8": 8*2**30, "new8": 8*2**30}.get(k)
                def solve(d=delta):
                    return scan.batch_devices(**kw, onsite_deltas=d, out="cupy", chunk_bytes=budget)
                target = np.asarray(db["disorder"])
                info = timed(solve, target[:b], reps if b >= 64 else max(11, reps))
                if b < 3:
                    for i in range(3-b):
                        err = abs(solve(cp.asarray(shifts[1+i:1+i+b])).get()-target[1+i:1+i+b]).max()
                        info["error"] = max(info["error"], float(err))
                st = scan.stats
                row.update(route=st.get("algorithm") or st.get("chain_order") or st.get("reduction")
                           or st.get("method"), retries=st.get("order_retries", st.get("fallbacks",0)),
                           chunk=st.get("chunk_samples"), budget=st.get("chunk_bytes"),
                           reused=st.get("reused_preparation"))
                emit(dict(row, **info))
            except Exception as exc:
                emit(dict(row, failed=repr(exc)))
            free()
        if k == "prepared":
            routing.fixed_tree = original
        if k in ("old", "new"):
            for mode, opts in sweeps(name, kw):
                row = dict(name=name, b=64, kind=k+"_"+mode)
                try:
                    target = np.asarray(db[mode])[:, None]
                    info = timed(lambda: scan.batch_devices(**opts, out="cupy")[0], target, reps)
                    st = scan.stats
                    emit(dict(row, **info, route=st.get("algorithm") or st.get("reduction") or st.get("method")))
                except Exception as exc:
                    emit(dict(row, failed=repr(exc)))
        scan.clear()
        del scan
        free()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["refs", "screen", "compare"])
    parser.add_argument("--names", nargs="+", default=CASES)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--endpoints", action="store_true",
                        help="Reuse the measured saturation endpoints for an equal-B comparison")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--refs", type=Path, default=Path("results/integration/refs.json"))
    parser.add_argument("--out", type=Path, default=Path("output.jsonl"))
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    if args.action == "refs":
        return refs(args.refs, args.names)
    import cupy as cp
    import _kwantgpu
    gpu = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    os.environ["KWANTGPU_BACKEND"] = "cuda"
    db = json.loads(args.refs.read_text())
    with args.out.open("a") as file:
        def emit(row):
            row.update(gpu=gpu, job=os.getenv("SLURM_JOB_ID"), module=_kwantgpu.__file__)
            print(json.dumps(row), file=file, flush=True)
            print(row["name"], row["b"], row["kind"], row.get("ms", row.get("failed")),
                  row.get("error"), flush=True)
        for name in args.names:
            free()
            fn = screen if args.action == "screen" else compare
            cfg = case(name, args.extended or args.endpoints)
            if args.endpoints and (name in STRIPS or name in CUBES):
                b = ENDPOINT[name]
                cfg = (*cfg[:3], [cfg[3][0], b], cfg[-1])
            elif (args.extended and (name in STRIPS or name in CUBES)):
                cfg = plateau(name, cfg, db[name], emit)
            fn(name, cfg, db[name], emit, args.reps, args.only)


if __name__ == "__main__":
    main()
