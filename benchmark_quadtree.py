"""Head-to-head benchmark for the 2D quadtree Schur reduction on RTX A6000.

Compares Quadtree Schur, the 1D binary chain reduction, batched cuDSS
(post-453f200 engine), and single-core stock Kwant on 64-point energy sweeps
and batched disordered-device transport.  Saves a single JSON file; no .npz
artifacts are written.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone

import cupy as cp
import kwant
import numpy as np

import kwantgpu
from _kwantgpu import cudss_batch
from _kwantgpu.quadtree import QuadTreePlan


def sync():
    cp.cuda.Stream.null.synchronize()


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 16 else f"array{list(x.shape)}"
    try:
        if isinstance(x, (complex, np.complexfloating)):
            return [float(x.real), float(x.imag)]
    except Exception:
        pass
    return x


def build_2d(W, L):
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(L) for y in range(W))] = 4.0
    syst[lat.neighbors()] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(W))] = 4.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _lift_chain_cap_for_benchmark():
    """Allow diagnostic chain baselines above the production width cap.

    The production guard in ``_kwantgpu.compiled._chain_blocks`` is w<=160
    and a 1 GiB dense-basis heuristic.  For the head-to-head comparison on
    180x360 and 224x448 we benchmark the same chain math with the guard lifted
    (recorded in the JSON metadata); the production repository is not edited.
    """
    from _kwantgpu import compiled as C
    src = inspect.getsource(C._chain_blocks)
    src2 = src.replace(
        "if w <= 160 and 64*distance*w*w*(len(matrices)+1) <= 1024 * 2**20:",
        "if w <= 1024 and 64*distance*w*w*(len(matrices)+1) <= 8 * 1024 * 2**20:")
    if src2 == src:
        return False
    exec(compile(src2, "<chain_cap_benchmark_patch>", "exec"), C.__dict__)
    return True


def timed(fn, repeats, warmup=True):
    if warmup:
        out = fn()
        sync()
    samples = []
    last = None
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        last = fn()
        sync()
        samples.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(samples)), samples, last


def run_quadtree_sweep(fs, es, prec, repeats):
    plan = QuadTreePlan.from_system(fs, leaf_max=48)
    call = lambda: plan.transmissions(es, params=[{}] * len(es), precision=prec)
    med, samples, out = timed(call, repeats)
    return {
        "median_ms": med, "samples_ms": samples, "out": out,
        "build_s": plan.build_s, "stats": dict(plan.stats),
        "depth": plan.max_depth, "leaf_max": 48,
    }


def run_quadtree_batch(fs, e0, deltas, prec, repeats):
    plan = QuadTreePlan.from_system(fs, leaf_max=48)
    call = lambda: plan.batch_devices(e0, params={}, onsite_deltas=deltas,
                                      precision=prec, out="cupy")
    med, samples, out = timed(call, repeats)
    return {
        "median_ms": med, "samples_ms": samples, "out": out,
        "build_s": plan.build_s, "stats": dict(plan.stats),
        "depth": plan.max_depth, "leaf_max": 48,
    }


def run_chain_sweep(fs, es, prec, repeats):
    scan = kwantgpu.Scan(fs, compile=True, precision=prec)
    call = lambda: scan.transmissions(es, params=[{}] * len(es))
    med, samples, out = timed(call, repeats)
    return {
        "median_ms": med, "samples_ms": samples,
        "out": np.asarray(out), "stats": dict(scan.stats),
    }


def run_chain_batch(fs, e0, deltas, prec, repeats):
    scan = kwantgpu.Scan(fs, compile=True, precision=prec)
    call = lambda: scan.batch_devices(e0, params={}, onsite_deltas=deltas,
                                      precision=prec, out="cupy")
    med, samples, out = timed(call, repeats)
    return {
        "median_ms": med, "samples_ms": samples,
        "out": cp.asnumpy(out) if hasattr(out, "get") else np.asarray(out),
        "stats": dict(scan.stats),
    }


def run_cudss_sweep(fs, es, prec, repeats):
    cache = OrderedDict()
    point_cache = OrderedDict()
    pts = [{}] * len(es)
    def call():
        mats, _ = cudss_batch.scatter_batch_systems(
            fs, es, pts, check_hermiticity=True, precision=prec,
            cache=cache, point_cache=point_cache, transmission_only=True)
        return np.stack([np.asarray(m, dtype=(np.float32 if prec == "float32"
                                              else np.float64)) for m in mats])
    # Warmup also populates symbolic cache/solver session.
    med, samples, out = timed(call, repeats)
    return {"median_ms": med, "samples_ms": samples, "out": out,
            "stats": {"batched_solver": "cudss", "solver": "cudss_batch",
                      "precision": prec}}


def run_cudss_batch(fs, e0, deltas, prec, repeats):
    cache = OrderedDict()
    point_cache = OrderedDict()
    pts = [{}]
    es = [float(e0)]
    def call():
        vals, _ = cudss_batch.batch_devices_cudss(
            fs, es, pts, onsite_deltas=deltas, check_hermiticity=True,
            precision=prec, cache=cache, point_cache=point_cache)
        return np.asarray(vals)
    med, samples, out = timed(call, repeats)
    return {"median_ms": med, "samples_ms": samples, "out": out[:, 0],
            "stats": {"batched_solver": "cudss", "solver": "cudss_batch",
                      "precision": prec}}


def _gpu_used_mb():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True)
    return float(out.strip().splitlines()[0])


def measure_peak_vram(fn):
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    sync()
    base_used = _gpu_used_mb()
    peak = [base_used]
    stop = [False]

    def sampler():
        while not stop[0]:
            try:
                used = _gpu_used_mb()
                if used > peak[0]:
                    peak[0] = used
            except Exception:
                pass
            time.sleep(0.05)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t0 = time.perf_counter()
    out = fn()
    sync()
    dt = time.perf_counter() - t0
    stop[0] = True
    th.join(timeout=1.0)
    return {
        "call_ms": dt * 1e3,
        "peak_used_mb": peak[0],
        "baseline_used_mb": base_used,
        "peak_incremental_mb": max(0.0, peak[0] - base_used),
    }, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/quadtree-a6000/results.json")
    ap.add_argument("--vram", action="store_true", help="also measure peak VRAM")
    ap.add_argument("--sizes", default="3k,10k,30k,65k,100k")
    args = ap.parse_args()
    sizes = {
        "3k": (39, 77, 256),
        "10k": (71, 141, 128),
        "30k": (122, 246, 32),
        "65k": (180, 360, 32),
        "100k": (224, 448, 32),
    }
    selected = [s.strip() for s in args.sizes.split(",") if s.strip()]
    chain_cap_lifted = _lift_chain_cap_for_benchmark()
    # The head-to-head chain baseline must exercise the chain engine, not the
    # new automatic Scan quadtree route; timing is otherwise unchanged.
    kwantgpu.Scan._try_quadtree_transmissions = lambda self, *a, **k: None
    kwantgpu.Scan._try_quadtree_batch_devices = lambda self, *a, **k: None
    energies = np.linspace(0.5, 2.5, 64)
    params64 = [{}] * len(energies)
    e_batch = 1.5
    records = []
    vram_records = []

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": socket.gethostname(),
        "gpu_name": cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
                    if isinstance(cp.cuda.runtime.getDeviceProperties(0)["name"], bytes)
                    else str(cp.cuda.runtime.getDeviceProperties(0)["name"]),
        "cupy": cp.__version__,
        "numpy": np.__version__,
        "kwant": kwant.__version__,
        "python": sys.version.split()[0],
        "chain_cap_lifted_for_benchmark": bool(chain_cap_lifted),
        "chain_cap_note": ("Production cap w<=160; benchmark temporarily lifts the "
                           "in-memory guard to w<=1024 / 8 GiB for 180x360 and 224x448 "
                           "so the exact same chain reduction math can be timed."),
        "chain_baseline_disables_auto_quadtree_route": True,
        "sweep_energies": {"start": 0.5, "stop": 2.5, "points": 64},
        "batch_energy": e_batch,
        "disorder": "uniform(-0.15, 0.15), numpy default_rng(42)",
        "quadtree": {"leaf_max": 48, "solver": "dense batched cuBLAS zgetrf/getrs + GEMM"},
        "cpu": "stock kwant.smatrix 1-thread (run.sh pin)",
    }

    for key in selected:
        W, L, B = sizes[key]
        label = f"2D_{W}x{L}"
        fs = build_2d(W, L)
        N = len(fs.sites)
        print(f"=== {label} N={N} B={B} ===", flush=True)
        # Base Kwant CPU probes at two sweep energies.
        probe_es = [float(energies[0]), float(energies[32])]
        cpu_times = []
        for e in probe_es:
            t0 = time.perf_counter()
            _ = kwant.smatrix(fs, e).transmission(1, 0)
            cpu_times.append((time.perf_counter() - t0) * 1e3)
        cpu_per_pt = float(np.mean(cpu_times))
        print(f"  CPU per-point mean {cpu_per_pt:.2f} ms ({cpu_times})", flush=True)
        rng = np.random.default_rng(42)
        deltas_np = rng.uniform(-0.15, 0.15, size=(B, N))
        deltas_by_prec = {
            "float64": cp.asarray(deltas_np, dtype=cp.float64),
            "float32": cp.asarray(deltas_np, dtype=cp.float32),
        }
        repeats = 3 if N <= 30012 else 2
        for prec in ("float64", "float32"):
            print(f"  -- {prec} sweep64 --", flush=True)
            q = run_quadtree_sweep(fs, energies, prec, repeats)
            print(f"     quadtree {q['median_ms']:.1f} ms", flush=True)
            ch = run_chain_sweep(fs, energies, prec, repeats)
            print(f"     chain    {ch['median_ms']:.1f} ms", flush=True)
            cu = run_cudss_sweep(fs, energies, prec, repeats)
            print(f"     cudss    {cu['median_ms']:.1f} ms", flush=True)
            qout = q.pop("out")
            if hasattr(qout, "get"):
                qout = qout.get()
            qout = np.asarray(qout)
            chout = ch.pop("out")
            if hasattr(chout, "get"):
                chout = chout.get()
            chout = np.asarray(chout)
            cuout = cu.pop("out")
            if hasattr(cuout, "get"):
                cuout = cuout.get()
            cuout = np.asarray(cuout)
            rec = {
                "label": label, "key": key, "width": W, "length": L,
                "sites": N, "workload": "sweep64", "precision": prec,
                "n_points": len(energies), "batch_size": None,
                "repeats": repeats,
                "quadtree": q,
                "chain": ch,
                "cudss": cu,
                "base_kwant_cpu": {
                    "probe_energies": probe_es, "probe_ms": cpu_times,
                    "per_point_ms": cpu_per_pt,
                    "total_ms": cpu_per_pt * len(energies),
                },
                "accuracy": {
                    "max_abs_quadtree_vs_cudss": float(np.max(np.abs(qout - cuout))),
                    "max_abs_quadtree_vs_chain": float(np.max(np.abs(qout - chout))),
                    "max_abs_chain_vs_cudss": float(np.max(np.abs(chout - cuout))),
                },
                "speedups": {
                    "quadtree_vs_cudss": cu["median_ms"] / q["median_ms"],
                    "quadtree_vs_chain": ch["median_ms"] / q["median_ms"],
                    "quadtree_vs_cpu": cpu_per_pt * len(energies) / q["median_ms"],
                    "cudss_vs_cpu": cpu_per_pt * len(energies) / cu["median_ms"],
                    "chain_vs_cpu": cpu_per_pt * len(energies) / ch["median_ms"],
                },
            }
            records.append(_jsonable(rec))
            print(f"     speedup quad/cudss {rec['speedups']['quadtree_vs_cudss']:.2f}x "
                  f"quad/chain {rec['speedups']['quadtree_vs_chain']:.2f}x "
                  f"acc {rec['accuracy']['max_abs_quadtree_vs_cudss']:.2e}", flush=True)

            print(f"  -- {prec} batch B={B} --", flush=True)
            deltas = deltas_by_prec[prec]
            q = run_quadtree_batch(fs, e_batch, deltas, prec, repeats)
            print(f"     quadtree {q['median_ms']:.1f} ms", flush=True)
            ch = run_chain_batch(fs, e_batch, deltas, prec, repeats)
            print(f"     chain    {ch['median_ms']:.1f} ms", flush=True)
            cu = run_cudss_batch(fs, e_batch, deltas, prec, repeats)
            print(f"     cudss    {cu['median_ms']:.1f} ms", flush=True)
            qout = q.pop("out")
            if hasattr(qout, "get"):
                qout = qout.get()
            qout = np.asarray(qout)
            chout = ch.pop("out")
            if hasattr(chout, "get"):
                chout = chout.get()
            chout = np.asarray(chout)
            cuout = cu.pop("out")
            if hasattr(cuout, "get"):
                cuout = cuout.get()
            cuout = np.asarray(cuout)
            rec = {
                "label": label, "key": key, "width": W, "length": L,
                "sites": N, "workload": "batch_devices", "precision": prec,
                "n_points": 1, "batch_size": B, "energy": e_batch,
                "repeats": repeats,
                "quadtree": q,
                "chain": ch,
                "cudss": cu,
                "base_kwant_cpu": {
                    "per_device_ms": cpu_per_pt,
                    "total_ms": cpu_per_pt * B,
                },
                "accuracy": {
                    "max_abs_quadtree_vs_cudss": float(np.max(np.abs(qout - cuout))),
                    "max_abs_quadtree_vs_chain": float(np.max(np.abs(qout - chout))),
                    "max_abs_chain_vs_cudss": float(np.max(np.abs(chout - cuout))),
                },
                "speedups": {
                    "quadtree_vs_cudss": cu["median_ms"] / q["median_ms"],
                    "quadtree_vs_chain": ch["median_ms"] / q["median_ms"],
                    "quadtree_vs_cpu": cpu_per_pt * B / q["median_ms"],
                    "cudss_vs_cpu": cpu_per_pt * B / cu["median_ms"],
                    "chain_vs_cpu": cpu_per_pt * B / ch["median_ms"],
                },
            }
            records.append(_jsonable(rec))
            print(f"     speedup quad/cudss {rec['speedups']['quadtree_vs_cudss']:.2f}x "
                  f"quad/chain {rec['speedups']['quadtree_vs_chain']:.2f}x "
                  f"acc {rec['accuracy']['max_abs_quadtree_vs_cudss']:.2e}", flush=True)

        if args.vram and key in ("65k", "100k"):
            for prec in ("float64", "float32"):
                p_str = prec
                # Fresh quadtree plan for peak memory during first call.
                def qt_sweep():
                    p = QuadTreePlan.from_system(fs, leaf_max=48)
                    return p.transmissions(energies, params=params64, precision=p_str)
                m, _ = measure_peak_vram(qt_sweep)
                print(f"  VRAM quadtree sweep64 {prec}: peak {m['peak_used_mb']:.1f} MB "
                      f"(+{m['peak_incremental_mb']:.1f} MB, {m['call_ms']:.1f} ms)", flush=True)
                vram_records.append({"label": label, "sites": N, "workload": "sweep64",
                                     "precision": prec, "method": "quadtree",
                                     "note": "includes lazy plan GPU maps + lead cache", **m})
                cache = OrderedDict(); pcache = OrderedDict()
                def cu_sweep():
                    mats, _ = cudss_batch.scatter_batch_systems(
                        fs, energies, params64, check_hermiticity=True, precision=p_str,
                        cache=cache, point_cache=pcache, transmission_only=True)
                    return mats
                m, _ = measure_peak_vram(cu_sweep)
                print(f"  VRAM cudss sweep64 {prec}: peak {m['peak_used_mb']:.1f} MB "
                      f"(+{m['peak_incremental_mb']:.1f} MB, {m['call_ms']:.1f} ms)", flush=True)
                vram_records.append({"label": label, "sites": N, "workload": "sweep64",
                                     "precision": prec, "method": "cudss",
                                     "note": "includes solver session cache + workspace", **m})

                def qt_batch():
                    p = QuadTreePlan.from_system(fs, leaf_max=48)
                    return p.batch_devices(e_batch, params={},
                                           onsite_deltas=deltas_by_prec[prec],
                                           precision=p_str, out="cupy")
                m, _ = measure_peak_vram(qt_batch)
                print(f"  VRAM quadtree batch {prec}: peak {m['peak_used_mb']:.1f} MB "
                      f"(+{m['peak_incremental_mb']:.1f} MB, {m['call_ms']:.1f} ms)", flush=True)
                vram_records.append({"label": label, "sites": N, "workload": "batch_devices",
                                     "precision": prec, "method": "quadtree", "batch_size": B,
                                     "note": "includes lazy plan GPU maps + lead cache", **m})
                cache = OrderedDict(); pcache = OrderedDict()
                def cu_batch():
                    vals, _ = cudss_batch.batch_devices_cudss(
                        fs, [e_batch], [{}], onsite_deltas=deltas_by_prec[prec],
                        check_hermiticity=True, precision=p_str, cache=cache,
                        point_cache=pcache)
                    return vals
                m, _ = measure_peak_vram(cu_batch)
                print(f"  VRAM cudss batch {prec}: peak {m['peak_used_mb']:.1f} MB "
                      f"(+{m['peak_incremental_mb']:.1f} MB, {m['call_ms']:.1f} ms)", flush=True)
                vram_records.append({"label": label, "sites": N, "workload": "batch_devices",
                                     "precision": prec, "method": "cudss", "batch_size": B,
                                     "note": "includes solver session cache + workspace", **m})

    result = {"metadata": _jsonable(meta), "records": records,
              "vram_records": vram_records}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print("SAVED", args.out, flush=True)


if __name__ == "__main__":
    main()
