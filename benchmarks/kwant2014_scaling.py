"""Kwant-2014 style 1D/2D/3D CPU vs GPU scaling benchmark.

Runs 64-point energy sweeps and independent-disorder batches through
KwantGPU's automatic ``chain`` / batched ``cuDSS`` dispatch.  The output is a
single ``results.json`` (no ``.npz`` files are written).

Example (on the RTX A6000 host)::

    ./run.sh -m benchmarks.kwant2014_scaling \\
        --out results/kwant2014-scaling-a6000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import cupy as cp
import kwant

import kwantgpu
from benchmarks.devices import build_majorana_1d


def _sync():
    cp.cuda.Stream.null.synchronize()


def build_2d_conductor(W, L):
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


def build_3d_conductor(W, L):
    lat = kwant.lattice.cubic(norbs=1)
    syst = kwant.Builder()
    syst[(lat(x, y, z) for x in range(L)
          for y in range(W) for z in range(W))] = 6.0
    syst[lat.neighbors()] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0, 0)))
    lead[(lat(0, y, z) for y in range(W) for z in range(W))] = 6.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _warm_median(fn, repeats=5):
    _ = fn()
    _sync()
    samples = []
    for _ in range(repeats):
        _sync()
        t0 = time.perf_counter()
        _ = fn()
        _sync()
        samples.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(samples)), [float(x) for x in samples]


def bench_sweep(label, fsyst, energies, params=None, *, batch_B=256,
                cpu_probe=4, check_hermiticity=True, repeats=5):
    n_pts = len(energies)
    n_sites = len(fsyst.sites)
    if params is None:
        params = [{} for _ in range(n_pts)]
    params = [dict(p) for p in params]
    energies = [float(e) for e in energies]

    # 1. Stock Kwant CPU timing, projected from a small probe to 64 points.
    probe = min(int(cpu_probe), n_pts)
    t0 = time.perf_counter()
    for i in range(probe):
        _ = kwant.smatrix(
            fsyst, energies[i], params=params[i],
            check_hermiticity=check_hermiticity).transmission(1, 0)
    cpu_per_pt = (time.perf_counter() - t0) / max(1, probe)
    cpu_sweep_s = cpu_per_pt * n_pts
    res = {
        "label": label,
        "sites": int(n_sites),
        "n_pts": int(n_pts),
        "cpu_per_pt_ms": cpu_per_pt * 1e3,
        "cpu_sweep_ms": cpu_sweep_s * 1e3,
        "cpu_probe": probe,
    }

    # 2. Single-device GPU sweep, FP64 and FP32.
    for prec in ("float64", "float32"):
        scan = kwantgpu.Scan(
            fsyst, compile=True, precision=prec,
            check_hermiticity=check_hermiticity)
        med, samples = _warm_median(
            lambda: scan.transmissions(energies, params=params),
            repeats=repeats)
        res[f"gpu_{prec}_ms"] = med
        res[f"gpu_{prec}_samples_ms"] = samples
        res[f"sp_{prec}"] = (cpu_sweep_s * 1e3) / med
        res[f"reduction_{prec}"] = scan.stats.get(
            "reduction", scan.stats.get("method", "?"))
        res[f"solver_{prec}"] = scan.stats.get("batched_solver", "native")
        del scan
        cp.get_default_memory_pool().free_all_blocks()

    # 3. Independent-disorder device batch (B devices at one energy).
    res["reduction"] = res["reduction_float64"]
    if batch_B > 0:
        rng = np.random.default_rng(42)
        deltas_np = rng.uniform(-0.15, 0.15, size=(batch_B, n_sites))
        e0 = energies[len(energies) // 2]
        p0 = params[len(params) // 2]
        for prec in ("float64", "float32"):
            try:
                scan = kwantgpu.Scan(
                    fsyst, compile=True, precision=prec,
                    check_hermiticity=check_hermiticity)
                d_np = (deltas_np.astype(np.float32)
                        if prec == "float32" else deltas_np)
                deltas = cp.asarray(d_np)
                med, samples = _warm_median(
                    lambda: scan.batch_devices(
                        e0, params=p0, onsite_deltas=deltas, out="cupy"),
                    repeats=repeats)
                res["batch_B"] = int(batch_B)
                res[f"batch_{prec}_ms"] = med
                res[f"batch_{prec}_samples_ms"] = samples
                res[f"batch_sp_{prec}"] = (
                    cpu_per_pt * batch_B * 1e3) / med
                res[f"batch_reduction_{prec}"] = scan.stats.get(
                    "reduction", scan.stats.get("method", "?"))
                res[f"batch_solver_{prec}"] = scan.stats.get(
                    "batched_solver", "native")
                del scan, deltas
                cp.get_default_memory_pool().free_all_blocks()
            except Exception as exc:  # pragma: no cover - recorded for report
                res[f"batch_{prec}_err"] = f"{type(exc).__name__}: {exc}"

    print(
        f"{label:18s} N={n_sites:6d} {res['reduction_float64']:7s} | "
        f"CPU={res['cpu_sweep_ms']:9.1f}ms ({n_pts}pt) | "
        f"GPU64={res['gpu_float64_ms']:7.2f}ms "
        f"({res['sp_float64']:6.1f}x) "
        f"GPU32={res['gpu_float32_ms']:7.2f}ms "
        f"({res['sp_float32']:6.1f}x) | "
        f"Batch(B={res.get('batch_B', 0):3d}): "
        f"{res.get('batch_sp_float64', 0):6.1f}x FP64 / "
        f"{res.get('batch_sp_float32', 0):7.1f}x FP32",
        flush=True,
    )
    return res


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", default="results/kwant2014-scaling-a6000",
        help="Output directory for results.json.")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cpu-probe", type=int, default=4)
    args = parser.parse_args(argv)

    energies64 = np.linspace(0.5, 2.5, 64)
    out = []

    # 1D Majorana wire: 100 -> 10,000 sites.
    for n in (100, 300, 1000, 3000, 10000):
        fsyst, spec = build_majorana_1d(size="small", n=n, points=64)
        out.append(bench_sweep(
            f"1D_maj_{n}", fsyst, spec["energies"], spec["params"],
            batch_B=512 if n <= 3000 else 128,
            cpu_probe=args.cpu_probe,
            check_hermiticity=spec["check_hermiticity"],
            repeats=args.repeats))
        del fsyst
        cp.get_default_memory_pool().free_all_blocks()

    # 2D Kwant-2014 square-lattice conductor: N = 98 -> 30,012.
    for W, L, B in [
        (7, 14, 512),
        (12, 25, 512),
        (22, 45, 512),
        (39, 77, 256),
        (71, 141, 128),
        (122, 246, 32),
        (180, 360, 32),
        (224, 448, 16),
    ]:
        fsyst = build_2d_conductor(W, L)
        out.append(bench_sweep(
            f"2D_{W}x{L}", fsyst, energies64, None,
            batch_B=B, cpu_probe=args.cpu_probe,
            check_hermiticity=True, repeats=args.repeats))
        del fsyst
        cp.get_default_memory_pool().free_all_blocks()

    # 3D Kwant-2014 cubic conductor, including 16^3 and 10x10x100.
    for W, L, B in [
        (4, 4, 512),
        (6, 6, 512),
        (8, 8, 256),
        (10, 10, 128),
        (12, 12, 64),
        (16, 16, 64),
        (20, 20, 32),
        (10, 100, 32),
    ]:
        fsyst = build_3d_conductor(W, L)
        label = (f"3D_{W}x{W}x{L}" if L != W
                 else f"3D_{W}^3")
        out.append(bench_sweep(
            label, fsyst, energies64, None,
            batch_B=B, cpu_probe=args.cpu_probe,
            check_hermiticity=True, repeats=args.repeats))
        del fsyst
        cp.get_default_memory_pool().free_all_blocks()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
