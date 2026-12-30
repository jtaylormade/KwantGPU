"""Systematic system-size (1D/2D/3D) and batch-size scaling benchmarks.

Example usage
-------------
Smoke test (CPU)::

    python -m benchmarks.paper_scaling --sizes 100 300 --batches 1 8 --backend cpu --out /tmp/scale-smoke

Full paper scaling (GPU)::

    python -m benchmarks.paper_scaling \\
        --sizes 100 300 1000 3000 10000 30000 100000 \\
        --batches 1 8 32 128 512 2048 8192 \\
        --backend cuda --cpu-workers 4 --out results/paper-a100/scaling
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import resource
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import kwant
import numpy as np

from .devices import (
    TAU_Z,
    build_hall6,
    build_majorana_1d,
    build_majorana_3d,
    build_qpc,
    build_rashba_spin,
    smatrix_transmission_matrix,
)
from .runner import _collect_metadata, _sync_cuda


# ---------------------------------------------------------------------------
# Memory helpers
# ---------------------------------------------------------------------------

def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "outofmemory" in name
        or "out of memory" in msg
        or "oom" in msg
        or "failed to allocate" in msg
    )


def _cpu_rss_bytes() -> int:
    """Peak process RSS in bytes (Linux ``ru_maxrss`` is KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(ru)
    return int(ru) * 1024


def _gpu_mem_info(use_cuda: bool) -> dict[str, int | None]:
    if not use_cuda:
        return {"pool_used_bytes": None, "pool_total_bytes": None, "vram_used_bytes": None, "vram_total_bytes": None}
    try:
        import cupy as cp

        pool = cp.get_default_memory_pool()
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        return {
            "pool_used_bytes": int(pool.used_bytes()),
            "pool_total_bytes": int(pool.total_bytes()),
            "vram_used_bytes": int(total_b - free_b),
            "vram_total_bytes": int(total_b),
        }
    except Exception:
        return {"pool_used_bytes": None, "pool_total_bytes": None, "vram_used_bytes": None, "vram_total_bytes": None}


def _reset_gpu_pool(use_cuda: bool) -> None:
    if not use_cuda:
        return
    try:
        import cupy as cp

        cp.cuda.Stream.null.synchronize()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Geometry sizing helpers for 1D / 2D / 3D
# ---------------------------------------------------------------------------

def _dims_for_target(dim: int, target_sites: int) -> dict[str, int]:
    n = max(12, int(target_sites))
    if dim == 1:
        return {"n": n, "width": 1, "length": n}
    if dim == 2:
        w = max(4, int(round(math.sqrt(n / 2.0))))
        L = max(6, int(round(n / w)))
        return {"width": w, "length": L}
    if dim == 3:
        wy = max(2, int(round((n / 4.0) ** (1.0 / 3.0))))
        wz = wy
        L = max(4, int(round(n / (wy * wz))))
        return {"length": L, "width_y": wy, "width_z": wz, "width": wy * wz}
    raise ValueError(f"Unsupported dim={dim}")


def _build_scaling_system(dim: int, target_sites: int, points: int):
    geom = _dims_for_target(dim, target_sites)
    if dim == 1:
        sys, spec = build_majorana_1d(size="small", n=geom["n"], points=points)
    elif dim == 2:
        sys, spec = build_qpc(size="small", width=geom["width"], length=geom["length"], points=points)
    else:
        sys, spec = build_majorana_3d(
            size="small",
            length=geom["length"],
            width_y=geom["width_y"],
            width_z=geom["width_z"],
            points=points,
        )
    return sys, spec, geom


# ---------------------------------------------------------------------------
# Multicore CPU Kwant helper
# ---------------------------------------------------------------------------

_SC_SYS = None
_SC_CHECK_H = True


def _sc_init(dim: int, target_sites: int, points: int) -> None:
    global _SC_SYS, _SC_CHECK_H
    _SC_SYS, spec, _ = _build_scaling_system(dim, target_sites, points)
    _SC_CHECK_H = bool(spec["check_hermiticity"])


def _sc_chunk(chunk: list[tuple[float, dict]]) -> list[np.ndarray]:
    return [
        smatrix_transmission_matrix(
            kwant.smatrix(_SC_SYS, float(e), params=p, check_hermiticity=_SC_CHECK_H)
        )
        for e, p in chunk
    ]


def _run_cpu_kwant(dim: int, target_sites: int, system, spec: dict, workers: int) -> tuple[float, float | None]:
    energies = spec["energies"]
    params = spec["params"]
    check_h = bool(spec["check_hermiticity"])

    t0 = time.perf_counter()
    for e, p in zip(energies, params):
        sm = kwant.smatrix(system, float(e), params=p, check_hermiticity=check_h)
        _ = smatrix_transmission_matrix(sm)
    single_s = time.perf_counter() - t0

    mc_s: float | None = None
    if workers > 1 and len(params) >= 2:
        items = [(float(e), p) for e, p in zip(energies, params)]
        n_w = min(int(workers), len(items))
        chunks = [items[k::n_w] for k in range(n_w)]
        t0 = time.perf_counter()
        with ProcessPoolExecutor(
            max_workers=n_w,
            initializer=_sc_init,
            initargs=(dim, target_sites, len(params)),
        ) as pool:
            _ = list(pool.map(_sc_chunk, chunks))
        mc_s = time.perf_counter() - t0
    return float(single_s), mc_s


# ---------------------------------------------------------------------------
# System-size scaling sweep
# ---------------------------------------------------------------------------

def _measure_scan_stages(
    system,
    spec: dict[str, Any],
    *,
    precision: str,
    backend: str,
    repeats: int,
) -> dict[str, Any]:
    import kwantgpu as kg

    use_cuda = backend == "cuda"
    prev_backend = os.environ.get("KWANTGPU_BACKEND")
    os.environ["KWANTGPU_BACKEND"] = backend
    _reset_gpu_pool(use_cuda)
    tracemalloc.start()
    try:
        # Stage: Hamiltonian assembly probe (single point).
        t0 = time.perf_counter()
        _ = system.hamiltonian_submatrix(sparse=True, params=spec["params"][0])
        h_build_s = time.perf_counter() - t0

        # Stage: Lead modes computation probe (single energy/param).
        t0 = time.perf_counter()
        try:
            _ = system.precalculate(float(spec["energies"][0]), params=spec["params"][0], what="modes")
            lead_modes_s = time.perf_counter() - t0
        except Exception:
            lead_modes_s = None

        # Cold Scan compile + first solve.
        scan = kg.Scan(
            system,
            compile=True,
            check_hermiticity=spec["check_hermiticity"],
            precision=precision,
        )
        _sync_cuda(use_cuda)
        t0 = time.perf_counter()
        out = scan.transmissions(spec["energies"], params=spec["params"])
        _sync_cuda(use_cuda)
        cold_s = time.perf_counter() - t0
        stats = dict(scan.stats)
        _, py_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Warm cached solves (without tracemalloc overhead).
        cached_times = []
        for _ in range(max(1, repeats)):
            _sync_cuda(use_cuda)
            t0 = time.perf_counter()
            out = scan.transmissions(spec["energies"], params=spec["params"])
            _sync_cuda(use_cuda)
            cached_times.append(time.perf_counter() - t0)

        # Warm fresh leads (measures lead mode + self-energy rebuild cost).
        scan.clear_leads()
        _sync_cuda(use_cuda)
        t0 = time.perf_counter()
        _ = scan.transmissions(spec["energies"], params=spec["params"])
        _sync_cuda(use_cuda)
        fresh_s = time.perf_counter() - t0

        gpu_mem = _gpu_mem_info(use_cuda)
        warm_cached_s = float(np.median(cached_times))
        reduction_fact_s = max(0.0, cold_s - warm_cached_s)
        out_bytes = int(np.asarray(out).nbytes)
        reduction = stats.get("reduction", stats.get("method", "unknown"))
        # Stage: approximate host<->device transfer cost for result array.
        transfer_s: float | None = None
        if use_cuda:
            try:
                import cupy as cp

                cp.cuda.Stream.null.synchronize()
                t0 = time.perf_counter()
                _d = cp.asarray(out)
                _ = cp.asnumpy(_d)
                cp.cuda.Stream.null.synchronize()
                transfer_s = float(time.perf_counter() - t0)
            except Exception:
                transfer_s = None
        else:
            transfer_s = 0.0

        return {
            "status": "ok",
            "precision": precision,
            "backend": stats.get("backend", backend),
            "reduction": reduction,
            "cold_s": float(cold_s),
            "warm_cached_s": warm_cached_s,
            "warm_fresh_s": float(fresh_s),
            "stages": {
                "hamiltonian_build_s": float(h_build_s),
                "lead_modes_s": float(lead_modes_s) if lead_modes_s is not None else None,
                "reduction_factorization_s": float(reduction_fact_s),
                "solve_s": warm_cached_s,
                "transfer_s": transfer_s,
            },
            "output_bytes": out_bytes,
            "cpu_rss_bytes": _cpu_rss_bytes(),
            "py_peak_bytes": int(py_peak_bytes),
            "gpu_mem": gpu_mem,
            "stats": stats,
        }
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        if prev_backend is None:
            os.environ.pop("KWANTGPU_BACKEND", None)
        else:
            os.environ["KWANTGPU_BACKEND"] = prev_backend


def _run_size_scaling(
    sizes: list[int],
    *,
    dims: tuple[int, ...] = (1, 2, 3),
    points: int,
    backend: str,
    cpu_workers: int,
    repeats: int,
    max_cpu_sites: int,
    fp64_only=False,
    skip_sizes=None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dim in dims:
        stopped_reason: str | None = None
        for target in sizes:
            if skip_sizes and (dim, target) in skip_sizes:
                rows.append(dict(skip_sizes[dim, target]))
                continue
            if stopped_reason is not None:
                rows.append(
                    {
                        "dim": dim,
                        "target_sites": int(target),
                        "status": "skipped_after_oom",
                        "note": stopped_reason,
                    }
                )
                continue

            print(f"[size-scaling] dim={dim}D target_sites={target} ...", flush=True)
            try:
                t_b0 = time.perf_counter()
                system, spec, geom = _build_scaling_system(dim, target, points)
                build_s = time.perf_counter() - t_b0
            except Exception as exc:
                if _is_oom_error(exc):
                    stopped_reason = f"OOM during build at {target} sites: {exc}"
                rows.append(
                    {
                        "dim": dim,
                        "target_sites": int(target),
                        "status": "oom" if _is_oom_error(exc) else "error",
                        "note": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue

            actual_sites = int(spec["sites"])
            orbitals = int(spec["orbitals"])
            width = int(geom.get("width", geom.get("width_y", 1)))
            row: dict[str, Any] = {
                "dim": dim,
                "device": spec["name"],
                "target_sites": int(target),
                "actual_sites": actual_sites,
                "orbitals": orbitals,
                "norb": int(spec["norb"]),
                "width": width,
                "length": int(geom.get("length", actual_sites)),
                "points": int(points),
                "system_build_s": float(build_s),
                "status": "ok",
                "cpu_single_s": None,
                "cpu_multicore_s": None,
                "cpu_workers": int(cpu_workers),
                "fp64": None,
                "fp32": None,
            }

            # CPU Kwant reference (guarded by max_cpu_sites).
            if actual_sites <= max_cpu_sites:
                try:
                    c1, cmc = _run_cpu_kwant(dim, target, system, spec, cpu_workers)
                    row["cpu_single_s"] = c1
                    row["cpu_multicore_s"] = cmc
                except Exception as exc:
                    row["cpu_note"] = f"{type(exc).__name__}: {exc}"
            else:
                row["cpu_note"] = f"skipped (> max_cpu_sites={max_cpu_sites})"

            # Scan FP64 and FP32.
            for prec, key in (("float64", "fp64"), ("float32", "fp32")):
                if fp64_only and prec == "float32":
                    continue
                try:
                    res = _measure_scan_stages(
                        system, spec, precision=prec, backend=backend, repeats=repeats
                    )
                    row[key] = res
                except Exception as exc:
                    is_oom = _is_oom_error(exc)
                    row[key] = {
                        "status": "oom" if is_oom else "error",
                        "note": f"{type(exc).__name__}: {exc}",
                    }
                    if is_oom:
                        stopped_reason = f"OOM during {prec} at {actual_sites} sites: {exc}"

            if row["fp64"] and row["fp64"].get("status") == "ok":
                c1_str = f"{row['cpu_single_s']:.3f}s" if row["cpu_single_s"] is not None else "skip"
                print(
                    f"  sites={actual_sites} orbs={orbitals} red={row['fp64']['reduction']} "
                    f"cpu={c1_str} fp64={row['fp64']['warm_cached_s']*1e3:.2f}ms "
                    f"fp32={(row['fp32']['warm_cached_s']*1e3 if row['fp32'] and row['fp32'].get('status')=='ok' else -1):.2f}ms",
                    flush=True,
                )
            rows.append(row)
            del system
            gc.collect()
    return rows


# ---------------------------------------------------------------------------
# Batch-size sweep via Scan.batch_devices
# ---------------------------------------------------------------------------

def _make_strip_system(width: int, length: int):
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(length) for y in range(width))] = 4.0
    syst[lat.neighbors()] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = 4.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _build_batch_target(name: str, compact: bool) -> dict[str, Any]:
    """Build one of ``majorana_1d``, ``strip_16x64``, ``rashba12``, ``hall24``."""
    if name == "majorana_1d":
        n_sites = 40 if compact else 100
        # Share the large wire's background, zero-bias point and all-site shifts.
        from .batch_large import DEVICE_CONFIG
        sys, spec = build_majorana_1d(size="large", n=n_sites)
        mid = len(spec["params"]) // 2
        return {
            "name": name,
            "system": sys,
            "energy": float(spec["energies"][mid]),
            "params": spec["params"][mid],
            "sites": None,
            "delta_width": n_sites,
            "matrix_term": TAU_Z,
            "check_hermiticity": False,
            "affine": False,
            "compile": True,
            "sigma": DEVICE_CONFIG[name]["disorder"],
        }
    if name == "strip_16x64":
        w, L = (8, 16) if compact else (16, 64)
        sys = _make_strip_system(w, L)
        return {
            "name": name,
            "system": sys,
            "energy": 1.5,
            "params": {},
            "sites": None,
            "delta_width": len(sys.sites),
            "matrix_term": None,
            "check_hermiticity": True,
            "affine": True,
            "compile": False,
            "sigma": 0.4,
        }
    if name == "rashba12":
        if not compact:
            try:
                import standard_models as sm

                sys = sm.rashba_system(12)
                return {
                    "name": name,
                    "system": sys,
                    "energy": -2.4,
                    "params": {"alpha": 0.5, "vg": 1.5},
                    "sites": None,
                    "delta_width": len(sys.sites),
                    "matrix_term": None,
                    "check_hermiticity": True,
                    "affine": False,
                    "compile": True,
                    "sigma": 0.4,
                }
            except Exception:
                pass
        sys, spec = build_rashba_spin(size="small" if compact else "medium", points=1)
        return {
            "name": name,
            "system": sys,
            "energy": float(spec["energies"][0]),
            "params": spec["params"][0],
            "sites": None,
            "delta_width": len(sys.sites),
            "matrix_term": None,
            "check_hermiticity": True,
            "affine": False,
            "compile": True,
            "sigma": 0.4,
        }
    if name == "hall24":
        if not compact:
            try:
                import standard_models as sm

                sys = sm.hall_system(24)
                return {
                    "name": name,
                    "system": sys,
                    "energy": float(sm.energy("hall", 24)),
                    "params": {"phi": 0.055},
                    "sites": None,
                    "delta_width": len(sys.sites),
                    "matrix_term": None,
                    "check_hermiticity": True,
                    "affine": False,
                    "compile": True,
                    "sigma": 0.35,
                }
            except Exception:
                pass
        sys, spec = build_hall6(size="small" if compact else "medium", points=1)
        return {
            "name": name,
            "system": sys,
            "energy": float(spec["energies"][0]),
            "params": spec["params"][0],
            "sites": None,
            "delta_width": len(sys.sites),
            "matrix_term": None,
            "check_hermiticity": True,
            "affine": False,
            "compile": True,
            "sigma": 0.35,
        }
    raise KeyError(f"Unknown batch target {name!r}")


def _run_batch_scaling(
    batches: list[int],
    *,
    targets: tuple[str, ...] = ("majorana_1d", "strip_16x64", "rashba12", "hall24"),
    backend: str,
    cpu_workers: int,
    repeats: int,
    compact: bool = False,
    stock_per_target=None,
    probe_batch=None,
    fp64_only=False,
) -> list[dict[str, Any]]:
    import kwantgpu as kg

    use_cuda = backend == "cuda"
    rng = np.random.default_rng(20261219)
    rows: list[dict[str, Any]] = []

    prev_backend = os.environ.get("KWANTGPU_BACKEND")
    os.environ["KWANTGPU_BACKEND"] = backend
    try:
        for tname in targets:
            cfg = _build_batch_target(tname, compact=compact)
            sys_obj = cfg["system"]
            n_sites = len(sys_obj.sites)

            # Time baseline single-device stock Kwant (used for speedup estimate).
            if stock_per_target is not None:
                stock_per_dev_s = stock_per_target[tname]
            else:
                t0 = time.perf_counter()
                for _ in range(2):
                    _ = kwant.smatrix(
                        sys_obj,
                        cfg["energy"],
                        params=cfg["params"],
                        check_hermiticity=cfg["check_hermiticity"],
                    )
                stock_per_dev_s = (time.perf_counter() - t0) / 2.0
            eff_mc_per_dev_s = stock_per_dev_s / max(1, cpu_workers) if cpu_workers > 1 else stock_per_dev_s

            out_modes = ("cupy", "numpy") if use_cuda else ("numpy",)
            for prec in ("float64", "float32"):
                if fp64_only and prec == "float32":
                    # Preserve the v1 RNG sequence for the next target.
                    for b in batches:
                        rng.standard_normal((int(b), cfg["delta_width"]))
                    continue
                scan = kg.Scan(
                    sys_obj,
                    affine=cfg["affine"],
                    compile=cfg["compile"],
                    check_hermiticity=cfg["check_hermiticity"],
                    precision=prec,
                )
                stopped_reason: str | None = None
                for b in batches:
                    if stopped_reason is not None:
                        rows.append(
                            {
                                "target": tname,
                                "sites": n_sites,
                                "precision": prec,
                                "batch": int(b),
                                "out_mode": "—",
                                "status": "skipped_after_oom",
                                "note": stopped_reason,
                            }
                        )
                        continue

                    try:
                        deltas_np = cfg["sigma"] * rng.standard_normal((int(b), cfg["delta_width"]))
                    except MemoryError as exc:
                        stopped_reason = f"CPU OOM allocating deltas for B={b}: {exc}"
                        rows.append(
                            {
                                "target": tname,
                                "sites": n_sites,
                                "precision": prec,
                                "batch": int(b),
                                "out_mode": "—",
                                "status": "oom",
                                "note": stopped_reason,
                            }
                        )
                        continue

                    for out_mode in out_modes:
                        try:
                            deltas_in = deltas_np
                            if out_mode == "cupy":
                                import cupy as cp

                                deltas_in = cp.asarray(deltas_np)

                            _reset_gpu_pool(use_cuda)
                            # Warmup.
                            _ = scan.batch_devices(
                                cfg["energy"],
                                params=cfg["params"],
                                onsite_deltas=deltas_in,
                                sites=cfg["sites"],
                                matrix_term=cfg["matrix_term"],
                                out=out_mode,
                                check_hermiticity=cfg["check_hermiticity"],
                            )
                            _sync_cuda(use_cuda)

                            times = []
                            for _ in range(max(1, repeats)):
                                _sync_cuda(use_cuda)
                                t0 = time.perf_counter()
                                values = scan.batch_devices(
                                    cfg["energy"],
                                    params=cfg["params"],
                                    onsite_deltas=deltas_in,
                                    sites=cfg["sites"],
                                    matrix_term=cfg["matrix_term"],
                                    out=out_mode,
                                    check_hermiticity=cfg["check_hermiticity"],
                                )
                                _sync_cuda(use_cuda)
                                times.append(time.perf_counter() - t0)

                            med_s = float(np.median(times))
                            dev_per_s = float(b) / med_s if med_s > 0 else float("inf")
                            gpu_mem = _gpu_mem_info(use_cuda)
                            row = {
                                "target": tname,
                                "sites": n_sites,
                                "precision": prec,
                                "backend": scan.stats.get("backend", backend),
                                "batch": int(b),
                                "out_mode": out_mode,
                                "status": "ok",
                                "latency_ms": med_s * 1e3,
                                "devices_per_s": dev_per_s,
                                "stock_1core_s_per_dev": stock_per_dev_s,
                                "speedup_vs_1core": dev_per_s * stock_per_dev_s,
                                "speedup_vs_multicore": dev_per_s * eff_mc_per_dev_s,
                                "cpu_workers": int(cpu_workers),
                                "cpu_rss_bytes": _cpu_rss_bytes(),
                                "gpu_mem": gpu_mem,
                                "stats": dict(scan.stats),
                            }
                            if probe_batch is not None and out_mode == "cupy":
                                row["stock_probe"] = probe_batch(cfg, deltas_np, values.get())
                            rows.append(row)
                            print(
                                f"[batch:{tname}] {prec} B={b:4d} out={out_mode:5s} "
                                f"lat={med_s*1e3:7.2f}ms thru={dev_per_s:9.1f} dev/s "
                                f"spd1={row['speedup_vs_1core']:.1f}x",
                                flush=True,
                            )
                        except Exception as exc:
                            is_oom = _is_oom_error(exc)
                            rows.append(
                                {
                                    "target": tname,
                                    "sites": n_sites,
                                    "precision": prec,
                                    "batch": int(b),
                                    "out_mode": out_mode,
                                    "status": "oom" if is_oom else "error",
                                    "note": f"{type(exc).__name__}: {exc}",
                                }
                            )
                            if is_oom:
                                stopped_reason = f"OOM at B={b} ({prec}, out={out_mode}): {exc}"
                                break
                    del deltas_np
                    gc.collect()
    finally:
        if prev_backend is None:
            os.environ.pop("KWANTGPU_BACKEND", None)
        else:
            os.environ["KWANTGPU_BACKEND"] = prev_backend
    return rows


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

def _write_size_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "dim",
        "device",
        "target_sites",
        "actual_sites",
        "orbitals",
        "width",
        "status",
        "cpu_single_s",
        "cpu_multicore_s",
        "fp64_reduction",
        "fp64_cold_s",
        "fp64_warm_s",
        "fp64_h_build_s",
        "fp64_lead_modes_s",
        "fp64_fact_s",
        "fp64_cpu_rss_mb",
        "fp64_gpu_vram_mb",
        "fp32_warm_s",
        "fp32_gpu_vram_mb",
        "note",
    ]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            f64 = r.get("fp64") or {}
            f32 = r.get("fp32") or {}
            st64 = f64.get("stages") or {}
            gm64 = f64.get("gpu_mem") or {}
            gm32 = f32.get("gpu_mem") or {}
            w.writerow(
                {
                    "dim": r.get("dim"),
                    "device": r.get("device"),
                    "target_sites": r.get("target_sites"),
                    "actual_sites": r.get("actual_sites"),
                    "orbitals": r.get("orbitals"),
                    "width": r.get("width"),
                    "status": r.get("status"),
                    "cpu_single_s": r.get("cpu_single_s"),
                    "cpu_multicore_s": r.get("cpu_multicore_s"),
                    "fp64_reduction": f64.get("reduction"),
                    "fp64_cold_s": f64.get("cold_s"),
                    "fp64_warm_s": f64.get("warm_cached_s"),
                    "fp64_h_build_s": st64.get("hamiltonian_build_s"),
                    "fp64_lead_modes_s": st64.get("lead_modes_s"),
                    "fp64_fact_s": st64.get("reduction_factorization_s"),
                    "fp64_cpu_rss_mb": (f64.get("cpu_rss_bytes") / (1024 ** 2)) if f64.get("cpu_rss_bytes") else None,
                    "fp64_gpu_vram_mb": (gm64.get("vram_used_bytes") / (1024 ** 2)) if gm64.get("vram_used_bytes") else None,
                    "fp32_warm_s": f32.get("warm_cached_s"),
                    "fp32_gpu_vram_mb": (gm32.get("vram_used_bytes") / (1024 ** 2)) if gm32.get("vram_used_bytes") else None,
                    "note": r.get("note") or r.get("cpu_note") or "",
                }
            )


def _write_batch_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "target",
        "sites",
        "precision",
        "backend",
        "batch",
        "out_mode",
        "status",
        "latency_ms",
        "devices_per_s",
        "stock_1core_s_per_dev",
        "speedup_vs_1core",
        "speedup_vs_multicore",
        "cpu_rss_mb",
        "gpu_vram_mb",
        "note",
    ]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            gm = r.get("gpu_mem") or {}
            w.writerow(
                {
                    "target": r.get("target"),
                    "sites": r.get("sites"),
                    "precision": r.get("precision"),
                    "backend": r.get("backend"),
                    "batch": r.get("batch"),
                    "out_mode": r.get("out_mode"),
                    "status": r.get("status"),
                    "latency_ms": r.get("latency_ms"),
                    "devices_per_s": r.get("devices_per_s"),
                    "stock_1core_s_per_dev": r.get("stock_1core_s_per_dev"),
                    "speedup_vs_1core": r.get("speedup_vs_1core"),
                    "speedup_vs_multicore": r.get("speedup_vs_multicore"),
                    "cpu_rss_mb": (r.get("cpu_rss_bytes") / (1024 ** 2)) if r.get("cpu_rss_bytes") else None,
                    "gpu_vram_mb": (gm.get("vram_used_bytes") / (1024 ** 2)) if gm.get("vram_used_bytes") else None,
                    "note": r.get("note") or "",
                }
            )


def _format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# KwantGPU System-Size & Batch-Size Scaling Summary\n",
        f"- Backend: `{report['config']['backend']}` | Points/size: `{report['config']['points']}`\n",
        "## System-Size Scaling (1D / 2D / 3D)\n",
        "| Dim | Device | Sites | Orbs | Width | Method | CPU 1c (s) | FP64 Warm (ms) | FP32 Warm (ms) | RSS (MB) | VRAM (MB) | Status |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in report["size_scaling"]:
        if r.get("status") != "ok":
            lines.append(
                f"| {r['dim']}D | — | {r['target_sites']} | — | — | — | — | — | — | — | — | {r['status']} ({r.get('note','')}) |"
            )
            continue
        f64 = r.get("fp64") or {}
        f32 = r.get("fp32") or {}
        cpu_s = f"{r['cpu_single_s']:.3f}" if r.get("cpu_single_s") is not None else "skip"
        w64 = f"{f64['warm_cached_s']*1e3:.2f}" if f64.get("status") == "ok" else f64.get("status", "—")
        w32 = f"{f32['warm_cached_s']*1e3:.2f}" if f32.get("status") == "ok" else f32.get("status", "—")
        rss = f"{f64['cpu_rss_bytes']/(1024**2):.1f}" if f64.get("cpu_rss_bytes") else "—"
        gm = f64.get("gpu_mem") or {}
        vram = f"{gm['vram_used_bytes']/(1024**2):.1f}" if gm.get("vram_used_bytes") else "—"
        lines.append(
            f"| {r['dim']}D | {r['device']} | {r['actual_sites']} | {r['orbitals']} | {r['width']} "
            f"| {f64.get('reduction','—')} | {cpu_s} | {w64} | {w32} | {rss} | {vram} | ok |"
        )

    lines.extend(
        [
            "\n## Batch-Size Scaling (`Scan.batch_devices`)\n",
            "| Target | Sites | Precision | Batch | Out | Latency (ms) | Dev/s | Speedup vs 1c | VRAM (MB) | Status |",
            "|---|---:|---|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for r in report["batch_scaling"]:
        if r.get("status") != "ok":
            lines.append(
                f"| {r['target']} | {r.get('sites','—')} | {r['precision']} | {r['batch']} | {r.get('out_mode','—')} "
                f"| — | — | — | — | {r['status']} |"
            )
            continue
        gm = r.get("gpu_mem") or {}
        vram = f"{gm['vram_used_bytes']/(1024**2):.1f}" if gm.get("vram_used_bytes") else "—"
        lines.append(
            f"| {r['target']} | {r['sites']} | {r['precision']} | {r['batch']} | {r['out_mode']} "
            f"| {r['latency_ms']:.2f} | {r['devices_per_s']:.1f} | {r['speedup_vs_1core']:.1f}x | {vram} | ok |"
        )
    return "\n".join(lines) + "\n"


def run_scaling(
    *,
    sizes: list[int],
    batches: list[int],
    backend: str = "auto",
    cpu_workers: int = 0,
    points: int = 8,
    repeats: int = 3,
    max_cpu_sites: int = 10000,
    compact_batch: bool = False,
    stock_per_target=None,
    probe_batch=None,
    fp64_only=False,
    skip_sizes=None,
    out_dir: str | Path = "results/paper-scaling",
) -> dict[str, Any]:
    import kwantgpu as kg

    eff_backend = ("cuda" if kg.cuda_available() else "cpu") if backend == "auto" else backend
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    meta = _collect_metadata()

    size_rows = _run_size_scaling(
        sizes,
        points=points,
        backend=eff_backend,
        cpu_workers=cpu_workers,
        repeats=repeats,
        max_cpu_sites=max_cpu_sites, fp64_only=fp64_only, skip_sizes=skip_sizes,
    )
    batch_rows = _run_batch_scaling(
        batches,
        backend=eff_backend,
        cpu_workers=cpu_workers,
        repeats=repeats,
        compact=compact_batch,
        stock_per_target=stock_per_target, fp64_only=fp64_only, probe_batch=probe_batch,
    )

    report = {
        "metadata": meta,
        "config": {
            "sizes": [int(s) for s in sizes],
            "batches": [int(b) for b in batches],
            "backend": eff_backend,
            "cpu_workers": int(cpu_workers),
            "points": int(points),
            "repeats": int(repeats),
            "max_cpu_sites": int(max_cpu_sites),
            "compact_batch": bool(compact_batch),
        },
        "size_scaling": size_rows,
        "batch_scaling": batch_rows,
    }
    (out_path / "scaling.json").write_text(json.dumps(report, indent=2))
    _write_size_csv(size_rows, out_path / "scaling_size.csv")
    _write_batch_csv(batch_rows, out_path / "scaling_batch.csv")
    (out_path / "scaling_summary.md").write_text(_format_markdown(report))
    print(f"Saved scaling results to {out_path}/{{scaling.json,scaling_size.csv,scaling_batch.csv,scaling_summary.md}}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="System-size and batch-size scaling benchmarks.")
    parser.add_argument("--sizes", nargs="+", type=int, default=[100, 300, 1000, 3000, 10000, 30000, 100000])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32, 128, 512, 2048, 8192])
    parser.add_argument("--backend", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--cpu-workers", type=int, default=0)
    parser.add_argument("--points", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-cpu-sites", type=int, default=10000)
    parser.add_argument("--compact-batch", action="store_true", help="Use smaller geometries for batch targets (smoke tests).")
    parser.add_argument("--out", default="results/paper-scaling")
    args = parser.parse_args(argv)

    run_scaling(
        sizes=args.sizes,
        batches=args.batches,
        backend=args.backend,
        cpu_workers=args.cpu_workers,
        points=args.points,
        repeats=args.repeats,
        max_cpu_sites=args.max_cpu_sites,
        compact_batch=args.compact_batch,
        out_dir=args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
