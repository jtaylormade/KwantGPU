"""Benchmark Scan.batch_devices (FP64 & FP32) across all 9 large paper devices.

For each device:
  - Uses the large preset at its midpoint (energy, params) with lead_groups == 1.
  - Generates onsite disorder deltas of shape (B, N_sites) via NumPy (avoids
    libcurand dependency) and applies matrix_term=TAU_Z for the 3 BdG 4-orbital
    devices (majorana_1d, planar_jj, majorana_3d).
  - Compares warm GPU throughput (out="cupy" and out="numpy") against serial
    stock CPU Kwant 1.5 on n_check distinct disordered devices.
  - Saves results.json, results.csv, and summary.md (never .npz files).

Example usage (on m2connect):
    ./run.sh -m benchmarks.batch_large --out results/batch-large-a6000
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import kwant
import numpy as np

import kwantgpu as kg
from _kwantgpu.surface import TransmissionBatch
from .devices import DEVICES, TAU_Z, build_device, smatrix_transmission_matrix
from .runner import _collect_metadata

# Device order matches benchmarks/devices.py. Batch sizes stay comfortably
# inside the 48 GiB RTX A6000 VRAM budget for the large preset.
DEVICE_CONFIG: dict[str, dict[str, Any]] = {
    "qpc":         dict(batch=256, disorder=0.15, bdg=False),
    "rtd":         dict(batch=512, disorder=0.15, bdg=False),
    "ab_ring":     dict(batch=512, disorder=0.15, bdg=False),
    "graphene":    dict(batch=512, disorder=0.10, bdg=False),
    "hall6":       dict(batch=128, disorder=0.15, bdg=False),
    "rashba_spin": dict(batch=256, disorder=0.15, bdg=False),
    "majorana_1d": dict(batch=512, disorder=0.50, bdg=True),
    "planar_jj":   dict(batch=128, disorder=0.10, bdg=True),
    "majorana_3d": dict(batch=64,  disorder=0.10, bdg=True),
}


def _sync_cuda() -> None:
    import cupy as cp

    cp.cuda.Stream.null.synchronize()


def _free_cuda_pool() -> None:
    import cupy as cp

    cp.cuda.Stream.null.synchronize()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def _build_perturbed_ref(
    fsys: kwant.builder.FiniteSystem,
    p0: dict[str, Any],
    delta_row: np.ndarray,
    mat_term: np.ndarray | None,
) -> kwant.builder.FiniteSystem:
    """Build an exact stock Kwant FiniteSystem with per-site onsite delta added.

    Evaluates the scattering region at fixed p0 into a fresh kwant.Builder,
    adds delta_row[i] * (mat_term or I_norb) to site i, and attaches the exact
    finalized InfiniteSystem leads and interface mappings from fsys.
    """
    b = kwant.Builder()
    sites = fsys.sites
    for i, s in enumerate(sites):
        h_ii = fsys.hamiltonian(i, i, params=p0)
        if np.ndim(h_ii) == 0:
            val = h_ii + float(delta_row[i])
        else:
            mat = np.eye(h_ii.shape[0], dtype=h_ii.dtype) if mat_term is None else mat_term
            val = h_ii + float(delta_row[i]) * mat
        b[s] = val
    for i, j in fsys.graph:
        if i < j:
            b[sites[i], sites[j]] = fsys.hamiltonian(i, j, params=p0)

    ref = b.finalized()
    rmap = {s: idx for idx, s in enumerate(ref.sites)}
    ref.leads = list(fsys.leads)
    ref.lead_interfaces = [
        np.array([rmap[sites[i]] for i in iface], dtype=int)
        for iface in fsys.lead_interfaces
    ]
    ref.lead_paddings = [
        np.array([rmap[sites[i]] for i in pad], dtype=int)
        for pad in fsys.lead_paddings
    ]
    return ref


def _describe_layout(scan: kg.Scan, p0: dict[str, Any], prec: str) -> str:
    plan = scan._prepare_chain(p0)
    tb = TransmissionBatch(plan, cuda=True, precision=prec)
    b = tb.basis
    if isinstance(b, tuple) and isinstance(b[0], str):
        return b[0]
    if isinstance(b, tuple):
        return f"diag_packed({len(b)})"
    if b.ndim == 2:
        return f"diag_1d({b.shape[0]})"
    return f"dense({b.shape[0]})"


def _error_metrics(
    got: np.ndarray, ref: np.ndarray, check_hermiticity: bool
) -> dict[str, Any]:
    a = np.asarray(got, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    n_nonfinite = int(np.count_nonzero(~np.isfinite(a)))
    diff = np.abs(a - r)
    finite_diff = diff[np.isfinite(diff)]
    if finite_diff.size == 0:
        max_abs = float("inf")
        mean_abs = float("inf")
        p99_abs = float("inf")
    else:
        max_abs = float(np.max(finite_diff))
        mean_abs = float(np.mean(finite_diff))
        p99_abs = float(np.percentile(finite_diff, 99))

    unitarity_max: float | None = None
    if check_hermiticity and a.ndim == 3 and a.shape[-1] == a.shape[-2]:
        diag = np.diagonal(a, axis1=-2, axis2=-1)
        row_off = np.sum(a, axis=-1) - diag
        col_off = np.sum(a, axis=-2) - diag
        res = np.maximum(np.abs(row_off - diag), np.abs(col_off - diag))
        finite_res = res[np.isfinite(res)]
        unitarity_max = float(np.max(finite_res)) if finite_res.size else float("inf")

    return {
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "p99_abs": p99_abs,
        "n_nonfinite": n_nonfinite,
        "unitarity_max": unitarity_max,
    }


def _time_gpu_call(fn, *, repeats: int, warmup: int = 2) -> tuple[Any, dict[str, float]]:
    out = None
    for _ in range(warmup):
        out = fn()
        _sync_cuda()
    samples_ms: list[float] = []
    for _ in range(repeats):
        _sync_cuda()
        t0 = time.perf_counter()
        out = fn()
        _sync_cuda()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(samples_ms, dtype=float)
    return out, {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "samples_ms": [round(float(x), 4) for x in arr],
    }


def _bench_device(
    name: str,
    *,
    batch_override: int | None,
    n_check: int,
    repeats: int,
    seed: int,
    reference=None,
    fp64_only=False,
) -> dict[str, Any]:
    import cupy as cp

    cfg = DEVICE_CONFIG[name]
    b_size = int(cfg["batch"] if batch_override is None else batch_override)
    disorder = float(cfg["disorder"])
    is_bdg = bool(cfg["bdg"])
    mat_term = TAU_Z if is_bdg else None

    fsys, spec = build_device(name, size="large")
    mid = len(spec["params"]) // 2
    e0 = float(spec["energies"][mid])
    p0 = dict(spec["params"][mid])
    check_h = bool(spec["check_hermiticity"])
    n_sites = int(spec["sites"])
    n_orbs = int(spec["orbitals"])
    norb = int(spec["norb"])
    n_leads = int(spec["n_leads"])

    rng = np.random.default_rng(seed + sum(ord(c) for c in name) * 131)
    deltas_np64 = disorder * rng.standard_normal((b_size, n_sites))
    deltas_np32 = None if fp64_only else deltas_np64.astype(np.float32)
    deltas_cp64 = cp.asarray(deltas_np64)
    deltas_cp32 = None if fp64_only else cp.asarray(deltas_np32)

    n_chk = min(int(n_check), b_size)

    # 1. Stock serial CPU Kwant 1.5 reference & timing on n_chk distinct disordered devices.
    if reference is not None:
        ref_arr = reference["values"][:n_chk]
        stock_med_ms = reference["times"]["median_ms_per_dev"]
        stock_mean_ms = reference["times"]["mean_ms_per_dev"]
        stock_arr = [reference["times"][k+"_ms_per_dev"] for k in ("min", "max")]
    else:
        ref_mats = []
        stock_times_ms = []
        for i in range(n_chk):
            ref_sys = _build_perturbed_ref(fsys, p0, deltas_np64[i], mat_term)
            t0 = time.perf_counter()
            sm = kwant.smatrix(
                ref_sys,
                e0,
                params=p0,
                in_leads=spec["in_leads"],
                out_leads=spec["out_leads"],
                check_hermiticity=check_h,
            )
            t_mat = smatrix_transmission_matrix(sm)
            stock_times_ms.append((time.perf_counter() - t0) * 1000.0)
            ref_mats.append(t_mat)
        ref_arr = np.stack(ref_mats, axis=0)
        stock_arr = np.asarray(stock_times_ms, dtype=float)
        stock_med_ms = float(np.median(stock_arr))
        stock_mean_ms = float(np.mean(stock_arr))
    stock_batch_med_s = stock_med_ms * b_size / 1000.0
    stock_batch_mean_s = stock_mean_ms * b_size / 1000.0

    # Also record transmission variance across checked devices to confirm disorder is active.
    t_spread = float(np.std(ref_arr, axis=0).max())

    # 2. GPU FP64 (auto_fp64 -> 'mixed' Ozaki on low-FP64 GPUs, native 'float64' on datacenter GPUs) & FP32 benchmarks.
    from _kwantgpu.precision import normalize_precision
    fp64_exec = normalize_precision("auto_fp64")
    prec_results: dict[str, dict[str, Any]] = {}
    for label, prec, d_cp, d_np in (
        ("float64", fp64_exec, deltas_cp64, deltas_np64),
        ("float32", "float32", deltas_cp32, deltas_np32),
    ):
        if fp64_only and prec == "float32":
            continue
        scan = kg.Scan(
            fsys, compile=True, check_hermiticity=check_h, precision=prec
        )
        layout = _describe_layout(scan, p0, prec)

        # Warm and time out="cupy" (device-resident input & output).
        out_cp, t_cp = _time_gpu_call(
            lambda: scan.batch_devices(
                e0,
                params=p0,
                onsite_deltas=d_cp,
                matrix_term=mat_term,
                out="cupy",
                precision=prec,
            ),
            repeats=repeats,
        )
        stats_cp = dict(scan.stats)
        out_cp_host = cp.asnumpy(out_cp)

        # Warm and time out="numpy" (host input -> GPU -> host output).
        out_np, t_np = _time_gpu_call(
            lambda: scan.batch_devices(
                e0,
                params=p0,
                onsite_deltas=d_np,
                matrix_term=mat_term,
                out="numpy",
                precision=prec,
            ),
            repeats=repeats,
        )
        cupy_vs_numpy = float(np.max(np.abs(out_cp_host - out_np)))

        err = _error_metrics(out_cp_host[:n_chk], ref_arr, check_h)
        err_full_fin = int(np.count_nonzero(~np.isfinite(out_cp_host)))

        dev_per_s_cp = b_size / (t_cp["median_ms"] / 1000.0)
        dev_per_s_np = b_size / (t_np["median_ms"] / 1000.0)
        speedup_cp = stock_batch_med_s / (t_cp["median_ms"] / 1000.0)
        speedup_np = stock_batch_med_s / (t_np["median_ms"] / 1000.0)

        prec_results[label] = {
            "effective_precision": prec,
            "layout": layout,
            "cupy": {
                **t_cp,
                "devices_per_s": dev_per_s_cp,
                "speedup_vs_stock": speedup_cp,
            },
            "numpy": {
                **t_np,
                "devices_per_s": dev_per_s_np,
                "speedup_vs_stock": speedup_np,
            },
            "cupy_vs_numpy_max_diff": cupy_vs_numpy,
            "accuracy_check": err,
            "full_batch_nonfinite": err_full_fin,
            "stats": {
                "algorithm": stats_cp.get("algorithm") or stats_cp.get("reduction"),
                "chunk_bytes": stats_cp.get("chunk_bytes"),
                "retries": stats_cp.get("order_retries", stats_cp.get("fallbacks", 0)),
                "backend": stats_cp.get("backend"),
                "lead_groups": stats_cp.get("lead_groups"),
                "lead_fallbacks": stats_cp.get("lead_fallbacks"),
                "chunk_samples": stats_cp.get("chunk_samples"),
                "delta_mode": stats_cp.get("delta_mode"),
                "hermitian_shortcut": stats_cp.get("hermitian_shortcut"),
                "n_sec": int(out_cp_host.shape[-1]),
            },
        }
        if reference is not None and label == "float64":
            reference["selected"] = out_cp_host
        del out_cp, out_cp_host, out_np, scan
        _free_cuda_pool()
        gc.collect()

    fp32_vs_fp64_cp = None if fp64_only else (
        prec_results["float64"]["cupy"]["median_ms"]
        / prec_results["float32"]["cupy"]["median_ms"]
    )
    fp32_vs_fp64_np = None if fp64_only else (
        prec_results["float64"]["numpy"]["median_ms"]
        / prec_results["float32"]["numpy"]["median_ms"]
    )

    record = {
        "device": name,
        "size": "large",
        "sites": n_sites,
        "orbitals": n_orbs,
        "norb": norb,
        "n_leads": n_leads,
        "n_sec": prec_results["float64"]["stats"]["n_sec"],
        "batch_size": b_size,
        "energy": e0,
        "params": p0,
        "check_hermiticity": check_h,
        "disorder_amp": disorder,
        "matrix_term": "TAU_Z" if is_bdg else "identity",
        "disorder_t_std_max": t_spread,
        "n_check": n_chk,
        "repeats": repeats,
        "stock_kwant": {
            "median_ms_per_dev": stock_med_ms,
            "mean_ms_per_dev": stock_mean_ms,
            "min_ms_per_dev": float(np.min(stock_arr)),
            "max_ms_per_dev": float(np.max(stock_arr)),
            "full_batch_median_s": stock_batch_med_s,
            "full_batch_mean_s": stock_batch_mean_s,
        },
        "float64": prec_results["float64"],
        "float32": prec_results.get("float32"),
        "fp32_vs_fp64_speedup_cupy": fp32_vs_fp64_cp,
        "fp32_vs_fp64_speedup_numpy": fp32_vs_fp64_np,
    }

    del deltas_cp64, deltas_cp32, deltas_np64, deltas_np32, fsys
    _free_cuda_pool()
    gc.collect()
    return record


def _fmt_sci(v: float | None) -> str:
    if v is None:
        return "—"
    if not math.isfinite(v):
        return str(v)
    return f"{v:.2e}"


def _write_markdown(records: list[dict[str, Any]], meta: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# `Scan.batch_devices` Benchmark — 9 `large`-Preset Devices (RTX A6000)",
        "",
        f"- **GPU**: {meta.get('gpu_name')} ({meta.get('gpu_vram_gb')} GiB VRAM, CC {meta.get('gpu_cc')})",
        f"- **Host**: {meta.get('hostname')} | CPU: {meta.get('cpu_model')} ({meta.get('cpu_cores')} cores)",
        f"- **Stack**: Python {meta.get('python')}, NumPy {meta.get('numpy')}, SciPy {meta.get('scipy')}, CuPy {meta.get('cupy')}, Kwant {meta.get('kwant')}",
        f"- **Timestamp (UTC)**: {meta.get('timestamp_utc')}",
        "- **Setup**: midpoint `(energy, params)`, `lead_groups == 1`, Gaussian onsite disorder `(B, N_sites)` (`matrix_term=TAU_Z` for BdG 4-orbital devices `majorana_1d`, `planar_jj`, `majorana_3d`). Warm median of `repeats` runs after 2 warmups. `out=\"cupy\"` uses GPU-resident inputs & outputs; `out=\"numpy\"` includes host↔device transfer. Accuracy checked against freshly built stock Kwant 1.5 systems on `n_check` disordered devices.",
        "",
        "| Device | Sites/Orbs | `B` | Layout | Stock Kwant (ms/dev) | Stock Full Batch (s) | FP64 `cupy` (ms) | FP64 dev/s | FP64 Speedup | FP64 max \\|ΔT\\| | FP32 `cupy` (ms) | FP32 dev/s | FP32 Speedup | FP32/64 | FP32 max \\|ΔT\\| |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        f64 = r["float64"]
        f32 = r["float32"]
        lines.append(
            f"| `{r['device']}` "
            f"| {r['sites']}/{r['orbitals']} "
            f"| {r['batch_size']} "
            f"| `{f64['layout']}` "
            f"| {r['stock_kwant']['median_ms_per_dev']:.2f} "
            f"| {r['stock_kwant']['full_batch_median_s']:.2f} "
            f"| {f64['cupy']['median_ms']:.2f} "
            f"| {f64['cupy']['devices_per_s']:,.0f} "
            f"| {f64['cupy']['speedup_vs_stock']:,.0f}× "
            f"| {_fmt_sci(f64['accuracy_check']['max_abs'])} "
            f"| {f32['cupy']['median_ms']:.2f} "
            f"| {f32['cupy']['devices_per_s']:,.0f} "
            f"| {f32['cupy']['speedup_vs_stock']:,.0f}× "
            f"| {r['fp32_vs_fp64_speedup_cupy']:.2f}× "
            f"| {_fmt_sci(f32['accuracy_check']['max_abs'])} |"
        )

    lines.extend([
        "",
        "## `out=\"numpy\"` (Host↔GPU Round-Trip) & Detailed Accuracy",
        "",
        "| Device | `B` | FP64 `numpy` (ms) | FP64 `numpy` dev/s | FP64 `numpy` Speedup | FP64 mean \\|ΔT\\| | FP64 nonfin | FP32 `numpy` (ms) | FP32 `numpy` dev/s | FP32 `numpy` Speedup | FP32 mean \\|ΔT\\| | FP32 nonfin | Chunk (64/32) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for r in records:
        f64 = r["float64"]
        f32 = r["float32"]
        lines.append(
            f"| `{r['device']}` "
            f"| {r['batch_size']} "
            f"| {f64['numpy']['median_ms']:.2f} "
            f"| {f64['numpy']['devices_per_s']:,.0f} "
            f"| {f64['numpy']['speedup_vs_stock']:,.0f}× "
            f"| {_fmt_sci(f64['accuracy_check']['mean_abs'])} "
            f"| {f64['full_batch_nonfinite']} "
            f"| {f32['numpy']['median_ms']:.2f} "
            f"| {f32['numpy']['devices_per_s']:,.0f} "
            f"| {f32['numpy']['speedup_vs_stock']:,.0f}× "
            f"| {_fmt_sci(f32['accuracy_check']['mean_abs'])} "
            f"| {f32['full_batch_nonfinite']} "
            f"| {f64['stats']['chunk_samples']}/{f32['stats']['chunk_samples']} |"
        )
    out_path.write_text("\n".join(lines) + "\n")


def _write_csv(records: list[dict[str, Any]], out_path: Path) -> None:
    fields = [
        "device", "sites", "orbitals", "norb", "n_leads", "n_sec", "batch_size",
        "energy", "disorder_amp", "matrix_term", "layout", "check_hermiticity",
        "n_check", "stock_med_ms_per_dev", "stock_mean_ms_per_dev", "stock_full_batch_s",
        "fp64_cupy_ms", "fp64_cupy_dev_s", "fp64_cupy_speedup",
        "fp64_numpy_ms", "fp64_numpy_dev_s", "fp64_numpy_speedup",
        "fp64_max_abs", "fp64_mean_abs", "fp64_p99_abs", "fp64_nonfinite",
        "fp64_unitarity_max", "fp64_chunk", "fp64_herm_shortcut",
        "fp32_cupy_ms", "fp32_cupy_dev_s", "fp32_cupy_speedup",
        "fp32_numpy_ms", "fp32_numpy_dev_s", "fp32_numpy_speedup",
        "fp32_max_abs", "fp32_mean_abs", "fp32_p99_abs", "fp32_nonfinite",
        "fp32_unitarity_max", "fp32_chunk", "fp32_herm_shortcut",
        "fp32_vs_fp64_cupy", "fp32_vs_fp64_numpy",
        "lead_groups", "cupy_vs_numpy_diff_fp64", "cupy_vs_numpy_diff_fp32",
    ]
    with out_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in records:
            f64, f32 = r["float64"], r["float32"]
            w.writerow({
                "device": r["device"],
                "sites": r["sites"],
                "orbitals": r["orbitals"],
                "norb": r["norb"],
                "n_leads": r["n_leads"],
                "n_sec": r["n_sec"],
                "batch_size": r["batch_size"],
                "energy": r["energy"],
                "disorder_amp": r["disorder_amp"],
                "matrix_term": r["matrix_term"],
                "layout": f64["layout"],
                "check_hermiticity": r["check_hermiticity"],
                "n_check": r["n_check"],
                "stock_med_ms_per_dev": round(r["stock_kwant"]["median_ms_per_dev"], 4),
                "stock_mean_ms_per_dev": round(r["stock_kwant"]["mean_ms_per_dev"], 4),
                "stock_full_batch_s": round(r["stock_kwant"]["full_batch_median_s"], 4),
                "fp64_cupy_ms": round(f64["cupy"]["median_ms"], 4),
                "fp64_cupy_dev_s": round(f64["cupy"]["devices_per_s"], 2),
                "fp64_cupy_speedup": round(f64["cupy"]["speedup_vs_stock"], 2),
                "fp64_numpy_ms": round(f64["numpy"]["median_ms"], 4),
                "fp64_numpy_dev_s": round(f64["numpy"]["devices_per_s"], 2),
                "fp64_numpy_speedup": round(f64["numpy"]["speedup_vs_stock"], 2),
                "fp64_max_abs": f64["accuracy_check"]["max_abs"],
                "fp64_mean_abs": f64["accuracy_check"]["mean_abs"],
                "fp64_p99_abs": f64["accuracy_check"]["p99_abs"],
                "fp64_nonfinite": f64["full_batch_nonfinite"],
                "fp64_unitarity_max": f64["accuracy_check"]["unitarity_max"],
                "fp64_chunk": f64["stats"]["chunk_samples"],
                "fp64_herm_shortcut": f64["stats"]["hermitian_shortcut"],
                "fp32_cupy_ms": round(f32["cupy"]["median_ms"], 4),
                "fp32_cupy_dev_s": round(f32["cupy"]["devices_per_s"], 2),
                "fp32_cupy_speedup": round(f32["cupy"]["speedup_vs_stock"], 2),
                "fp32_numpy_ms": round(f32["numpy"]["median_ms"], 4),
                "fp32_numpy_dev_s": round(f32["numpy"]["devices_per_s"], 2),
                "fp32_numpy_speedup": round(f32["numpy"]["speedup_vs_stock"], 2),
                "fp32_max_abs": f32["accuracy_check"]["max_abs"],
                "fp32_mean_abs": f32["accuracy_check"]["mean_abs"],
                "fp32_p99_abs": f32["accuracy_check"]["p99_abs"],
                "fp32_nonfinite": f32["full_batch_nonfinite"],
                "fp32_unitarity_max": f32["accuracy_check"]["unitarity_max"],
                "fp32_chunk": f32["stats"]["chunk_samples"],
                "fp32_herm_shortcut": f32["stats"]["hermitian_shortcut"],
                "fp32_vs_fp64_cupy": round(r["fp32_vs_fp64_speedup_cupy"], 4),
                "fp32_vs_fp64_numpy": round(r["fp32_vs_fp64_speedup_numpy"], 4),
                "lead_groups": f64["stats"]["lead_groups"],
                "cupy_vs_numpy_diff_fp64": f64["cupy_vs_numpy_max_diff"],
                "cupy_vs_numpy_diff_fp32": f32["cupy_vs_numpy_max_diff"],
            })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark Scan.batch_devices across all 9 large paper devices."
    )
    parser.add_argument(
        "--devices", nargs="+", default=["all"],
        help="Device names or 'all' (default: all).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Optional uniform batch size override for all devices.",
    )
    parser.add_argument(
        "--n-check", type=int, default=8,
        help="Number of distinct disordered devices to verify against stock Kwant (default: 8).",
    )
    parser.add_argument(
        "--repeats", type=int, default=5,
        help="Number of timed warm GPU runs per mode (default: 5).",
    )
    parser.add_argument(
        "--seed", type=int, default=20261219,
        help="Base RNG seed for disorder generation.",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/batch-large-a6000"),
        help="Output directory for results.json, results.csv, summary.md.",
    )
    args = parser.parse_args(argv)

    names = list(DEVICES) if args.devices == ["all"] else list(args.devices)
    for n in names:
        if n not in DEVICE_CONFIG:
            raise ValueError(f"Unknown device {n!r}; expected one of {list(DEVICE_CONFIG)}")

    meta = _collect_metadata()
    records: list[dict[str, Any]] = []
    for name in names:
        print(f"Benchmarking {name} (large)...", flush=True)
        rec = _bench_device(
            name,
            batch_override=args.batch_size,
            n_check=args.n_check,
            repeats=args.repeats,
            seed=args.seed,
        )
        records.append(rec)
        f64, f32 = rec["float64"], rec["float32"]
        print(
            f"  B={rec['batch_size']:4d} | stock={rec['stock_kwant']['median_ms_per_dev']:6.2f} ms/dev "
            f"| FP64={f64['cupy']['median_ms']:6.2f} ms ({f64['cupy']['devices_per_s']:8,.0f} dev/s, "
            f"{f64['cupy']['speedup_vs_stock']:6,.0f}x, max|dT|={f64['accuracy_check']['max_abs']:.2e}) "
            f"| FP32={f32['cupy']['median_ms']:6.2f} ms ({f32['cupy']['devices_per_s']:8,.0f} dev/s, "
            f"{f32['cupy']['speedup_vs_stock']:6,.0f}x, {rec['fp32_vs_fp64_speedup_cupy']:.2f}x vs 64, "
            f"max|dT|={f32['accuracy_check']['max_abs']:.2e})",
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": meta, "records": records}
    (args.out / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    _write_csv(records, args.out / "results.csv")
    _write_markdown(records, meta, args.out / "summary.md")
    print(f"Wrote results to {args.out}/{{results.json,results.csv,summary.md}}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
