"""10,000+ randomized validation, S-matrix gauge check, and API audit.

Example usage
-------------
Smoke test (CPU)::

    python -m benchmarks.paper_validation --total-points 90 --backend cpu --out /tmp/val-smoke

Full paper validation (GPU)::

    python -m benchmarks.paper_validation --total-points 10000 --backend cuda \\
        --cpu-workers 4 --run-upstream-kwant --out results/paper-a100/validation
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import kwant
import numpy as np
from kwant.builder import HoppingKind

from .devices import (
    DEVICES,
    SIGMA_X,
    TAU_X,
    TAU_Z,
    build_device,
    smatrix_transmission_matrix,
)
from .runner import _collect_metadata, _sync_cuda


# ---------------------------------------------------------------------------
# Randomized parameter sampling across all 9 devices
# ---------------------------------------------------------------------------

def _sample_points_for_device(
    name: str,
    spec: dict[str, Any],
    count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Generate ``count`` randomized (energy, params) points for ``name``."""
    if count <= 0:
        return np.empty(0, dtype=float), []

    if name == "qpc":
        energies = rng.uniform(0.25, 1.50, size=count)
        vgs = rng.uniform(0.0, 2.50, size=count)
        params = [{"vg": float(v)} for v in vgs]
    elif name == "rtd":
        energies = rng.uniform(0.10, 2.20, size=count)
        vbs = rng.uniform(0.50, 3.00, size=count)
        params = [{"vb": float(v)} for v in vbs]
    elif name == "ab_ring":
        period = float(spec.get("phi_period", 0.05))
        energies = rng.uniform(0.30, 1.60, size=count)
        phis = rng.uniform(0.0, 2.5 * period, size=count)
        params = [{"phi": float(p)} for p in phis]
    elif name == "graphene":
        energies = rng.uniform(0.15, 1.20, size=count)
        gates = rng.uniform(0.0, 1.30, size=count)
        params = [{"gate": float(g)} for g in gates]
    elif name == "hall6":
        energies = rng.uniform(0.40, 1.80, size=count)
        phis = rng.uniform(0.02, 0.45, size=count)
        params = [{"phi": float(p)} for p in phis]
    elif name == "rashba_spin":
        energies = rng.uniform(0.50, 2.50, size=count)
        alphas = rng.uniform(0.0, 1.50, size=count)
        params = [{"alpha": float(a)} for a in alphas]
    elif name == "majorana_1d":
        mus = rng.uniform(0.0, 1.0, size=count)
        fields = rng.uniform(0.0, 1.5, size=count)
        biases = rng.uniform(-0.30, 0.30, size=count)
        energies = biases.copy()
        params = [
            {"mu": float(m), "field": float(f), "bias": float(b)}
            for m, f, b in zip(mus, fields, biases)
        ]
    elif name == "planar_jj":
        energies = rng.uniform(0.01, 0.35, size=count)
        phis = rng.uniform(0.0, 2.0 * math.pi, size=count)
        vzs = rng.uniform(0.0, 0.60, size=count)
        params = [{"phi": float(p), "vz": float(v)} for p, v in zip(phis, vzs)]
    elif name == "majorana_3d":
        energies = rng.uniform(0.01, 0.35, size=count)
        vzs = rng.uniform(0.0, 1.00, size=count)
        params = [{"vz": float(v)} for v in vzs]
    else:
        raise KeyError(f"Unsupported device {name!r}")

    return energies.astype(float), params


def _allocate_counts(devices: list[str], total_points: int) -> dict[str, int]:
    n = len(devices)
    base, rem = divmod(max(0, int(total_points)), n)
    return {d: base + (1 if i < rem else 0) for i, d in enumerate(devices)}


# ---------------------------------------------------------------------------
# Stock reference evaluation (optional multiprocessing)
# ---------------------------------------------------------------------------

_VAL_SYS = None
_VAL_SPEC = None


def _val_worker_init(name: str, size: str) -> None:
    global _VAL_SYS, _VAL_SPEC
    _VAL_SYS, _VAL_SPEC = build_device(name, size=size)


def _val_worker_chunk(
    chunk: list[tuple[int, float, dict[str, float]]]
) -> list[tuple[int, np.ndarray, np.ndarray, float]]:
    out = []
    check_h = bool(_VAL_SPEC["check_hermiticity"])
    for idx, energy, p in chunk:
        sm = kwant.smatrix(_VAL_SYS, float(energy), params=p, check_hermiticity=check_h)
        t_mat = smatrix_transmission_matrix(sm)
        block_sizes = getattr(sm, "leads_block_sizes", None)
        if block_sizes is not None:
            counts = np.concatenate(block_sizes).astype(float)
        else:
            counts = np.array(
                [sm.submatrix(i, i).shape[1] for i in range(len(sm.lead_info))],
                dtype=float,
            )
        uni_err = float("nan")
        if check_h and sm.data.size:
            eye = np.eye(sm.data.shape[1], dtype=np.complex128)
            uni_err = float(np.max(np.abs(sm.data.conj().T @ sm.data - eye)))
        elif check_h:
            uni_err = 0.0
        out.append((idx, t_mat, counts, uni_err))
    return out


def _eval_stock_reference(
    name: str,
    size: str,
    system,
    spec: dict[str, Any],
    energies: np.ndarray,
    params: list[dict[str, float]],
    cpu_workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return ``(T_ref, mode_counts, cpu_unitarity, elapsed_s)``."""
    count = len(params)
    items = [(i, float(e), p) for i, (e, p) in enumerate(zip(energies, params))]
    t0 = time.perf_counter()
    if cpu_workers > 1 and count >= cpu_workers * 2:
        n_workers = min(int(cpu_workers), count)
        chunks = [items[k::n_workers] for k in range(n_workers)]
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_val_worker_init,
            initargs=(name, size),
        ) as pool:
            parts = list(pool.map(_val_worker_chunk, chunks))
        rows = [row for part in parts for row in part]
        rows.sort(key=lambda r: r[0])
    else:
        check_h = bool(spec["check_hermiticity"])
        rows = []
        for idx, energy, p in items:
            sm = kwant.smatrix(system, energy, params=p, check_hermiticity=check_h)
            t_mat = smatrix_transmission_matrix(sm)
            block_sizes = getattr(sm, "leads_block_sizes", None)
            if block_sizes is not None:
                counts = np.concatenate(block_sizes).astype(float)
            else:
                counts = np.array(
                    [sm.submatrix(i, i).shape[1] for i in range(len(sm.lead_info))],
                    dtype=float,
                )
            uni_err = float("nan")
            if check_h and sm.data.size:
                eye = np.eye(sm.data.shape[1], dtype=np.complex128)
                uni_err = float(np.max(np.abs(sm.data.conj().T @ sm.data - eye)))
            elif check_h:
                uni_err = 0.0
            rows.append((idx, t_mat, counts, uni_err))
    elapsed = time.perf_counter() - t0
    t_ref = np.stack([r[1] for r in rows], axis=0)
    mode_counts = np.stack([r[2] for r in rows], axis=0)
    uni_errs = np.array([r[3] for r in rows], dtype=float)
    return t_ref, mode_counts, uni_errs, elapsed


# ---------------------------------------------------------------------------
# Transmission error & current-conservation statistics
# ---------------------------------------------------------------------------

def _summarize_transmission_errors(
    t_got: np.ndarray,
    t_ref: np.ndarray,
    mode_counts: np.ndarray,
    energies: np.ndarray,
    params: list[dict[str, float]],
    *,
    tol: float,
    check_hermiticity: bool,
    max_fail_records: int = 50,
) -> dict[str, Any]:
    a = np.asarray(t_got, dtype=np.float64)
    r = np.asarray(t_ref, dtype=np.float64)
    n_pts = int(r.shape[0])

    diff = np.abs(a - r)
    nonfinite_mask = ~np.isfinite(a)
    n_nonfinite = int(np.count_nonzero(nonfinite_mask))

    # Per-point max |ΔT| (treat any non-finite entry as +inf failure).
    pt_err = np.max(np.where(np.isfinite(diff), diff, np.inf), axis=(-2, -1))
    fail_idx = np.where((pt_err > tol) | ~np.isfinite(pt_err))[0]
    n_failures = int(fail_idx.size)

    finite_diff = diff[np.isfinite(diff)]
    if finite_diff.size:
        med = float(np.median(finite_diff))
        p95 = float(np.percentile(finite_diff, 95))
        p99 = float(np.percentile(finite_diff, 99))
        mx = float(np.max(finite_diff))
    else:
        med = p95 = p99 = mx = float("inf")

    # Current conservation residual in Scan's transmission convention:
    # off-diag T_ij = T(i<-j), diag T_jj = N_j - R_jj.
    # For Hermitian systems: sum_i T_ij(actual) - N_j == sum_{i!=j} T_ij - T_jj.
    cons_max: float | None = None
    cons_p95: float | None = None
    if check_hermiticity and a.ndim == 3 and a.shape[-1] == a.shape[-2]:
        diag = np.diagonal(a, axis1=-2, axis2=-1)
        col_off = np.sum(a, axis=-2) - diag
        row_off = np.sum(a, axis=-1) - diag
        col_res = np.abs(col_off - diag)
        row_res = np.abs(row_off - diag)
        res = np.maximum(col_res, row_res)
        # Also verify against explicit mode counts N_j where available:
        # sum_{i!=j} T_ij + (N_j - T_jj) - N_j = sum_{i!=j} T_ij - T_jj (identical),
        # so we additionally flag negative diagonal (R_jj > N_j).
        neg_diag = np.maximum(0.0, -diag)
        exceed_modes = np.maximum(0.0, diag - mode_counts)
        res = np.maximum(res, np.maximum(neg_diag, exceed_modes))
        finite_res = res[np.isfinite(res)]
        if finite_res.size:
            cons_max = float(np.max(finite_res))
            cons_p95 = float(np.percentile(finite_res, 95))
        else:
            cons_max = cons_p95 = float("inf")

    failing_points = []
    for idx in fail_idx[:max_fail_records]:
        i = int(idx)
        err_val = float(pt_err[i])
        failing_points.append(
            {
                "index": i,
                "energy": float(energies[i]),
                "params": params[i],
                "max_abs_err": err_val if math.isfinite(err_val) else "inf",
                "nonfinite": bool(not np.isfinite(a[i]).all()),
            }
        )

    return {
        "count": n_pts,
        "tol": float(tol),
        "n_failures": n_failures,
        "n_nonfinite": n_nonfinite,
        "median": med,
        "p95": p95,
        "p99": p99,
        "max": mx,
        "current_conservation_max": cons_max,
        "current_conservation_p95": cons_p95,
        "failing_points": failing_points,
        "failing_points_truncated": n_failures > max_fail_records,
    }


def _aggregate_overall(device_entries: list[dict[str, Any]], key: str, tol: float) -> dict[str, Any]:
    total = sum(e[key]["count"] for e in device_entries)
    n_fail = sum(e[key]["n_failures"] for e in device_entries)
    n_nf = sum(e[key]["n_nonfinite"] for e in device_entries)
    max_vals = [e[key]["max"] for e in device_entries if math.isfinite(e[key]["max"])]
    p99_vals = [e[key]["p99"] for e in device_entries if math.isfinite(e[key]["p99"])]
    p95_vals = [e[key]["p95"] for e in device_entries if math.isfinite(e[key]["p95"])]
    med_vals = [e[key]["median"] for e in device_entries if math.isfinite(e[key]["median"])]
    cons_vals = [
        e[key]["current_conservation_max"]
        for e in device_entries
        if e[key]["current_conservation_max"] is not None
        and math.isfinite(e[key]["current_conservation_max"])
    ]
    return {
        "count": int(total),
        "tol": float(tol),
        "n_failures": int(n_fail),
        "n_nonfinite": int(n_nf),
        "median_of_device_medians": float(np.median(med_vals)) if med_vals else None,
        "max_device_p95": float(np.max(p95_vals)) if p95_vals else None,
        "max_device_p99": float(np.max(p99_vals)) if p99_vals else None,
        "max": float(np.max(max_vals)) if max_vals else float("inf"),
        "current_conservation_max": float(np.max(cons_vals)) if cons_vals else None,
    }


# ---------------------------------------------------------------------------
# Phase-invariant / degenerate-subspace S-matrix comparison
# ---------------------------------------------------------------------------

def _block_slices_from_smatrix(sm) -> list[slice]:
    """Return contiguous slices in ``sm.data`` for each lead/conservation sector."""
    block_sizes = getattr(sm, "leads_block_sizes", None)
    if block_sizes is not None:
        sizes = [int(sz) for grp in block_sizes for sz in grp]
    else:
        sizes = [int(sm.submatrix(i, i).shape[1]) for i in range(len(sm.lead_info))]
    slices = []
    pos = 0
    for sz in sizes:
        slices.append(slice(pos, pos + sz))
        pos += sz
    return slices


def _block_unitary_align(
    s_gpu: np.ndarray,
    s_cpu: np.ndarray,
    slices: list[slice],
    n_iter: int = 8,
) -> tuple[float, np.ndarray]:
    """Find block-diagonal unitaries ``U_out, U_in`` minimizing ``||S_gpu - U_out S_cpu U_in||_F``.

    Uses alternating orthogonal Procrustes (SVD per sector block) so gauge
    phases and rotations inside degenerate lead-mode subspaces are removed
    while preserving inter-sector coupling amplitudes.
    """
    n = s_cpu.shape[0]
    if n == 0:
        return 0.0, np.empty(0, dtype=float)
    u_out = np.eye(n, dtype=np.complex128)
    u_in = np.eye(n, dtype=np.complex128)
    for _ in range(n_iter):
        # Optimize U_out blockwise with U_in fixed.
        m_out = s_gpu @ (s_cpu @ u_in).conj().T
        for sl in slices:
            if sl.stop == sl.start:
                continue
            blk = m_out[sl, sl]
            u, _, vh = np.linalg.svd(blk, full_matrices=True)
            u_out[sl, sl] = u @ vh
        # Optimize U_in blockwise with U_out fixed.
        m_in = (u_out @ s_cpu).conj().T @ s_gpu
        for sl in slices:
            if sl.stop == sl.start:
                continue
            blk = m_in[sl, sl]
            u, _, vh = np.linalg.svd(blk, full_matrices=True)
            u_in[sl, sl] = u @ vh
    resid = s_gpu - u_out @ s_cpu @ u_in
    sv = np.linalg.svd(resid, compute_uv=False)
    return float(sv[0]) if sv.size else 0.0, sv


def _smatrix_subset_audit(
    system,
    spec: dict[str, Any],
    energies: np.ndarray,
    params: list[dict[str, float]],
    *,
    backend: str,
    subset_size: int,
) -> dict[str, Any]:
    """Compare full S-matrices (unitarity, Gram, sector |S|^2, Procrustes SVD)."""
    import kwantgpu as kg

    k = min(int(subset_size), len(params))
    if k <= 0:
        return {"count": 0}

    prev_backend = os.environ.get("KWANTGPU_BACKEND")
    os.environ["KWANTGPU_BACKEND"] = backend
    try:
        scan = kg.Scan(system, compile=True, check_hermiticity=spec["check_hermiticity"], precision="float64")
        raw_max_list = []
        sector_t_list = []
        gram_out_list = []
        gram_in_list = []
        aligned_sv_max_list = []
        unitarity_gpu_list = []
        unitarity_cpu_list = []
        for i in range(k):
            e = float(energies[i])
            p = params[i]
            sm_cpu = kwant.smatrix(system, e, params=p, check_hermiticity=spec["check_hermiticity"])
            sm_gpu = scan(e, params=p)
            sc = np.asarray(sm_cpu.data, dtype=np.complex128)
            sg = np.asarray(sm_gpu.data, dtype=np.complex128)
            if sc.shape != sg.shape:
                raise AssertionError(f"S-matrix shape mismatch: cpu={sc.shape} gpu={sg.shape}")
            if sc.size == 0:
                raw_max_list.append(0.0)
                sector_t_list.append(0.0)
                gram_out_list.append(0.0)
                gram_in_list.append(0.0)
                aligned_sv_max_list.append(0.0)
                if spec["check_hermiticity"]:
                    unitarity_gpu_list.append(0.0)
                    unitarity_cpu_list.append(0.0)
                continue

            raw_max_list.append(float(np.max(np.abs(sg - sc))))
            t_cpu = smatrix_transmission_matrix(sm_cpu)
            t_gpu = smatrix_transmission_matrix(sm_gpu)
            sector_t_list.append(float(np.max(np.abs(t_gpu - t_cpu))))
            gram_out_list.append(float(np.max(np.abs(sg @ sg.conj().T - sc @ sc.conj().T))))
            gram_in_list.append(float(np.max(np.abs(sg.conj().T @ sg - sc.conj().T @ sc))))

            slices = _block_slices_from_smatrix(sm_cpu)
            sv_max, _ = _block_unitary_align(sg, sc, slices)
            aligned_sv_max_list.append(sv_max)

            if spec["check_hermiticity"]:
                eye = np.eye(sc.shape[1], dtype=np.complex128)
                unitarity_gpu_list.append(float(np.max(np.abs(sg.conj().T @ sg - eye))))
                unitarity_cpu_list.append(float(np.max(np.abs(sc.conj().T @ sc - eye))))
    finally:
        if prev_backend is None:
            os.environ.pop("KWANTGPU_BACKEND", None)
        else:
            os.environ["KWANTGPU_BACKEND"] = prev_backend

    return {
        "count": k,
        "raw_s_max_abs": float(np.max(raw_max_list)),
        "sector_t_max_abs": float(np.max(sector_t_list)),
        "gram_out_max_abs": float(np.max(gram_out_list)),
        "gram_in_max_abs": float(np.max(gram_in_list)),
        "aligned_residual_sv_max": float(np.max(aligned_sv_max_list)),
        "aligned_residual_sv_median": float(np.median(aligned_sv_max_list)),
        "unitarity_gpu_max": float(np.max(unitarity_gpu_list)) if unitarity_gpu_list else None,
        "unitarity_cpu_max": float(np.max(unitarity_cpu_list)) if unitarity_cpu_list else None,
    }


# ---------------------------------------------------------------------------
# API parity audit: greens_function, wave_function, ldos
# ---------------------------------------------------------------------------

def _audit_non_smatrix_apis() -> dict[str, Any]:
    import kwantgpu as kg

    sys_qpc, spec_qpc = build_device("qpc", size="small")
    energy = float(spec_qpc["energies"][0])
    params = spec_qpc["params"][0]
    audit: dict[str, Any] = {}

    for api_name in ("smatrix", "greens_function", "wave_function", "ldos"):
        k_fn = getattr(kwant, api_name)
        g_fn = getattr(kg, api_name)
        same_obj = g_fn is k_fn
        mod_name = getattr(g_fn, "__module__", "unknown")
        entry: dict[str, Any] = {
            "exposed": hasattr(kg, api_name),
            "same_object_as_kwant": bool(same_obj),
            "module": mod_name,
            "acceleration": "cpu_delegated" if same_obj else "gpu_wrapper",
        }
        try:
            if api_name == "smatrix":
                r_k = k_fn(sys_qpc, energy, params=params).data
                r_g = g_fn(sys_qpc, energy, params=params).data
                entry["max_abs_diff"] = float(np.max(np.abs(r_g - r_k)))
            elif api_name == "greens_function":
                gf_k = k_fn(sys_qpc, energy, params=params)
                gf_g = g_fn(sys_qpc, energy, params=params)
                diffs = [
                    float(np.max(np.abs(gf_g.submatrix(a, b) - gf_k.submatrix(a, b))))
                    for a in (0, 1)
                    for b in (0, 1)
                ]
                entry["max_abs_diff"] = max(diffs)
                entry["transmission_diff"] = float(abs(gf_g.transmission(1, 0) - gf_k.transmission(1, 0)))
            elif api_name == "wave_function":
                wf_k = k_fn(sys_qpc, energy, params=params)
                wf_g = g_fn(sys_qpc, energy, params=params)
                entry["max_abs_diff"] = float(np.max(np.abs(wf_g(0) - wf_k(0))))
            elif api_name == "ldos":
                l_k = k_fn(sys_qpc, energy, params=params)
                l_g = g_fn(sys_qpc, energy, params=params)
                entry["max_abs_diff"] = float(np.max(np.abs(l_g - l_k)))
            entry["status"] = "pass" if entry["max_abs_diff"] <= 1e-12 else "fail"
        except Exception as exc:
            entry["status"] = "error"
            entry["error"] = f"{type(exc).__name__}: {exc}"
        audit[api_name] = entry

    return audit


# ---------------------------------------------------------------------------
# Edge-case compatibility audit
# ---------------------------------------------------------------------------

def _run_single_edge_case(name: str, builder_fn, energy: float, params: dict, *, backend: str) -> dict[str, Any]:
    import kwantgpu as kg

    prev_backend = os.environ.get("KWANTGPU_BACKEND")
    os.environ["KWANTGPU_BACKEND"] = backend
    try:
        sys, check_h = builder_fn()
        sm_ref = kwant.smatrix(sys, energy, params=params, check_hermiticity=check_h)
        t_ref = smatrix_transmission_matrix(sm_ref)

        scan = kg.Scan(sys, compile=True, check_hermiticity=check_h, precision="float64")
        t_gpu = scan.transmissions(energy, params=[params])[0]
        err = float(np.max(np.abs(t_gpu - t_ref))) if t_ref.size else 0.0
        sm_gpu = scan(energy, params=params)
        t_sm_err = (
            float(np.max(np.abs(smatrix_transmission_matrix(sm_gpu) - t_ref)))
            if t_ref.size
            else 0.0
        )
        ok = (
            np.isfinite(t_gpu).all()
            and err <= 1e-8
            and t_sm_err <= 1e-8
        )
        return {
            "case": name,
            "status": "pass" if ok else "fail",
            "transmissions_max_err": err,
            "smatrix_max_err": t_sm_err,
            "reduction": scan.stats.get("reduction", scan.stats.get("method", "unknown")),
            "lead_shapes": [list(s.shape) for s in [sm_ref.submatrix(i, i) for i in range(len(sm_ref.lead_info))]],
        }
    except Exception as exc:
        return {
            "case": name,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if prev_backend is None:
            os.environ.pop("KWANTGPU_BACKEND", None)
        else:
            os.environ["KWANTGPU_BACKEND"] = prev_backend


def _edge_case_audit(backend: str) -> list[dict[str, Any]]:
    def _singular_intercell():
        lat = kwant.lattice.square(norbs=2)
        h_sing = np.array([[-1.0, 0.0], [0.0, 0.0]], dtype=complex)
        h_onsite = np.array([[4.0, 0.25], [0.25, 4.0]], dtype=complex)
        syst = kwant.Builder()
        for x in range(8):
            for y in range(3):
                syst[lat(x, y)] = h_onsite
        syst[HoppingKind((1, 0), lat)] = h_sing
        syst[HoppingKind((0, 1), lat)] = -np.eye(2)
        for sym in ((-1, 0), (1, 0)):
            lead = kwant.Builder(kwant.TranslationalSymmetry(sym))
            lead[(lat(0, y) for y in range(3))] = h_onsite
            lead[HoppingKind((1, 0), lat)] = h_sing
            lead[HoppingKind((0, 1), lat)] = -np.eye(2)
            syst.attach_lead(lead)
        return syst.finalized(), True

    def _degenerate_modes():
        lat = kwant.lattice.square(norbs=2)
        syst = kwant.Builder()
        for x in range(10):
            for y in range(6):
                syst[lat(x, y)] = 4.0 * np.eye(2)
        syst[HoppingKind((1, 0), lat)] = -np.eye(2)
        syst[HoppingKind((0, 1), lat)] = -np.eye(2)
        for sym in ((-1, 0), (1, 0)):
            lead = kwant.Builder(kwant.TranslationalSymmetry(sym))
            lead[(lat(0, y) for y in range(6))] = 4.0 * np.eye(2)
            lead[HoppingKind((1, 0), lat)] = -np.eye(2)
            lead[HoppingKind((0, 1), lat)] = -np.eye(2)
            syst.attach_lead(lead)
        return syst.finalized(), True

    def _band_edge():
        w = 6
        lat = kwant.lattice.square(norbs=1)
        syst = kwant.Builder()
        syst[(lat(x, y) for x in range(12) for y in range(w))] = 4.0
        syst[HoppingKind((1, 0), lat)] = -1.0
        syst[HoppingKind((0, 1), lat)] = -1.0
        for sym in ((-1, 0), (1, 0)):
            lead = kwant.Builder(kwant.TranslationalSymmetry(sym))
            lead[(lat(0, y) for y in range(w))] = 4.0
            lead[HoppingKind((1, 0), lat)] = -1.0
            lead[HoppingKind((0, 1), lat)] = -1.0
            syst.attach_lead(lead)
        return syst.finalized(), True

    def _zero_modes():
        return _band_edge()

    def _narrow_resonance():
        sys, _ = build_device(
            "rtd",
            size="small",
            length=21,
            width=1,
            barrier_width=3,
            well_width=5,
            vb=3.5,
        )
        return sys, True

    def _strong_disorder():
        rng = np.random.default_rng(7)
        w, L = 6, 16
        dis = rng.uniform(-2.0, 2.0, size=(L, w))
        lat = kwant.lattice.square(norbs=1)
        syst = kwant.Builder()
        for x in range(L):
            for y in range(w):
                syst[lat(x, y)] = 4.0 + float(dis[x, y])
        syst[HoppingKind((1, 0), lat)] = -1.0
        syst[HoppingKind((0, 1), lat)] = -1.0
        for sym in ((-1, 0), (1, 0)):
            lead = kwant.Builder(kwant.TranslationalSymmetry(sym))
            lead[(lat(0, y) for y in range(w))] = 4.0
            lead[HoppingKind((1, 0), lat)] = -1.0
            lead[HoppingKind((0, 1), lat)] = -1.0
            syst.attach_lead(lead)
        return syst.finalized(), True

    def _disconnected_region():
        lat = kwant.lattice.square(norbs=1)
        syst = kwant.Builder()
        for x in range(10):
            for y in range(4):
                syst[lat(x, y)] = 4.0
        syst[HoppingKind((1, 0), lat)] = -1.0
        syst[HoppingKind((0, 1), lat)] = -1.0
        # Add disconnected island.
        for x in range(4, 6):
            for y in range(7, 9):
                syst[lat(x, y)] = 4.0
        for a, b in (
            (lat(4, 7), lat(5, 7)),
            (lat(4, 8), lat(5, 8)),
            (lat(4, 7), lat(4, 8)),
            (lat(5, 7), lat(5, 8)),
        ):
            syst[a, b] = -1.0
        for sym in ((-1, 0), (1, 0)):
            lead = kwant.Builder(kwant.TranslationalSymmetry(sym))
            lead[(lat(0, y) for y in range(4))] = 4.0
            lead[HoppingKind((1, 0), lat)] = -1.0
            lead[HoppingKind((0, 1), lat)] = -1.0
            syst.attach_lead(lead)
        return syst.finalized(), True

    def _different_lead_widths():
        lat = kwant.lattice.square(norbs=1)
        syst = kwant.Builder()
        for x in range(12):
            for y in range(8):
                syst[lat(x, y)] = 4.0
        syst[HoppingKind((1, 0), lat)] = -1.0
        syst[HoppingKind((0, 1), lat)] = -1.0
        lead_l = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
        lead_l[(lat(0, y) for y in range(4))] = 4.0
        lead_l[HoppingKind((1, 0), lat)] = -1.0
        lead_l[HoppingKind((0, 1), lat)] = -1.0
        syst.attach_lead(lead_l)
        lead_r = kwant.Builder(kwant.TranslationalSymmetry((1, 0)))
        lead_r[(lat(0, y) for y in range(8))] = 4.0
        lead_r[HoppingKind((1, 0), lat)] = -1.0
        lead_r[HoppingKind((0, 1), lat)] = -1.0
        syst.attach_lead(lead_r)
        return syst.finalized(), True

    def _conservation_laws():
        sys, _ = build_device("rashba_spin", size="small")
        return sys, True

    def _bdg_conservation_laws():
        sys, _ = build_device("majorana_1d", size="small")
        return sys, False

    subband_edge = 4.0 - 2.0 * math.cos(math.pi / 7.0) - 2.0 * math.cos(0.0) + 1e-6
    cases = [
        ("singular_intercell_hopping", _singular_intercell, 1.0, {}),
        ("degenerate_modes", _degenerate_modes, 1.2, {}),
        ("band_edge", _band_edge, subband_edge, {}),
        ("zero_propagating_modes", _zero_modes, -1.0, {}),
        ("narrow_resonance", _narrow_resonance, 0.5675, {"vb": 3.5}),
        ("strong_disorder", _strong_disorder, 1.1, {}),
        ("disconnected_region", _disconnected_region, 1.0, {}),
        ("different_lead_widths", _different_lead_widths, 1.1, {}),
        ("conservation_law_spin", _conservation_laws, 1.35, {"alpha": 0.4}),
        ("conservation_law_bdg", _bdg_conservation_laws, 0.0, {"mu": 0.3, "field": 0.8, "bias": 0.0}),
    ]
    results = []
    for name, fn, energy, params in cases:
        res = _run_single_edge_case(name, fn, energy, params, backend=backend)
        results.append(res)
        print(f"  [edge:{name}] status={res['status']}", flush=True)
    return results


# ---------------------------------------------------------------------------
# Optional upstream Kwant solver test check
# ---------------------------------------------------------------------------

def _run_upstream_kwant_tests(out_dir: Path, backend: str) -> dict[str, Any]:
    tests_dir = Path(kwant.__file__).resolve().parent / "solvers" / "tests"
    found = sorted(p.name for p in tests_dir.glob("*.py")) if tests_dir.exists() else []
    repo_root = Path(__file__).resolve().parent.parent
    runner = repo_root / "run_kwant_tests.py"
    info: dict[str, Any] = {
        "kwant_tests_dir": str(tests_dir),
        "files_found": found,
        "runner_script": str(runner) if runner.exists() else None,
        "modes": {},
    }
    if not runner.exists():
        info["status"] = "skipped_no_runner"
        return info

    env = dict(os.environ)
    env["KWANTGPU_BACKEND"] = backend
    modes = ("stock", "activated") if backend == "cpu" else ("stock", "activated", "cuda-fixture")
    for mode in modes:
        mode_out = out_dir / f"upstream_kwant_{mode}.json"
        cmd = [sys.executable, str(runner), "--mode", mode, "--output", str(mode_out)]
        if mode != "cuda-fixture":
            cmd.extend(["--", "-k", "solvers"])
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        elapsed = time.perf_counter() - t0
        mode_entry: dict[str, Any] = {
            "exit_code": int(proc.returncode),
            "elapsed_s": round(elapsed, 2),
        }
        if mode_out.exists():
            data = json.loads(mode_out.read_text())
            mode_entry.update(
                summary=data.get("summary", {}),
                tests_run=data.get("tests_run", 0),
                gpu_solve_calls=data.get("gpu_solve_calls", 0),
                tests_invoking_gpu_solve=data.get("tests_invoking_gpu_solve", 0),
                non_passing=data.get("non_passing", {}),
            )
        else:
            mode_entry["stderr_tail"] = proc.stderr[-1000:]
        info["modes"][mode] = mode_entry
    return info


# ---------------------------------------------------------------------------
# Main runner + writers
# ---------------------------------------------------------------------------

def _run_scan_chunked(
    system,
    spec: dict[str, Any],
    energies: np.ndarray,
    params: list[dict[str, float]],
    *,
    precision: str,
    backend: str,
    chunk_size: int = 256,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    import kwantgpu as kg

    prev_backend = os.environ.get("KWANTGPU_BACKEND")
    os.environ["KWANTGPU_BACKEND"] = backend
    use_cuda = backend == "cuda"
    chunks = []
    stats: dict[str, Any] = {}
    t0 = time.perf_counter()
    try:
        scan = kg.Scan(
            system,
            compile=True,
            check_hermiticity=spec["check_hermiticity"],
            precision=precision,
        )
        n = len(params)
        for lo in range(0, n, chunk_size):
            hi = min(n, lo + chunk_size)
            vals = scan.transmissions(energies[lo:hi], params=params[lo:hi])
            chunks.append(np.asarray(vals))
        _sync_cuda(use_cuda)
        stats = dict(scan.stats)
    finally:
        if prev_backend is None:
            os.environ.pop("KWANTGPU_BACKEND", None)
        else:
            os.environ["KWANTGPU_BACKEND"] = prev_backend
    elapsed = time.perf_counter() - t0
    return np.concatenate(chunks, axis=0), elapsed, stats


def _write_csv(report: dict[str, Any], path: Path) -> None:
    fields = [
        "device",
        "size",
        "sites",
        "orbitals",
        "precision",
        "count",
        "tol",
        "n_failures",
        "n_nonfinite",
        "median",
        "p95",
        "p99",
        "max",
        "current_conservation_max",
        "smatrix_unitarity_gpu_max",
        "smatrix_gram_out_max",
        "smatrix_aligned_sv_max",
        "reduction",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for dev in report["devices"]:
            sm = dev.get("smatrix_subset", {})
            for prec in ("fp64", "fp32"):
                st = dev[prec]
                writer.writerow(
                    {
                        "device": dev["name"],
                        "size": dev["size"],
                        "sites": dev["sites"],
                        "orbitals": dev["orbitals"],
                        "precision": prec,
                        "count": st["count"],
                        "tol": st["tol"],
                        "n_failures": st["n_failures"],
                        "n_nonfinite": st["n_nonfinite"],
                        "median": st["median"],
                        "p95": st["p95"],
                        "p99": st["p99"],
                        "max": st["max"],
                        "current_conservation_max": st["current_conservation_max"],
                        "smatrix_unitarity_gpu_max": sm.get("unitarity_gpu_max") if prec == "fp64" else None,
                        "smatrix_gram_out_max": sm.get("gram_out_max_abs") if prec == "fp64" else None,
                        "smatrix_aligned_sv_max": sm.get("aligned_residual_sv_max") if prec == "fp64" else None,
                        "reduction": dev[f"{prec}_reduction"],
                    }
                )


def _format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# KwantGPU Validation & API Compatibility Summary\n",
        f"- Total randomized points: **{report['overall_fp64']['count']}**",
        f"- Backend: `{report['config']['backend']}` | Device preset: `{report['config']['size']}` | Seed: `{report['config']['seed']}`",
        f"- FP64 overall failures (`>{report['config']['fp64_tol']:.0e}`): **{report['overall_fp64']['n_failures']}** (non-finite: {report['overall_fp64']['n_nonfinite']})",
        f"- FP32 overall failures (`>{report['config']['fp32_tol']:.0e}`): **{report['overall_fp32']['n_failures']}** (non-finite: {report['overall_fp32']['n_nonfinite']})\n",
        "## Randomized Transmission Validation (per device)\n",
        "| Device | Precision | Count | Fails | Nonfinite | Median |ΔT| | p95 |ΔT| | p99 |ΔT| | Max |ΔT| | Cons. Res. | Reduction |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for dev in report["devices"]:
        for prec in ("fp64", "fp32"):
            s = dev[prec]
            cons = f"{s['current_conservation_max']:.2e}" if s["current_conservation_max"] is not None else "—"
            lines.append(
                f"| {dev['name']} | {prec} | {s['count']} | {s['n_failures']} | {s['n_nonfinite']} "
                f"| {s['median']:.2e} | {s['p95']:.2e} | {s['p99']:.2e} | {s['max']:.2e} | {cons} | {dev[f'{prec}_reduction']} |"
            )

    lines.extend(
        [
            "\n## Phase-Invariant / Degenerate-Subspace S-Matrix Audit (FP64 subset)\n",
            "| Device | Subset | Raw |ΔS| | Sector |ΔT| | ||S_g S_g^H - S_c S_c^H|| | Aligned SV max | ||S_g^H S_g - I|| |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for dev in report["devices"]:
        sm = dev.get("smatrix_subset", {})
        if not sm.get("count"):
            continue
        uni = f"{sm['unitarity_gpu_max']:.2e}" if sm.get("unitarity_gpu_max") is not None else "—"
        lines.append(
            f"| {dev['name']} | {sm['count']} | {sm['raw_s_max_abs']:.2e} | {sm['sector_t_max_abs']:.2e} "
            f"| {sm['gram_out_max_abs']:.2e} | {sm['aligned_residual_sv_max']:.2e} | {uni} |"
        )

    lines.extend(
        [
            "\n## Non-`smatrix` API Parity Audit\n",
            "| API | Exposed | Acceleration | Module | Max |Δ| | Status |",
            "|---|---|---|---|---:|---|",
        ]
    )
    for api_name, info in report["api_audit"].items():
        diff = f"{info['max_abs_diff']:.2e}" if "max_abs_diff" in info else "—"
        lines.append(
            f"| `{api_name}` | {info['exposed']} | `{info['acceleration']}` | `{info['module']}` | {diff} | {info['status']} |"
        )

    lines.extend(
        [
            "\n## Edge-Case Compatibility Audit\n",
            "| Case | Status | Trans. Max Err | SMatrix Max Err | Reduction / Note |",
            "|---|---|---:|---:|---|",
        ]
    )
    for ec in report["edge_cases"]:
        te = f"{ec['transmissions_max_err']:.2e}" if "transmissions_max_err" in ec else "—"
        se = f"{ec['smatrix_max_err']:.2e}" if "smatrix_max_err" in ec else "—"
        note = ec.get("reduction") or ec.get("error", "")
        lines.append(f"| `{ec['case']}` | {ec['status']} | {te} | {se} | {note} |")

    if report.get("upstream_kwant"):
        lines.append("\n## Upstream Kwant Solver Tests\n")
        uk = report["upstream_kwant"]
        lines.append(f"- Tests directory: `{uk['kwant_tests_dir']}`")
        lines.append(f"- Files found: `{uk['files_found']}`")
        for mode, mi in uk.get("modes", {}).items():
            lines.append(
                f"- `{mode}`: exit={mi['exit_code']}, tests={mi.get('tests_run', 'n/a')}, "
                f"summary={mi.get('summary', {})}, gpu_calls={mi.get('gpu_solve_calls', 0)}"
            )
    return "\n".join(lines) + "\n"


def run_validation(
    *,
    devices: list[str] | None = None,
    total_points: int = 10000,
    size: str = "small",
    backend: str = "auto",
    seed: int = 20261219,
    cpu_workers: int = 1,
    smatrix_subset: int = 90,
    fp64_tol: float = 1e-8,
    fp32_tol: float = 1e-3,
    run_upstream_kwant: bool = False,
    out_dir: str | Path = "results/paper-validation",
) -> dict[str, Any]:
    import kwantgpu as kg

    eff_backend = ("cuda" if kg.cuda_available() else "cpu") if backend == "auto" else backend
    selected = list(DEVICES) if not devices else list(devices)
    counts = _allocate_counts(selected, total_points)
    sm_counts = _allocate_counts(selected, smatrix_subset)
    rng = np.random.default_rng(int(seed))
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    meta = _collect_metadata()
    device_reports: list[dict[str, Any]] = []

    for name in selected:
        n_pts = counts[name]
        system, spec = build_device(name, size=size)
        energies, params = _sample_points_for_device(name, spec, n_pts, rng)
        print(
            f"[validation:{name}] n={n_pts} sites={spec['sites']} orbs={spec['orbitals']} "
            f"backend={eff_backend}",
            flush=True,
        )

        t_ref, mode_counts, cpu_uni, stock_s = _eval_stock_reference(
            name, size, system, spec, energies, params, cpu_workers
        )
        t64, fp64_s, stats64 = _run_scan_chunked(
            system, spec, energies, params, precision="float64", backend=eff_backend
        )
        t32, fp32_s, stats32 = _run_scan_chunked(
            system, spec, energies, params, precision="float32", backend=eff_backend
        )

        err64 = _summarize_transmission_errors(
            t64, t_ref, mode_counts, energies, params,
            tol=fp64_tol, check_hermiticity=spec["check_hermiticity"],
        )
        err32 = _summarize_transmission_errors(
            t32, t_ref, mode_counts, energies, params,
            tol=fp32_tol, check_hermiticity=spec["check_hermiticity"],
        )
        sm_audit = _smatrix_subset_audit(
            system, spec, energies, params,
            backend=eff_backend, subset_size=sm_counts[name],
        )

        print(
            f"  fp64 max={err64['max']:.2e} p99={err64['p99']:.2e} fails={err64['n_failures']}/{n_pts} | "
            f"fp32 max={err32['max']:.2e} p99={err32['p99']:.2e} fails={err32['n_failures']}/{n_pts}",
            flush=True,
        )

        device_reports.append(
            {
                "name": name,
                "size": spec["size"],
                "sites": spec["sites"],
                "orbitals": spec["orbitals"],
                "check_hermiticity": spec["check_hermiticity"],
                "stock_s": float(stock_s),
                "fp64_s": float(fp64_s),
                "fp32_s": float(fp32_s),
                "cpu_unitarity_max": float(np.nanmax(cpu_uni)) if spec["check_hermiticity"] and np.any(np.isfinite(cpu_uni)) else None,
                "fp64_reduction": stats64.get("reduction", stats64.get("method", "unknown")),
                "fp32_reduction": stats32.get("reduction", stats32.get("method", "unknown")),
                "fp64": err64,
                "fp32": err32,
                "smatrix_subset": sm_audit,
            }
        )

    print("[validation] auditing greens_function / wave_function / ldos ...", flush=True)
    api_audit = _audit_non_smatrix_apis()

    print("[validation] running edge-case compatibility audit ...", flush=True)
    edge_cases = _edge_case_audit(eff_backend)

    upstream = _run_upstream_kwant_tests(out_path, eff_backend) if run_upstream_kwant else None

    report: dict[str, Any] = {
        "metadata": meta,
        "config": {
            "devices": selected,
            "total_points": int(total_points),
            "size": size,
            "backend": eff_backend,
            "seed": int(seed),
            "cpu_workers": int(cpu_workers),
            "smatrix_subset": int(smatrix_subset),
            "fp64_tol": float(fp64_tol),
            "fp32_tol": float(fp32_tol),
            "run_upstream_kwant": bool(run_upstream_kwant),
        },
        "overall_fp64": _aggregate_overall(device_reports, "fp64", fp64_tol),
        "overall_fp32": _aggregate_overall(device_reports, "fp32", fp32_tol),
        "devices": device_reports,
        "api_audit": api_audit,
        "edge_cases": edge_cases,
        "upstream_kwant": upstream,
    }

    (out_path / "validation.json").write_text(json.dumps(report, indent=2))
    _write_csv(report, out_path / "validation.csv")
    (out_path / "validation_summary.md").write_text(_format_markdown(report))
    print(f"Saved validation results to {out_path}/{{validation.json,validation.csv,validation_summary.md}}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="10,000+ randomized validation & API compatibility audit.")
    parser.add_argument("--total-points", type=int, default=10000)
    parser.add_argument("--devices", nargs="+", default=["all"])
    parser.add_argument("--size", default="small", choices=("small", "medium", "large", "paper"))
    parser.add_argument("--backend", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--cpu-workers", type=int, default=1)
    parser.add_argument("--smatrix-subset", type=int, default=90)
    parser.add_argument("--fp64-tol", type=float, default=1e-8)
    parser.add_argument("--fp32-tol", type=float, default=1e-3)
    parser.add_argument("--run-upstream-kwant", action="store_true")
    parser.add_argument("--out", default="results/paper-validation")
    args = parser.parse_args(argv)

    selected = list(DEVICES) if args.devices == ["all"] else list(args.devices)
    for name in selected:
        if name not in DEVICES:
            parser.error(f"Unknown device {name!r}; expected {list(DEVICES)} or 'all'")

    run_validation(
        devices=selected,
        total_points=args.total_points,
        size=args.size,
        backend=args.backend,
        seed=args.seed,
        cpu_workers=args.cpu_workers,
        smatrix_subset=args.smatrix_subset,
        fp64_tol=args.fp64_tol,
        fp32_tol=args.fp32_tol,
        run_upstream_kwant=args.run_upstream_kwant,
        out_dir=args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
