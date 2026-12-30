"""Comprehensive FP32 vs FP64 vs stock Kwant 1.5 benchmark on RTX A6000.

Covers:
  A. Single-device sweeps (all standard Kwant setups + large sweeps + fresh/cached leads).
  B. Multi-device ML batching (Scan.batch_devices, out="cupy" and out="numpy").

Caches any newly computed stock reference .npz arrays in --out-dir on remote only.
"""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import cupy as cp
import kwant
import numpy as np

import benchmark_batch_devices as bbd
import benchmark_standard as bs
import benchmark_widths as bw
import kwantgpu as kg
import majorana
import standard_models as sm
from benchmark_strip_gpu import strip


def _err_stats(arr, ref):
    diff = np.abs(np.asarray(arr, dtype=np.float64) - np.asarray(ref, dtype=np.float64))
    n_nonfinite = int(np.count_nonzero(~np.isfinite(arr)))
    finite_diff = diff[np.isfinite(diff)]
    if finite_diff.size == 0:
        return dict(max_abs=float("inf"), mean_abs=float("inf"), p99_abs=float("inf"),
                    n_nonfinite=n_nonfinite)
    return dict(
        max_abs=float(np.max(finite_diff)),
        mean_abs=float(np.mean(finite_diff)),
        p99_abs=float(np.percentile(finite_diff, 99)),
        n_nonfinite=n_nonfinite,
    )


def _load_stock_time(path):
    d = json.loads(Path(path).read_text())
    if "stock_s" in d:
        return float(d["stock_s"])
    runs = d.get("runs", [])
    if runs:
        return float(runs[0].get("wall_s", runs[0].get("total_s")))
    return float(d["wall_s"])


def _get_hall48_ref(cache_dir):
    ref_path = cache_dir / "hall48-96.npz"
    summary_path = Path("results/hall-v1/hall48-summary.json")
    stock_s = _load_stock_time(summary_path) if summary_path.exists() else None
    sys, calls = sm.make_case("hall", 48, 96)
    if ref_path.exists():
        with np.load(ref_path) as d:
            g = d["g"]
            if stock_s is None:
                stock_s = float(d["stock_s"])
        return sys, calls, g, stock_s
    t0 = time.perf_counter()
    sms = [kwant.smatrix(sys, **c) for c in calls]
    t1 = time.perf_counter()
    g = np.array([[s.transmission(j, 0) for j in (1, 2)] for s in sms], dtype=float)
    measured_s = t1 - t0
    np.savez(ref_path, g=g, stock_s=measured_s)
    return sys, calls, g, (stock_s if stock_s is not None else measured_s)


def _profile_breakdown(scan, energies, params, targets, fresh_leads):
    """Synchronized lead vs device+tx breakdown (one clean warm run)."""
    from _kwantgpu.surface import transmissions

    cp.cuda.Stream.null.synchronize()
    if fresh_leads:
        scan.clear_leads()
    # Trigger _leads / device / transmissions separately via the prepared transport.
    transport = scan._transport
    plan = transport.plan
    xp = transport.xp
    pts = [plan._point(p) for p in params]
    n = len(pts)
    es = np.broadcast_to(np.asarray(energies, float), (n,))

    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    sigma, index = transport._leads(pts, es)
    cp.cuda.Stream.null.synchronize()
    leads_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    sig_use = sigma if sigma.dtype == transport.complex_dtype else sigma.astype(transport.complex_dtype, copy=False)
    if plan.method == "chain":
        weights = plan.weights(pts, xp, es)
        ends = plan.reduce_coefficients(weights, transport.basis, xp)
        if transport.order is not None:
            ends = ends[:, transport.order][:, :, transport.order]
        sig_sl = sig_use if sig_use.shape[0] == 1 else sig_use[xp.asarray(index)]
        vals = transmissions(ends, sig_sl, transport.sizes, xp)
        _ = xp.asnumpy(vals)
    else:
        groups = {}
        for i, e in enumerate(es):
            groups.setdefault(e, []).append(i)
        out = np.empty((n, len(transport.sizes), len(transport.sizes)), dtype=transport.real_dtype)
        for energy, indices in groups.items():
            base = plan.interior(energy)
            ids = np.asarray(indices)
            ends = plan.local_matrices(pts, ids, base, xp, dtype=transport.complex_dtype)
            if transport.order is not None:
                ends = ends[:, transport.order][:, :, transport.order]
            sig_sl = sig_use if sig_use.shape[0] == 1 else sig_use[xp.asarray(index[ids])]
            vals = transmissions(ends, sig_sl, transport.sizes, xp)
            out[ids] = xp.asnumpy(vals)
    cp.cuda.Stream.null.synchronize()
    device_tx_s = time.perf_counter() - t1
    return leads_s, device_tx_s


def _bench_single_variant(label, system, energies, params, targets, ref_g, stock_s,
                          *, affine, compile_flag, precision, fresh_leads, repeats,
                          prime_gate=False):
    scan = kg.Scan(system, affine=affine, compile=compile_flag, precision=precision)
    if prime_gate:
        priming = [dict(p, vg=p["vg"] - 0.25) for p in params]
        scan.transmissions(energies, params=priming)
        cp.cuda.Stream.null.synchronize()

    # Warmup
    if fresh_leads:
        scan.clear_leads()
    out = scan.transmissions(energies, params=params)
    cp.cuda.Stream.null.synchronize()

    times = []
    for _ in range(repeats):
        if fresh_leads:
            scan.clear_leads()
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        out = scan.transmissions(energies, params=params)
        cp.cuda.Stream.null.synchronize()
        times.append(time.perf_counter() - t0)

    g = out[:, targets, 0] if targets is not None else out[:, 1, 0]
    errs = _err_stats(g, ref_g)
    leads_s, device_tx_s = _profile_breakdown(scan, energies, params, targets, fresh_leads)
    med_s = float(np.median(times))
    stats = dict(scan.stats)
    return dict(
        label=label,
        precision=precision,
        dtype=str(out.dtype),
        warm_s=med_s,
        warm_ms=med_s * 1e3,
        min_ms=float(np.min(times)) * 1e3,
        max_ms=float(np.max(times)) * 1e3,
        times_ms=[t * 1e3 for t in times],
        speedup_vs_stock=stock_s / med_s if stock_s else None,
        leads_ms=leads_s * 1e3,
        device_tx_ms=device_tx_s * 1e3,
        lead_fallbacks=stats.get("lead_fallbacks"),
        reduction=stats.get("reduction"),
        method=stats.get("method"),
        **errs,
    )


def _run_single_suite(cache_dir, repeats=5):
    print("\n=== A. SINGLE-DEVICE SWEEPS ===", flush=True)
    results = []

    def add_case(name, system, energies, params, targets, ref_g, stock_s,
                 *, affine, compile_flag, mode_label, fresh_leads=False, prime_gate=False):
        r64 = _bench_single_variant(
            name, system, energies, params, targets, ref_g, stock_s,
            affine=affine, compile_flag=compile_flag, precision="float64",
            fresh_leads=fresh_leads, repeats=repeats, prime_gate=prime_gate,
        )
        r32 = _bench_single_variant(
            name, system, energies, params, targets, ref_g, stock_s,
            affine=affine, compile_flag=compile_flag, precision="float32",
            fresh_leads=fresh_leads, repeats=repeats, prime_gate=prime_gate,
        )
        ratio = r64["warm_s"] / r32["warm_s"]
        entry = dict(
            case=name,
            mode=mode_label,
            points=len(params),
            sites=len(system.sites),
            orbitals=int(system.site_ranges[-1][2]),
            stock_s=stock_s,
            stock_ms=stock_s * 1e3,
            fresh_leads=fresh_leads,
            prime_gate=prime_gate,
            fp64=r64,
            fp32=r32,
            fp32_vs_fp64_speedup=ratio,
        )
        results.append(entry)
        print(
            f"{name:24s} ({mode_label:11s}) "
            f"stock={stock_s*1e3:8.1f}ms  "
            f"fp64={r64['warm_ms']:7.2f}ms ({r64['speedup_vs_stock']:6.1f}x, err={r64['max_abs']:.2e})  "
            f"fp32={r32['warm_ms']:7.2f}ms ({r32['speedup_vs_stock']:6.1f}x, err={r32['max_abs']:.2e}, "
            f"p99={r32['p99_abs']:.2e}, nf={r32['n_nonfinite']})  "
            f"32/64={ratio:.2f}x  "
            f"[leads={r32['leads_ms']:.1f}ms dev+tx={r32['device_tx_ms']:.1f}ms]",
            flush=True,
        )

    # 1. 96-point standard models
    std96_specs = [
        ("cavity",   96, "results/standard-v2/cavity-96.npz",   "results/standard/cavity-96-stock-1.json",   False, False, "local"),
        ("energy",   96, "results/standard-v2/energy-96.npz",   "results/standard/energy-96-stock-1.json",   True,  False, "chain-diag"),
        ("etched",   96, "results/standard-v2/etched-96.npz",   "results/standard/etched-96-stock-1.json",   True,  False, "chain-diag"),
        ("qpc",      96, "results/standard-v2/qpc-96.npz",      "results/standard/qpc-96-stock-1.json",      True,  False, "chain-diag"),
        ("graphene", 96, "results/standard-v2/graphene-96.npz", "results/standard/graphene-96-stock-1.json", True,  False, "chain-dense"),
    ]
    for name, n, ref_p, stock_p, aff, comp, label in std96_specs:
        sys, calls = bs.problem(name, n)
        es = [c["energy"] for c in calls]
        ps = [c["params"] for c in calls]
        targets = list(range(1, len(sys.leads)))
        ref_g = np.load(ref_p)["g"]
        stock_s = _load_stock_time(stock_p)
        add_case(name, sys, es, ps, targets, ref_g, stock_s,
                 affine=aff, compile_flag=comp, mode_label=label, fresh_leads=False)

    # rashba12 (96) fresh & cached/newgate
    for name, stock_p, ref_p in [
        ("rashba12", "results/standard/rashba12-96-stock-2.json", "results/wide-leads-v2/rashba12-96.npz"),
        ("rashba",   "results/standard/rashba-96-stock-2.json",   "results/wide-leads-v2/rashba-96.npz"),
    ]:
        sys, calls = bs.problem(name, 96)
        es = [c["energy"] for c in calls]
        ps = [c["params"] for c in calls]
        targets = list(range(1, len(sys.leads)))
        ref_g = np.load(ref_p)["g"]
        stock_s = _load_stock_time(stock_p)
        add_case(f"{name}_fresh", sys, es, ps, targets, ref_g, stock_s,
                 affine=False, compile_flag=True, mode_label="fresh-leads", fresh_leads=True)
        add_case(f"{name}_cached", sys, es, ps, targets, ref_g, stock_s,
                 affine=False, compile_flag=True, mode_label="newgate", fresh_leads=False, prime_gate=True)

    # hall(24, 96) fresh & cached
    sys_h24, calls_h24 = bs.problem("hall", 96)
    es_h24 = [c["energy"] for c in calls_h24]
    ps_h24 = [c["params"] for c in calls_h24]
    ref_h24 = np.load("results/hall-v1/hall-96.npz")["g"]
    stock_h24 = _load_stock_time("results/hall-v1/hall-96-stock-1.json")
    add_case("hall24_fresh", sys_h24, es_h24, ps_h24, [1, 2], ref_h24, stock_h24,
             affine=False, compile_flag=True, mode_label="fresh-leads", fresh_leads=True)
    add_case("hall24_cached", sys_h24, es_h24, ps_h24, [1, 2], ref_h24, stock_h24,
             affine=False, compile_flag=True, mode_label="cached-lead", fresh_leads=False)

    # hall(48, 96) fresh & cached
    sys_h48, calls_h48, ref_h48, stock_h48 = _get_hall48_ref(cache_dir)
    es_h48 = [c["energy"] for c in calls_h48]
    ps_h48 = [c["params"] for c in calls_h48]
    add_case("hall48_fresh", sys_h48, es_h48, ps_h48, [1, 2], ref_h48, stock_h48,
             affine=False, compile_flag=True, mode_label="fresh-leads", fresh_leads=True)
    add_case("hall48_cached", sys_h48, es_h48, ps_h48, [1, 2], ref_h48, stock_h48,
             affine=False, compile_flag=True, mode_label="cached-lead", fresh_leads=False)

    # 2. Large single-device sweeps
    large_specs = [
        ("qpc_3072",          "qpc",          3072, "results/standard-v2/qpc-3072.npz",          "results/standard/qpc-3072-stock-1.json",       True,  False, False, "chain-diag"),
        ("etched_3072",       "etched",       3072, "results/standard-v2/etched-3072.npz",       "results/standard/etched-3072-stock-1.json",    True,  False, False, "chain-diag"),
        ("rashba12_map_768",  "rashba12_map",  768, "results/wide-leads-v2/rashba12_map-768.npz","results/wide-leads/rashba12_map-768-stock-1.json", False, True, True, "fresh-leads"),
        ("rashba_map_768",    "rashba_map",    768, "results/wide-leads-v2/rashba_map-768.npz",  "results/wide-leads/rashba_map-768-stock-1.json",   False, True, True, "fresh-leads"),
    ]
    for label, name, n, ref_p, stock_p, aff, comp, fresh, mode_lbl in large_specs:
        sys, calls = bs.problem(name, n)
        es = [c["energy"] for c in calls]
        ps = [c["params"] for c in calls]
        targets = list(range(1, len(sys.leads)))
        ref_g = np.load(ref_p)["g"]
        stock_s = _load_stock_time(stock_p)
        add_case(label, sys, es, ps, targets, ref_g, stock_s,
                 affine=aff, compile_flag=comp, mode_label=mode_lbl, fresh_leads=fresh)

    # Disordered 2D strip w16-l129-p3072
    sys_st = strip(16, 129)
    es_st, ps_st = zip(*bw.inputs(192))  # 16 * 192 = 3072
    ref_st = np.load("results/standard-v2/w16-l129-p3072.npz")["data"]
    stock_st = _load_stock_time("results/widths/w16-l129-p3072-stock-1.json")
    add_case("w16-l129-p3072", sys_st, list(es_st), list(ps_st), None, ref_st, stock_st,
             affine=True, compile_flag=False, mode_label="chain-diag", fresh_leads=False)

    # Diagnostic: check rashba (w=96) FP32 use_herm vs 4-product accuracy
    print("\n--- Diagnostic: rashba (w=96) FP32 Hermitian shortcut vs full 4-product ---", flush=True)
    sys_r, calls_r = bs.problem("rashba", 96)
    es_r = [c["energy"] for c in calls_r]
    ps_r = [c["params"] for c in calls_r]
    ref_r = np.load("results/wide-leads-v2/rashba-96.npz")["g"]
    scan_r = kg.Scan(sys_r, compile=True, precision="float32")
    scan_r.transmissions(es_r, params=ps_r)
    tr = scan_r._transport
    pts_r = [tr.plan._point(p) for p in ps_r]
    sigma_r, idx_r = tr._leads(pts_r, np.asarray(es_r, float))
    sig32 = sigma_r.astype(cp.complex64)
    w_r = tr.plan.weights(pts_r, cp, np.asarray(es_r, float))
    from _kwantgpu.surface import transmissions as tx_fn
    diag_herm = {}
    for flag in (True, False):
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        ends = tr.plan.reduce_coefficients(w_r, tr.basis, cp, allow_hermitian=flag)
        vals = cp.asnumpy(tx_fn(ends, sig32[cp.asarray(idx_r)], tr.sizes, cp))[:, 1, 0]
        cp.cuda.Stream.null.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1e3
        st = _err_stats(vals, ref_r[:, 1]) if ref_r.ndim == 2 and ref_r.shape[1] == 2 else _err_stats(vals, ref_r.reshape(-1))
        diag_herm["herm_true" if flag else "herm_false"] = dict(device_tx_ms=dt_ms, **st)
        print(f"  allow_hermitian={str(flag):5s}: dev+tx={dt_ms:6.2f}ms  max={st['max_abs']:.3e}  mean={st['mean_abs']:.3e}  p99={st['p99_abs']:.3e}", flush=True)

    return results, diag_herm


def _get_or_compute_batch_ref(cache_dir, case_name, check_ids, energy, params, ref_fn, check_hermiticity):
    ref_path = cache_dir / f"batch_ref_{case_name}_{len(check_ids)}.npz"
    if ref_path.exists():
        with np.load(ref_path) as d:
            if np.array_equal(d["check_ids"], np.asarray(check_ids)):
                return d["refs"], float(d["kwant_med_s"])
    refs = []
    kwant_times = []
    for bi in check_ids:
        ref_sys = ref_fn(int(bi))
        t0 = time.perf_counter()
        expected = bbd._reference_transmissions(
            ref_sys, energy, params, check_hermiticity=check_hermiticity)
        kwant_times.append(time.perf_counter() - t0)
        refs.append(expected)
    refs_arr = np.stack(refs)
    kwant_med = float(np.median(kwant_times))
    np.savez(ref_path, check_ids=np.asarray(check_ids), refs=refs_arr, kwant_med_s=kwant_med)
    return refs_arr, kwant_med


def _bench_batch_variant(scan, energy, params, V_np, V_cp, *, sites, matrix_term,
                         check_hermiticity, repeats, refs_arr, check_ids, kwant_med_s, precision):
    b = V_np.shape[0]
    # Warmup
    _ = scan.batch_devices(
        energy, params=params, onsite_deltas=V_cp, sites=sites,
        matrix_term=matrix_term, out="cupy", check_hermiticity=check_hermiticity)
    cp.cuda.Stream.null.synchronize()

    cupy_times = []
    for _ in range(repeats):
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        res_cp = scan.batch_devices(
            energy, params=params, onsite_deltas=V_cp, sites=sites,
            matrix_term=matrix_term, out="cupy", check_hermiticity=check_hermiticity)
        cp.cuda.Stream.null.synchronize()
        cupy_times.append(time.perf_counter() - t0)

    numpy_times = []
    for _ in range(repeats):
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        res_np = scan.batch_devices(
            energy, params=params, onsite_deltas=V_np, sites=sites,
            matrix_term=matrix_term, out="numpy", check_hermiticity=check_hermiticity)
        cp.cuda.Stream.null.synchronize()
        numpy_times.append(time.perf_counter() - t0)

    cupy_med = float(np.median(cupy_times))
    numpy_med = float(np.median(numpy_times))
    errs = _err_stats(res_np[check_ids], refs_arr)
    stats = dict(scan.stats)
    return dict(
        precision=precision,
        cupy_dtype=str(res_cp.dtype),
        numpy_dtype=str(res_np.dtype),
        cupy_s=cupy_med,
        cupy_ms=cupy_med * 1e3,
        cupy_dev_per_s=b / cupy_med,
        numpy_s=numpy_med,
        numpy_ms=numpy_med * 1e3,
        numpy_dev_per_s=b / numpy_med,
        speedup_cupy_vs_kwant=(b / cupy_med) * kwant_med_s,
        speedup_numpy_vs_kwant=(b / numpy_med) * kwant_med_s,
        chunk_samples=stats.get("chunk_samples"),
        hermitian_shortcut=stats.get("hermitian_shortcut"),
        **errs,
    )


def _run_batch_suite(cache_dir, repeats=5, n_check=32):
    print("\n=== B. MULTI-DEVICE ML BATCHING (Scan.batch_devices) ===", flush=True)
    rng = np.random.default_rng(20261219)
    results = []

    def run_case(name, system, energy, params, V_f64, *, affine, compile_flag,
                 sites=None, matrix_term=None, ref_fn, check_hermiticity=True):
        b = V_f64.shape[0]
        V_f32 = V_f64.astype(np.float32)
        V_cp64 = cp.asarray(V_f64, dtype=cp.float64)
        V_cp32 = cp.asarray(V_f32, dtype=cp.float32)
        check_rng = np.random.default_rng(0)
        check_ids = sorted(check_rng.choice(b, size=min(n_check, b), replace=False).tolist())
        refs_arr, kwant_med_s = _get_or_compute_batch_ref(
            cache_dir, name, check_ids, energy, params, ref_fn, check_hermiticity)

        s64 = kg.Scan(system, affine=affine, compile=compile_flag,
                      check_hermiticity=check_hermiticity, precision="float64")
        s32 = kg.Scan(system, affine=affine, compile=compile_flag,
                      check_hermiticity=check_hermiticity, precision="float32")
        smap = s64.site_map(params=params)

        r64 = _bench_batch_variant(
            s64, energy, params, V_f64, V_cp64, sites=sites, matrix_term=matrix_term,
            check_hermiticity=check_hermiticity, repeats=repeats,
            refs_arr=refs_arr, check_ids=check_ids, kwant_med_s=kwant_med_s,
            precision="float64")
        r32 = _bench_batch_variant(
            s32, energy, params, V_f32, V_cp32, sites=sites, matrix_term=matrix_term,
            check_hermiticity=check_hermiticity, repeats=repeats,
            refs_arr=refs_arr, check_ids=check_ids, kwant_med_s=kwant_med_s,
            precision="float32")
        cupy_ratio = r64["cupy_s"] / r32["cupy_s"]
        numpy_ratio = r64["numpy_s"] / r32["numpy_s"]
        entry = dict(
            case=name,
            batch=b,
            sites=len(system.sites),
            width=int(smap["width"]),
            edges=int(smap["edges"]),
            n_check=len(check_ids),
            stock_kwant_s_per_dev=kwant_med_s,
            fp64=r64,
            fp32=r32,
            fp32_vs_fp64_cupy_speedup=cupy_ratio,
            fp32_vs_fp64_numpy_speedup=numpy_ratio,
        )
        results.append(entry)
        print(
            f"{name:16s} B={b:4d} w={entry['width']:2d} e={entry['edges']:2d} | "
            f"cupy64={r64['cupy_ms']:6.2f}ms ({r64['cupy_dev_per_s']:8.0f}/s) "
            f"cupy32={r32['cupy_ms']:6.2f}ms ({r32['cupy_dev_per_s']:8.0f}/s) "
            f"[{cupy_ratio:.2f}x] | "
            f"np64={r64['numpy_ms']:6.2f}ms np32={r32['numpy_ms']:6.2f}ms [{numpy_ratio:.2f}x] | "
            f"vsK={r32['speedup_cupy_vs_kwant']:7.1f}x | "
            f"err32 max={r32['max_abs']:.2e} mean={r32['mean_abs']:.2e} p99={r32['p99_abs']:.2e} nf={r32['n_nonfinite']}",
            flush=True,
        )

    # 1. majorana_L100 (B=4096, w=4, e=99)
    n_maj = 100
    wire = majorana.make_wire(n=n_maj, disorder=0.0, eta=1e-4)
    interior = np.array([i for i, s in enumerate(wire.sites) if 2 <= s.tag[0] < n_maj - 2], dtype=np.intp)
    p_maj = majorana.point(mu=0.5, vz=0.8, energy=0.0)
    V_maj = 0.6 * rng.standard_normal((4096, len(interior)))

    def ref_maj(bi):
        pot = np.zeros(n_maj - 4)
        for col, sidx in enumerate(interior):
            pot[wire.sites[sidx].tag[0] - 2] = V_maj[bi, col]
        return bbd._make_majorana_ref(n_maj, pot)

    run_case("majorana_L100", wire, 0.0, p_maj, V_maj, affine=True, compile_flag=False,
             sites=interior, matrix_term=majorana.TAU_Z, ref_fn=ref_maj, check_hermiticity=False)

    # 2. strip_16x64 (B=1024, w=16, e=63)
    st = bbd._make_strip(16, 64)
    V_strip = 0.4 * rng.standard_normal((1024, len(st.sites)))

    def ref_strip(bi):
        by_pos = {(int(round(st.sites[i].pos[0])), int(round(st.sites[i].pos[1]))): V_strip[bi, i]
                  for i in range(len(st.sites))}
        return bbd._make_strip(16, 64, delta_by_pos=by_pos)

    run_case("strip_16x64", st, 1.5, {}, V_strip, affine=True, compile_flag=False, ref_fn=ref_strip)

    # 3. rashba12 (B=512, w=48, e=11)
    r12 = sm.rashba_system(12)
    p_r12 = dict(alpha=0.5, vg=1.5)
    e_r12 = -2.4
    V_r12 = 0.4 * rng.standard_normal((512, len(r12.sites)))

    def ref_r12(bi):
        by_pos = {(int(round(r12.sites[i].pos[0])), int(round(r12.sites[i].pos[1]))): V_r12[bi, i]
                  for i in range(len(r12.sites))}
        return bbd._make_rashba_ref(12, p_r12["vg"], by_pos)

    run_case("rashba12", r12, e_r12, p_r12, V_r12, affine=False, compile_flag=True, ref_fn=ref_r12)

    # 4. hall24 (B=256, w=24, e=47, 3-terminal)
    h24 = sm.hall_system(24)
    p_h24 = dict(phi=0.055)
    e_h24 = sm.energy("hall", 24)
    V_h24 = 0.35 * rng.standard_normal((256, len(h24.sites)))

    def ref_h24(bi):
        by_pos = {(int(round(h24.sites[i].pos[0])), int(round(h24.sites[i].pos[1]))): V_h24[bi, i]
                  for i in range(len(h24.sites))}
        return bbd._make_hall_ref(24, by_pos)

    run_case("hall24", h24, e_h24, p_h24, V_h24, affine=False, compile_flag=True, ref_fn=ref_h24)

    # 5. rashba24 (B=128, w=96, e=23)
    r24 = sm.rashba_system(24)
    p_r24 = dict(alpha=0.5, vg=2.0)
    e_r24 = sm.energy("rashba", 24)
    V_r24 = 0.4 * rng.standard_normal((128, len(r24.sites)))

    def ref_r24(bi):
        by_pos = {(int(round(r24.sites[i].pos[0])), int(round(r24.sites[i].pos[1]))): V_r24[bi, i]
                  for i in range(len(r24.sites))}
        return bbd._make_rashba_ref(24, p_r24["vg"], by_pos)

    run_case("rashba24", r24, e_r24, p_r24, V_r24, affine=False, compile_flag=True, ref_fn=ref_r24)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results/fp32-vs-fp64")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--n-check", type=int, default=32)
    args = parser.parse_args()

    os.environ["KWANTGPU_BACKEND"] = "cuda"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    props = cp.cuda.runtime.getDeviceProperties(0)
    gpu_name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    print(f"GPU: {gpu_name} ({props['totalGlobalMem'] / 2**30:.1f} GiB VRAM), "
          f"CuPy {cp.__version__}, NumPy {np.__version__}, Kwant {kwant.__version__}", flush=True)

    single_rows, herm_diag = _run_single_suite(out_dir, repeats=args.repeats)
    batch_rows = _run_batch_suite(out_dir, repeats=args.repeats, n_check=args.n_check)

    payload = dict(
        gpu=gpu_name,
        vram_bytes=int(props["totalGlobalMem"]),
        python=platform.python_version(),
        numpy=np.__version__,
        cupy=cp.__version__,
        kwant=kwant.__version__,
        repeats=args.repeats,
        n_check_batch=args.n_check,
        lead_precision="float64 (complex128)",
        single_device=single_rows,
        rashba_hermitian_diag=herm_diag,
        batch_devices=batch_rows,
    )
    out_json = out_dir / "benchmarks.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
