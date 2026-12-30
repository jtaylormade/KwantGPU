"""Native FP64 vs mixed (FP64 via FP32 refinement + Ozaki) vs pure FP32 on an RTX A6000.

Single-device sweeps (``Scan.transmissions``) and multi-device batches
(``Scan.batch_devices``) are timed for every requested precision and checked
against stock Kwant references. Stock references that are not already cached
are computed once and cached as ``.npz`` files in ``--cache-dir`` (remote only).
Outputs JSON only into ``--out-dir``.

    ./run.sh benchmark_mixed_fp64.py --tag after --precisions float64 mixed float32 \
        --out-dir results/mixed-fp64-a6000 --cache-dir results/fp32-vs-fp64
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
import kwantgpu as kg
import majorana
import standard_models as sm
from benchmark_fp32_vs_fp64 import (_err_stats, _get_hall48_ref, _get_or_compute_batch_ref,
                                    _load_stock_time)

SINGLE_CASES = ("majorana_3d_large", "rashba_cached", "rashba_fresh", "rashba_map_768", "hall48_cached",
                "rashba12_cached", "qpc_3072")
BATCH_CASES = ("rashba24", "rashba12", "planar_jj", "majorana_3d", "qpc")


def _sync():
    cp.cuda.Stream.null.synchronize()


def _bench_single(system, energies, params, targets, ref_g, stock_s, *, affine, compile_flag,
                  precision, fresh_leads, repeats, prime_gate=False):
    scan = kg.Scan(system, affine=affine, compile=compile_flag, precision=precision)
    if prime_gate:
        priming = [dict(p, vg=p["vg"] - 0.25) for p in params]
        scan.transmissions(energies, params=priming)
        _sync()
    if fresh_leads:
        scan.clear_leads()
    out = scan.transmissions(energies, params=params)
    _sync()
    times = []
    for _ in range(repeats):
        if fresh_leads:
            scan.clear_leads()
        _sync()
        t0 = time.perf_counter()
        out = scan.transmissions(energies, params=params)
        _sync()
        times.append(time.perf_counter() - t0)
    g = out[:, targets, 0] if targets is not None else out[:, 1, 0]
    med = float(np.median(times))
    stats = dict(scan.stats)
    return dict(precision=precision, dtype=str(out.dtype), warm_ms=med * 1e3,
                min_ms=min(times) * 1e3, max_ms=max(times) * 1e3,
                times_ms=[t * 1e3 for t in times],
                speedup_vs_stock=stock_s / med if stock_s else None,
                reduction=stats.get("reduction"), lead_fallbacks=stats.get("lead_fallbacks"),
                **_err_stats(g, ref_g))


def run_majorana_3d_large(cache_dir, precisions, repeats):
    """majorana_3d large (1,000 sites, 4,000 orbitals, w = 100, 24 points) vs stock Kwant."""
    from benchmarks.devices import build_device, smatrix_transmission_matrix
    fsys, spec = build_device("majorana_3d", size="large")
    es = [float(e) for e in spec["energies"]]
    ps = list(spec["params"])
    chk = bool(spec["check_hermiticity"])
    ref_path = Path(cache_dir) / "majorana_3d_large-24.npz"
    if ref_path.exists():
        with np.load(ref_path) as d:
            ref, stock_s = d["T"], float(d["stock_s"])
    else:
        t0 = time.perf_counter()
        ref = np.array([smatrix_transmission_matrix(kwant.smatrix(
            fsys, e, params=p, check_hermiticity=chk)) for e, p in zip(es, ps)])
        stock_s = time.perf_counter() - t0
        np.savez(ref_path, T=ref, stock_s=stock_s)
    row = dict(case="majorana_3d_large", mode="chain w=100", points=len(ps), sites=len(fsys.sites),
               orbitals=int(spec["orbitals"]), stock_ms=stock_s * 1e3, prior_general_ms=3369.0)
    msg = f"majorana_3d_large stock={stock_s*1e3:9.1f}ms"
    for prec in precisions:
        scan = kg.Scan(fsys, compile=True, check_hermiticity=chk, precision=prec)
        out = scan.transmissions(es, params=ps)
        _sync()
        times = []
        for _ in range(repeats):
            _sync()
            t0 = time.perf_counter()
            out = scan.transmissions(es, params=ps)
            _sync()
            times.append(time.perf_counter() - t0)
        med = float(np.median(times))
        st = dict(scan.stats)
        row[prec] = dict(precision=prec, dtype=str(out.dtype), warm_ms=med * 1e3,
                         min_ms=min(times) * 1e3, max_ms=max(times) * 1e3,
                         times_ms=[t * 1e3 for t in times], speedup_vs_stock=stock_s / med,
                         reduction=st.get("reduction"), lead_fallbacks=st.get("lead_fallbacks"),
                         **_err_stats(out, ref))
        msg += f" | {prec}={med*1e3:8.2f}ms err={row[prec]['max_abs']:.1e} ({st.get('reduction')})"
    print(msg, flush=True)
    return row


def run_single(cache_dir, precisions, repeats, only):
    print("\n=== A. SINGLE-DEVICE ===", flush=True)
    rows = []

    def add(name, system, es, ps, targets, ref_g, stock_s, *, affine, compile_flag, mode,
            fresh_leads=False, prime_gate=False):
        if only and name not in only:
            return
        row = dict(case=name, mode=mode, points=len(ps), sites=len(system.sites),
                   stock_ms=stock_s * 1e3, fresh_leads=fresh_leads)
        msg = f"{name:18s} stock={stock_s*1e3:9.1f}ms"
        for prec in precisions:
            r = _bench_single(system, es, ps, targets, ref_g, stock_s, affine=affine,
                              compile_flag=compile_flag, precision=prec,
                              fresh_leads=fresh_leads, repeats=repeats, prime_gate=prime_gate)
            row[prec] = r
            msg += f" | {prec}={r['warm_ms']:8.2f}ms err={r['max_abs']:.1e}"
        rows.append(row)
        print(msg, flush=True)

    def problem(name, n, ref_p, stock_p):
        sys_, calls = bs.problem(name, n)
        es = [c["energy"] for c in calls]
        ps = [c["params"] for c in calls]
        targets = list(range(1, len(sys_.leads)))
        return sys_, es, ps, targets, np.load(ref_p)["g"], _load_stock_time(stock_p)

    wanted = lambda *names: not only or any(n in only for n in names)  # noqa: E731
    if wanted("majorana_3d_large"):
        rows.append(run_majorana_3d_large(cache_dir, precisions, repeats))
    if wanted("rashba_cached", "rashba_fresh"):
        s, es, ps, t, g, st = problem("rashba", 96, "results/wide-leads-v2/rashba-96.npz",
                                      "results/standard/rashba-96-stock-2.json")
        add("rashba_fresh", s, es, ps, t, g, st, affine=False, compile_flag=True,
            mode="fresh-leads", fresh_leads=True)
        add("rashba_cached", s, es, ps, t, g, st, affine=False, compile_flag=True,
            mode="newgate", prime_gate=True)
    if wanted("rashba12_cached", "rashba12_fresh"):
        s, es, ps, t, g, st = problem("rashba12", 96, "results/wide-leads-v2/rashba12-96.npz",
                                      "results/standard/rashba12-96-stock-2.json")
        add("rashba12_cached", s, es, ps, t, g, st, affine=False, compile_flag=True,
            mode="newgate", prime_gate=True)
    if wanted("hall48_cached"):
        s, calls, g, st = _get_hall48_ref(cache_dir)
        add("hall48_cached", s, [c["energy"] for c in calls], [c["params"] for c in calls],
            [1, 2], g, st, affine=False, compile_flag=True, mode="cached-lead")
    if wanted("rashba_map_768"):
        s, es, ps, t, g, st = problem("rashba_map", 768, "results/wide-leads-v2/rashba_map-768.npz",
                                      "results/wide-leads/rashba_map-768-stock-1.json")
        add("rashba_map_768", s, es, ps, t, g, st, affine=False, compile_flag=True,
            mode="fresh-leads", fresh_leads=True)
    if wanted("qpc_3072"):
        s, es, ps, t, g, st = problem("qpc", 3072, "results/standard-v2/qpc-3072.npz",
                                      "results/standard/qpc-3072-stock-1.json")
        add("qpc_3072", s, es, ps, t, g, st, affine=True, compile_flag=False, mode="chain-diag")
    return rows


def _bench_batch(scan, energy, params, V_np, V_cp, *, sites, matrix_term, check_hermiticity,
                 repeats, refs, check_ids, kwant_med_s, precision):
    b = V_np.shape[0]
    kw = dict(params=params, sites=sites, matrix_term=matrix_term,
              check_hermiticity=check_hermiticity)
    scan.batch_devices(energy, onsite_deltas=V_cp, out="cupy", **kw)
    _sync()
    cupy_t, numpy_t = [], []
    for _ in range(repeats):
        _sync()
        t0 = time.perf_counter()
        res_cp = scan.batch_devices(energy, onsite_deltas=V_cp, out="cupy", **kw)
        _sync()
        cupy_t.append(time.perf_counter() - t0)
    for _ in range(repeats):
        _sync()
        t0 = time.perf_counter()
        res_np = scan.batch_devices(energy, onsite_deltas=V_np, out="numpy", **kw)
        _sync()
        numpy_t.append(time.perf_counter() - t0)
    cm, nm = float(np.median(cupy_t)), float(np.median(numpy_t))
    stats = dict(scan.stats)
    return dict(precision=precision, cupy_dtype=str(res_cp.dtype), cupy_ms=cm * 1e3,
                cupy_dev_per_s=b / cm, numpy_ms=nm * 1e3, numpy_dev_per_s=b / nm,
                speedup_cupy_vs_kwant=(b / cm) * kwant_med_s,
                chunk_samples=stats.get("chunk_samples"),
                hermitian_shortcut=stats.get("hermitian_shortcut"),
                **_err_stats(res_np[check_ids], refs))


def run_batch(cache_dir, precisions, repeats, n_check, only):
    print("\n=== B. MULTI-DEVICE (Scan.batch_devices) ===", flush=True)
    rng = np.random.default_rng(20261219)
    rows = []

    def case(name, system, energy, params, V, *, affine, compile_flag, sites=None,
             matrix_term=None, ref_fn, check_hermiticity=True):
        if only and name not in only:
            return
        b = V.shape[0]
        crng = np.random.default_rng(0)
        check_ids = sorted(crng.choice(b, size=min(n_check, b), replace=False).tolist())
        refs, kwant_med_s = _get_or_compute_batch_ref(cache_dir, "mixed_" + name, check_ids, energy, params,
                                                      ref_fn, check_hermiticity)
        row = dict(case=name, batch=b, sites=len(system.sites), n_check=len(check_ids),
                   stock_kwant_s_per_dev=kwant_med_s)
        msg = f"{name:12s} B={b:4d}"
        for prec in precisions:
            rd = np.float32 if prec == "float32" else np.float64
            scan = kg.Scan(system, affine=affine, compile=compile_flag,
                           check_hermiticity=check_hermiticity, precision=prec)
            if "width" not in row:
                smap = scan.site_map(params=params)
                row.update(width=int(smap["width"]), edges=int(smap["edges"]))
            r = _bench_batch(scan, energy, params, V.astype(rd), cp.asarray(V, dtype=rd),
                             sites=sites, matrix_term=matrix_term,
                             check_hermiticity=check_hermiticity, repeats=repeats, refs=refs,
                             check_ids=check_ids, kwant_med_s=kwant_med_s, precision=prec)
            row[prec] = r
            msg += f" | {prec}={r['cupy_ms']:8.2f}ms err={r['max_abs']:.1e}"
            del scan
            cp.get_default_memory_pool().free_all_blocks()
        rows.append(row)
        print(msg, flush=True)

    # rashba24 (w=96) B=128
    r24 = sm.rashba_system(24)
    p_r24, e_r24 = dict(alpha=0.5, vg=2.0), sm.energy("rashba", 24)
    V_r24 = 0.4 * rng.standard_normal((128, len(r24.sites)))

    def ref_r24(bi):
        by = {(int(round(r24.sites[i].pos[0])), int(round(r24.sites[i].pos[1]))): V_r24[bi, i]
              for i in range(len(r24.sites))}
        return bbd._make_rashba_ref(24, p_r24["vg"], by)

    case("rashba24", r24, e_r24, p_r24, V_r24, affine=False, compile_flag=True, ref_fn=ref_r24)

    # rashba12 (w=48) B=512
    r12 = sm.rashba_system(12)
    p_r12, e_r12 = dict(alpha=0.5, vg=1.5), -2.4
    V_r12 = 0.4 * rng.standard_normal((512, len(r12.sites)))

    def ref_r12(bi):
        by = {(int(round(r12.sites[i].pos[0])), int(round(r12.sites[i].pos[1]))): V_r12[bi, i]
              for i in range(len(r12.sites))}
        return bbd._make_rashba_ref(12, p_r12["vg"], by)

    case("rashba12", r12, e_r12, p_r12, V_r12, affine=False, compile_flag=True, ref_fn=ref_r12)

    # medium paper devices (planar_jj, majorana_3d, qpc), B=512
    from benchmarks.batch_medium import DEVICE_CONFIG, _build_perturbed_ref
    from benchmarks.devices import TAU_Z, build_device, smatrix_transmission_matrix
    for dev in ("planar_jj", "majorana_3d", "qpc"):
        if only and dev not in only:
            continue
        cfg = DEVICE_CONFIG[dev]
        fsys, spec = build_device(dev, size="medium")
        mid = len(spec["params"]) // 2
        e0, p0 = float(spec["energies"][mid]), dict(spec["params"][mid])
        check_h = bool(spec["check_hermiticity"])
        mat = TAU_Z if cfg["bdg"] else None
        drng = np.random.default_rng(20261219 + sum(map(ord, dev)) * 131)
        V = cfg["disorder"] * drng.standard_normal((512, int(spec["sites"])))
        ref_cache = {}

        def ref_fn(bi, fsys=fsys, p0=p0, V=V, mat=mat, spec=spec):
            return _build_perturbed_ref(fsys, p0, V[bi], mat)

        # The shared reference helper needs kwant.smatrix on in/out leads of the spec.
        def _ref_transmissions(ref_sys, energy, params, *, check_hermiticity, spec=spec):
            sm_ = kwant.smatrix(ref_sys, energy, params=params, in_leads=spec["in_leads"],
                                out_leads=spec["out_leads"], check_hermiticity=check_hermiticity)
            return smatrix_transmission_matrix(sm_)

        old = bbd._reference_transmissions
        bbd._reference_transmissions = _ref_transmissions
        try:
            case(dev, fsys, e0, p0, V, affine=False, compile_flag=True, matrix_term=mat,
                 ref_fn=ref_fn, check_hermiticity=check_h)
        finally:
            bbd._reference_transmissions = old
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/mixed-fp64-a6000")
    ap.add_argument("--cache-dir", default="results/fp32-vs-fp64")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--precisions", nargs="+", default=["float64", "mixed", "float32"])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n-check", type=int, default=16)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--skip-single", action="store_true")
    ap.add_argument("--skip-batch", action="store_true")
    args = ap.parse_args()
    os.environ["KWANTGPU_BACKEND"] = "cuda"
    out_dir, cache_dir = Path(args.out_dir), Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    props = cp.cuda.runtime.getDeviceProperties(0)
    gpu = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    print(f"GPU {gpu}, CuPy {cp.__version__}, Kwant {kwant.__version__}", flush=True)
    only = set(args.only)
    single = [] if args.skip_single else run_single(cache_dir, args.precisions, args.repeats, only)
    batch = [] if args.skip_batch else run_batch(cache_dir, args.precisions, args.repeats,
                                                 args.n_check, only)
    payload = dict(tag=args.tag, gpu=gpu, python=platform.python_version(), numpy=np.__version__,
                   cupy=cp.__version__, kwant=kwant.__version__, repeats=args.repeats,
                   precisions=args.precisions, single_device=single, batch_devices=batch)
    dest = out_dir / f"bench-{args.tag}.json"
    dest.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
