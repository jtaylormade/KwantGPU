"""Realistic large-scale disordered 1D Majorana dataset benchmark.

Generates ``N_disorder x N_mu x N_Vz x N_Vbias`` BdG transport evaluations
using ``kwantgpu.Scan.batch_devices`` (FP64 & FP32), computes all 4 conductance
channels ``(G_LL, G_RR, G_LR, G_RL)``, extracts disorder-averaged phase-diagram
slices for publication plotting, validates a random subset against stock
``kwant.smatrix``, and extrapolates CPU Kwant time-to-dataset.

Example usage
-------------
Smoke test (CPU, 64 evaluations)::

    python -m benchmarks.paper_majorana --n-sites 40 --n-disorder 2 --n-mu 2 \\
        --n-vz 4 --n-vbias 4 --validate-count 8 --backend cpu --out /tmp/maj-smoke

Paper preset (GPU A100, 524,288 evaluations)::

    python -m benchmarks.paper_majorana --n-sites 100 --n-disorder 32 --n-mu 16 \\
        --n-vz 32 --n-vbias 32 --validate-count 64 --backend cuda --cpu-workers 8 \\
        --out results/paper-a100/majorana
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import kwant
import numpy as np

from .devices import (
    TAU_Z,
    _M_ZEEMAN_PER_T,
    _correlated_disorder,
    build_majorana_1d,
    majorana_conductances,
    smatrix_transmission_matrix,
)
from .runner import _collect_metadata, _sync_cuda


def _generate_disorder_bank(
    n_disorder: int,
    n_sites: int,
    interior_tags: np.ndarray,
    disorder_mev: float,
    correlation_nm: float,
    seed: int,
    disorder_seeds=None,
) -> np.ndarray:
    """Return ``(n_disorder, len(interior_tags))`` correlated disorder potentials."""
    bank = np.empty((n_disorder, len(interior_tags)), dtype=np.float64)
    for d in range(n_disorder):
        row_seed = seed + d if disorder_seeds is None else disorder_seeds[d]
        full = _correlated_disorder(n_sites, disorder_mev, correlation_nm, row_seed)
        bank[d] = full[interior_tags]
    return bank


def _run_dataset_precision(
    scan,
    deltas_np: np.ndarray,
    interior: np.ndarray,
    mus: np.ndarray,
    vzs: np.ndarray,
    biases: np.ndarray,
    *,
    precision: str,
    use_cuda: bool,
    batch_chunk: int,
) -> dict[str, Any]:
    """Run the full 4D Majorana dataset sweep and collect slices & stats."""
    n_d = deltas_np.shape[0]
    n_mu = len(mus)
    n_vz = len(vzs)
    n_vb = len(biases)
    mid_mu_idx = n_mu // 2
    zero_bias_idx = int(np.argmin(np.abs(biases)))

    # Accumulators for disorder-averaged conductance maps.
    g_vz_vbias = np.zeros((n_vz, n_vb, 4), dtype=np.float64)
    g_vz_mu = np.zeros((n_vz, n_mu, 4), dtype=np.float64)
    # Also store sample per-realization G_LL slice for validation lookups.
    sample_g = np.empty((n_d, n_mu, n_vz, n_vb, 4), dtype=np.float32) if (n_d * n_mu * n_vz * n_vb <= 1_000_000) else None
    g_min = np.full(4, np.inf, dtype=np.float64)
    g_max = np.full(4, -np.inf, dtype=np.float64)
    g_sum = np.zeros(4, dtype=np.float64)
    n_nonfinite = 0
    total_evals = n_d * n_mu * n_vz * n_vb

    out_mode = "cupy" if use_cuda else "numpy"
    chunks = []
    for lo in range(0, n_d, max(1, batch_chunk)):
        hi = min(n_d, lo + max(1, batch_chunk))
        sub = deltas_np[lo:hi]
        if use_cuda:
            import cupy as cp

            sub_in = cp.asarray(sub)
        else:
            sub_in = sub
        chunks.append((lo, hi, sub_in))

    # Warm-up on first point to exclude JIT compilation from dataset wall time.
    f0 = float(vzs[0] / _M_ZEEMAN_PER_T)
    p0 = [{"mu": float(mus[0]), "field": f0, "bias": float(b)} for b in biases]
    _ = scan.batch_devices(
        biases,
        params=p0,
        onsite_deltas=chunks[0][2],
        sites=interior,
        matrix_term=TAU_Z,
        out=out_mode,
        check_hermiticity=False,
        precision=precision,
    )
    _sync_cuda(use_cuda)

    # The last Scan.stats covers only one field, chemical potential and
    # disorder chunk. Keep a count for every timed call, excluding warm-up.
    retries = []
    t0 = time.perf_counter()
    for im, mu in enumerate(mus):
        mu_f = float(mu)
        for iv, vz in enumerate(vzs):
            field_f = float(vz / _M_ZEEMAN_PER_T)
            pts = [{"mu": mu_f, "field": field_f, "bias": float(b)} for b in biases]
            for lo, hi, sub_in in chunks:
                t_out = scan.batch_devices(
                    biases,
                    params=pts,
                    onsite_deltas=sub_in,
                    sites=interior,
                    matrix_term=TAU_Z,
                    out=out_mode,
                    check_hermiticity=False,
                    precision=precision,
                )
                retries.append(int(scan.stats["order_retries"]) +
                               int(scan.stats.get("fp32_fp64_retries", 0)))
                if use_cuda:
                    import cupy as cp

                    t_np = cp.asnumpy(t_out)
                else:
                    t_np = np.asarray(t_out)
                g_np = majorana_conductances(t_np)  # (chunk, n_vb, 4)
                n_nonfinite += int(np.count_nonzero(~np.isfinite(g_np)))
                finite = np.where(np.isfinite(g_np), g_np, 0.0)
                g_sum += np.sum(finite, axis=(0, 1))
                if np.any(np.isfinite(g_np)):
                    g_min = np.minimum(g_min, np.nanmin(g_np, axis=(0, 1)))
                    g_max = np.maximum(g_max, np.nanmax(g_np, axis=(0, 1)))
                if im == mid_mu_idx:
                    g_vz_vbias[iv] += np.sum(finite, axis=0)
                g_vz_mu[iv, im] += np.sum(finite[:, zero_bias_idx, :], axis=0)
                if sample_g is not None:
                    sample_g[lo:hi, im, iv] = g_np.astype(np.float32)
    _sync_cuda(use_cuda)
    elapsed_s = time.perf_counter() - t0

    g_vz_vbias /= float(n_d)
    g_vz_mu /= float(n_d)
    g_mean = g_sum / max(1, total_evals)

    return {
        "precision": precision,
        "elapsed_s": float(elapsed_s),
        "evals_per_s": float(total_evals) / elapsed_s if elapsed_s > 0 else float("inf"),
        "n_nonfinite": int(n_nonfinite),
        "channel_stats": {
            ch: {"min": float(g_min[i]), "max": float(g_max[i]), "mean": float(g_mean[i])}
            for i, ch in enumerate(("G_LL", "G_RL", "G_RR", "G_LR"))
        },
        "slice_vz_vbias_g_ll": g_vz_vbias[:, :, 0].tolist(),
        "slice_vz_vbias_g_rr": g_vz_vbias[:, :, 2].tolist(),
        "slice_vz_vbias_g_rl": g_vz_vbias[:, :, 1].tolist(),
        "slice_vz_vbias_g_lr": g_vz_vbias[:, :, 3].tolist(),
        "slice_vz_mu_g_ll": g_vz_mu[:, :, 0].tolist(),
        "mid_mu_index": int(mid_mu_idx),
        "mid_mu_mev": float(mus[mid_mu_idx]),
        "zero_bias_index": int(zero_bias_idx),
        "zero_bias_mev": float(biases[zero_bias_idx]),
        "_sample_g": sample_g,
        "scan_stats": dict(scan.stats),
        "retries_per_call": retries,
        "total_retries": sum(retries),
    }


def _validate_random_subset(
    scan,
    *,
    n_sites: int,
    disorder_mev: float,
    correlation_nm: float,
    seed: int,
    deltas_np: np.ndarray,
    interior: np.ndarray,
    mus: np.ndarray,
    vzs: np.ndarray,
    biases: np.ndarray,
    validate_count: int,
    use_cuda: bool,
    fp64_only=False,
    disorder_seeds=None,
) -> dict[str, Any]:
    n_d, n_mu, n_vz, n_vb = len(deltas_np), len(mus), len(vzs), len(biases)
    total = n_d * n_mu * n_vz * n_vb
    k = min(int(validate_count), total)
    rng = np.random.default_rng(seed + 999)
    flat_ids = rng.choice(total, size=k, replace=False)

    errs_fp64 = []
    errs_fp32 = []
    stock_times = []
    out_mode = "cupy" if use_cuda else "numpy"

    for fid in flat_ids:
        id_d, rem = divmod(int(fid), n_mu * n_vz * n_vb)
        id_m, rem = divmod(rem, n_vz * n_vb)
        id_v, id_b = divmod(rem, n_vb)

        mu_f = float(mus[id_m])
        field_f = float(vzs[id_v] / _M_ZEEMAN_PER_T)
        bias_f = float(biases[id_b])
        p = {"mu": mu_f, "field": field_f, "bias": bias_f}

        # Exact stock Kwant reference with identical correlated disorder realization.
        ref_sys, _ = build_majorana_1d(
            size="small",
            n=n_sites,
            disorder=disorder_mev,
            correlation_nm=correlation_nm,
            disorder_seed=seed + id_d if disorder_seeds is None else disorder_seeds[id_d],
            points=1,
        )
        t0 = time.perf_counter()
        sm = kwant.smatrix(ref_sys, bias_f, params=p, check_hermiticity=False)
        t_ref = smatrix_transmission_matrix(sm)
        stock_times.append(time.perf_counter() - t0)
        g_ref = majorana_conductances(t_ref)

        delta_row = deltas_np[id_d : id_d + 1]
        delta_in = delta_row
        if use_cuda:
            import cupy as cp

            delta_in = cp.asarray(delta_row)

        for prec, bucket in (("float64", errs_fp64), ("float32", errs_fp32)):
            if fp64_only and prec == "float32":
                continue
            t_out = scan.batch_devices(
                bias_f,
                params=p,
                onsite_deltas=delta_in,
                sites=interior,
                matrix_term=TAU_Z,
                out=out_mode,
                check_hermiticity=False,
                precision=prec,
            )
            if use_cuda:
                import cupy as cp

                t_np = cp.asnumpy(t_out)[0]
            else:
                t_np = np.asarray(t_out)[0]
            g_got = majorana_conductances(t_np)
            bucket.append(float(np.max(np.abs(g_got - g_ref))))

    stock_med_s = float(np.median(stock_times)) if stock_times else 0.0
    e64 = np.asarray(errs_fp64, dtype=float)
    e32 = np.asarray(errs_fp32, dtype=float)
    return {
        "count": k,
        "stock_1core_median_s_per_eval": stock_med_s,
        "stock_1core_total_extrap_s": stock_med_s * float(total),
        "fp64": {
            "median": float(np.median(e64)),
            "p95": float(np.percentile(e64, 95)),
            "max": float(np.max(e64)),
            "n_failures_1e8": int(np.count_nonzero(e64 > 1e-8)),
        },
        "fp32": None if fp64_only else {
            "median": float(np.median(e32)),
            "p95": float(np.percentile(e32, 95)),
            "max": float(np.max(e32)),
            "n_failures_1e3": int(np.count_nonzero(e32 > 1e-3)),
        },
    }


def _format_markdown(report: dict[str, Any]) -> str:
    cfg = report["config"]
    fp64 = report["fp64"]
    fp32 = report["fp32"]
    val = report["validation"]
    ext = report["cpu_extrapolation"]
    lines = [
        "# Large-Scale 1D Majorana Dataset Benchmark\n",
        f"- Grid: `{cfg['n_disorder']} disorder × {cfg['n_mu']} mu × {cfg['n_vz']} V_Z × {cfg['n_vbias']} V_bias = {cfg['total_evals']:,}` evaluations",
        f"- Wire: `L={cfg['n_sites']}` sites (`{cfg['n_sites']*4}` BdG orbitals), disorder=`{cfg['disorder_mev']}` meV, L_c=`{cfg['correlation_nm']}` nm",
        f"- Backend: `{cfg['backend']}`\n",
        "## Time-to-Dataset Comparison\n",
        "| Method | Wall Time (s) | Evals/s | Speedup vs 1c CPU |",
        "|---|---:|---:|---:|",
        f"| Stock Kwant 1-core (extrap.) | {ext['cpu_1core_s']:,.1f} | {ext['cpu_1core_evals_per_s']:.1f} | 1.0x |",
    ]
    if ext["cpu_workers"] > 1:
        lines.append(
            f"| Stock Kwant {ext['cpu_workers']}-core (extrap.) | {ext['cpu_multicore_s']:,.1f} | {ext['cpu_multicore_evals_per_s']:.1f} | {ext['cpu_1core_s']/max(ext['cpu_multicore_s'],1e-12):.1f}x |"
        )
    lines.extend(
        [
            f"| KwantGPU FP64 | {fp64['elapsed_s']:.3f} | {fp64['evals_per_s']:,.0f} | {ext['cpu_1core_s']/max(fp64['elapsed_s'],1e-12):.1f}x |",
            f"| KwantGPU FP32 | {fp32['elapsed_s']:.3f} | {fp32['evals_per_s']:,.0f} | {ext['cpu_1core_s']/max(fp32['elapsed_s'],1e-12):.1f}x |\n",
        ]
    )
    lines.extend(
        [
            "## Validation vs Stock `kwant.smatrix`\n",
            f"- Random subset: **{val['count']}** points",
            f"- FP64: median={val['fp64']['median']:.2e}, p95={val['fp64']['p95']:.2e}, max={val['fp64']['max']:.2e}, fails(>1e-8)={val['fp64']['n_failures_1e8']}",
            f"- FP32: median={val['fp32']['median']:.2e}, p95={val['fp32']['p95']:.2e}, max={val['fp32']['max']:.2e}, fails(>1e-3)={val['fp32']['n_failures_1e3']}\n",
        ]
    )
    return "\n".join(lines) + "\n"


def run_majorana_demo(
    *,
    n_sites: int = 100,
    n_disorder: int = 32,
    n_mu: int = 16,
    n_vz: int = 32,
    n_vbias: int = 32,
    disorder_mev: float = 1.0,
    correlation_nm: float = 30.0,
    seed: int = 20261219,
    backend: str = "auto",
    cpu_workers: int = 8,
    validate_count: int = 64,
    batch_chunk: int = 128,
    fp64_only=False,
    out_dir: str | Path = "results/paper-majorana",
    disorder_seeds=None,
) -> dict[str, Any]:
    import kwantgpu as kg

    eff_backend = ("cuda" if kg.cuda_available() else "cpu") if backend == "auto" else backend
    use_cuda = eff_backend == "cuda"
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    meta = _collect_metadata()

    mus = np.linspace(0.0, 0.8, n_mu)
    vzs = np.linspace(0.0, 1.8, n_vz)
    biases = np.linspace(-0.25, 0.25, n_vbias)
    total_evals = int(n_disorder * n_mu * n_vz * n_vbias)

    base_sys, _ = build_majorana_1d(size="small", n=n_sites, disorder=0.0, points=1)
    interior = np.array([i for i, s in enumerate(base_sys.sites) if 2 <= s.tag[0] < n_sites - 2], dtype=np.intp)
    interior_tags = np.array([base_sys.sites[i].tag[0] for i in interior], dtype=int)
    if disorder_seeds is not None:
        disorder_seeds = list(map(int, disorder_seeds))
        if len(disorder_seeds) != n_disorder:
            raise ValueError("Expected one disorder seed per realization")
    deltas_np = _generate_disorder_bank(
        n_disorder, n_sites, interior_tags, disorder_mev, correlation_nm, seed,
        disorder_seeds=disorder_seeds)

    prev_backend = os.environ.get("KWANTGPU_BACKEND")
    os.environ["KWANTGPU_BACKEND"] = eff_backend
    try:
        scan = kg.Scan(base_sys, compile=True, check_hermiticity=False, precision="float64")
        print(
            f"[majorana] grid={n_disorder}x{n_mu}x{n_vz}x{n_vbias}={total_evals:,} "
            f"L={n_sites} backend={eff_backend}",
            flush=True,
        )
        res64 = _run_dataset_precision(
            scan, deltas_np, interior, mus, vzs, biases,
            precision="float64", use_cuda=use_cuda, batch_chunk=batch_chunk,
        )
        print(f"  fp64: {res64['elapsed_s']:.3f}s ({res64['evals_per_s']:,.0f} evals/s)", flush=True)
        res32 = None
        if not fp64_only:
            res32 = _run_dataset_precision(
                scan, deltas_np, interior, mus, vzs, biases,
                precision="float32", use_cuda=use_cuda, batch_chunk=batch_chunk,
            )
            print(f"  fp32: {res32['elapsed_s']:.3f}s ({res32['evals_per_s']:,.0f} evals/s)", flush=True)

        val = _validate_random_subset(
            scan,
            n_sites=n_sites,
            disorder_mev=disorder_mev,
            correlation_nm=correlation_nm,
            seed=seed,
            deltas_np=deltas_np,
            disorder_seeds=disorder_seeds,
            interior=interior,
            mus=mus,
            vzs=vzs,
            biases=biases,
            validate_count=validate_count, fp64_only=fp64_only,
            use_cuda=use_cuda,
        )
        print(
            f"  val ({val['count']} pts): fp64 max={val['fp64']['max']:.2e} "
            + ("" if fp64_only else f"fp32 max={val['fp32']['max']:.2e}"),
            flush=True,
        )
    finally:
        if prev_backend is None:
            os.environ.pop("KWANTGPU_BACKEND", None)
        else:
            os.environ["KWANTGPU_BACKEND"] = prev_backend

    cpu_1c_s = val["stock_1core_total_extrap_s"]
    eff_workers = max(1, int(cpu_workers))
    cpu_mc_s = cpu_1c_s / eff_workers

    # Save compact 2D phase-diagram slices separately for lightweight plotting.
    phase_slice = {
        "vzs_mev": vzs.tolist(),
        "mus_mev": mus.tolist(),
        "biases_mev": biases.tolist(),
        "mid_mu_mev": res64["mid_mu_mev"],
        "zero_bias_mev": res64["zero_bias_mev"],
        "g_ll_vz_vbias_fp64": res64["slice_vz_vbias_g_ll"],
        "g_rr_vz_vbias_fp64": res64["slice_vz_vbias_g_rr"],
        "g_rl_vz_vbias_fp64": res64["slice_vz_vbias_g_rl"],
        "g_lr_vz_vbias_fp64": res64["slice_vz_vbias_g_lr"],
        "g_ll_vz_mu_fp64": res64["slice_vz_mu_g_ll"],
        "g_ll_vz_vbias_fp32": None if fp64_only else res32["slice_vz_vbias_g_ll"],
        "g_ll_vz_mu_fp32": None if fp64_only else res32["slice_vz_mu_g_ll"],
    }
    (out_path / "majorana_phase_slice.json").write_text(json.dumps(phase_slice, indent=2))

    # Strip internal arrays before JSON serialization.
    for r in (res64, res32):
        if r is None:
            continue
        r.pop("_sample_g", None)
        r.pop("slice_vz_vbias_g_ll", None)
        r.pop("slice_vz_vbias_g_rr", None)
        r.pop("slice_vz_vbias_g_rl", None)
        r.pop("slice_vz_vbias_g_lr", None)
        r.pop("slice_vz_mu_g_ll", None)

    report = {
        "metadata": meta,
        "config": {
            "n_sites": int(n_sites),
            "n_disorder": int(n_disorder),
            "n_mu": int(n_mu),
            "n_vz": int(n_vz),
            "n_vbias": int(n_vbias),
            "total_evals": total_evals,
            "disorder_mev": float(disorder_mev),
            "correlation_nm": float(correlation_nm),
            "seed": int(seed),
            "backend": eff_backend,
            "batch_chunk": int(batch_chunk),
        },
        "cpu_extrapolation": {
            "cpu_1core_s": float(cpu_1c_s),
            "cpu_1core_evals_per_s": float(total_evals) / cpu_1c_s if cpu_1c_s > 0 else 0.0,
            "cpu_workers": eff_workers,
            "cpu_multicore_s": float(cpu_mc_s),
            "cpu_multicore_evals_per_s": float(total_evals) / cpu_mc_s if cpu_mc_s > 0 else 0.0,
        },
        "disorder_seeds": (disorder_seeds if disorder_seeds is not None
                           else list(range(seed, seed + n_disorder))),
        "disorder_sha256": hashlib.sha256(deltas_np.astype("<f8", copy=False).tobytes()).hexdigest(),
        "fp64": res64,
        "fp32": res32,
        "validation": val,
        "phase_slice_file": "majorana_phase_slice.json",
    }
    (out_path / "majorana_demo.json").write_text(json.dumps(report, indent=2))
    if not fp64_only:
        (out_path / "majorana_demo.md").write_text(_format_markdown(report))
    print(f"Saved Majorana dataset results to {out_path}/{{majorana_demo.json,majorana_demo.md,majorana_phase_slice.json}}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Large-scale disordered 1D Majorana dataset benchmark.")
    parser.add_argument("--n-sites", type=int, default=100)
    parser.add_argument("--n-disorder", type=int, default=32)
    parser.add_argument("--n-mu", type=int, default=16)
    parser.add_argument("--n-vz", type=int, default=32)
    parser.add_argument("--n-vbias", type=int, default=32)
    parser.add_argument("--disorder", type=float, default=1.0)
    parser.add_argument("--correlation-nm", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--backend", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--cpu-workers", type=int, default=8)
    parser.add_argument("--validate-count", type=int, default=64)
    parser.add_argument("--batch-chunk", type=int, default=128)
    parser.add_argument("--out", default="results/paper-majorana")
    args = parser.parse_args(argv)

    run_majorana_demo(
        n_sites=args.n_sites,
        n_disorder=args.n_disorder,
        n_mu=args.n_mu,
        n_vz=args.n_vz,
        n_vbias=args.n_vbias,
        disorder_mev=args.disorder,
        correlation_nm=args.correlation_nm,
        seed=args.seed,
        backend=args.backend,
        cpu_workers=args.cpu_workers,
        validate_count=args.validate_count,
        batch_chunk=args.batch_chunk,
        out_dir=args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
