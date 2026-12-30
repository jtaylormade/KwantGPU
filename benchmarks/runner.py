"""Reusable CLI benchmark runner for the 9-device Kwant / KwantGPU suite.

Example usage
-------------
CPU quick validation::

    python -m benchmarks.runner --devices qpc rtd --size small --backend cpu --precision fp64

Full GPU FP64 vs FP32 benchmark::

    python -m benchmarks.runner --devices all --size medium --backend cuda \\
        --precision fp64 fp32 --repeats 5 --cpu-workers 4 --out results/paper_bench
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import kwant
import numpy as np

from .devices import DEVICES, build_device, hall_resistances, smatrix_transmission_matrix


def _sync_cuda(use_cuda: bool) -> None:
    if not use_cuda:
        return
    try:
        import cupy as cp

        cp.cuda.Stream.null.synchronize()
    except Exception:
        pass


def _collect_metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": platform.processor() or _read_cpu_model(),
        "cpu_cores": os.cpu_count(),
        "numpy": np.__version__,
        "kwant": kwant.__version__,
        "git_commit": _read_git_commit(),
    }
    try:
        import scipy

        meta["scipy"] = scipy.__version__
    except ImportError:
        meta["scipy"] = None
    try:
        import cupy as cp

        meta["cupy"] = cp.__version__
        try:
            dev = cp.cuda.Device()
            props = cp.cuda.runtime.getDeviceProperties(dev.id)
            name = props.get("name", b"unknown")
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            meta["gpu_name"] = name
            meta["gpu_vram_gb"] = round(props.get("totalGlobalMem", 0) / (1024 ** 3), 2)
            meta["gpu_cc"] = f"{props.get('major', '?')}.{props.get('minor', '?')}"
        except Exception as exc:
            meta["gpu_name"] = f"error: {exc}"
    except ImportError:
        meta["cupy"] = None
        meta["gpu_name"] = None
    return meta


def _read_cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.machine()


def _read_git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _error_metrics(arr: np.ndarray, ref: np.ndarray | None, check_hermiticity: bool) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    n_nonfinite = int(np.count_nonzero(~np.isfinite(a)))
    metrics: dict[str, Any] = {"n_nonfinite": n_nonfinite}

    if check_hermiticity and a.ndim >= 3 and a.shape[-1] == a.shape[-2]:
        diag = np.diagonal(a, axis1=-2, axis2=-1)
        row_off = np.sum(a, axis=-1) - diag
        col_off = np.sum(a, axis=-2) - diag
        row_res = np.abs(row_off - diag)
        col_res = np.abs(col_off - diag)
        res = np.maximum(row_res, col_res)
        finite_res = res[np.isfinite(res)]
        metrics["unitarity_max"] = float(np.max(finite_res)) if finite_res.size else float("inf")
    else:
        metrics["unitarity_max"] = None

    if ref is None:
        metrics.update(max_abs=None, p99_abs=None, p95_abs=None, median_abs=None)
        return metrics

    r = np.asarray(ref, dtype=np.float64)
    diff = np.abs(a - r)
    finite_diff = diff[np.isfinite(diff)]
    if finite_diff.size == 0:
        metrics.update(
            max_abs=float("inf"),
            p99_abs=float("inf"),
            p95_abs=float("inf"),
            median_abs=float("inf"),
        )
    else:
        metrics.update(
            max_abs=float(np.max(finite_diff)),
            p99_abs=float(np.percentile(finite_diff, 99)),
            p95_abs=float(np.percentile(finite_diff, 95)),
            median_abs=float(np.median(finite_diff)),
        )
    return metrics


def _timing_stats(samples: list[float]) -> dict[str, float]:
    arr = np.asarray(samples, dtype=float)
    return {
        "median_s": float(np.median(arr)),
        "min_s": float(np.min(arr)),
        "max_s": float(np.max(arr)),
    }


def _stock_eval_point(args: tuple[str, str, dict, int, float, dict]) -> np.ndarray:
    name, size, build_kwargs, _idx, energy, params = args
    sys, spec = build_device(name, size=size, **build_kwargs)
    sm = kwant.smatrix(
        sys,
        float(energy),
        params=params,
        in_leads=spec["in_leads"],
        out_leads=spec["out_leads"],
        check_hermiticity=spec["check_hermiticity"],
    )
    return smatrix_transmission_matrix(sm)


def _worker_init(name: str, size: str, build_kwargs: dict) -> None:
    global _WORKER_SYS, _WORKER_SPEC
    _WORKER_SYS, _WORKER_SPEC = build_device(name, size=size, **build_kwargs)


def _worker_run_chunk(chunk: list[tuple[int, float, dict]]) -> list[tuple[int, np.ndarray]]:
    out = []
    in_leads = _WORKER_SPEC["in_leads"]
    out_leads = _WORKER_SPEC["out_leads"]
    check_h = _WORKER_SPEC["check_hermiticity"]
    for idx, energy, params in chunk:
        sm = kwant.smatrix(
            _WORKER_SYS,
            float(energy),
            params=params,
            in_leads=in_leads,
            out_leads=out_leads,
            check_hermiticity=check_h,
        )
        out.append((idx, smatrix_transmission_matrix(sm)))
    return out


def run_stock_single(system, spec) -> tuple[np.ndarray, float]:
    energies = spec["energies"]
    params = spec["params"]
    in_leads = spec["in_leads"]
    out_leads = spec["out_leads"]
    check_h = spec["check_hermiticity"]
    t0 = time.perf_counter()
    results = []
    for e, p in zip(energies, params):
        sm = kwant.smatrix(
            system,
            float(e),
            params=p,
            in_leads=in_leads,
            out_leads=out_leads,
            check_hermiticity=check_h,
        )
        results.append(smatrix_transmission_matrix(sm))
    elapsed = time.perf_counter() - t0
    return np.stack(results, axis=0), elapsed


def run_stock_multicore(
    name: str,
    size: str,
    spec: dict,
    workers: int,
    build_kwargs: dict | None = None,
) -> tuple[np.ndarray, float]:
    bkw = {} if build_kwargs is None else dict(build_kwargs)
    items = [(i, float(e), p) for i, (e, p) in enumerate(zip(spec["energies"], spec["params"]))]
    n_workers = max(1, min(int(workers), len(items)))
    chunks = [items[k::n_workers] for k in range(n_workers)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_worker_init,
        initargs=(name, size, bkw),
    ) as pool:
        chunk_results = list(pool.map(_worker_run_chunk, chunks))
    elapsed = time.perf_counter() - t0
    ordered: list[np.ndarray | None] = [None] * len(items)
    for part in chunk_results:
        for idx, mat in part:
            ordered[idx] = mat
    return np.stack(ordered, axis=0), elapsed  # type: ignore[arg-type]


def _scan_run(scan, spec, api: str = "transmissions") -> tuple[np.ndarray, str]:
    """Run the sweep through ``Scan.transmissions`` (or the SMatrix path on request)."""
    if api == "transmissions":
        return scan.transmissions(spec["energies"], params=spec["params"]), "transmissions"
    sms = scan(
        spec["energies"],
        params=spec["params"],
        in_leads=spec["in_leads"],
        out_leads=spec["out_leads"],
    )
    arr = np.stack([smatrix_transmission_matrix(s) for s in sms], axis=0)
    return arr, "smatrix"


def run_scan_benchmark(
    system,
    spec: dict,
    *,
    precision: str,
    backend: str,
    repeats: int,
    warmup: int,
    ref_t: np.ndarray | None,
) -> dict[str, Any]:
    import kwantgpu as kg

    prev_backend = os.environ.get("KWANTGPU_BACKEND")
    os.environ["KWANTGPU_BACKEND"] = backend
    use_cuda = backend == "cuda"
    try:
        # Cold compile + first execution.
        scan = kg.Scan(
            system,
            compile=True,
            check_hermiticity=spec["check_hermiticity"],
            precision=precision,
        )
        _sync_cuda(use_cuda)
        t0 = time.perf_counter()
        out, api_used = _scan_run(scan, spec)
        _sync_cuda(use_cuda)
        cold_s = time.perf_counter() - t0
        stats = dict(scan.stats)

        # Warm-up iterations.
        for _ in range(max(0, warmup)):
            out, _ = _scan_run(scan, spec, api=api_used)
            _sync_cuda(use_cuda)

        # Warm cached-lead timings.
        cached_times = []
        for _ in range(max(1, repeats)):
            _sync_cuda(use_cuda)
            t0 = time.perf_counter()
            out, _ = _scan_run(scan, spec, api=api_used)
            _sync_cuda(use_cuda)
            cached_times.append(time.perf_counter() - t0)

        # Warm fresh-lead timings.
        fresh_times = []
        for _ in range(max(1, repeats)):
            scan.clear_leads()
            _sync_cuda(use_cuda)
            t0 = time.perf_counter()
            out_fresh, _ = _scan_run(scan, spec, api=api_used)
            _sync_cuda(use_cuda)
            fresh_times.append(time.perf_counter() - t0)
        stats_fresh = dict(scan.stats)
    finally:
        if prev_backend is None:
            os.environ.pop("KWANTGPU_BACKEND", None)
        else:
            os.environ["KWANTGPU_BACKEND"] = prev_backend

    reduction = stats.get("reduction", stats.get("method", "unknown"))
    err = _error_metrics(out_fresh, ref_t, spec["check_hermiticity"])

    entry: dict[str, Any] = {
        "precision": precision,
        "dtype": str(out.dtype),
        "backend": stats.get("backend", backend),
        "api": api_used,
        "reduction": reduction,
        "method": stats.get("method"),
        "algorithm": stats.get("algorithm"),
        "chunk_bytes": stats.get("chunk_bytes"),
        "compiled": stats.get("compiled"),
        "coefficient_count": stats.get("coefficient_count"),
        "lead_groups": stats_fresh.get("lead_groups"),
        "lead_fallbacks": stats_fresh.get("lead_fallbacks"),
        "compiled_leads": stats_fresh.get("compiled_leads"),
        "wide_blocks": stats_fresh.get("wide_blocks"),
        "reused_lead_groups": stats.get("reused_lead_groups"),
        "cold_s": float(cold_s),
        "warm_cached": _timing_stats(cached_times),
        "warm_fresh": _timing_stats(fresh_times),
        "accuracy": err,
        "raw_stats": stats_fresh,
    }
    if spec["name"] == "hall6":
        rh = hall_resistances(out)
        entry["hall_sample"] = {
            "R_xx_min": float(np.min(rh["R_xx"])),
            "R_xx_max": float(np.max(rh["R_xx"])),
            "R_xy_min": float(np.min(rh["R_xy"])),
            "R_xy_max": float(np.max(rh["R_xy"])),
        }
    return entry


def format_markdown_table(report: dict[str, Any]) -> str:
    lines = [
        "| Device | Size | Sites | Orbs | Pts | Precision | Backend | Reduction | Lead FB | Cold (s) | Warm Cached (ms) | Warm Fresh (ms) | Stock (s) | Speedup (cached) | Max |ΔT| | Unitarity | Nonfinite |",
        "|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dev in report["results"]:
        stock_s = dev.get("stock_single_s")
        stock_str = f"{stock_s:.3f}" if stock_s is not None else "—"
        for run in dev["runs"]:
            cached_s = run["warm_cached"]["median_s"]
            fresh_s = run["warm_fresh"]["median_s"]
            speedup = f"{stock_s / cached_s:.1f}x" if (stock_s and cached_s > 0) else "—"
            acc = run["accuracy"]
            max_err = f"{acc['max_abs']:.2e}" if acc["max_abs"] is not None else "—"
            uni = f"{acc['unitarity_max']:.2e}" if acc["unitarity_max"] is not None else "—"
            lead_fb = run["lead_fallbacks"] if run["lead_fallbacks"] is not None else "—"
            lines.append(
                f"| {dev['name']} | {dev['size']} | {dev['sites']} | {dev['orbitals']} | {dev['points']} "
                f"| {run['precision']} | {run['backend']} | {run['reduction']} | {lead_fb} "
                f"| {run['cold_s']:.3f} | {cached_s * 1e3:.2f} | {fresh_s * 1e3:.2f} "
                f"| {stock_str} | {speedup} | {max_err} | {uni} | {acc['n_nonfinite']} |"
            )
    return "\n".join(lines) + "\n"


def _write_csv(report: dict[str, Any], path: Path) -> None:
    fields = [
        "name",
        "size",
        "dim",
        "norb",
        "n_leads",
        "sites",
        "orbitals",
        "points",
        "stock_single_s",
        "stock_multicore_s",
        "cpu_workers",
        "precision",
        "dtype",
        "backend",
        "reduction",
        "compiled",
        "coefficient_count",
        "lead_groups",
        "lead_fallbacks",
        "compiled_leads",
        "wide_blocks",
        "reused_lead_groups",
        "cold_s",
        "warm_cached_median_s",
        "warm_cached_min_s",
        "warm_cached_max_s",
        "warm_fresh_median_s",
        "warm_fresh_min_s",
        "warm_fresh_max_s",
        "max_abs",
        "p99_abs",
        "p95_abs",
        "median_abs",
        "unitarity_max",
        "n_nonfinite",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for dev in report["results"]:
            for run in dev["runs"]:
                acc = run["accuracy"]
                writer.writerow(
                    {
                        "name": dev["name"],
                        "size": dev["size"],
                        "dim": dev["dim"],
                        "norb": dev["norb"],
                        "n_leads": dev["n_leads"],
                        "sites": dev["sites"],
                        "orbitals": dev["orbitals"],
                        "points": dev["points"],
                        "stock_single_s": dev.get("stock_single_s"),
                        "stock_multicore_s": dev.get("stock_multicore_s"),
                        "cpu_workers": dev.get("cpu_workers"),
                        "precision": run["precision"],
                        "dtype": run["dtype"],
                        "backend": run["backend"],
                        "reduction": run["reduction"],
                        "compiled": run["compiled"],
                        "coefficient_count": run["coefficient_count"],
                        "lead_groups": run["lead_groups"],
                        "lead_fallbacks": run["lead_fallbacks"],
                        "compiled_leads": run["compiled_leads"],
                        "wide_blocks": run["wide_blocks"],
                        "reused_lead_groups": run["reused_lead_groups"],
                        "cold_s": run["cold_s"],
                        "warm_cached_median_s": run["warm_cached"]["median_s"],
                        "warm_cached_min_s": run["warm_cached"]["min_s"],
                        "warm_cached_max_s": run["warm_cached"]["max_s"],
                        "warm_fresh_median_s": run["warm_fresh"]["median_s"],
                        "warm_fresh_min_s": run["warm_fresh"]["min_s"],
                        "warm_fresh_max_s": run["warm_fresh"]["max_s"],
                        "max_abs": acc["max_abs"],
                        "p99_abs": acc["p99_abs"],
                        "p95_abs": acc["p95_abs"],
                        "median_abs": acc["median_abs"],
                        "unitarity_max": acc["unitarity_max"],
                        "n_nonfinite": acc["n_nonfinite"],
                    }
                )


def run_suite(
    devices: list[str],
    *,
    size: str = "medium",
    precisions: list[str] | None = None,
    backend: str = "auto",
    repeats: int = 3,
    warmup: int = 1,
    points: int | None = None,
    cpu_workers: int = 0,
    skip_stock: bool = False,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    precs = ["fp64"] if precisions is None else list(precisions)
    meta = _collect_metadata()
    if backend == "auto":
        import kwantgpu as kg

        eff_backend = "cuda" if kg.cuda_available() else "cpu"
    else:
        eff_backend = backend

    report: dict[str, Any] = {
        "metadata": meta,
        "config": {
            "devices": devices,
            "size": size,
            "precisions": precs,
            "backend": eff_backend,
            "repeats": repeats,
            "warmup": warmup,
            "points": points,
            "cpu_workers": cpu_workers,
            "skip_stock": skip_stock,
        },
        "results": [],
    }

    for name in devices:
        bkw = {"points": points} if points is not None else {}
        system, spec = build_device(name, size=size, **bkw)
        print(
            f"[{name}] size={spec['size']} sites={spec['sites']} "
            f"orbitals={spec['orbitals']} leads={spec['n_leads']} points={spec['points']}",
            flush=True,
        )

        ref_t: np.ndarray | None = None
        stock_single_s: float | None = None
        stock_multicore_s: float | None = None

        if not skip_stock:
            ref_t, stock_single_s = run_stock_single(system, spec)
            print(f"  stock 1-core: {stock_single_s:.3f} s", flush=True)
            if cpu_workers and cpu_workers > 1:
                mc_t, stock_multicore_s = run_stock_multicore(
                    name, size, spec, cpu_workers, build_kwargs=bkw
                )
                mc_err = _error_metrics(mc_t, ref_t, spec["check_hermiticity"])["max_abs"]
                print(
                    f"  stock {cpu_workers}-core: {stock_multicore_s:.3f} s (max |ΔT|={mc_err:.2e})",
                    flush=True,
                )

        runs = []
        for prec in precs:
            entry = run_scan_benchmark(
                system,
                spec,
                precision=prec,
                backend=eff_backend,
                repeats=repeats,
                warmup=warmup,
                ref_t=ref_t,
            )
            acc = entry["accuracy"]
            err_str = f"{acc['max_abs']:.2e}" if acc["max_abs"] is not None else "n/a"
            print(
                f"  scan {prec} ({entry['backend']}, {entry['reduction']}): "
                f"cold={entry['cold_s']:.3f}s "
                f"cached={entry['warm_cached']['median_s'] * 1e3:.2f}ms "
                f"fresh={entry['warm_fresh']['median_s'] * 1e3:.2f}ms "
                f"max|ΔT|={err_str}",
                flush=True,
            )
            runs.append(entry)

        report["results"].append(
            {
                "name": spec["name"],
                "size": spec["size"],
                "dim": spec["dim"],
                "norb": spec["norb"],
                "n_leads": spec["n_leads"],
                "sites": spec["sites"],
                "orbitals": spec["orbitals"],
                "points": spec["points"],
                "observables": spec["observables"],
                "description": spec["description"],
                "stock_single_s": stock_single_s,
                "stock_multicore_s": stock_multicore_s,
                "cpu_workers": cpu_workers if stock_multicore_s is not None else 0,
                "runs": runs,
            }
        )

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "results.json").write_text(json.dumps(report, indent=2))
        _write_csv(report, out_path / "results.csv")
        md = format_markdown_table(report)
        (out_path / "summary.md").write_text(md)
        print(f"\nSaved results to {out_path}/{{results.json,results.csv,summary.md}}")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the 9-device Kwant/KwantGPU benchmark suite.")
    parser.add_argument(
        "--devices",
        nargs="+",
        default=["all"],
        help=f"Device names or 'all'. Choices: {list(DEVICES)}",
    )
    parser.add_argument(
        "--size",
        default="medium",
        choices=("small", "medium", "large", "paper"),
        help="Device size preset (default: medium).",
    )
    parser.add_argument(
        "--precision",
        nargs="+",
        default=["fp64"],
        choices=("fp64", "fp32", "float64", "float32"),
        help="Precisions to benchmark (default: fp64).",
    )
    parser.add_argument(
        "--backend",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Execution backend (default: auto).",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Timed repeats per run.")
    parser.add_argument("--warmup", type=int, default=1, help="Warm-up runs before timing.")
    parser.add_argument("--points", type=int, default=None, help="Override sweep point count.")
    parser.add_argument(
        "--cpu-workers",
        type=int,
        default=0,
        help="Optional multicore CPU Kwant ProcessPoolExecutor worker count.",
    )
    parser.add_argument(
        "--skip-stock",
        action="store_true",
        help="Skip stock Kwant reference runs (useful for huge GPU sweeps).",
    )
    parser.add_argument("--out", default=None, help="Output directory for JSON/CSV/Markdown.")
    args = parser.parse_args(argv)

    if args.devices == ["all"]:
        selected = list(DEVICES)
    else:
        for name in args.devices:
            if name not in DEVICES:
                parser.error(f"Unknown device {name!r}; choose from {list(DEVICES)} or 'all'")
        selected = list(args.devices)

    report = run_suite(
        selected,
        size=args.size,
        precisions=args.precision,
        backend=args.backend,
        repeats=args.repeats,
        warmup=args.warmup,
        points=args.points,
        cpu_workers=args.cpu_workers,
        skip_stock=args.skip_stock,
        out_dir=args.out,
    )
    print("\n" + format_markdown_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
