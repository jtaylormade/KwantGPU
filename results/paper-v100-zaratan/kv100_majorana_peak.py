#!/usr/bin/env python3
"""Focused scratch-side majorana runner for the V100 benchmark (not part of repo).

Runs:
  1. Peak B=8,192 ``majorana_1d`` ``batch_devices`` point using
     ``benchmarks.paper_scaling._run_batch_scaling`` (float64 & float32,
     out=cupy/numpy) plus an FP64-vs-FP32 accuracy check at the peak batch.
  2. The 524,288-evaluation 1D Majorana ML dataset demo via
     ``benchmarks.paper_majorana.run_majorana_demo``.

Writes only JSON/MD artifacts under ``--out`` and removes any ``.npz`` files.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def _delete_npz(root: Path) -> None:
    if not root.exists():
        return
    for p in root.rglob("*.npz"):
        try:
            p.unlink()
            print(f"[cleanup] removed {p}", flush=True)
        except FileNotFoundError:
            pass


def _collect_meta() -> dict:
    import cupy as cp
    import kwant
    import scipy

    props = cp.cuda.runtime.getDeviceProperties(0)
    name = props.get("name", "unknown")
    if isinstance(name, bytes):
        name = name.decode("utf-8", errors="replace")
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": getattr(scipy, "__version__", "unknown"),
        "kwant": getattr(kwant, "__version__", "unknown"),
        "cupy": getattr(cp, "__version__", "unknown"),
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "repo_commit": os.environ.get(
            "KWANTGPU_COMMIT", "bd4d39c2a40080fa4fd8b7f8ae249f68c88acb5a"
        ),
        "gpu_name": name,
        "gpu_total_mb": float(props.get("totalGlobalMem", 0)) / (1024 ** 2),
        "cc": f"{props.get('major', '?')}.{props.get('minor', '?')}",
        "description": (
            "Peak B=8,192 majorana_1d batch_devices point (100-site "
            "majorana_1d scaling target, float64 & float32, out=cupy/numpy), "
            "using benchmarks.paper_scaling._run_batch_scaling."
        ),
    }


def _peak_accuracy(batch: int) -> dict:
    import cupy as cp

    import kwantgpu as kg
    from benchmarks.paper_scaling import _build_batch_target

    cfg = _build_batch_target("majorana_1d", compact=False)
    rng = np.random.default_rng(20261219)
    deltas_np = cfg["sigma"] * rng.standard_normal((int(batch), cfg["delta_width"]))
    deltas = cp.asarray(deltas_np)
    outs: dict[str, np.ndarray] = {}
    for prec in ("float64", "float32"):
        scan = kg.Scan(
            cfg["system"],
            affine=cfg["affine"],
            compile=cfg["compile"],
            check_hermiticity=cfg["check_hermiticity"],
            precision=prec,
        )
        out = scan.batch_devices(
            cfg["energy"],
            params=cfg["params"],
            onsite_deltas=deltas,
            sites=cfg["sites"],
            matrix_term=cfg["matrix_term"],
            out="cupy",
            check_hermiticity=cfg["check_hermiticity"],
        )
        cp.cuda.Stream.null.synchronize()
        outs[prec] = cp.asnumpy(out)
    diff = np.abs(
        outs["float32"].astype(np.float64) - outs["float64"].astype(np.float64)
    )
    return {
        "max_abs_fp32_vs_fp64": float(np.max(diff)),
        "shape": [int(x) for x in outs["float64"].shape],
        "n_elements": int(diff.size),
    }


def _format_md(meta: dict, rows: list[dict], accuracy: dict) -> str:
    lines = [
        "# Majorana `majorana_1d` Peak Batch `B=8,192`\n",
        f"- **GPU**: {meta['gpu_name']} (CC {meta['cc']}, {meta['gpu_total_mb']:.0f} MiB)",
        f"- **Timestamp (UTC)**: {meta['timestamp_utc']}",
        f"- **Accuracy max |T_fp32 - T_fp64|**: `{accuracy['max_abs_fp32_vs_fp64']:.3e}`\n",
        "| Target | Sites | Precision | Batch | Out | Latency (ms) | Dev/s | Speedup vs 1c | VRAM (MB) | Status |",
        "|---|---:|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        if r.get("status") != "ok":
            lines.append(
                f"| {r.get('target', '')} | {r.get('sites', '')} | {r.get('precision', '')} "
                f"| {r.get('batch', '')} | {r.get('out_mode', '')} | — | — | — | — | {r.get('status')} |"
            )
            continue
        gm = r.get("gpu_mem") or {}
        vram_mb = float(gm.get("vram_used_bytes") or 0) / (1024 ** 2)
        lines.append(
            f"| {r['target']} | {r['sites']} | {r['precision']} | {r['batch']} | {r['out_mode']} "
            f"| {r['latency_ms']:.2f} | {r['devices_per_s']:,.1f} "
            f"| {r['speedup_vs_1core']:,.1f}x | {vram_mb:,.1f} | ok |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8192)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = _collect_meta()

    print(
        f"\n=== Majorana peak batch B={args.batch} (majorana_1d scaling target) ===",
        flush=True,
    )
    from benchmarks.paper_scaling import _run_batch_scaling

    t0 = time.perf_counter()
    rows = _run_batch_scaling(
        [int(args.batch)],
        targets=("majorana_1d",),
        backend="cuda",
        cpu_workers=8,
        repeats=3,
    )
    print(f"batch scaling rows done in {time.perf_counter() - t0:.2f}s", flush=True)
    acc = _peak_accuracy(int(args.batch))
    print(
        f"peak B={args.batch} accuracy max|T_fp32-T_fp64|="
        f"{acc['max_abs_fp32_vs_fp64']:.3e}",
        flush=True,
    )
    payload = {
        "metadata": meta,
        "target": "majorana_1d",
        "batch": int(args.batch),
        "rows": rows,
        "accuracy_peak_batch": acc,
    }
    (out / "majorana_batch_peak.json").write_text(json.dumps(payload, indent=2))
    (out / "majorana_batch_peak.md").write_text(_format_md(meta, rows, acc))
    print(
        f"Saved {out / 'majorana_batch_peak.json'} and {out / 'majorana_batch_peak.md'}",
        flush=True,
    )
    _delete_npz(out)

    print(
        "\n=== Majorana 524,288-eval ML dataset demo (float64 & float32) ===",
        flush=True,
    )
    from benchmarks.paper_majorana import run_majorana_demo

    run_majorana_demo(
        n_sites=100,
        n_disorder=32,
        n_mu=16,
        n_vz=32,
        n_vbias=32,
        disorder_mev=1.0,
        correlation_nm=30.0,
        seed=20261219,
        backend="cuda",
        cpu_workers=8,
        validate_count=64,
        batch_chunk=128,
        out_dir=out,
    )
    print(f"Saved Majorana demo into {out}", flush=True)
    _delete_npz(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
