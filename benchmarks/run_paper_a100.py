"""Master orchestrator for the KwantGPU paper validation, scaling & figure suite.

Designed to run end-to-end on a Google Colab A100, an RTX A6000 (`m2connect`),
or locally on CPU in ``--mode smoke``.

Example usage
-------------
Local CPU smoke test::

    OMP_NUM_THREADS=1 python -m benchmarks.run_paper_a100 \\
        --backend cpu --mode smoke --out /tmp/paper-smoke

Full Colab A100 paper run::

    python -m benchmarks.run_paper_a100 \\
        --backend cuda --mode full --cpu-workers 8 --run-upstream-kwant \\
        --out results/paper-a100
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .devices import DEVICES
from .make_figures import generate_figures
from .paper_majorana import run_majorana_demo
from .paper_scaling import run_scaling
from .paper_validation import run_validation
from .runner import format_markdown_table, run_suite


def _cmd_output(cmd: list[str]) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=15).strip()
    except Exception:
        return None


def _collect_full_metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_cores": os.cpu_count(),
        "git_sha": _cmd_output(["git", "rev-parse", "HEAD"]),
        "git_short": _cmd_output(["git", "rev-parse", "--short", "HEAD"]),
        "git_dirty": bool(_cmd_output(["git", "status", "--porcelain"])),
        "nvidia_smi": _cmd_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ]
        ),
        "lscpu": _cmd_output(["lscpu"]),
    }
    versions: dict[str, str | None] = {}
    for pkg in ("numpy", "scipy", "kwant", "cupy", "matplotlib", "nvmath", "cuda", "pytest"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            versions[pkg] = None
    meta["versions"] = versions
    try:
        import cupy as cp

        meta["cuda_runtime_version"] = cp.cuda.runtime.runtimeGetVersion()
    except Exception:
        meta["cuda_runtime_version"] = None
    return meta


def _demote_headings(md: str, section_title: str) -> str:
    out = []
    replaced = False
    for line in md.splitlines():
        if not replaced and line.startswith("# "):
            out.append(f"## {section_title}")
            replaced = True
        elif line.startswith("## "):
            out.append("#" + line)
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def _write_master_report(
    out_path: Path,
    meta: dict[str, Any],
    mode: str,
    backend: str,
    timings: dict[str, float],
    figs: list[Path],
    runner_report: dict[str, Any] | None,
    runner_large_report: dict[str, Any] | None,
    val_report: dict[str, Any] | None,
    scale_report: dict[str, Any] | None,
    maj_report: dict[str, Any] | None,
) -> Path:
    v = meta.get("versions", {})
    cpu_model = "unknown"
    if meta.get("lscpu"):
        for line in meta["lscpu"].splitlines():
            if line.lower().startswith("model name:"):
                cpu_model = line.split(":", 1)[1].strip()
                break

    lines = [
        "# KwantGPU Paper Evaluation Report\n",
        f"- **Generated (UTC):** {meta['timestamp_utc']}",
        f"- **Mode:** `{mode}` | **Backend:** `{backend}`",
        f"- **Git:** `{meta.get('git_short') or 'unknown'}` (dirty={meta.get('git_dirty')})",
        f"- **Host:** `{meta['hostname']}` ({meta['os']})",
        f"- **CPU:** {cpu_model} ({meta['cpu_cores']} logical cores)",
        f"- **GPU (`nvidia-smi`):** `{meta.get('nvidia_smi') or 'none'}`",
        f"- **Software:** Python `{meta['python']}`, NumPy `{v.get('numpy')}`, SciPy `{v.get('scipy')}`, "
        f"Kwant `{v.get('kwant')}`, CuPy `{v.get('cupy')}`, CUDA runtime `{meta.get('cuda_runtime_version')}`, "
        f"Matplotlib `{v.get('matplotlib')}`\n",
        "## Stage Wall Times\n",
        "| Stage | Wall Time (s) |",
        "|---|---:|",
    ]
    for stage, dt in timings.items():
        lines.append(f"| `{stage}` | {dt:.2f} |")
    lines.append(f"| **Total** | **{sum(timings.values()):.2f}** |\n")

    if runner_report is not None:
        lines.append("## 1. Nine-Device Benchmark Suite (`medium` / primary)\n")
        lines.append(format_markdown_table(runner_report))

    if runner_large_report is not None:
        lines.append("## 1b. Nine-Device Benchmark Suite (`large`)\n")
        lines.append(format_markdown_table(runner_large_report))

    if val_report is not None:
        val_md = out_path / "validation" / "validation_summary.md"
        if val_md.exists():
            lines.append("\n" + _demote_headings(val_md.read_text(), "2. Validation & API Compatibility"))

    if scale_report is not None:
        sc_md = out_path / "scaling" / "scaling_summary.md"
        if sc_md.exists():
            lines.append("\n" + _demote_headings(sc_md.read_text(), "3. System-Size & Batch-Size Scaling"))

    if maj_report is not None:
        mj_md = out_path / "majorana" / "majorana_demo.md"
        if mj_md.exists():
            lines.append("\n" + _demote_headings(mj_md.read_text(), "4. Large-Scale 1D Majorana Dataset"))

    lines.extend(["\n## 5. Publication Figures\n"])
    if figs:
        for fp in figs:
            lines.append(f"- `{fp.relative_to(out_path)}`")
    else:
        lines.append("- None generated (see logs).")

    lines.extend(
        [
            "\n## 6. Limitations & CPU Fallbacks\n",
            "- `greens_function`, `wave_function`, and `ldos` pass through directly to `kwant.solvers.common` (CPU-delegated; exact parity verified in `validation/validation.json`).",
            "- `majorana_1d` is non-Hermitian (retarded self-energy); scattering-matrix unitarity is therefore omitted for `majorana_1d` while accuracy vs. stock `kwant.smatrix` is measured directly.",
            "- On CPU-only environments, GPU VRAM fields are `null` and `out='cupy'` is replaced by `out='numpy'`.",
            "- System-size and batch-size sweeps gracefully halt per dimension/target on OOM and record the exact boundary.",
            "\n## 7. Reproduction Commands\n",
            "```bash",
            "# Local CPU smoke check",
            "OMP_NUM_THREADS=1 python -m benchmarks.run_paper_a100 --backend cpu --mode smoke --out /tmp/paper-smoke",
            "",
            "# Full Colab A100 / RTX A6000 run",
            "python -m benchmarks.run_paper_a100 --backend cuda --mode full --cpu-workers 8 --run-upstream-kwant --out results/paper-a100",
            "```",
        ]
    )

    report_path = out_path / "PAPER_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n")
    return report_path


def run_all(
    *,
    out_dir: str | Path,
    mode: str = "full",
    backend: str = "auto",
    cpu_workers: int = 0,
    run_upstream_kwant: bool = False,
    skip_stages: set[str] | None = None,
) -> dict[str, Any]:
    import kwantgpu as kg

    skips = set() if skip_stages is None else set(skip_stages)
    eff_backend = ("cuda" if kg.cuda_available() else "cpu") if backend == "auto" else backend
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    is_smoke = mode == "smoke"

    print(f"=== KwantGPU Paper Suite: mode={mode} backend={eff_backend} out={out_path} ===", flush=True)
    t_meta0 = time.perf_counter()
    meta = _collect_full_metadata()
    (out_path / "metadata.json").write_text(json.dumps(meta, indent=2))
    timings: dict[str, float] = {"metadata": time.perf_counter() - t_meta0}

    runner_report = None
    runner_large_report = None
    if "runner" not in skips:
        t0 = time.perf_counter()
        if is_smoke:
            runner_report = run_suite(
                list(DEVICES),
                size="small",
                precisions=["fp64", "fp32"],
                backend=eff_backend,
                repeats=1,
                warmup=0,
                points=2,
                cpu_workers=0,
                skip_stock=False,
                out_dir=out_path / "runner",
            )
        else:
            runner_report = run_suite(
                list(DEVICES),
                size="medium",
                precisions=["fp64", "fp32"],
                backend=eff_backend,
                repeats=5,
                warmup=1,
                cpu_workers=cpu_workers,
                skip_stock=False,
                out_dir=out_path / "runner",
            )
            if eff_backend == "cuda":
                runner_large_report = run_suite(
                    list(DEVICES),
                    size="large",
                    precisions=["fp64", "fp32"],
                    backend=eff_backend,
                    repeats=3,
                    warmup=1,
                    cpu_workers=cpu_workers,
                    skip_stock=False,
                    out_dir=out_path / "runner_large",
                )
        timings["runner"] = time.perf_counter() - t0

    val_report = None
    if "validation" not in skips:
        t0 = time.perf_counter()
        val_report = run_validation(
            total_points=90 if is_smoke else 10000,
            size="small",
            backend=eff_backend,
            cpu_workers=1 if is_smoke else max(1, cpu_workers),
            smatrix_subset=18 if is_smoke else 90,
            run_upstream_kwant=run_upstream_kwant,
            out_dir=out_path / "validation",
        )
        timings["validation"] = time.perf_counter() - t0

    scale_report = None
    if "scaling" not in skips:
        t0 = time.perf_counter()
        scale_report = run_scaling(
            sizes=[100, 300] if is_smoke else [100, 300, 1000, 3000, 10000, 30000, 100000],
            batches=[1, 8] if is_smoke else [1, 8, 32, 128, 512, 2048, 8192],
            backend=eff_backend,
            cpu_workers=0 if is_smoke else cpu_workers,
            points=2 if is_smoke else 8,
            repeats=1 if is_smoke else 3,
            max_cpu_sites=300 if is_smoke else 10000,
            compact_batch=is_smoke,
            out_dir=out_path / "scaling",
        )
        timings["scaling"] = time.perf_counter() - t0

    maj_report = None
    if "majorana" not in skips:
        t0 = time.perf_counter()
        maj_report = run_majorana_demo(
            n_sites=40 if is_smoke else 100,
            n_disorder=2 if is_smoke else 32,
            n_mu=2 if is_smoke else 16,
            n_vz=4 if is_smoke else 32,
            n_vbias=4 if is_smoke else 32,
            backend=eff_backend,
            cpu_workers=max(1, cpu_workers),
            validate_count=8 if is_smoke else 64,
            batch_chunk=16 if is_smoke else 128,
            out_dir=out_path / "majorana",
        )
        timings["majorana"] = time.perf_counter() - t0

    figs: list[Path] = []
    if "figures" not in skips:
        t0 = time.perf_counter()
        figs = generate_figures(
            results_dir=out_path,
            out_dir=out_path / "figures",
        )
        timings["figures"] = time.perf_counter() - t0

    report_path = _write_master_report(
        out_path, meta, mode, eff_backend, timings, figs,
        runner_report, runner_large_report, val_report, scale_report, maj_report,
    )
    print(f"\n=== Completed! Master report: {report_path} ===", flush=True)
    return {"report_path": str(report_path), "timings": timings, "figures": [str(f) for f in figs]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the complete KwantGPU paper benchmark suite.")
    parser.add_argument("--out", default="results/paper-a100")
    parser.add_argument("--mode", default="full", choices=("full", "smoke"))
    parser.add_argument("--backend", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--cpu-workers", type=int, default=0)
    parser.add_argument("--run-upstream-kwant", action="store_true")
    parser.add_argument(
        "--skip-stages",
        nargs="*",
        default=[],
        choices=("runner", "validation", "scaling", "majorana", "figures"),
    )
    args = parser.parse_args(argv)

    run_all(
        out_dir=args.out,
        mode=args.mode,
        backend=args.backend,
        cpu_workers=args.cpu_workers,
        run_upstream_kwant=args.run_upstream_kwant,
        skip_stages=set(args.skip_stages),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
