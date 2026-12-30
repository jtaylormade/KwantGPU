"""Self-contained Google Colab A100 benchmark runner for KwantGPU.

Quick start in a Google Colab A100 cell
---------------------------------------
1. Runtime -> Change runtime type -> **A100 GPU**.
2. Paste and run::

       !nvidia-smi
       !git clone https://github.com/jacob/KwantGPU.git /content/KwantGPU
       %cd /content/KwantGPU
       !python -m benchmarks.colab_a100 --size medium --out /content/results_a100

   Or pass ``--install`` to auto-install CUDA/Kwant dependencies first::

       !python benchmarks/colab_a100.py --install --size large --out /content/results_a100

Outputs ``results.json``, ``results.csv``, ``batch_devices.json``, and
``summary.md`` in ``--out``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd, cwd=str(cwd) if cwd else None)


def _ensure_environment(repo_dir: Path, repo_url: str, install: bool) -> None:
    if not repo_dir.exists():
        print(f"Cloning {repo_url} -> {repo_dir} ...", flush=True)
        _run_cmd(["git", "clone", repo_url, str(repo_dir)])
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    if install:
        _run_cmd(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "kwant",
                "cupy-cuda12x",
                "cuda-python",
                "nvmath-python[cu12]",
            ]
        )
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], cwd=repo_dir)


def _detect_gpu() -> dict:
    info = {"cuda_available": False, "gpu_name": None, "vram_gb": None, "is_a100": False}
    try:
        import cupy as cp

        dev = cp.cuda.Device()
        props = cp.cuda.runtime.getDeviceProperties(dev.id)
        name = props.get("name", b"unknown")
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")
        vram = round(props.get("totalGlobalMem", 0) / (1024 ** 3), 2)
        info.update(
            cuda_available=True,
            gpu_name=name,
            vram_gb=vram,
            cc=f"{props.get('major', '?')}.{props.get('minor', '?')}",
            is_a100="A100" in name.upper(),
        )
    except Exception as exc:
        info["error"] = str(exc)
    return info


def _benchmark_batch_devices(
    *,
    batch_size: int = 256,
    n_sites: int = 120,
    n_energies: int = 16,
    precisions: tuple[str, ...] = ("fp64", "fp32"),
) -> list[dict]:
    """Benchmark ``Scan.batch_devices`` throughput on disordered 1D Majorana wires."""
    import cupy as cp
    import numpy as np

    import kwantgpu as kg
    from benchmarks.devices import TAU_Z, build_majorana_1d

    system, spec = build_majorana_1d(size="medium", n=n_sites, disorder=0.0, points=n_energies)
    energies = spec["energies"]
    params = spec["params"]
    rng = np.random.default_rng(12345)
    deltas = rng.normal(0.0, 0.5, size=(batch_size, n_sites))

    prev_backend = os.environ.get("KWANTGPU_BACKEND")
    os.environ["KWANTGPU_BACKEND"] = "cuda"
    results = []
    try:
        for prec in precisions:
            scan = kg.Scan(system, compile=True, check_hermiticity=False, precision=prec)
            # Warmup.
            _ = scan.batch_devices(
                energies, params=params, onsite_deltas=deltas, matrix_term=TAU_Z, out="cupy"
            )
            cp.cuda.Stream.null.synchronize()

            times = []
            for _ in range(3):
                cp.cuda.Stream.null.synchronize()
                t0 = time.perf_counter()
                out = scan.batch_devices(
                    energies, params=params, onsite_deltas=deltas, matrix_term=TAU_Z, out="cupy"
                )
                cp.cuda.Stream.null.synchronize()
                times.append(time.perf_counter() - t0)

            med_s = float(np.median(times))
            total_solves = batch_size * n_energies
            results.append(
                {
                    "device": "majorana_1d",
                    "n_sites": n_sites,
                    "batch_size": batch_size,
                    "n_energies": n_energies,
                    "total_solves": total_solves,
                    "precision": prec,
                    "dtype": str(out.dtype),
                    "median_s": med_s,
                    "solves_per_s": total_solves / med_s if med_s > 0 else float("inf"),
                    "stats": dict(scan.stats),
                }
            )
            print(
                f"[batch_devices {prec}] B={batch_size} E={n_energies} "
                f"time={med_s:.3f}s throughput={total_solves / med_s:,.0f} solves/s",
                flush=True,
            )
    finally:
        if prev_backend is None:
            os.environ.pop("KWANTGPU_BACKEND", None)
        else:
            os.environ["KWANTGPU_BACKEND"] = prev_backend
    return results


def _format_batch_md(batch_results: list[dict]) -> str:
    if not batch_results:
        return ""
    lines = [
        "\n## `Scan.batch_devices` Throughput (1D Majorana)\n",
        "| Sites | Batch (B) | Energies (E) | Total Solves | Precision | Median (s) | Solves/s |",
        "|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in batch_results:
        lines.append(
            f"| {r['n_sites']} | {r['batch_size']} | {r['n_energies']} | {r['total_solves']} "
            f"| {r['precision']} | {r['median_s']:.3f} | {r['solves_per_s']:,.0f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab A100 runner for the 9-device KwantGPU suite.")
    parser.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--repo-url", default="https://github.com/jacob/KwantGPU.git")
    parser.add_argument("--install", action="store_true", help="Install dependencies and editable repo.")
    parser.add_argument("--size", default="medium", choices=("small", "medium", "large", "paper"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cpu-workers", type=int, default=0)
    parser.add_argument("--skip-stock", action="store_true")
    parser.add_argument("--skip-batch-devices", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out", default="results/colab_a100")
    args = parser.parse_args(argv)

    repo_dir = Path(args.repo_dir).resolve()
    _ensure_environment(repo_dir, args.repo_url, args.install)

    gpu_info = _detect_gpu()
    print(f"GPU detection: {json.dumps(gpu_info)}", flush=True)
    if not gpu_info["cuda_available"]:
        raise RuntimeError(
            "No CUDA GPU detected. In Colab, enable Runtime -> Change runtime type -> A100 GPU."
        )
    if not gpu_info["is_a100"]:
        print(
            f"WARNING: Detected {gpu_info['gpu_name']} (not an A100); continuing anyway.",
            flush=True,
        )

    from benchmarks.devices import DEVICES
    from benchmarks.runner import format_markdown_table, run_suite

    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)

    report = run_suite(
        list(DEVICES),
        size=args.size,
        precisions=["fp64", "fp32"],
        backend="cuda",
        repeats=args.repeats,
        warmup=1,
        cpu_workers=args.cpu_workers,
        skip_stock=args.skip_stock,
        out_dir=out_path,
    )

    batch_results = []
    if not args.skip_batch_devices:
        batch_results = _benchmark_batch_devices(batch_size=args.batch_size)
        (out_path / "batch_devices.json").write_text(json.dumps(batch_results, indent=2))

    md = format_markdown_table(report) + _format_batch_md(batch_results)
    (out_path / "summary.md").write_text(md)
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
