"""Generate publication-quality vector PDF figures for the KwantGPU paper.

Figures produced
----------------
1. ``fig1_nine_devices_speedup.pdf`` — 9-device speedup (FP64 & FP32 vs 1-core
   and multicore CPU Kwant) + cold vs warm runtime breakdown.
2. ``fig2_accuracy_distributions.pdf`` — 10,000-point FP64 & FP32 ``|ΔT|`` error
   distributions (median / p95 / p99 / max) across all 9 devices with ``1e-8``
   reference line.
3. ``fig3_size_and_batch_scaling.pdf`` — 2-panel figure: (a) runtime & memory
   scaling vs lattice sites (1D/2D/3D), (b) batched throughput (devices/s) vs
   batch size (FP64 vs FP32).
4. ``fig4_majorana_phase_diagram.pdf`` — Disorder-averaged Majorana conductance
   map ``G_LL(V_Z, V_bias)`` + CPU vs GPU time-to-dataset comparison.

Example usage
-------------
    python -m benchmarks.make_figures --results-dir results/paper-a100 \\
        --out-dir results/paper-a100/figures
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

# Okabe-Ito colorblind-safe palette.
OI_BLUE = "#0072B2"
OI_SKY = "#56B4E9"
OI_ORANGE = "#E69F00"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_PURPLE = "#CC79A7"
OI_YELLOW = "#F0E442"
OI_BLACK = "#1A1A1A"
OI_GRAY = "#6C757D"


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text())


def _configure_mpl(matplotlib) -> None:
    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def _short_device(name: str) -> str:
    return {
        "qpc": "QPC",
        "rtd": "RTD",
        "ab_ring": "AB Ring",
        "graphene": "Graphene",
        "hall6": "Hall-6",
        "rashba_spin": "Rashba",
        "majorana_1d": "Maj-1D",
        "planar_jj": "Planar JJ",
        "majorana_3d": "Maj-3D",
    }.get(name, name)


# ---------------------------------------------------------------------------
# Figure 1: 9-device speedup + cold vs warm breakdown
# ---------------------------------------------------------------------------

def plot_fig1(runner_data: dict[str, Any], out_path: Path, plt) -> None:
    results = runner_data.get("results", [])
    if not results:
        return

    names = [_short_device(r["name"]) for r in results]
    x = np.arange(len(names))

    spd64_1c, spd32_1c = [], []
    spd64_mc, spd32_mc = [], []
    cold64_ms, cached64_ms, fresh64_ms = [], [], []
    has_mc = False

    for r in results:
        s1 = r.get("stock_single_s")
        smc = r.get("stock_multicore_s")
        if smc is not None:
            has_mc = True
        by_prec = {run["precision"]: run for run in r.get("runs", [])}
        r64 = by_prec.get("fp64") or by_prec.get("float64")
        r32 = by_prec.get("fp32") or by_prec.get("float32")

        def _spd(ref, run):
            if ref and run and run["warm_cached"]["median_s"] > 0:
                return ref / run["warm_cached"]["median_s"]
            return np.nan

        spd64_1c.append(_spd(s1, r64))
        spd32_1c.append(_spd(s1, r32))
        spd64_mc.append(_spd(smc, r64))
        spd32_mc.append(_spd(smc, r32))

        if r64:
            cold64_ms.append(r64["cold_s"] * 1e3)
            cached64_ms.append(r64["warm_cached"]["median_s"] * 1e3)
            fresh64_ms.append(r64["warm_fresh"]["median_s"] * 1e3)
        else:
            cold64_ms.append(np.nan)
            cached64_ms.append(np.nan)
            fresh64_ms.append(np.nan)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.25, 1.0]})

    if has_mc:
        w = 0.20
        ax1.bar(x - 1.5 * w, spd64_1c, w, label="FP64 vs 1c CPU", color=OI_BLUE)
        ax1.bar(x - 0.5 * w, spd32_1c, w, label="FP32 vs 1c CPU", color=OI_SKY)
        ax1.bar(x + 0.5 * w, spd64_mc, w, label="FP64 vs MC CPU", color=OI_VERMILION)
        ax1.bar(x + 1.5 * w, spd32_mc, w, label="FP32 vs MC CPU", color=OI_ORANGE)
    else:
        w = 0.34
        ax1.bar(x - 0.5 * w, spd64_1c, w, label="FP64 vs 1c CPU", color=OI_BLUE)
        ax1.bar(x + 0.5 * w, spd32_1c, w, label="FP32 vs 1c CPU", color=OI_SKY)

    ax1.axhline(1.0, color=OI_BLACK, linestyle=":", linewidth=1.0, label="Parity (1×)")
    if np.nanmax(np.concatenate([spd64_1c, spd32_1c])) > 20:
        ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=28, ha="right")
    ax1.set_ylabel("Speedup (×, higher is better)")
    ax1.set_title("(a) 9-Device Speedup (Warm Cached)")
    ax1.legend(frameon=False, ncol=2 if has_mc else 1, loc="best")

    w2 = 0.26
    ax2.bar(x - w2, cold64_ms, w2, label="Cold (compile + 1st run)", color=OI_GRAY)
    ax2.bar(x, fresh64_ms, w2, label="Warm (fresh leads)", color=OI_ORANGE)
    ax2.bar(x + w2, cached64_ms, w2, label="Warm (cached leads)", color=OI_GREEN)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=28, ha="right")
    ax2.set_ylabel("Sweep wall time (ms, log scale)")
    ax2.set_title("(b) FP64 Cold vs. Warm Breakdown")
    ax2.legend(frameon=False, loc="best")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: 10,000-point FP64 & FP32 accuracy distributions
# ---------------------------------------------------------------------------

def plot_fig2(val_data: dict[str, Any], out_path: Path, plt) -> None:
    devs = val_data.get("devices", [])
    if not devs:
        return

    names = [_short_device(d["name"]) for d in devs]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    floor = 1e-16

    def _clamp(v):
        if v is None or not math.isfinite(v) or v <= 0:
            return floor
        return max(floor, float(v))

    for offset, prec, color, label in (
        (-0.17, "fp64", OI_BLUE, "FP64"),
        (0.17, "fp32", OI_VERMILION, "FP32"),
    ):
        meds = [_clamp(d[prec]["median"]) for d in devs]
        p95s = [_clamp(d[prec]["p95"]) for d in devs]
        p99s = [_clamp(d[prec]["p99"]) for d in devs]
        maxs = [_clamp(d[prec]["max"]) for d in devs]
        xp = x + offset

        # Vertical whisker from median to max; thick bar from median to p95.
        for xi, m, q95, q99, mx in zip(xp, meds, p95s, p99s, maxs):
            ax.plot([xi, xi], [m, mx], color=color, linewidth=1.1, alpha=0.85)
            ax.plot([xi, xi], [m, q95], color=color, linewidth=4.0, alpha=0.45)
        ax.scatter(xp, meds, color=color, s=26, marker="o", zorder=4, label=f"{label} median")
        ax.scatter(xp, p99s, color=color, s=24, marker="_", linewidths=1.8, zorder=4, label=f"{label} p99")
        ax.scatter(xp, maxs, color=color, s=26, marker="^", zorder=5, label=f"{label} max")

    tol64 = val_data.get("config", {}).get("fp64_tol", 1e-8)
    ax.axhline(tol64, color=OI_BLACK, linestyle="--", linewidth=1.0, label=f"FP64 threshold ({tol64:.0e})")
    ax.set_yscale("log")
    ax.set_ylim(floor * 0.5, 1e-1)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=24, ha="right")
    ax.set_ylabel(r"Absolute transmission error $|\Delta T|$")
    total_pts = val_data.get("overall_fp64", {}).get("count", 0)
    ax.set_title(f"Randomized Validation Error Distributions ({total_pts:,} points vs. stock Kwant)")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.34))

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: 2-panel system-size scaling + batch throughput scaling
# ---------------------------------------------------------------------------

def plot_fig3(scale_data: dict[str, Any], out_path: Path, plt) -> None:
    size_rows = [r for r in scale_data.get("size_scaling", []) if r.get("status") == "ok"]
    batch_rows = [r for r in scale_data.get("batch_scaling", []) if r.get("status") == "ok"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9))

    # Panel (a): Runtime & memory scaling vs lattice sites.
    dim_style = {
        1: (OI_BLUE, "o", "1D Majorana"),
        2: (OI_GREEN, "s", "2D QPC"),
        3: (OI_VERMILION, "^", "3D Majorana"),
    }
    has_vram = any(
        (r.get("fp64") or {}).get("gpu_mem", {}).get("vram_used_bytes")
        for r in size_rows
    )
    ax1_mem = ax1.twinx()
    ax1_mem.spines["top"].set_visible(False)

    for dim, (color, marker, label) in dim_style.items():
        sub = sorted([r for r in size_rows if r["dim"] == dim], key=lambda r: r["actual_sites"])
        if not sub:
            continue
        sites = [r["actual_sites"] for r in sub]
        t64 = [r["fp64"]["warm_cached_s"] * 1e3 for r in sub if r.get("fp64", {}).get("status") == "ok"]
        s64 = [r["actual_sites"] for r in sub if r.get("fp64", {}).get("status") == "ok"]
        if t64:
            ax1.loglog(s64, t64, color=color, marker=marker, linewidth=1.6, markersize=5, label=f"{label} (FP64)")
        cpu_s = [r["cpu_single_s"] * 1e3 for r in sub if r.get("cpu_single_s") is not None]
        cpu_x = [r["actual_sites"] for r in sub if r.get("cpu_single_s") is not None]
        if cpu_s:
            ax1.loglog(cpu_x, cpu_s, color=color, marker=marker, linestyle=":", alpha=0.65,
                       linewidth=1.2, markersize=4, label=f"{label} (CPU)")

        if has_vram:
            mem = [r["fp64"]["gpu_mem"]["vram_used_bytes"] / (1024 ** 2) for r in sub
                   if (r.get("fp64") or {}).get("gpu_mem", {}).get("vram_used_bytes")]
            mx = [r["actual_sites"] for r in sub
                  if (r.get("fp64") or {}).get("gpu_mem", {}).get("vram_used_bytes")]
            if mem:
                ax1_mem.loglog(mx, mem, color=color, linestyle="--", linewidth=1.0, alpha=0.45)
        else:
            mem = [r["fp64"]["cpu_rss_bytes"] / (1024 ** 2) for r in sub
                   if (r.get("fp64") or {}).get("cpu_rss_bytes")]
            mx = [r["actual_sites"] for r in sub
                  if (r.get("fp64") or {}).get("cpu_rss_bytes")]
            if mem:
                ax1_mem.loglog(mx, mem, color=color, linestyle="--", linewidth=1.0, alpha=0.45)

    ax1.set_xlabel("Lattice sites $N$")
    ax1.set_ylabel("Warm sweep time (ms)")
    ax1_mem.set_ylabel("Peak GPU VRAM (MB, dashed)" if has_vram else "Peak CPU RSS (MB, dashed)", color=OI_GRAY)
    ax1_mem.tick_params(axis="y", labelcolor=OI_GRAY)
    ax1.set_title("(a) System-Size Scaling (1D / 2D / 3D)")
    ax1.legend(frameon=False, fontsize=6.8, loc="upper left")

    # Panel (b): Batched throughput vs batch size.
    target_colors = {
        "majorana_1d": OI_BLUE,
        "strip_16x64": OI_GREEN,
        "rashba12": OI_ORANGE,
        "hall24": OI_VERMILION,
    }
    prefer_out = "cupy" if any(r.get("out_mode") == "cupy" for r in batch_rows) else "numpy"
    for target, color in target_colors.items():
        for prec, ls, marker in (("float64", "-", "o"), ("float32", "--", "s")):
            sub = sorted(
                [r for r in batch_rows if r["target"] == target and r["precision"] == prec and r["out_mode"] == prefer_out],
                key=lambda r: r["batch"],
            )
            if not sub:
                continue
            bx = [r["batch"] for r in sub]
            by = [r["devices_per_s"] for r in sub]
            p_lbl = "FP64" if prec == "float64" else "FP32"
            ax2.loglog(bx, by, color=color, linestyle=ls, marker=marker, markersize=4.5, linewidth=1.5,
                       label=f"{_short_device(target)} ({p_lbl})")

    ax2.set_xlabel("Batch size $B$ (devices)")
    ax2.set_ylabel("Throughput (devices/s)")
    ax2.set_title(f"(b) Batched Throughput (`out='{prefer_out}'`)")
    ax2.legend(frameon=False, fontsize=6.8, ncol=2, loc="best")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Majorana conductance map + CPU vs GPU time-to-dataset
# ---------------------------------------------------------------------------

def plot_fig4(maj_data: dict[str, Any], slice_data: dict[str, Any] | None, out_path: Path, plt) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), gridspec_kw={"width_ratios": [1.3, 1.0]})

    if slice_data is not None:
        vzs = np.asarray(slice_data["vzs_mev"], dtype=float)
        biases = np.asarray(slice_data["biases_mev"], dtype=float)
        g_map = np.asarray(slice_data["g_ll_vz_vbias_fp64"], dtype=float).T  # (n_vb, n_vz)
        im = ax1.pcolormesh(
            vzs,
            biases,
            g_map,
            shading="auto",
            cmap="viridis",
            vmin=0.0,
            vmax=max(2.0, float(np.nanmax(g_map)) if g_map.size else 2.0),
        )
        cbar = fig.colorbar(im, ax=ax1, pad=0.02)
        cbar.set_label(r"$\langle G_{LL} \rangle$ ($e^2/h$)")
        # Mark ideal topological phase boundary V_Z = sqrt(mu^2 + Delta_0^2).
        mu_mid = float(slice_data.get("mid_mu_mev", 0.0))
        vz_c = math.sqrt(mu_mid ** 2 + 0.2 ** 2)
        if vzs.min() <= vz_c <= vzs.max():
            ax1.axvline(vz_c, color="white", linestyle="--", linewidth=1.1, label=rf"$V_Z^c \approx {vz_c:.2f}$ meV")
            ax1.legend(frameon=False, loc="upper left", labelcolor="white")
        ax1.set_xlabel(r"Zeeman energy $V_Z$ (meV)")
        ax1.set_ylabel(r"Bias voltage $V_{\mathrm{bias}}$ (meV)")
        ax1.set_title(rf"(a) Majorana $\langle G_{{LL}}(V_Z, V_{{\mathrm{{bias}}}}) \rangle$ ($\mu={mu_mid:.2f}$ meV)")
        ax1.grid(False)
    else:
        ax1.text(0.5, 0.5, "Phase slice JSON missing", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_axis_off()

    ext = maj_data.get("cpu_extrapolation", {})
    fp64 = maj_data.get("fp64", {})
    fp32 = maj_data.get("fp32", {})
    cpu_w = int(ext.get("cpu_workers", 1) or 1)
    labels = ["CPU Kwant\n(1-core)"]
    times_s = [max(1e-6, float(ext.get("cpu_1core_s", 0.0)))]
    colors = [OI_GRAY]
    if cpu_w > 1:
        labels.append(f"CPU Kwant\n({cpu_w}-core)")
        times_s.append(max(1e-6, float(ext.get("cpu_multicore_s", 0.0))))
        colors.append(OI_ORANGE)
    labels.extend(["KwantGPU\n(FP64)", "KwantGPU\n(FP32)"])
    times_s.extend(
        [
            max(1e-6, float(fp64.get("elapsed_s", 0.0))),
            max(1e-6, float(fp32.get("elapsed_s", 0.0))),
        ]
    )
    colors.extend([OI_BLUE, OI_SKY])
    bars = ax2.bar(np.arange(len(labels)), times_s, color=colors, width=0.62)
    ax2.set_yscale("log")
    ax2.set_xticks(np.arange(len(labels)))
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Time to complete dataset (s, log scale)")
    total_evals = maj_data.get("config", {}).get("total_evals", 0)
    ax2.set_title(f"(b) Time-to-Dataset ({total_evals:,} evaluations)")
    for bar, tval in zip(bars, times_s):
        txt = f"{tval:.2f}s" if tval < 60 else (f"{tval/60:.1f}m" if tval < 3600 else f"{tval/3600:.1f}h")
        ax2.text(bar.get_x() + bar.get_width() / 2.0, tval * 1.15, txt, ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_figures(
    *,
    results_dir: str | Path | None = None,
    runner_json: str | Path | None = None,
    validation_json: str | Path | None = None,
    scaling_json: str | Path | None = None,
    majorana_json: str | Path | None = None,
    majorana_slice_json: str | Path | None = None,
    out_dir: str | Path = "results/figures",
) -> list[Path]:
    try:
        import matplotlib
    except ImportError:
        print("WARNING: matplotlib is not installed; skipping PDF figure generation.")
        return []

    _configure_mpl(matplotlib)
    import matplotlib.pyplot as plt

    base = Path(results_dir) if results_dir else None

    def _resolve(explicit: str | Path | None, *candidates: str) -> Path | None:
        if explicit is not None:
            return Path(explicit)
        if base is None:
            return None
        for rel in candidates:
            p = base / rel
            if p.exists():
                return p
        return None

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    p1 = _resolve(runner_json, "runner/results.json", "results.json")
    d1 = _load_json(p1)
    if d1 is not None:
        fp = out_path / "fig1_nine_devices_speedup.pdf"
        plot_fig1(d1, fp, plt)
        generated.append(fp)
        print(f"Wrote {fp}", flush=True)
    else:
        print("Skipping fig1_nine_devices_speedup.pdf (results.json not found)", flush=True)

    p2 = _resolve(validation_json, "validation/validation.json", "validation.json")
    d2 = _load_json(p2)
    if d2 is not None:
        fp = out_path / "fig2_accuracy_distributions.pdf"
        plot_fig2(d2, fp, plt)
        generated.append(fp)
        print(f"Wrote {fp}", flush=True)
    else:
        print("Skipping fig2_accuracy_distributions.pdf (validation.json not found)", flush=True)

    p3 = _resolve(scaling_json, "scaling/scaling.json", "scaling.json")
    d3 = _load_json(p3)
    if d3 is not None:
        fp = out_path / "fig3_size_and_batch_scaling.pdf"
        plot_fig3(d3, fp, plt)
        generated.append(fp)
        print(f"Wrote {fp}", flush=True)
    else:
        print("Skipping fig3_size_and_batch_scaling.pdf (scaling.json not found)", flush=True)

    p4 = _resolve(majorana_json, "majorana/majorana_demo.json", "majorana_demo.json")
    p4s = _resolve(majorana_slice_json, "majorana/majorana_phase_slice.json", "majorana_phase_slice.json")
    d4 = _load_json(p4)
    d4s = _load_json(p4s)
    if d4 is not None:
        fp = out_path / "fig4_majorana_phase_diagram.pdf"
        plot_fig4(d4, d4s, fp, plt)
        generated.append(fp)
        print(f"Wrote {fp}", flush=True)
    else:
        print("Skipping fig4_majorana_phase_diagram.pdf (majorana_demo.json not found)", flush=True)

    return generated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate publication-quality PDF figures for KwantGPU.")
    parser.add_argument("--results-dir", default=None, help="Directory containing runner/validation/scaling/majorana JSONs.")
    parser.add_argument("--runner-json", default=None)
    parser.add_argument("--validation-json", default=None)
    parser.add_argument("--scaling-json", default=None)
    parser.add_argument("--majorana-json", default=None)
    parser.add_argument("--majorana-slice-json", default=None)
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args(argv)

    generated = generate_figures(
        results_dir=args.results_dir,
        runner_json=args.runner_json,
        validation_json=args.validation_json,
        scaling_json=args.scaling_json,
        majorana_json=args.majorana_json,
        majorana_slice_json=args.majorana_slice_json,
        out_dir=args.out_dir,
    )
    print(f"Generated {len(generated)} PDF figure(s) in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
