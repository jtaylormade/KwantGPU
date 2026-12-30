"""Regenerate the six PRB figures from the archived benchmarks, without a GPU.

Run .env/bin/python3 paper/make_prb_figures.py from the repository root.
See benchmark_audit.md for reference times and the source limitation in Fig. 5(b).
"""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullLocator

PAPER = Path(__file__).resolve().parent
OUT = PAPER / "figures_prb"
RESULTS = PAPER.parent / "results"
DIRS = {
    "T4": "paper-t4-colab", "L4": "paper-l4-colab",
    "RTX A6000": "paper-a6000-m2connect", "V100": "paper-v100-zaratan",
    "A100": "paper-a100-final", "H100": "paper-h100-final",
}
CPU = "64-Core CPU"
FIG1_H100 = "paper-h100-v3"  # commit aac6bca, stock sweep times and Fig. 7 control
V5 = RESULTS / "paper-h100-v5/out/H100"  # published solver 1240c89, one H100, no repeated solves
SU = {CPU: 64, "H100": 144, "A100": 48, "V100": 12}
COLORS = {
    CPU: "#9CA3AF",          # Light neutral gray (CPU reference)
    "H100": "#76B900",       # Official NVIDIA Green (flagship)
    "A100": "#1F2933",       # NVIDIA Charcoal / Obsidian
    "V100": "#2E6B3E",       # Deep Forest Green
    "RTX A6000": "#0F766E",  # Deep Emerald Teal
    "L4": "#5E8C31",         # Muted Olive Green
    "T4": "#64748B",         # Cool Slate Gray
}
NAMES = {
    "majorana_3d": "3D\nMajorana", "hall6": "Hall\n6 leads", "planar_jj": "Planar\nJJ",
    "qpc": "QPC", "rashba_spin": "Rashba", "ab_ring": "AB ring",
    "graphene": "Graphene", "rtd": "RTD", "majorana_1d": "1D\nMajorana",
}
TARGETS = {"majorana_1d": "1D Majorana", "strip_16x64": "16 × 64 strip",
           "rashba12": "Rashba 12", "hall24": "Hall 24"}
BATCHES = [1, 8, 32, 128, 512, 2048, 8192]
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 10,
    "axes.titlesize": 10, "axes.titlepad": 7, "axes.linewidth": .65,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.edgecolor": "#42484d", "text.color": "#172127",
    "xtick.major.width": .65, "ytick.major.width": .65,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "grid.linewidth": .45, "grid.color": "#d9dfe3",
    "legend.frameon": False, "legend.borderaxespad": 0, "legend.columnspacing": 1.4,
    "legend.handletextpad": .5, "legend.handlelength": 1.7, "pdf.fonttype": 42,
    "lines.markersize": 4.5, "lines.linewidth": 1.5,
}


def read(folder, name):
    return json.loads((RESULTS / DIRS.get(folder, folder) / name).read_text())


def v5(task, key):
    """Median time in ms. A record with a flagged solve was measured again with a slightly shifted input (fix-*)."""
    for path in (V5 / task / f"{key}.json", V5 / "follow" / f"fix-{key}.json"):
        if path.exists():
            r = json.loads(path.read_text())
            if r.get("valid") and not any(c.get("flags") or c.get("repeats") for c in r["calls"]):
                assert np.isclose(r["median_ms"], np.median(r["samples_ms"]))
                return r["median_ms"]
    raise FileNotFoundError(key)


def large_data():
    """Use the same H100-host stock Kwant time for all seven throughput series."""
    data = {}
    for gpu in DIRS:
        separate = gpu in ("L4", "T4")
        filename = "batch_large_mixed" if separate else "batch_large"
        records = read(gpu, filename + "/results.json")["records"]
        data[gpu] = {r["device"]: r for r in records}
        assert len(records) == 9 and set(data[gpu]) == set(NAMES)
    cpu = read("H100", "scaling/cpu_multicore_64_all9_m2connect.json")["results"]
    rates = {r["device"]: next(t["evals_per_s"] for t in r["runs"] if t["cores"] == 64)
             for r in cpu}
    speeds = {}
    for dev, ref in data["H100"].items():
        t = ref["stock_kwant"]["median_ms_per_dev"] / 1000
        speeds[dev] = {CPU: t * rates[dev]}
        for gpu, records in data.items():
            r = records[dev]
            assert all(r[k] == ref[k] for k in ("sites", "orbitals", "size", "batch_size"))
            timing = r["mixed" if gpu in ("L4", "T4") else "float64"]
            expected = "mixed" if gpu in ("T4", "L4", "RTX A6000") else "float64"
            assert timing.get("effective_precision", "float64") == expected
            rate = timing["cupy"]["devices_per_s"]
            assert np.isclose(rate * timing["cupy"]["median_ms"], 1000 * r["batch_size"])
            speeds[dev][gpu] = t * rate
    return dict(sorted(speeds.items(), key=lambda pair: pair[1]["H100"]))


def scaling_data(gpu):
    rows = read(gpu, "scaling/scaling.json")["batch_scaling"]
    return {(r["target"], r["batch"]): r for r in rows
            if r["precision"] == "float64" and r["out_mode"] == "cupy" and r["status"] == "ok"}


def size_data():
    plane = [r for r in read("quadtree-h100", "results.json")["records"]
             if r["workload"] == "sweep64" and r["precision"] == "float64"]
    cubes = {}
    for name in ("cudss_3d_h100.json", "cudss_3d_large_h100.json"):
        for r in read("quadtree-h100", name)["records"]:
            if r["precision"] != "float64":
                continue
            # Smaller cubes have separate forced cuDSS and automatic timings.
            solver = r["gpu"] if "gpu" in r else r["cudss"]
            assert solver["stats"]["solver"] == "cudss_batch"
            count = r["batch_size"] or r["n_points"]
            ratio = r["cpu_per_pt_ms"] * count / solver["median_ms"]
            assert np.isclose(ratio, r["speedups"].get("cudss_vs_cpu", r.get("gpu_speedup_vs_cpu")))
            cubes.setdefault(r["sites"], {})["Batch" if r["batch_size"] else "Sweep"] = ratio
    return sorted(plane, key=lambda r: r["sites"]), dict(sorted(cubes.items()))


def precision_data():
    rows = read("L4", "cudss_3d_l4.json")["records"]
    times = {(r["workload"], r["edge"], r["precision"]): r["median_ms"] for r in rows}
    keys = [(work, n) for work in ("batch_devices", "sweep32") for n in (12, 16, 20)]
    l4 = [[times[w, n, "float64"] / times[w, n, p] for w, n in keys]
          for p in ("float64", "mixed", "float32")]
    # Rounded labels in paper-h100-final/figures/fig9_mixed_precision_3d_cudss.pdf.
    # No raw RTX A6000 3D timing file is present in the archived directories.
    rtx = [[1.] * 6, [1.86, 1.95, 1.97, 1.37, 1.39, 1.58], [3.3, 3.7, 3.8, 2.5, 2.7, 2.9]]
    return {"Colab L4": l4, "RTX A6000": rtx}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, metadata={"Creator": "KwantGPU"})
    plt.close(fig)


def panel(ax, index, title):
    ax.set_title(f"({chr(97 + index)})  {title}", loc="left")


def relative(ax, ticks, *, log=False):
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:,.0f}×"))
    ax.grid(axis="y")


def devices(speeds, fig_number):
    fig, ax = plt.subplots(figsize=(7.05, 3.05 if fig_number == 1 else 2.85))
    fig.subplots_adjust(left=.127, right=.994, top=.875, bottom=.165)
    x = np.arange(len(speeds))
    ax.set_xticks(x, [NAMES[k] for k in speeds])
    ax.set_xlim(-.5, len(x) - .5)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_ylabel("Speedup over 1-core CPU")
    if fig_number == 1:
        for i, gpu in enumerate((CPU, "A100", "H100")):
            values = [s[gpu] for s in speeds.values()]
            bars = ax.bar(x + (i - 1) * .274, values, .25, color=COLORS[gpu], label=gpu)
            ax.bar_label(bars, labels=[f"{v:,.0f}" for v in values], rotation=90, padding=3)
        relative(ax, range(0, 5000, 1000))
        ax.set_ylim(0, 5100)
        name = "fig1_devices_speedup"
    elif fig_number == 4:
        for i, (gpu, marker) in enumerate(zip(DIRS, "vsoD^P")):
            ax.plot(x + (i - 2.5) * .135, [s[gpu] for s in speeds.values()],
                    marker=marker, ls="none", ms=4.65, color=COLORS[gpu], label=gpu)
        relative(ax, [10, 30, 100, 300, 1000, 3000], log=True)
        ax.set_ylim(7, 6000)
        name = "fig4_gpu_tiers"
    else:
        for i, (gpu, weight) in enumerate(SU.items()):
            xpos = x + (i - 1.5) * .206
            values = [s[gpu] / weight for s in speeds.values()]
            if gpu == CPU:
                # A 0.5× bar is less than one point tall at journal scale.
                ax.plot(xpos, values, "o", color="#65737c", ms=4.5, zorder=4,
                        label="64-Core CPU (64 SU/hr)")
            else:
                ax.bar(xpos, values, .19, color=COLORS[gpu], label=f"{gpu} ({weight})")
        ax.axhline(1, color="#383d43", lw=.85, dashes=(4, 3), label="1-core CPU", zorder=1)
        ax.set_ylabel("Relative evaluations per SU")
        relative(ax, range(0, 151, 25))
        ax.set_ylim(-3, 151)
        ax.spines["bottom"].set_visible(False)
        ax.yaxis.get_gridlines()[0].set_visible(False)
        name = "fig6_cost_efficiency"
    handles, labels = ax.get_legend_handles_labels()
    if fig_number == 6:
        handles, labels = handles[:1] + handles[2:] + handles[1:2], labels[:1] + labels[2:] + labels[1:2]
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(.53, .99))
    save(fig, name)


def size_scaling():
    plane, cubes = size_data()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.05, 2.95))
    fig.subplots_adjust(left=.113, right=.977, bottom=.29, top=.87, wspace=.3)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(axis="x")
        ax.set_xlabel("Sites")
    a.set_ylabel("Speedup over 1-core CPU")
    panel(a, 0, "2D strip, 64-point sweep")
    panel(b, 1, "3D cube, cuDSS")
    x = [r["sites"] for r in plane]
    for key, label, color, marker in (("quadtree", "Quadtree", "H100", "o"),
                                       ("chain", "Chain", "A100", "s"),
                                       ("cudss", "cuDSS", "V100", "^")):
        a.plot(x, [r["speedups"][key + "_vs_cpu"] for r in plane],
               marker=marker, color=COLORS[color], label=label)
    first = next(r for r in plane if r["speedups"]["quadtree_vs_chain"] > 1)
    a.axvline(first["sites"], lw=.9, dashes=(2, 3), color="#68747b", zorder=1.6)
    a.set_xticks([3000, 10000, 30000, 100000], ["3,000", "10,000", "30,000", "100,000"])
    a.set_xlim(2350, 152000)
    relative(a, [100, 200, 400, 800], log=True)
    a.set_ylim(70, 875)
    for key, color, marker in (("Sweep", "H100", "o"), ("Batch", "A100", "s")):
        b.plot(list(cubes), [r[key] for r in cubes.values()],
               marker=marker, color=COLORS[color], label=key)
    b.set_xticks([1728, 4096, 8000, 16384, 32768], ["1,728", "4,096", "8,000", "16,384", "32,768"])
    b.set_xlim(1380, 44500)
    relative(b, [60, 100, 150, 200, 300], log=True)
    b.set_ylim(52, 335)
    for ax in (a, b):
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.32), ncol=3, columnspacing=1.)
    save(fig, "fig2_size_scaling")


def batch_scaling(speeds):
    h, a = scaling_data("H100"), scaling_data("A100")
    # No 64-core runs on these four geometries. Use the measured nine-device median.
    ref = np.median([r[CPU] for r in speeds.values()])
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(7.05, 4.45))
    fig.subplots_adjust(left=.136, right=.897, bottom=.126, top=.855, hspace=.38, wspace=.32)
    for i, (ax, (dev, title)) in enumerate(zip(axes.flat, TARGETS.items())):
        panel(ax, i, title)
        ax.set_xscale("log", base=2)
        ax.set_xticks(BATCHES, [f"{x:,}" if x != 2048 else "" for x in BATCHES])
        ax.set_xlim(.72, 11000)
        ax.grid(axis="x")
        relative(ax, [10, 100, 1000, 10000], log=True)
        ax.set_ylim(1, 51000)
        for gpu, records, marker, style, offset in (
                ("H100", h, "o", "-", 3), ("A100", a, "s", "--", -3)):
            y = [records[dev, n]["devices_per_s"] * h[dev, n]["stock_1core_s_per_dev"]
                 for n in BATCHES]
            ax.plot(BATCHES, y, color=COLORS[gpu], label=gpu, marker=marker, ms=4, ls=style)
            ax.annotate(f"{y[-1]:,.0f}×", (BATCHES[-1], y[-1]), xytext=(6, offset),
                        textcoords="offset points", color=COLORS[gpu], va="center")
        ax.axhline(ref, color="#737d85", lw=.9, dashes=(4, 3), label="64-core CPU median")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3)
    fig.supylabel("Speedup over 1-core CPU", x=.007, fontsize=10)
    fig.supxlabel("Batch size", y=.015, fontsize=10)
    save(fig, "fig3_batch_scaling")


def mixed_precision():
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.05, 2.8))
    fig.subplots_adjust(left=.09, right=.994, top=.76, bottom=.215, wspace=.12)
    x = np.array([0, 1, 2, 3.45, 4.45, 5.45])
    for i, (ax, (gpu, data)) in enumerate(zip(axes, precision_data().items())):
        panel(ax, i, gpu)
        for j, (values, color, label) in enumerate(zip(data, (CPU, "H100", "A100"),
                                                       ("Native FP64", "Mixed", "FP32"))):
            ax.bar(x + (j - 1) * .27, values, .248, color=COLORS[color], label=label)
        relative(ax, range(5))
        ax.set_ylim(0, 4.1)
        ax.set_xlim(-.54, 5.99)
        ax.set_xticks(x, ["12³", "16³", "20³"] * 2)
        ax.tick_params(axis="x", length=0, pad=5)
        for xpos, label in [(1, "Batch"), (4.45, "32-point sweep")]:
            ax.text(xpos, -.29, label, ha="center", transform=ax.get_xaxis_transform())
    axes[0].set_ylabel("Speedup over native FP64")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3)
    save(fig, "fig5_mixed_precision")


def wire_times(sites):
    """FP64 paired wire medians in ms, with independent checks of the fastest batch."""
    path = RESULTS / "chain-zaratan-20261227" / {
        100: "samewire-h100.jsonl", 300: "pairedwire-h100.jsonl"}[sites]
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert "H100" in records[0]["gpu"] and records[-1]["complete"]
    assert all(r["pids"] == [str(r["own"])] for r in records if "pids" in r)
    rows = [r for r in records if r.get("length") == sites]
    times = {}
    for r in rows:
        if "batch" not in r:
            continue
        b = r["batch"]
        samples = r["samples_ms"]["paired"]
        assert len(samples) == 11 and b not in times and not r["flags"]
        assert max(r["errors"]["paired"], r["max_difference"]) < 1e-8
        times[b] = np.median(samples)
        assert np.isclose(r["rate"], 1000 * b / times[b])
    check, = [r for r in rows if "audit" in r]
    assert check["peak"] == max(times, key=lambda b: b / times[b])
    audit = check["audit"]
    assert audit["comparator"] == "cudss" and audit["disagreement"]["count"] == check["peak"]
    assert max(audit["stock_errors"]) < 1e-8
    return times


def best_batches():
    """Highest H100 throughput among doubled batches up to 65,536, and B, the smallest batch within 5% of it."""
    ref = {r["device"]: r["stock_kwant"]["median_ms_per_dev"] / 1000
           for r in read("H100", "batch_large/results.json")["records"]}
    cpu = {r["device"]: next(t["evals_per_s"] for t in r["runs"] if t["cores"] == 64)
           for r in read("H100", "scaling/cpu_multicore_64_all9_m2connect.json")["results"]}
    rates = {k: {} for k in ref}
    for dev in ref:
        if dev == "majorana_1d":
            rates[dev] = {b: 1000 * b / ms for b, ms in wire_times(300).items()}
            assert set(rates[dev]) == {2**i for i in range(9, 17)}
            continue
        for path in (V5 / "nine").glob(f"batch-{dev}-*-cupy.json"):
            batch = int(path.stem.split("-")[2])
            rates[dev][batch] = 1000 * batch / v5("nine", path.stem)
    best = {}
    for dev, curve in rates.items():
        peak = max(curve.values())
        size = min(b for b, v in curve.items() if v >= .95 * peak)
        best[dev] = {"B": size, "rate": peak, "H100": peak * ref[dev], CPU: cpu[dev] * ref[dev]}
    return dict(sorted(best.items(), key=lambda pair: pair[1]["H100"]))


def device_sweeps():
    """Fig. 1(a) includes the lead calculation on each warm H100 sweep."""
    path = RESULTS / "lead-setup-20261228" / "fig1-h100.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert "H100" in records[0]["gpu"] and records[-1]["complete"]
    cpu = {r["name"]: r for r in read(FIG1_H100, "runner_large/results.json")["results"]}
    speeds = {}
    for r in records[1:-1]:
        if r["length"] is not None:
            continue
        name = r["name"]
        assert name not in speeds and r["sites"] == cpu[name]["sites"]
        assert r["checked"] == r["points"] == cpu[name]["points"]
        assert not r["flags"] and max(r["error"].values()) < 1e-8
        times = r["samples"]["fresh"]
        assert len(times) == 11 and np.isclose(r["ms"]["fresh"], np.median(times))
        speeds[name] = 1000 * cpu[name]["stock_single_s"] / np.median(times)
    assert set(speeds) == set(NAMES)
    return speeds


ROWS = {**NAMES, "majorana_1d": "1D wire", "majorana_3d": "3D wire", "hall6": "Hall bar",
        "planar_jj": "Planar JJ"}


def device_rows(ax, speeds):
    """Horizontal device axis shared by the one-column nine-device figures."""
    ax.set_yticks(np.arange(len(speeds)), [ROWS[k] for k in speeds], fontsize=8)
    ax.set_ylim(-.55, len(speeds) - .45)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", labelsize=8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}×"))


def devices_column():
    """First-page figure: H100 sweeps of one device, batches, and the 64-core CPUs that match a batch."""
    speeds, sweeps = best_batches(), device_sweeps()
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.65), sharey=True, width_ratios=(1, 1.95))
    fig.subplots_adjust(left=.178, right=.845, top=.855, bottom=.16, wspace=.09)
    batches = [r["H100"] for r in speeds.values()]
    panels = [("(a) One device", [sweeps[k] for k in speeds], COLORS["A100"], 1150, (0, 500)),
              ("(b) Batch", batches, COLORS["H100"], 135000, (0, 40000, 80000))]
    for ax, (title, values, color, right, ticks) in zip(axes, panels):
        bars = ax.barh(np.arange(len(speeds)), values, .64, color=color)
        ax.bar_label(bars, labels=[f"{v:,.0f}×" for v in values], padding=2, fontsize=7.2, weight="bold")
        device_rows(ax, speeds)
        ax.spines["left"].set_color(COLORS[CPU])
        ax.tick_params(axis="y", labelsize=7.8, pad=3)
        ax.tick_params(axis="x", labelsize=7.2)
        ax.set_xlim(0, right)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.grid(axis="x")
        ax.set_title(title, loc="left", fontsize=7.4, pad=4)
    rows = axes[1].get_yaxis_transform()
    for i, r in enumerate(speeds.values()):
        axes[1].text(1.165, i, f"{r['H100'] / r[CPU]:,.0f}", transform=rows, ha="center", va="center", fontsize=8)
    axes[1].text(1.165, len(speeds) - .36, "64-core\nCPUs to\nmatch (b)", transform=rows,
                 ha="center", va="bottom", fontsize=6.8, linespacing=1.08)
    fig.supxlabel("Speedup of one H100 over one CPU core (×)", fontsize=8.2, x=.51, y=.012)
    save(fig, "fig1_devices_column")


def short_wire_cpu_ms():
    """Use the same 120-site control as the other Fig. 7 curves."""
    path = RESULTS / "chain-zaratan-20261227/samewire-h100.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    cpu, = [r["cpu_reference"] for r in rows if "cpu_reference" in r]
    old = read(FIG1_H100, "fig7_reference.json")["devices"]["wire_120"]
    assert cpu["shifts_sha256"]["120"] == old["shifts_sha256"]
    assert cpu["anchor_ms"] == old["archived_ms"]
    times = cpu["samples_ms"]
    assert len(times["100"]) == len(times["120"]) == 40
    ms = np.median(times["100"]) * cpu["anchor_ms"] / np.median(times["120"])
    assert np.isclose(ms, cpu["normalized_ms"])
    return ms


def batch_column(speeds):
    """All four geometries in one panel, H100 only."""
    reference = read(FIG1_H100, "fig7_reference.json")
    data = reference["curves"]
    ref = np.median([r[CPU] for r in speeds.values()])
    fig, ax = plt.subplots(figsize=(3.4, 2.75))
    fig.subplots_adjust(left=.26, right=.955, bottom=.145, top=.975)
    looks = {"majorana_1d": ("100-site Majorana wire", "H100", "o"), "strip_16x64": ("16 × 64 strip", "A100", "s"),
             "rashba12": ("Rashba strip", "RTX A6000", "^"), "hall24": ("Hall bar", "T4", "D")}
    for dev, (label, color, marker) in looks.items():
        points = data[dev]["points"]
        sizes = [p["batch"] for p in points]
        times = wire_times(100) if dev == "majorana_1d" else {
            b: v5("scaling", f"fig7-{dev}-{b}") for b in sizes}
        assert set(times) == set(sizes)
        cpu_ms = short_wire_cpu_ms() if dev == "majorana_1d" else reference["devices"][dev]["normalized_ms"]
        ax.plot(sizes, [cpu_ms * b / times[b] for b in sizes],
                color=COLORS[color], marker=marker, ms=4, label=label)
    ax.axhline(ref, color="#737d85", lw=.9, dashes=(4, 3))
    ax.text(65536, ref * .8, "64-core CPU", ha="right", va="top", fontsize=8, color="#5b656c")
    ax.set_xscale("log", base=2)
    ticks = [1, 8, 64, 512, 4096, 65536]
    ax.set_xticks(ticks, [f"{n:,}" for n in ticks])
    relative(ax, [10, 100, 1000, 10000, 100000], log=True)
    ax.set_ylim(2.5, 300000)
    ax.grid(axis="x")
    ax.tick_params(labelsize=8)
    ax.set_xlabel("Devices per call, $B$", fontsize=9, labelpad=2)
    ax.set_ylabel("Speedup over one CPU core", fontsize=9)
    ax.legend(loc="upper left", fontsize=8, handlelength=1.8, bbox_to_anchor=(.01, 1.))
    save(fig, "fig3_batch_column")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with mpl.rc_context(STYLE):
        speeds = large_data()
        for number in (1, 4, 6):
            devices(speeds, number)
        size_scaling()
        batch_scaling(speeds)
        mixed_precision()
        devices_column()
        batch_column(speeds)
