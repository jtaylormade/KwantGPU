"""Regenerate the manuscript graphics and tables from checked JSON records."""
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator, ScalarFormatter
import numpy as np

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT))
from qpc import qpc_grid

GREEN, DARK, INK, GRAY = "#76B900", "#396000", "#141617", "#676D70"
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
                     "axes.linewidth": .7, "lines.linewidth": 1.55, "xtick.major.size": 3,
                     "ytick.major.size": 3, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "legend.fontsize": 8, "axes.axisbelow": True,
                     "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK})


def read(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text())


def title(ax, letter, label):
    ax.set_title(f"({letter})  {label}", weight="bold", loc="left", pad=9, fontsize=9)


def save(fig, name):
    fig.savefig(PAPER / "figures" / (name+".pdf"), bbox_inches="tight", pad_inches=.035, dpi=320)
    plt.close(fig)


def qpc():
    d = read("wire/session-native-qpc")
    g = qpc_grid(d["width"], d["energy"])
    v = g.onsite - 4 + d["gates"][8] * g.envelope.reshape(g.onsite.shape)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 1.78), gridspec_kw={"wspace": .35})
    colors = LinearSegmentedColormap.from_list("gate", ["#f7f8f6", "#c8e58e", GREEN, "#395718", INK])
    im = a.imshow(v.T, origin="lower", aspect="auto", extent=(0, 512, 0, 256), cmap=colors)
    a.contour(np.arange(512)+.5, np.arange(256)+.5, v.T, levels=[d["energy"]], colors="white",
              linewidths=.95, linestyles="dashed")
    a.set(xticks=[0,128,256,384,512], yticks=[0,128,256], xlabel=r"Position $x/a$", ylabel=r"$y/a$")
    cb = fig.colorbar(im, ax=a, fraction=.055, pad=.045, ticks=[0,.4,.8])
    cb.ax.tick_params(labelsize=7)
    cb.ax.set_title(r"$U/t$", fontsize=8, pad=5)
    title(a, "a", "Gate potential")
    b.grid(axis="y", color="#e0e1e1", linewidth=.6)
    b.plot(d["gates"], d["reference_transmissions"], c=INK, label="Kwant")
    b.plot(d["gates"], d["transmissions"], "o", ms=4.2, mec=DARK, mew=.55, mfc=GREEN,
           label="Split wire", linestyle="none")
    b.set(xlabel=r"Saddle gate $g/t$", ylabel=r"$G/(e^2/h)$", yticks=range(5),
          xticks=[.33,.35,.37,.39,.41], ylim=(-.17,4.28))
    b.legend(loc="upper right", borderaxespad=.2, handlelength=1.6)
    title(b, "b", "Conductance through the constriction")
    save(fig, "constriction")


def geometry():
    fig, ax = plt.subplots(figsize=(3.5, 1.10))
    ax.set(xlim=(-1.65,10.65), ylim=(-1.6,4.65))
    ax.axis("off")
    for x in (-1.62,9.32):
        ax.add_patch(Rectangle((x,-.3),1.30,3.6,fc="#e9ece9",ec="none"))
    for j in range(4):
        ax.plot(range(10),[j]*10,color=GRAY, lw=.65,zorder=1)
        ax.plot([4,5],[j,j], color=DARK,lw=2.2,zorder=1)
        ax.scatter(range(10), [j]*10, s=11, color=GRAY, zorder=2)
    for i in range(10):
        ax.plot([i,i], [0,3], c=GRAY, lw=.65, zorder=1)
    for i in (0,4,5,9):
        ax.scatter([i]*4,range(4),s=23,fc=GREEN,ec=INK,lw=.65,zorder=3)
    for x in (-.97,9.97):
        ax.text(x,1.5,"Lead",rotation=90,ha="center",va="center",fontsize=7.5)
    for x, text in [(2,"Left interior"), (7,"Right interior")]:
        ax.text(x,4.06,text,fontsize=7.5,ha="center")
    for x, text in [(0,"Contact"), (4.5,"Complex link"), (9,"Contact")]:
        ax.text(x,-1.25,text,color=DARK,fontsize=7.3,weight="bold",ha="center")
    save(fig,"split")


def scaling():
    ws = [32,64,128,256,512,1024]
    cpu = [read(f"wire/scale-stock-{w}") for w in ws]
    gpu = [read(f"wire/scale-single-{w}") for w in ws]
    fig, (a,b) = plt.subplots(1, 2, figsize=(6.85, 1.97), gridspec_kw={"wspace": .36})
    for ax in a,b:
        ax.set_xscale("log",base=2)
        ax.set_xticks(ws, list(map(str,ws)))
        ax.set_xlabel(r"Width $W/a$")
        ax.set_yscale("log")
        ax.grid(axis="y", color="#e0e1e1", linewidth=.55)
        ax.yaxis.set_minor_locator(NullLocator())
    a.plot(ws, [d["total_s"] for d in cpu], "-s", c=INK, ms=4.,label="Kwant")
    a.plot(ws, [d["total_s"] for d in gpu], "-o", c=GREEN, mec=DARK, mew=.6, ms=5.,label="Split wire")
    a.set_ylabel("Two-point sweep (s)")
    a.set_yticks([.1,1,10,100],["0.1","1","10","100"])
    a.legend(loc="upper left",borderaxespad=.25)
    title(a,"a","Time including initialization")
    b.plot(ws, [d["max_error_s"] for d in gpu], "-o", c=GREEN, mec=DARK, mew=.6, ms=5.,
           label=r"$\max|S-S_{\rm Kwant}|$")
    b.plot(ws, [d["max_unitarity_error"] for d in gpu], "--s", c=INK, ms=4.,
           label=r"$\max|S^\dagger S-I|$")
    b.set(ylim=(1.e-14,2.e-8), ylabel="Maximum absolute error",
          yticks=[1e-14,1e-12,1e-10,1e-8])
    b.legend(loc="upper left", borderaxespad=.25)
    title(b,"b","Amplitude and unitarity checks")
    save(fig,"scaling")


def samples(label):
    if label == "stock":
        return [read("pipeline/pipeline-stock-1")] + [read(f"dropin/paper-stock-{i}") for i in [2,3]]
    return [read(f"dropin/paper-{label}-{i}") for i in [1,2,3]]


def times(label):
    return np.array([d["total_s"] for d in samples(label)])


def tables():
    rows = []
    for key,name in (("stock","Kwant"),("alias","Import only"),
                     ("batch","Batch"),("affine","Affine wire"),("grid","Array wire")):
        t = times(key)
        error = max(d.get("max_error_s",0.) for d in samples(key))
        if error:
            assert error < 1e-8 and max(d["max_error_t"] for d in samples(key)) < 1e-8
            m,e = f"{error:.1e}".split("e")
            err = rf"${m}\times 10^{{{int(e)}}}$"
        else:
            err = "---"
        rows.append(rf"{name} & {np.median(t):.2f} & {min(t):.2f}--{max(t):.2f} & "
                    rf"{np.median(times('stock'))/np.median(t):.1f}$\times$ & {err} \\")
    (PAPER/"timings.tex").write_text("\n".join(rows)+"\n")
    rows = []
    for case, label in [("hall","Hall junction"),("rashba","Rashba wire"),("etched","Etched neck")]:
        for w in [24,48]:
            prefix = f"{case}-{w}-"
            methods = ["stock","alias","batch"]
            t = [np.median(times(prefix+m)) for m in methods]
            runs = [d for m in methods[1:] for d in samples(prefix+m)]
            error = max(d["max_error_s"] for d in runs)
            assert error < 1e-8 and max(d["max_error_t"] for d in runs) < 1e-8
            m, e = f"{error:.1e}".split("e")
            rows.append(rf"{label} & {w} & {t[0]:.3f} & {t[1]:.3f} & {t[2]:.3f} & "
                        rf"${m}\times 10^{{{int(e)}}}$ \\")
    (PAPER/"controls.tex").write_text("\n".join(rows)+"\n")


if __name__ == "__main__":
    qpc()
    geometry()
    scaling()
    tables()
