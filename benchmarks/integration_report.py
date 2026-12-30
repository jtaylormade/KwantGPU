"""Regenerate the markdown timing and accuracy tables from the JSONL logs."""
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path("results/integration")
REF = json.loads((ROOT / "refs.json").read_text())
NAMES = ["qpc", "rtd", "ab_ring", "graphene", "hall6", "rashba_spin",
         "majorana_1d", "planar_jj", "majorana_3d"]
ALL = [*NAMES, "wire100", "strip10", "strip30", "strip100", "cube12", "cube16",
       "cube20", "film_wide"]
LABEL = {"chain": "cyclic", "hermitian_chain": "cyclic H", "fused_oneway": "fused fold",
         "oneway": "fold", "general": "cuDSS", "real_quadtree": "real sweep"}


def rows(gpu, files):
    for f in files.split():
        path = ROOT / f"{gpu}-{f}.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                yield json.loads(line)


def index(gpu, files):
    return {(r["name"], r["b"], r["kind"]): r for r in rows(gpu, files) if "kind" in r}


def table(columns, data):
    lines = ["| " + " | ".join(map(str, row)) + " |"
             for row in (columns, ["---"]*len(columns), *data)]
    return "\n".join(lines) + "\n"


def number(x):
    if x is None:
        return "—"
    if isinstance(x, str):
        return x
    return f"{x:.2f}"


def speed(a, b):
    if not a or not b:
        return "—"
    gain = a/b
    return f"{gain:.2f}" if gain >= .01 else f"{gain:.4f}"


def route(row):
    method = row.get("method") or row.get("route") or row.get("algorithm")
    return LABEL.get(method, method or "—")


def comparison():
    results, sweeps, methods = [], [], []
    ratios = {}
    for gpu in ("h100", "a6000"):
        d = index(gpu, "controls compare compare-v7 compare-final compare-extra equal paired")
        experiments = index(gpu, "screen supp")
        blocks = index(gpu, "blocks")
        for name in ALL:
            ref = REF[name]
            sizes = sorted({b for n, b, k in d if n == name and k == "old"})
            for b in sizes:
                def get(k):
                    return d.get((name, b, k), {})
                def ms(k):
                    return get(k).get("ms")
                old, new = ms("old"), ms("new")
                selected = get("new")
                error = selected.get("error")
                results.append([gpu.upper(), name, b, number(old), number(new), speed(old,new),
                                route(selected), selected.get("retries", "—"),
                                f"{error:.2e}" if error is not None else "—",
                                number(ms("old8")), number(ms("new8")), speed(ms("old8"), ms("new8"))])
                def ex(k):
                    return experiments.get((name, b, k), {})
                def x(k):
                    return ex(k).get("ms")
                def gain(k):
                    if k.startswith("chain") and len(ref["disorder"][0]) > 2 and name in ("film_wide", "hall6"):
                        return "multi"
                    if k != "cudss" and not ref["hermitian"]:
                        return "NH"
                    if k.startswith("real") and not ref["real"]:
                        return "C"
                    if k == "oneway" and len(ref["disorder"][0]) != 2:
                        return "sector"
                    if k.startswith("chain") and "failed" in ex("chain"):
                        return "width"
                    if "failed" in ex(k):
                        return "failed"
                    return speed(ms("matched10"), x(k))
                def block(k):
                    cell = blocks.get((name, b, k), {})
                    if "failed" in cell:
                        return "NH" if not ref["hermitian"] else "failed"
                    return speed(ms("old8"), cell.get("ms"))
                for k in ("chain", "tree", "real"):
                    if x(k) and x(k+"_eager"):
                        ratios.setdefault((gpu, k), []).append(x(k+"_eager")/x(k))
                methods.append([gpu.upper(), name, b, number(ms("matched10")),
                               *[gain(k) for k in ("cudss", "chain_eager", "chain", "tree_eager",
                                  "tree", "fused", "separator", "fill", "refine", "real_eager",
                                  "real", "apf", "oneway")],
                               speed(old, ms("prepared")), block("all"), block("fold"), block("fused"),
                               speed(ms("old8"), ms("new8"))])
            for mode in ("energy", "gate"):
                if mode in ref:
                    a = d.get((name, 64, "old_"+mode), {})
                    b = d.get((name, 64, "new_"+mode), {})
                    sweeps.append([gpu.upper(), name, mode, number(a.get("ms")), number(b.get("ms")),
                                   speed(a.get("ms"), b.get("ms")), route(b),
                                   f"{b['error']:.2e}" if "error" in b else "—"])
    header = """# FP64 comparisons

Each time is the median of synchronized warm calls in milliseconds with CuPy inputs
and outputs. Hardware names refer to an H100 SXM 80 GB and an RTX A6000 48 GB.
The first gain is old time divided by new time with each solver's own defaults.
The last three columns use the same explicit 8 GiB cap. Accuracy is the largest
absolute difference on the **selected** route from three stock Kwant scattering
matrices per case. The [larger audit](checks.md) uses independent orders to choose
additional stock probes. Cyclic H exploits Hermitian symmetry. Fold eliminates
from both ends. A dash means no measurement.

"""
    (ROOT/"comparison.md").write_text(header + table(
        ["GPU", "Device", "B", "Old", "New", "Gain", "Selected", "Retried", "Max error",
         "Old 8", "New 8", "Gain 8"], results) + """
## Vector energy and gate sweeps

64 clean points in one call to `batch_devices`. The old control includes the
empty-delta map bug fix. The much larger ratios here include removing the loop
over clean points. Ordinary `Scan.transmissions` already takes vector inputs.

""" + table(["GPU", "Device", "Sweep", "Old", "New", "Gain", "Selected", "Max error"], sweeps))
    header = """# Method gains over ordinary Scan

Entries are speed factors. 0.50 means twice as slow. The first timing is the
old Scan with a 10 GiB cap, in ms. Graph candidates use up to 10 GiB for their
private pool, with smaller chunks to fit. That pool includes intermediates,
whereas the Scan limit covers formed blocks. Forced cuDSS uses its own memory
estimator and bounds host CSR assembly. Its denominator is also Old 10.
The chain, tree and real pairs compare identical eager and captured arithmetic.
Divide the second gain by the first to isolate capture. The fused tree, spatial
vertex separator, fill, refine, APF and single-incident contact columns include
capture. Prep 2 is the ordinary cyclic code with caching and updated kernels
at the old 2 GiB chain cap, compared with the original default.
The last four gains use the 8 GiB old Scan. Recursive replaces every eligible
solve, fold uses the fused two-ended update, eager fused forces a tree, and
selected includes all guards. The block experiments force the candidate
and include their own numerical guards. See [the kernel study](../blocks/h100/oneway/summary.md)
for additional forced solves on strips and all nine devices.

NH means Hermiticity checking is disabled. C means complex Hamiltonian. Multi
means more than two contacts. Sector requires two leads with one sector each.
Width means the chain compiler found no compact reduction. A dash means
unmeasured. Losses are retained. Numerical accuracy is reported separately
for the selected method only.

"""
    (ROOT/"methods.md").write_text(header + table(
        ["GPU", "Device", "B", "Old 10", "cuDSS", "Chain eager", "Chain graph", "Tree eager",
         "Tree graph", "Fused", "Spatial", "Fill", "Refine", "Real eager", "Real graph", "APF",
         "Incident", "Prep 2", "Recursive", "Fold", "Eager fused", "Selected 8"], methods)
         + "\n## Capture alone\n\n" + table(["GPU", "Arithmetic", "Cases", "Minimum", "Median", "Maximum"],
            [[g.upper(), k, len(rs), number(min(rs)), number(median(rs)), number(max(rs))]
             for (g,k),rs in sorted(ratios.items())]))


def profiles():
    timings, routes, crossover, comparisons, widths = [], [], [], [], []
    for gpu in ("h100", "a100", "a6000"):
        d = index(gpu, "profile profile-final profile-graphene")
        comp = index(gpu, "compare compare-v7 compare-final compare-extra paired")
        blocks = index(gpu, "blocks")
        for name in ALL:
            b = 64 if name == "wire100" else REF[name]["batches"][0]
            def item(k):
                return d.get((name, b, k), {})
            sel = item("selected")
            base = item("baseline")
            if not sel:
                continue
            def t(row, key):
                return number(row.get(key))
            delta = base["ms"]-sel["ms"]
            first = sel["cold_ms"]-base["cold_ms"]
            recoup = 1+max(0, math.ceil(first/delta)) if delta > 0 else "no gain"
            timings.append([gpu.upper(), name, b, route(sel), t(base,"cold_ms"), t(sel,"cold_ms"),
                            t(sel,"plan_ms"), t(sel,"build_ms"), t(sel,"first_ms"),
                            t(base,"ms"), t(sel,"ms"), recoup, t(item("no_cache"),"ms"), t(item("cache"),"ms")])
            if name in NAMES:
                r512 = comp.get((name,512,"new"), blocks.get((name,512,"auto"), {}))
                routes.append([gpu.upper(), name, route(item("sweep")), route(item("tiny")),
                               b, route(sel), route(r512)])
        for b in (128,192,256,320,384,448,512,2048):
            def h(k):
                return blocks.get(("hall6",b,k),{})
            if not h("all"):
                continue
            auto = comp.get(("hall6",b,"new"), h("auto"))
            crossover.append([gpu.upper(), b, *[number(h(k).get("ms")) for k in ("native","width48","all")],
                              h("all")["retries"]//4, number(auto.get("ms"))])
        for (n,b,k), row in blocks.items():
            if k == "fused":
                comparisons.append([gpu.upper(),n,b,*[number(blocks[n,b,method].get("ms"))
                                                       for method in ("native", "all", "fold", "fused")]])
        test = index(gpu,"widths widths-final widths-extra")
        for (n,b,k), auto in test.items():
            if k != "auto":
                continue
            vals = [test[n,b,method].get("ms") for method in ("cyclic","oneway","fold","fused")]
            best = min(x for x in vals if x)
            loss = max(0, auto["ms"]/best-1) if "ms" in auto else float("nan")
            widths.append([gpu.upper(), n, auto["width"], b, *map(number,vals),
                           route(auto), number(auto.get("ms")), f"{loss:.1%}"])
    text = """# Observed dispatch and setup

Ordinary `Scan.transmissions` on the large preset's parameter grid, then
`batch_devices` for one device, the paper batch and 512. Different Scan
instances were used for the setup and warm measurements.

""" + table(["GPU", "Device", "Sweep", "B=1", "Paper B", "Paper", "B=512"],routes)
    text += """
## Setup in ms

Cold is the first solve on a fresh Scan after libraries have warmed. Plan is
the geometry subset of build. Build includes the plan, lead factors and
device-side preparation. First includes any remaining lazy compilation and
library initialization on that process. Compilation is shared across cases
and was not timed in isolation. There is no graph capture, parameter tracing
or dedicated warm-up in the fixed tree. Break-even uses cold time once and
warm time thereafter. The last pair toggles just retention of chain base,
injection tables and coefficients, holding the cyclic solver at 2 GiB.

""" + table(["GPU","Device","B","Route","Old cold","Cold","Plan","Build","First",
             "Old warm","Warm","Break-even calls","No cache","Cache"],timings)
    text += """
## Six-lead crossover at 8 GiB

All recursive includes the 12-wide lead blocks. Retry counts are per invocation,
averaged over the first call and three warm calls. They count individual rejected
inverse blocks, not whole devices. The tree uses native LU.

""" + table(["GPU","B","Native","Recursive W48","All recursive","Retried blocks","Fused tree"],crossover)
    text += """
## Two-ended fold versus tree at 8 GiB

Each entry is a forced route in ms. The QPC real tree appears separately in
the selected-route comparison.

""" + table(["GPU","Device","B","Native cyclic","Recursive cyclic","Fused fold","Fused tree"],comparisons)
    text += """
## Width checks at the default budget

Times include dispatch and checks. Loss measures additional latency against
the fastest forced method. The first six trials informed the compact-chain
exception. The last four geometries per GPU were held out.

""" + table(["GPU","Cross section and length","Width","B","Cyclic","Native fold","Fused fold",
             "Fused tree","Auto","Auto ms","Loss"],widths)
    (ROOT/"routes.md").write_text(text)


def checks():
    data = []
    for gpu in ("h100","a6000"):
        audit = {(r["name"],r["b"]):r for r in rows(gpu,"audit-initial audit check-final check-extra check-more check-paper")
                 if not r["cyclic_control"]}
        for (n,b), row in audit.items():
            if "failed" in row:
                data.append([gpu.upper(),n,b,row["failed"]]+["—"]*12)
                continue
            dist = row["disagreement"]
            stock = row["selected_errors"]
            data.append([gpu.upper(),n,b,route(row),row["retries"],f"{row['retries']/b:.4%}",
                         f"{1000*b/row['ms']:.0f}", row["comparator"],
                         *[f"{dist['quantiles'][key]:.2e}" for key in ("p50","p99","max")],
                         dist["above_1e_minus_8"],stock["count"],stock["nonfinite"],
                         stock["above_1e_minus_8"], f"{stock['quantiles']['max']:.2e}"])
    (ROOT/"checks.md").write_text("""# Selected-route accuracy

For each batch, compare every sector probability against another order or
solver. Sort devices by their maximum absolute disagreement. Call stock Kwant
for the five worst, eight random devices, and every disagreement above 1e−8
or nonfinite result. Disagreements alone do not determine which route is
accurate. JSONL records include the individual stock errors, indices and
additional quantiles. Throughput is one warm call on the audited array and
includes the checks and selective retries. It excludes the independent audit.

""" + table(["GPU","Device","B","Selected","Retries","Fraction","Devices/s","Comparator",
             "Diff p50","Diff p99","Diff max","Diff >1e−8","Stock n","Nonfinite","Stock >1e−8","Stock max"],data))


def contact():
    data, overhead, sweeps = [], [], []
    for gpu in ("h100","a6000"):
        d = index(gpu, "contact")
        for n,b,k in d:
            if k != "old":
                continue
            def ms(name):
                return d.get((n,b,name),{}).get("ms")
            if b == 64:
                data.append([gpu.upper(), n, *[number(ms(name)) for name in (
                    "old", "no_cache", "guarded", "modes", "eager", "replay")],
                    speed(ms("no_cache"), ms("guarded")), speed(ms("guarded"),ms("modes")),
                    speed(ms("eager"),ms("replay"))])
            elif ms("guarded") and ms("unchecked"):
                overhead.append([gpu.upper(), n, b, number(ms("old")), number(ms("unchecked")),
                                 number(ms("guarded")), f"{ms('guarded')/ms('unchecked')-1:+.2%}"])
        for row in rows(gpu, "sweeps"):
            sweeps.append([gpu.upper(),row["name"],row["b"],number(row["old_ms"]),
                           number(row["ms"]),speed(row["old_ms"],row["ms"]),route(row),
                           row["retries"],f"{row['error']:.2e}"])
    text = """# Where the prepared chain gains time

Matched B=64 cases from the earlier chain replay study. Times are milliseconds
with FP64 CuPy inputs and outputs, including validation and synchronization.
The old column uses legacy Scan. The next two columns force cyclic reduction
under the new code, with and without caching the base, weights and shift map.
Modes replaces just the final contact calculation with a solve on open-mode
columns and a projection onto sector probabilities. It uses the graph plan's
stream and includes a status synchronization. Eager and graph use identical
prepared operations on that stream. They precompute the contact ordering,
skip the general call's validation and dispatch, and use the graph's original
health checks. They are controls, not interchangeable guarded defaults.
The last three columns show individual speed factors. Dividing old by graph
also incorporates the changes between the controls.

""" + table(["GPU","Geometry","Old","No cache","Cached","Modes","Eager","Graph",
             "Cache gain","Modes gain","Capture gain"],data)
    text += """
## Cost of the tighter cyclic checks

B=65,536. All three controls use 8 GiB. The unchecked column turns off just
the new retry mask and its subsequent conservation check. Older checks
still run. The last column is the change in latency relative to unchecked
including retries. Small negative differences can occur because enabling
the mask also defers native pivot-status synchronization.

""" + table(["GPU","Device","B","Old","Unchecked","Checked","Latency"],overhead)
    text += """
## Ordinary clean sweeps

The large preset's `Scan.transmissions` calls use cached leads. Old and
new alternate in the same process. Report the median of eleven pairs after
two warm-ups, including the ordinary host output. Check the selected result
at the first, middle and last points against stock Kwant.

""" + table(["GPU","Device","Points","Old","New","Gain","Route","Retries","Max error"],sweeps)
    (ROOT/"contact.md").write_text(text)


if __name__ == "__main__":
    comparison()
    profiles()
    checks()
    contact()
