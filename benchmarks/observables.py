"""Serial Kwant vs FP64 observables, including host results and setup times.

Run via ./run.sh -m benchmarks.observables --out measurements.jsonl
Use --screen for route controls. Resume with the same file. --extend doubles
still-improving capped batches once per invocation. For a GPU-only
change on the same machine, --stock-times reuses the previous one-core
timings but recomputes each reference array.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import kwant
import numpy as np

import kwantgpu as kg
from .batch_large import DEVICE_CONFIG, TAU_Z, _build_perturbed_ref
from .devices import build_device
from .integration import STRIPS, CUBES, bulk

KINDS = ("wave_function", "ldos", "greens_function")
CASES = [*DEVICE_CONFIG, *STRIPS, *CUBES, "cube24"]


def case(name):
    term, check, sigma = None, True, .15
    if name in DEVICE_CONFIG:
        sys, spec = build_device(name, "large")
        mid = spec["points"] // 2
        e = float(spec["energies"][mid])
        p = spec["params"][mid]
        check = spec["check_hermiticity"]
        cfg = DEVICE_CONFIG[name]
        sigma = cfg["disorder"]
        if cfg["bdg"]:
            term = TAU_Z
    else:
        e, p = float(np.linspace(.5, 2.5, 64)[32]), {}
        if name in STRIPS:
            sys = bulk(*STRIPS[name][:2], 2)
        elif name.startswith("wire"):
            w = int(name[4:])
            sys = bulk(w, 2*w, 2)
        else:
            w = int(name[4:])
            sys = bulk(w, w, 3)
    return sys, e, p, check, term, sigma


def values(kind, obj, nleads):
    if kind == "wave_function":
        return np.concatenate([obj(i) for i in range(nleads)])
    if kind == "greens_function":
        return obj.data
    return obj


def timing(call):
    # First sample includes fresh Scan setup and lead assembly. It is also
    # the first of two warm-up calls. All outputs are CPU-resident here.
    times = []
    for i in range(7):
        t = perf_counter()
        result = call()
        times.append(perf_counter() - t)
        if i < 6:
            del result
    return dict(first=times[0], median=float(np.median(times[2:])), samples=times[2:]), result


def error(a, b):
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.max(abs(a - b), initial=0) / max(np.max(abs(b), initial=0), 1e-300))


def measure(name, args, write, done, resume, stock_times):
    import cupy as cp
    from _kwantgpu import interior

    system, energy, params, check, term, sigma = case(name)
    n = len(system.sites)
    leads = len(system.leads)
    rng = np.random.default_rng(12)
    es = np.linspace(energy - .0031, energy + .0031, 4 if n < 10000 else 2)
    points = [dict(params, bias=float(e)) if name == "majorana_1d" else params for e in es]
    delta = rng.normal(0., sigma, (2, n))
    refs = None
    original = interior._candidates
    # Plain scalar calls include assembly each time. Capture the method
    # selected by the real public API without changing its return object.
    selected = {}
    solve = interior.solve

    def observe(*a, **kw):
        result = solve(*a, **kw)
        selected.update(a[8])
        return result

    interior.solve = observe
    for kind in args.kinds:
        if not check and kind == "ldos":
            continue
        for mode in args.modes:
            tag = (name, kind, mode)
            if tag in done:
                continue
            common = dict(device=name, sites=n, orbitals=system.site_ranges[-1][-1],
                          kind=kind, mode=mode, stock=kwant.solvers.default.smodule.__name__)
            batch = mode == "batch"
            sweep = mode == "sweep"
            if batch and refs is None:
                refs = [_build_perturbed_ref(system, params, row, term) for row in delta]

            def stock():
                inputs = ([(s, energy, params) for s in refs] if batch else
                          [(system, e, p) for e, p in zip(es, points)] if sweep else
                          [(system, energy, params)])
                return [values(kind, getattr(kwant, kind)(s, e, params=p,
                              check_hermiticity=check), leads) for s, e, p in inputs]

            if tag in stock_times:
                old = stock_times[tag]
                if any(old[key] != value for key, value in common.items()):
                    raise ValueError(f"Stock configuration changed for {tag}")
                cpu, reference = old["cpu"], stock()
                if old["cpu_points"] != len(reference) or old["output_bytes"] != reference[0].nbytes:
                    raise ValueError(f"Stock output shape changed for {tag}")
                common.update(stock_job=old.get("stock_job", old["job"]))
            else:
                cpu, reference = timing(stock)
            cpu_points = len(reference)
            common.update(cpu=cpu, cpu_points=cpu_points, job=os.environ.get("SLURM_JOB_ID"))
            routes = ("cudss", "chain", "quadtree") if args.screen else ("auto",)
            for route in routes:
                if route == "chain" and (len(system.leads) != 2 or name in
                                         ("strip100", "cube16", "cube20", "cube24")):
                    continue
                if route == "quadtree" and len(system.sites[0].pos) != 2:
                    continue
                interior._candidates = (original if route == "auto" else
                                        lambda *a: () if route == "cudss" else (route,))
                count = (min(32, max(2, 2**28 // max(1, reference[0].nbytes)))
                         if args.screen and batch else cpu_points)
                best = 0.
                if batch and tag in resume:
                    previous = resume[tag]
                    best = previous["count"] / previous["gpu"]["median"]
                    count = previous["count"] * 2
                while True:
                    scan = kg.Scan(system, check_hermiticity=check)
                    kw = dict(energy=es if sweep else energy, params=points if sweep else params)
                    if batch:
                        rng = np.random.default_rng(12)
                        kw.update(onsite_deltas=rng.normal(0., sigma, (count, n)), matrix_term=term)

                    def gpu():
                        if mode == "single":
                            obj = getattr(kg, kind)(system, check_hermiticity=check, **kw)
                        else:
                            obj = getattr(scan, kind)(**kw)
                        if batch:
                            return obj
                        return [values(kind, item, leads) for item in (obj if sweep else [obj])]

                    run, result = timing(gpu)
                    err = max(error(result[i], b) for i, b in enumerate(reference))
                    rate = count / run["median"]
                    speedup = cpu["median"] * rate / cpu_points
                    # Check the size after each doubling. Leave room for
                    # copies and the two stock references on a 64 GiB node.
                    limit = 2**33 if args.extend else 2**31
                    cap = count * (reference[0].nbytes + n*8) >= limit
                    cap |= count >= (262144 if args.extend else 32768)
                    # A second doubling in the same job could take minutes.
                    # On extension, give each capped case one more size.
                    cap |= run["median"] >= 15 or (args.extend and tag in resume)
                    stop = (not batch or args.screen or rate <= best or cap)
                    record = dict(common, route=route, gpu=run,
                                  count=count, speedup=speedup, error=err, stats=selected,
                                  output_bytes=reference[0].nbytes, capped=cap,
                                  done=stop and route == "auto")
                    write(record)
                    print(name, kind, mode, route, selected["method"], count,
                          f'{speedup:.3g}x {err:.3g} err {run["median"]:.4g}s',
                          selected["retries"], flush=True)
                    if not err <= 1e-9:
                        raise ArithmeticError(f"Stock disagreement {err} for {tag}")
                    del result
                    scan.clear()
                    if stop:
                        break
                    best = rate
                    count *= 2
                gc.collect()
                cp.get_default_memory_pool().free_all_blocks()
            del reference
    interior._candidates = original
    interior.solve = solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--names", nargs="+", default=CASES)
    parser.add_argument("--kinds", nargs="+", default=KINDS)
    parser.add_argument("--modes", nargs="+", default=["single", "sweep", "batch"])
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--stock-times", type=Path)
    args = parser.parse_args()
    os.environ["KWANTGPU_BACKEND"] = "cuda"
    if any(os.environ.get(key) != "1" for key in
           ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise ValueError("Set all BLAS/OpenMP thread counts to 1")
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    print(platform.platform(), kwant.__version__, core, flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    stock_times = {}
    if args.stock_times:
        for line in args.stock_times.read_text().splitlines():
            row = json.loads(line)
            if row["route"] == "auto":
                stock_times[row["device"], row["kind"], row["mode"]] = row
    done, resume = set(), {}
    if args.out.exists() and not args.screen:
        for line in args.out.read_text().splitlines():
            row = json.loads(line)
            key = row["device"], row["kind"], row["mode"]
            if row["route"] != "auto":
                continue
            if row["mode"] == "batch":
                prev = resume.get(key)
                resume[key] = row
                if args.extend and row["capped"] and prev is not None:
                    larger = row["count"] / row["gpu"]["median"]
                    smaller = prev["count"] / prev["gpu"]["median"]
                    size = row["count"] * (row["output_bytes"] + row["sites"]*8)
                    if larger > smaller and size < 2**33 and row["count"] < 262144:
                        continue
            if row["done"]:
                done.add(key)
    with args.out.open("a") as sink:
        def write(row):
            print(json.dumps(row, default=lambda x: x.item()), file=sink, flush=True)

        for name in args.names:
            if any((name, k, m) not in done for k in args.kinds for m in args.modes
                   if name != "majorana_1d" or k != "ldos"):
                measure(name, args, write, done, resume, stock_times)


if __name__ == "__main__":
    main()
