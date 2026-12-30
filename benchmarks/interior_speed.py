"""Time clean samples. Count and replace rejected disorder draws before timing."""
import argparse
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cupy as cp
import kwant
import numpy as np

import kwantgpu as kg
from _kwantgpu import interior
from _kwantgpu.interior_reduction import Tree
from .batch_large import _build_perturbed_ref
from .devices import build_device
from .observables import DEVICE_CONFIG, case, error, values

KINDS = ("wave_function", "ldos")
sync = cp.cuda.get_current_stream().synchronize


class Retry(Exception):
    """A sample failed a numerical check. Discard the whole timing."""


def timing(call, stats=None):
    times = []
    for i in range(7):
        sync()
        t = perf_counter()
        result = call()
        sync()
        times.append(perf_counter() - t)
        if stats and stats()["retries"]:
            raise Retry(stats())
        if i < 6:
            del result
    return dict(first=times[0], median=float(np.median(times[2:])), times=times[2:]), result


def write(row):
    print(json.dumps(row, default=lambda x: x.item()), file=sink, flush=True)
    print(row["name"], row["kind"], row["mode"], row["method"], row["count"],
          f'{row["median"]*1e6/row["count"]:.2f}us', row.get("flagged", 0),
          row.get("error"), flush=True)
    if not row.get("error", 0) <= 1.e-9:
        raise ArithmeticError("Accuracy check failed")


@contextmanager
def measure_retries():
    """Measure matching and refinement separately from normal throughput."""
    retry_time = []
    direct = interior._Group.direct

    def observe(group, *args, **kwargs):
        if not kwargs.get("retry"):
            return direct(group, *args, **kwargs)
        sync()
        start = perf_counter()
        x = direct(group, *args, **kwargs)
        sync()
        retry_time.append(perf_counter() - start)
        return x

    with patch.object(interior._Group, "direct", observe):
        yield retry_time


def clean(call, scan, delta, rng, sigma):
    flagged = 0
    with measure_retries() as retry_time:
        for _ in range(5):
            call()
            bad = scan.stats.get("retry_devices")
            if not bad:
                return dict(flagged=flagged, drawn=len(delta) + flagged,
                            retry_seconds=sum(retry_time))
            flagged += len(bad)
            delta[bad] = rng.normal(0., sigma, (len(bad), delta.shape[1]))
    raise ArithmeticError("Persistent numerical rejects")


def batch(name, kind, route, args):
    system, e, params, check, term, sigma = case(name)
    scan = kg.Scan(system, check_hermiticity=check)
    n = len(system.sites)
    count = 2
    if args.mode == "screen":
        count = min(256, max(8, 2**20//n))
    if args.mode == "large":
        # Probe beyond the throughput maximum, with memory for the inputs,
        # returned array and the factorization on a 64 GiB host.
        count = args.large
    peak, best, previous = 0., 0, 0.
    ref = None
    while True:
        rng = np.random.default_rng(12)
        delta = rng.normal(0., sigma, (count, n))
        out = "numpy"

        def call():
            return getattr(scan, kind)(e, params=params, onsite_deltas=delta, matrix_term=term, out=out)

        try:
            rejects = clean(call, scan, delta, rng, sigma)
        except ArithmeticError as exc:
            print(name, kind, route, count, exc, flush=True)
            break
        method = scan.stats["method"]
        if route == "unpacked" and method == "quadtree":
            method = route
        if route != "auto" and method != route:
            break
        if args.mode != "screen" and (ref is None or not np.array_equal(delta[0], first)):
            first = delta[0].copy()
            stock = _build_perturbed_ref(system, params, first, term)
            ref = values(kind, getattr(kwant, kind)(stock, e, params=params,
                         check_hermiticity=check), len(system.leads))
        times, result = timing(call, lambda: scan.stats)
        rate = count / times["median"]
        err = 0 if ref is None else error(result[0], ref)
        size = result.nbytes + delta.nbytes
        del result
        write(dict(**times, **rejects, name=name, kind=kind, mode=args.mode,
                   method=method, count=count, error=err, stats=scan.stats, bytes=size))
        if rate > peak:
            peak, best = rate, count
        # A small-batch cuDSS peak can precede a second maximum on the
        # reduction. Probe at least 64 rows for the nine paper devices.
        if (args.mode != "batch" or
                (rate <= previous and (count >= 64 or name not in DEVICE_CONFIG)) or
                size >= 2**30 or count >= 32768 or times["median"] > 3.):
            break
        previous = rate
        count *= 2
    if args.mode == "batch" and best and kind == "wave_function":
        count, out = best, "cupy"
        rng = np.random.default_rng(12)
        delta = rng.normal(0., sigma, (count, n))
        rejects = clean(call, scan, delta, rng, sigma)
        times, result = timing(call, lambda: scan.stats)
        if not np.array_equal(first, delta[0]):
            stock = _build_perturbed_ref(system, params, delta[0], term)
            ref = values(kind, kwant.wave_function(stock, e, params=params,
                         check_hermiticity=check), len(system.leads))
        write(dict(**times, **rejects, name=name, kind=kind, mode="cupy", count=count,
                   method=scan.stats["method"], error=error(result[0].get(), ref)))
    scan.clear()


def sweep(name, kind, args):
    if name in DEVICE_CONFIG:
        system, spec = build_device(name, "large")
        energies, params, check = spec["energies"], spec["params"], spec["check_hermiticity"]
    else:
        system, e, params, check, _, _ = case(name)
        energies = np.linspace(.5, 2.5, 64)
        params = [params] * len(energies)
    scan = kg.Scan(system, check_hermiticity=check)
    single = args.mode == "single"
    if single:
        mid = len(energies)//2
        energies, params = [energies[mid]], [params[mid]]
    leads = len(system.leads)
    selected = {}
    solve = interior.solve

    def observe(*args, **kwargs):
        result = solve(*args, **kwargs)
        selected.update(args[8])
        return result

    def gpu(clear=False):
        if single:
            obj = getattr(kg, kind)(system, energies[0], params=params[0], check_hermiticity=check)
            return [values(kind, obj, leads)]
        if clear:
            scan.clear_leads()
        result = getattr(scan, kind)(energies, params=params)
        return [values(kind, item, leads) for item in result]

    def cpu():
        return [values(kind, getattr(kwant, kind)(system, e, params=p,
                       check_hermiticity=check), leads) for e, p in zip(energies, params)]

    if args.stock:
        stock, reference = timing(cpu)
    else:
        stock, reference = None, None
    rejected = {}
    # A fixed sweep cannot redraw the energy of a rejected sample. Repeat
    # the entire sweep on a different solver without dropping any points.
    for route in (None, (), ("quadtree",)):
        force = (nullcontext() if route is None else
                 patch.object(interior, "_candidates", lambda *a: route))
        with force, patch.object(interior, "solve", observe) if single else nullcontext():
            try:
                for cold in ([False] if single else [True, False]):
                    times, result = timing(lambda: gpu(cold), lambda: selected if single else scan.stats)
                    stats = selected if single else scan.stats
                    opts = ({} if reference is None else
                            dict(stock=stock, error=max(map(error, result, reference))))
                    write(dict(**times, **opts, name=name, kind=kind, mode="single" if single else
                               ("fresh" if cold else "reused"), count=len(energies),
                               method=stats["method"], stats=stats, rejected=rejected))
                    del result
                break
            except Retry as exc:
                stats = exc.args[0]
                with measure_retries() as retries:
                    gpu(False)
                rejected[stats["method"]] = dict(count=stats["retries"], seconds=sum(retries))
                print("Rejected", name, kind, rejected, flush=True)
                scan.clear()
    else:
        raise ArithmeticError("All routes require retries")
    scan.clear()


def main(args):
    os.environ["KWANTGPU_BACKEND"] = "cuda"
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for name in args.names:
        for kind in args.kinds:
            if name == "majorana_1d" and kind == "ldos":
                continue
            for route in args.routes:
                solver = "quadtree" if route == "unpacked" else route
                forced = () if solver == "cudss" else (solver,)
                select = (nullcontext() if route == "auto" else
                          patch.object(interior, "_candidates", lambda *a: forced))
                with select, patch.object(Tree, "packed", route != "unpacked"):
                    if args.mode in ("single", "sweep"):
                        sweep(name, kind, args)
                    else:
                        batch(name, kind, route, args)
                cp.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("single", "sweep", "screen", "batch", "large"))
    parser.add_argument("--names", nargs="+", default=list(DEVICE_CONFIG))
    parser.add_argument("--kinds", nargs="+", default=KINDS)
    parser.add_argument("--routes", nargs="+", default=["auto"])
    parser.add_argument("--large", type=int, default=4096)
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("a") as sink:
        main(args)
