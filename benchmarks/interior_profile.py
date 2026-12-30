"""Synchronized phase profile for the original wave/LDOS port."""
from collections import defaultdict
from contextlib import ExitStack
import json
import os
from time import perf_counter
from unittest.mock import patch

import cupy as cp
import numpy as np

import kwantgpu as kg
from _kwantgpu import cudss_batch as cu, interior, interior_reduction, observables
from .observables import case, DEVICE_CONFIG


def profile(name, kind, count):
    system, e, p, check, term, sigma = case(name)
    scan = kg.Scan(system, check_hermiticity=check)
    delta = np.random.default_rng(12).normal(0, sigma, (count, len(system.sites)))
    sync = cp.cuda.get_current_stream().synchronize

    def call():
        if not count:
            return getattr(kg, kind)(system, e, params=p, check_hermiticity=check)
        return getattr(scan, kind)(e, params=p, onsite_deltas=delta, matrix_term=term)

    def measure():
        sync()
        start = perf_counter()
        call()
        sync()
        return perf_counter() - start

    def tap(obj, attr, key):
        fn = getattr(obj, attr)

        def wrap(*args, **kw):
            sync()
            start = perf_counter()
            result = fn(*args, **kw)
            sync()
            phases[key] += perf_counter() - start
            return result

        stack.enter_context(patch.object(obj, attr, wrap))

    call()
    call()
    retries = scan.stats.get("retries", 0)
    samples = [measure() for _ in range(5)]
    # A synchronized decomposition is a diagnostic, separately from timings.
    phases = defaultdict(float)
    with ExitStack() as stack:
        tap(observables._Point, '__init__', 'assembly')
        tap(type(system), 'hamiltonian_submatrix', 'device')
        tap(type(system.leads[0]), 'modes', 'modes')
        tap(interior._Group, '__init__', 'group')
        tap(interior, '_plan', 'planning')
        tap(interior._Group, 'values', 'shifts')
        tap(interior._Group, 'residual', 'residual')
        tap(interior._Group, 'validate', 'conservation')
        tap(cu._Session, 'factor', 'factor')
        tap(cu._Session, 'solve_only', 'solve')
        tap(cp, 'asnumpy', 'readback')
        for cls in [interior_reduction.Chain, interior_reduction.Tree]:
            tap(cls, 'up', 'up')
            tap(cls, 'down', 'down')
        total = sum(measure() for _ in range(5))
    phases['assembly'] -= phases['device'] + phases['modes']
    phases['other'] = total - sum(phases.values())
    print(json.dumps(dict(device=name, kind=kind, batch=count, retries=retries,
                          stats=scan.stats, us_per_point=np.median(samples)*1e6/max(1, count),
                          phase_share={k: round(v/total, 5) for k, v in phases.items()})))


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    os.environ["KWANTGPU_BACKEND"] = "cuda"
    for name in DEVICE_CONFIG:
        for kind in ["wave_function", "ldos"]:
            if kind == "ldos" and name == "majorana_1d":
                continue
            profile(name, kind, 0)
    for n in (8, 16, 32, 128, 512):
        profile("ab_ring", "ldos", n)
    profile("rashba_spin", "ldos", 4)
    for n in (4, 16, 32, 64):
        profile("rashba_spin", "wave_function", n)
