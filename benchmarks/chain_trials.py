"""Paired warm FP64 Scan.batch_devices timings on one exclusively used GPU."""
import json
import os
import subprocess
import time
from contextlib import ExitStack
from unittest.mock import patch

import cupy as cp
import kwant
import numpy as np

import kwantgpu as kg
from _kwantgpu import block_cuda, merge4, surface
from .batch_large import DEVICE_CONFIG, _build_perturbed_ref
from .devices import TAU_Z, build_device, smatrix_transmission_matrix


def smi(query):
    return subprocess.check_output(["nvidia-smi", "-i", cp.cuda.Device().pci_bus_id,
                                    "--query-" + query, "--format=csv,noheader"], text=True).strip()


def exclusive():
    pids = smi("compute-apps=pid").splitlines()
    emit(pids=pids, own=os.getpid())
    others = set(pids) - {str(os.getpid())}
    if others:
        raise RuntimeError(f"GPU shared with {others}, discard timing")


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def profile(call):
    events = []
    def wrap(fn):
        def timed(*args, **kwargs):
            a, b = cp.cuda.Event(), cp.cuda.Event()
            a.record()
            result = fn(*args, **kwargs)
            b.record()
            events.append((fn.__name__, a, b))
            return result
        return timed
    with ExitStack() as ctx:
        for obj, name in [(block_cuda, 'inject_device_deltas'), (block_cuda, 'reduce_edges'),
                          (block_cuda, 'schur_pair'), (merge4, 'reduce4'), (surface, 'transmissions')]:
            ctx.enter_context(patch.object(obj, name, wrap(getattr(obj, name))))
        call()
        cp.cuda.Stream.null.synchronize()
    ms = {}
    for name, a, b in events:
        ms[name] = ms.get(name, 0.) + cp.cuda.get_elapsed_time(a, b)
    return ms


def set_variant(variant):
    os.environ['KWANTGPU_MERGE'] = variant


def trial(name, length, batches, variants, repeats=7, energy=0., seed=20261227,
          select=set_variant):
    system, spec = build_device(name, 'large', **({'n': length} if length else {}))
    cfg = DEVICE_CONFIG[name]
    p = dict(spec['params'][len(spec['params'])//2])
    if length:
        p['bias'] = energy
    else:
        energy = float(spec['energies'][len(spec['energies'])//2])
    check = spec['check_hermiticity']
    scan = kg.Scan(system, compile=True, check_hermiticity=check, precision='float64')
    term = TAU_Z if cfg['bdg'] else None
    delta = np.random.default_rng(seed).normal(0, cfg['disorder'], (max(batches), len(system.sites)))
    gpu = cp.asarray(delta)
    refs = []
    for row in delta[:3]:
        ref = _build_perturbed_ref(system, p, row, term)
        refs.append(smatrix_transmission_matrix(kwant.smatrix(
            ref, energy, params=p, check_hermiticity=check)))
    sync = cp.cuda.Stream.null.synchronize
    for batch in batches:
        def call():
            return scan.batch_devices(energy, params=p, onsite_deltas=gpu[:batch],
                                      matrix_term=term, out="cupy", precision="float64")
        timing = {v: [] for v in variants}
        info = {}
        for v in variants:
            select(v)
            call()
            got = call()
            if v == variants[0]:
                baseline = got.copy()
            err = float(cp.max(cp.abs(got - baseline)))
            stock = float(np.max(np.abs(got[:3].get() - refs)))
            assert err < 1e-8 and stock < 1e-8, (err, stock)
            if length and v in ('lanes', 'fused'):
                assert scan.stats['merge4'] == v, scan.stats
            info[v] = dict(vs_first=err, vs_kwant=stock, profile_ms=profile(call),
                           merge=scan.stats.get('merge4'), retries=scan.stats.get('order_retries'),
                           chunk=scan.stats.get('chunk_samples'), method=scan.stats['method'])
        sync()
        exclusive()
        for i in range(repeats):
            for v in (variants if i%2 == 0 else variants[::-1]):
                select(v)
                sync()
                t0 = time.perf_counter()
                got = call()
                sync()
                timing[v].append(1000*(time.perf_counter()-t0))
        exclusive()
        emit(name=name, length=length, batch=batch, energy=energy, seed=seed, info=info,
             median_ms={v: float(np.median(t)) for v,t in timing.items()}, samples_ms=timing)
    cp.get_default_memory_pool().free_all_blocks()


if __name__ == '__main__':
    cp.cuda.Device().synchronize()
    emit(gpu=smi("gpu=name,uuid,driver_version"), job=os.getenv('SLURM_JOB_ID'),
         cupy=cp.__version__, kwant=kwant.__version__, revision=os.getenv('REV'))
    from .chain_checks import check_batch, check_random_merge, check_pivot_flags
    for n in (2, 3, 4, 5, 8, 17, 98, 99):
        check_random_merge(n)
    check_pivot_flags()
    emit(validation='edge and pivot checks passed')
    check_batch()
    emit(validation='batch checks passed')
    variants = ['baseline', 'lanes', 'fused']
    for n, energy in [(100, 0.), (300, 0.), (299, .13), (1000, .21)]:
        batches = [512, 8192, 32768] if n < 500 else [1024, 8192, 16384]
        trial('majorana_1d', n, batches, variants, repeats=11, energy=energy, seed=79219)
    for mode in (False, True):
        emit(fused=mode, kernel=merge4.kernel(mode).attributes)
