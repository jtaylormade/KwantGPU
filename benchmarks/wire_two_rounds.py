"""Test two consecutive FP64 width-four rounds with an on-chip intermediate.

This is a benchmark only. Reuse merge4's exact pivot and update body.
Each eight threads produce one output edge. Two groups of four merge the
input edges, then one group reads their results from shared memory.
"""
import os
from statistics import median
import time
from unittest.mock import patch

import cupy as cp
import numpy as np

from _kwantgpu import merge4
from _kwantgpu.scan import Scan
from .chain_checks import check_random_merge, check_pivot_flags, check_batch
from .chain_trials import exclusive, emit, smi
from .paper_wire_fused import inputs

original = merge4.reduce4
kernel = merge4.paired_kernel


def reduce_pair(threads, all_rounds):
    def run(edges, flags, delta=None, coef=None, *, paired=False):
        assert not paired
        batch, n = len(flags), edges.shape[1]
        while n >= 3:
            width = (n+3)//4
            count = batch*width
            out = cp.empty((batch, width, 4, 4, 4), dtype=cp.complex128)
            extra = (np.uint64(0) if delta is None else delta,
                     np.uint64(0) if coef is None else coef)
            groups = threads//8
            kernel(delta is not None)(((count+groups-1)//groups,), (threads,),
                                      (edges, out, np.int64(n), np.int64(count), flags, *extra),
                                      shared_mem=groups*132*16)
            edges, n, delta = out, width, None
            if not all_rounds:
                break
        return original(edges, flags, delta, coef)
    return run


def test(n, b):
    fs, kw, x, ref = inputs(n, b, np.random.default_rng(20261219))
    scan = Scan(fs, compile=True, precision='float64', check_hermiticity=False)
    d = cp.asarray(x)
    os.environ['KWANTGPU_MERGE'] = 'fused'
    sync = cp.cuda.Device().synchronize

    def solve():
        return scan.batch_devices(**kw, onsite_deltas=d, precision='float64',
                                  out='cupy', retry=False)

    variants = {'fused': original, 'first128': reduce_pair(128, False),
                'all128': reduce_pair(128, True), 'all64': reduce_pair(64, True)}
    times = {k: [] for k in variants}
    base = solve()
    err = max(float(np.max(abs(base[int(i)].get()-v))) for i,v in ref.items())
    assert err < 1e-8
    errors = {}
    for k, fn in variants.items():
        with patch.object(merge4, 'reduce4', fn):
            got = solve()
            assert not scan.stats['flagged_points'] and scan.stats['merge4'] == 'fused'
            errors[k] = float(cp.max(abs(got-base)))
            assert errors[k] < 1e-8, (n,b,k,errors)
    exclusive()
    choices = list(variants)
    for i in range(16):
        j = i % len(choices)
        order = choices[j:] + choices[:j]
        for k in (order if (i//len(choices)) % 2 == 0 else order[::-1]):
            with patch.object(merge4, 'reduce4', variants[k]):
                sync()
                start = time.perf_counter()
                y = solve()
                sync()
                times[k].append(1000*(time.perf_counter()-start))
                assert not scan.stats['flagged_points'] and scan.stats['merge4'] == 'fused'
                del y
    exclusive()
    emit(length=n, batch=b, samples_ms=times, stock_error=err, vs_fused=errors,
         median_ms={k: median(v) for k,v in times.items()})


if __name__ == '__main__':
    cp.cuda.Device().synchronize()
    emit(gpu=smi('gpu=name,uuid,driver_version'), job=os.getenv('SLURM_JOB_ID'),
         rev=os.getenv('REV'))
    with patch.object(merge4, 'reduce4', reduce_pair(128, True)):
        for n in (*range(2, 14), 17, 98, 99):
            check_random_merge(n)
        check_pivot_flags()
        check_batch()
    emit(tests='passed', first=kernel(True).attributes, later=kernel(False).attributes)
    for n in (100, 300):
        for b in (16384, 32768, 65536):
            test(n, b)
            cp.get_default_memory_pool().free_all_blocks()
    emit(complete=True)
