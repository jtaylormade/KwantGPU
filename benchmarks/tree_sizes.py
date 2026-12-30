"""Vary prepared-tree leaf size on the same disordered devices, one Scan per choice."""
import os
from statistics import median
from time import perf_counter
from unittest.mock import patch

import cupy as cp
import kwant
import numpy as np

from _kwantgpu.quadtree import QuadTreePlan
from _kwantgpu.scan import Scan
from .batch_large import _build_perturbed_ref
from .chain_trials import emit, exclusive, smi
from .devices import smatrix_transmission_matrix
from .observables import case


def measure(name, batch, seed):
    fs, energy, params, check, term, disorder = case(name)
    host = np.random.default_rng(seed).normal(0, disorder, (batch, len(fs.sites)))
    gpu = cp.asarray(host)
    refs = []
    for row in host[:3]:
        rebuilt = _build_perturbed_ref(fs, params, row, term)
        refs.append(smatrix_transmission_matrix(kwant.smatrix(
            rebuilt, energy, params=params, check_hermiticity=check)))
    choices = [24, 12, 16, 32, 48, 64]
    times = {k: [] for k in choices}
    scans, info = {}, {}
    build = QuadTreePlan.from_system
    sync = cp.cuda.Device().synchronize

    def call(k):
        return scans[k].batch_devices(energy, params=params, matrix_term=term,
                                      onsite_deltas=gpu, out='cupy', precision='float64')

    for k in choices:
        def make(*args, **kw):
            kw['leaf_max'] = k
            return build(*args, **kw)
        scans[k] = Scan(fs, compile=True, precision='float64', check_hermiticity=check)
        with patch.object(QuadTreePlan, 'from_system', make):
            got = call(k)
        got = call(k)
        stats = scans[k].stats
        assert stats['method']=='quadtree' and stats['leaf_max']==k and stats['reused_preparation'], stats
        if k==24:
            ref = got.copy()
        diff = float(cp.max(abs(got-ref)))
        err = float(np.max(abs(got[:3].get()-refs)))
        assert max(diff,err)<1.e-8, (k,diff,err)
        info[k] = dict(depth=stats['depth'], retries=stats.get('fallbacks'), chunk=stats['chunk_samples'],
                       method=stats['algorithm'], vs_first=diff, vs_kwant=err)
        cp.get_default_memory_pool().free_all_blocks()

    for k in choices:
        call(k)
    sync()
    exclusive()
    for i in range(12):
        j = i % len(choices)
        order = choices[j:]+choices[:j]
        for k in (order if i < len(choices) else order[::-1]):
            sync()
            start = perf_counter()
            got = call(k)
            sync()
            times[k].append(1000*(perf_counter()-start))
            assert scans[k].stats['reused_preparation'] and scans[k].stats['leaf_max']==k
    exclusive()
    emit(name=name, batch=batch, seed=seed, info=info, samples_ms=times,
         median_ms={k: median(v) for k,v in times.items()})


if __name__ == '__main__':
    cp.cuda.Device().synchronize()
    emit(gpu=smi('gpu=name,uuid,driver_version'), job=os.getenv('SLURM_JOB_ID'),
         cupy=cp.__version__, kwant=kwant.__version__, revision=os.getenv('REV'))
    for name in ('ab_ring', 'hall6', 'qpc', 'rashba_spin', 'planar_jj'):
        measure(name, 128, 781424)
        cp.get_default_memory_pool().free_all_blocks()
    emit(complete=True)
