"""Verify candidate leaf sizes and the crossover between contact and tree solves."""
import os
from statistics import median
from time import perf_counter
from unittest.mock import patch

import cupy as cp
import kwant
import numpy as np

from _kwantgpu import routing
from _kwantgpu.quadtree import QuadTreePlan
from _kwantgpu.scan import Scan
from .chain_trials import emit, exclusive, smi
from .integration_check import audit
from .observables import case


def compare(name, leaf, seed):
    fs, energy, params, check, term, disorder = case(name)
    data = cp.asarray(np.random.default_rng(seed).normal(0, disorder, (512, len(fs.sites))))
    kw = dict(energy=energy, params=params, matrix_term=term)
    build = QuadTreePlan.from_system
    sync = cp.cuda.Device().synchronize

    def make(*args, **kwargs):
        kwargs['leaf_max'] = leaf
        return build(*args, **kwargs)

    tree = Scan(fs, compile=True, precision='float64', check_hermiticity=check)
    base = Scan(fs, compile=True, precision='float64', check_hermiticity=check)
    for b in (32, 64, 128, 256, 512):
        def call(k):
            if k == 'tree':
                with patch.object(routing, 'fixed_tree', lambda system, batch: 'fused'):
                    return tree.batch_devices(**kw, onsite_deltas=data[:b], out='cupy')
            return base.batch_devices(**kw, onsite_deltas=data[:b], out='cupy')
        with patch.object(QuadTreePlan, 'from_system', make):
            call('tree')
        call('default')
        ref = call('default')
        got = call('tree')
        assert tree.stats['leaf_max']==leaf and tree.stats['reused_preparation']
        err = float(cp.max(abs(got-ref)))
        assert err < 1.e-8, (b, err)
        times = {'default': [], 'tree': []}
        sync()
        exclusive()
        for i in range(16):
            for k in (list(times) if i%2==0 else list(times)[::-1]):
                sync()
                start = perf_counter()
                y = call(k)
                sync()
                times[k].append(1000*(perf_counter()-start))
        exclusive()
        emit(name=name, batch=b, seed=seed, leaf=leaf, samples_ms=times,
             info={'default': dict(vs_first=0, method=base.stats['method'], retries=base.stats.get('order_retries',base.stats.get('fallbacks'))),
                   'tree': dict(vs_first=err, method=tree.stats['algorithm'], retries=tree.stats['fallbacks'])},
             median_ms={k: median(t) for k,t in times.items()})
    a = audit(fs, check, kw, data, got, 'quadtree', 8*2**30, random=16, worst=8)
    emit(name=name, batch=b, audit=a)
    assert max(a['stock_errors']) < 1.e-8 and not a['disagreement']['nonfinite']


if __name__ == '__main__':
    cp.cuda.Device().synchronize()
    emit(gpu=smi('gpu=name,uuid,driver_version'), job=os.getenv('SLURM_JOB_ID'),
         cupy=cp.__version__, kwant=kwant.__version__, revision=os.getenv('REV'))
    os.environ['KWANTGPU_CONTACT'] = 'fused'
    for name, leaf in [('planar_jj',64), ('rashba_spin',48), ('ab_ring',48)]:
        compare(name, leaf, 992862)
        cp.get_default_memory_pool().free_all_blocks()
    emit(complete=True)
