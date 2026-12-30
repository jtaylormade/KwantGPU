"""Verify the opt-in leaf size on a single reused Scan, including a full batch audit."""
import os
from time import perf_counter
from statistics import median

import cupy as cp
import kwant
import numpy as np

from _kwantgpu.scan import Scan
from .chain_trials import emit, exclusive, smi
from .integration_check import audit
from .observables import case


def run(name, batch, seed):
    fs, e, p, check, term, sigma = case(name)
    kw = dict(energy=e, params=p, matrix_term=term)
    d = cp.asarray(np.random.default_rng(seed).normal(0, sigma, (batch, len(fs.sites))))
    sync = cp.cuda.Device().synchronize
    reused = Scan(fs, compile=True, precision='float64', check_hermiticity=check)
    times = {'default': [], 'leaf64': []}
    info = {}
    scans = {}

    def call(scan, k):
        if k == 'default':
            os.environ.pop('KWANTGPU_TREE_LEAF', None)
        else:
            os.environ['KWANTGPU_TREE_LEAF'] = '64'
        return scan.batch_devices(**kw, onsite_deltas=d, out='cupy')

    for k in ['default', 'leaf64', 'default']:
        call(reused, k)
        assert not reused.stats['reused_preparation']
        assert reused.stats['leaf_max'] == (24 if k=='default' else 64)
    for k in times:
        sc = scans[k] = Scan(fs, compile=True, precision='float64', check_hermiticity=check)
        call(sc, k)
        got = call(sc, k)
        assert sc.stats['reused_preparation']
        if k == 'default':
            ref = got.copy()
        err = float(cp.max(abs(got-ref)))
        assert err < 1e-8
        info[k] = dict(method=sc.stats['algorithm'], leaf=sc.stats['leaf_max'],
                       retries=sc.stats['fallbacks'], vs_first=err)
    sync()
    exclusive()
    for i in range(16):
        for k in (list(times) if i%2==0 else list(times)[::-1]):
            sync()
            start = perf_counter()
            y = call(scans[k], k)
            sync()
            times[k].append(1000*(perf_counter()-start))
            assert scans[k].stats['reused_preparation']
    exclusive()
    emit(name=name, batch=batch, seed=seed, info=info, samples_ms=times,
         median_ms={k: median(t) for k,t in times.items()})
    a = audit(fs, check, kw, d, got, 'quadtree', 8*2**30, random=16, worst=8)
    emit(name=name, batch=batch, audit=a)
    assert max(a['stock_errors'])<1.e-8 and not a['disagreement']['nonfinite']


if __name__ == '__main__':
    cp.cuda.Device().synchronize()
    emit(gpu=smi('gpu=name,uuid,driver_version'), job=os.getenv('SLURM_JOB_ID'),
         cupy=cp.__version__, kwant=kwant.__version__, revision=os.getenv('REV'))
    run('planar_jj', 128, 319253)
    emit(complete=True)
