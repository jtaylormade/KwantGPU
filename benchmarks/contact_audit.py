"""Independent confirmation of two FP64 solver configurations, with retries."""
import os
from statistics import median
from time import perf_counter

import cupy as cp
import kwant
import numpy as np

from _kwantgpu.scan import Scan
from .chain_trials import emit, exclusive, smi
from .integration_check import audit
from .observables import case
from .real_chain_trials import select as select_chain


def select(mode):
    os.environ.pop('KWANTGPU_TREE_LEAF', None)
    os.environ.pop('KWANTGPU_EARLY_TREE', None)
    if mode.startswith('early-'):
        os.environ['KWANTGPU_EARLY_TREE'] = '1'
        os.environ['KWANTGPU_TREE_LEAF'] = mode.split('-')[1]
        mode = 'default'
    select_chain(mode)


def run(name, mode, batches, seed):
    system, energy, params, check, term, disorder = case(name)
    kw = dict(energy=energy, params=params, matrix_term=term)
    scan = Scan(system, compile=True, precision='float64', check_hermiticity=check)
    gpu = cp.asarray(np.random.default_rng(seed).normal(0, disorder, (max(batches), len(system.sites))))
    sync = cp.cuda.Device().synchronize
    assert batches[-1] == len(gpu)
    for batch in batches:
        def call():
            return scan.batch_devices(**kw, onsite_deltas=gpu[:batch], out='cupy', precision='float64')

        modes = ['default', 'fused', mode] if mode.startswith('early-') else ['default', mode]
        timing = {k: [] for k in modes}
        info = {}
        for k in modes:
            select(k)
            call()
            result = call()
            if k == 'default':
                baseline = result.copy()
            err = float(cp.max(abs(result-baseline)))
            info[k] = dict(vs_first=err, method=scan.stats['method'],
                           retries=scan.stats.get('order_retries', scan.stats.get('fallbacks')))
            if k.startswith('early-'):
                assert scan.stats['method'] == 'quadtree' and scan.stats['reused_preparation']
                assert scan.stats['leaf_max'] == int(k.split('-')[1])
                info[k]['leaf'] = scan.stats['leaf_max']
            assert err < 1.e-8, (name, batch, info)
        sync()
        exclusive()
        for i in range(16):
            for k in (modes if i % 2 == 0 else modes[::-1]):
                select(k)
                sync()
                start = perf_counter()
                y = call()
                sync()
                timing[k].append(1000*(perf_counter()-start))
        exclusive()
        emit(name=name, batch=batch, seed=seed, info=info, samples_ms=timing,
             median_ms={k: median(v) for k, v in timing.items()})
        del baseline, y
    # Reuse the last warmup result from the candidate at the largest batch.
    select('default')
    # audit() selects the independent reference using its method argument.
    # Request the lead-inward order for the real chains, cuDSS for the other
    # geometries. The actual timed route is recorded in info[k]['method'].
    method = 'chain' if name in ('rtd', 'graphene') else 'quadtree'
    a = audit(system, check, kw, gpu, result, method, 8*2**30, random=16, worst=8)
    emit(name=name, batch=len(gpu), audit=a)
    assert max(a['stock_errors']) < 1.e-8 and not a['disagreement']['nonfinite']


if __name__ == '__main__':
    cp.cuda.Device().synchronize()
    emit(gpu=smi('gpu=name,uuid,driver_version'), job=os.getenv('SLURM_JOB_ID'),
         cupy=cp.__version__, kwant=kwant.__version__, revision=os.getenv('REV'))
    for entry in os.environ['AUDIT_CASES'].split():
        name, mode, sizes = entry.split(':')
        run(name, mode, list(map(int, sizes.split(','))), int(os.getenv('TRIAL_SEED', '916728')))
        cp.get_default_memory_pool().free_all_blocks()
    emit(complete=True)
