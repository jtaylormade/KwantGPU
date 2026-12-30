"""Compare two independent shifted cuts before the ordinary lead-inward retry."""
import os
from unittest.mock import patch

import cupy as cp
import kwant
import numpy as np

from _kwantgpu.surface import TransmissionBatch
from .chain_trials import emit, smi, trial
from .real_chain_trials import select

fold = TransmissionBatch._fold_values
calls = {}


def shifted_first(tb, edges, sigma):
    if os.environ.get('TRIAL_RETRY') != 'shift':
        return fold(tb, edges, sigma)
    values, bad = tb._shifted_values(edges, sigma, True)
    calls[(len(edges), int(bad.sum()))] = calls.get((len(edges), int(bad.sum())), 0)+1
    if bad.any():
        return fold(tb, edges, sigma)
    return values, bad


def choose(name):
    select(name.removesuffix('-shift'))
    os.environ['TRIAL_RETRY'] = name.split('-')[-1]


if __name__ == '__main__':
    cp.cuda.Device().synchronize()
    emit(gpu=smi('gpu=name,uuid,driver_version'), job=os.getenv('SLURM_JOB_ID'),
         cupy=cp.__version__, kwant=kwant.__version__, revision=os.getenv('REV'))
    with patch.object(TransmissionBatch, '_fold_values', shifted_first):
        for seed in (814207, 129082, 952715):
            calls.clear()
            trial('graphene', None, [2048, 4096, 8192],
                  ['default', 'fused+direct', 'fused+direct-shift'], repeats=11,
                  seed=seed, select=choose)
            emit(seed=seed, shifted_checks=[[*k, v] for k, v in calls.items()])
            cp.get_default_memory_pool().free_all_blocks()
    emit(complete=True)
