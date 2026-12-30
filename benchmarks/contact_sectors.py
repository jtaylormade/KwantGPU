"""Compare FP64 contact reductions across two-lead, spin and Hall systems."""
import os
from unittest.mock import patch

import cupy as cp
import kwant
import numpy as np

from _kwantgpu import surface, contact_cuda
from .chain_trials import trial, emit, smi


def select(name):
    os.environ['KWANTGPU_CONTACT'] = name.split('+')[0]
    os.environ['KWANTGPU_MERGE'] = 'split' if '+' in name else 'baseline'


def check_products():
    rng = np.random.default_rng(7982)
    select('fused')
    for sizes, extra, shared in [([16, 16], 0, True), ([20, 20], 8, False),
                                 ([24]*4, 0, True), ([5, 7, 2, 3, 9, 8], 2, False),
                                 ([48, 48, 12, 12, 12, 12], 0, True)]:
        m = sum(sizes)
        def draw(shape):
            return rng.normal(size=shape) + 1j*rng.normal(size=shape)
        a = draw((5, m+extra, m+extra))
        sigma = np.zeros((1 if shared else 5, m, m), dtype=complex)
        start = 0
        for w in sizes:
            sigma[:, start:start+w, start:start+w] = .1*draw((len(sigma), w, w))-3j*np.eye(w)
            start += w
        ends = a + a.conj().transpose(0, 2, 1)
        ref = surface.transmissions(ends, sigma, sizes)
        got = surface.transmissions(cp.asarray(ends), cp.asarray(sigma), sizes, cp)
        np.testing.assert_allclose(got.get(), ref, atol=1e-11, rtol=1e-11)
    emit(validation='dense FP64 products passed')


def run():
    cp.cuda.Device().synchronize()
    emit(gpu=smi('gpu=name,uuid,driver_version'), job=os.getenv('SLURM_JOB_ID'),
         cupy=cp.__version__, kwant=kwant.__version__, revision=os.getenv('REV'))
    check_products()
    original = contact_cuda.contract
    seen = set()
    def track(x, y, sizes):
        seen.add(tuple(map(int, sizes)))
        return original(x, y, sizes)
    with patch.object(contact_cuda, 'contract', track):
        for device in os.getenv('DEVICES', 'rashba_spin hall6 ab_ring planar_jj qpc rtd graphene').split():
            seen.clear()
            small = device in ('rtd', 'graphene')
            variants = ['default', 'dense', 'fused', 'fused+split'] if small else ['default', 'fused']
            batches = [128, 512, 4096] if small else [32, 128, 256]
            trial(device, None, batches, variants, repeats=13,
                  seed=int(os.getenv('TRIAL_SEED', '489254')), select=select)
            emit(device=device, sector_sizes=sorted(seen))
            cp.get_default_memory_pool().free_all_blocks()
    emit(complete=True)


if __name__ == '__main__':
    run()
