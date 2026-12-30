"""Measure first-round FP64 real shift injection on two different chain layouts."""
import os
from unittest.mock import patch

import cupy as cp
import kwant
import numpy as np

from _kwantgpu import real_chain
from _kwantgpu.compiled import _reduce
from .chain_trials import emit, smi, trial
from .real_chain_trials import select


def check_injection():
    rng = np.random.default_rng(8124)
    for w in (16, 20):
        for n in (2, 3, 6, 17):
            base = .1*rng.normal(size=(1, n, 4, w, w))
            base[:, :, 0] += 4*np.eye(w)
            base[:, 1, 0] = np.roll(4*np.eye(w), 1, axis=0)
            slots = rng.permutation((n+1)*w).reshape(n+1, w).astype(np.int32)
            slots[2, :3] = -1
            shifts = rng.normal(size=(13, 2*slots.size))*.1
            delta = np.where(slots >= 0, shifts[:, ::2][:, slots], 0)
            data = np.repeat(base, len(shifts), axis=0)
            data[:, :, 0] += delta[:, :-1, :, None]*np.eye(w)
            data[:, -1, 3] += delta[:, -1, :, None]*np.eye(w)
            ref = _reduce(data.astype(complex), np)
            flags = cp.zeros(len(shifts), cp.int32)
            got = real_chain.reduce_real(cp.asarray(base), flags, False, False,
                                         128, cp.asarray(shifts)[:, ::2], cp.asarray(slots))
            assert not flags.any()
            np.testing.assert_allclose(got.get(), ref, rtol=1e-11, atol=1e-11)
    emit(validation='injection, noncontiguous disorder, padding and odd tails passed')


if __name__ == '__main__':
    cp.cuda.Device().synchronize()
    emit(gpu=smi('gpu=name,uuid,driver_version'), job=os.getenv('SLURM_JOB_ID'),
         cupy=cp.__version__, kwant=kwant.__version__, revision=os.getenv('REV'))
    check_injection()
    original = real_chain.reduce_real
    seen = set()

    def track(edges, flags, hermitian, raw, threads, shifts=None, slots=None):
        t = int(os.environ['TRIAL_THREADS']) or threads
        seen.add((edges.shape[-1], t, bool(hermitian), shifts is not None))
        return original(edges, flags, hermitian, raw, t, shifts, slots)

    with patch.object(real_chain, 'reduce_real', track):
        for device in ('graphene', 'rtd'):
            seen.clear()
            trial(device, None, [128, 512, 2048, 4096],
                  ['default', 'fused+split', 'fused+direct-64', 'fused+direct-128', 'fused+direct-256'],
                  repeats=11, seed=int(os.getenv('TRIAL_SEED', '129082')), select=select)
            emit(device=device, launches=sorted(seen))
            cp.get_default_memory_pool().free_all_blocks()
    emit(complete=True)


def check_dispatch():
    """Reuse a plan across energies, arguments, real shifts and complex shifts."""
    from _kwantgpu.scan import Scan
    from .observables import case

    for name in ('graphene', 'rtd'):
        fs, energy, params, check, _, sigma = case(name)
        scan = Scan(fs, compile=True, precision='float64', check_hermiticity=check)
        d = cp.asarray(np.random.default_rng(29).normal(0, sigma, (11, 2*len(fs.sites))))[:, ::2]
        for de, data, sites, matrix, expected in [
                (0., d, None, None, True), (0., -d, None, None, True),
                (.01, d, None, None, True), (.01, d.astype(complex), None, None, False),
                (0., d, None, np.array([[2.]]), False),
                (0., d[:, :4], np.arange(4), None, False), (0., d, None, None, True)]:
            def call(mode):
                select(mode)
                return scan.batch_devices(energy+de, params=params, onsite_deltas=data,
                                          sites=sites, matrix_term=matrix, out='cupy',
                                          chunk_bytes=6*2**20)
            ref = call('default')
            result = call('fused+direct')
            assert scan.stats['direct_real'] == expected, scan.stats
            np.testing.assert_allclose(result.get(), ref.get(), atol=1.e-9, rtol=1.e-11)
    emit(validation='cache changes, reordered inputs, dispatch and partial chunks passed')
