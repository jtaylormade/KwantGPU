"""FP64 real interior with complex contacts. Compare against the general chain."""
import os
from unittest.mock import patch

import cupy as cp
import kwant
import numpy as np

from _kwantgpu import compiled, real_chain, routing
from _kwantgpu.compiled import _reduce
from .chain_trials import trial, emit, smi


def _experiment(edges, xp, *, hermitian=False, retry=None, **kwargs):
    """Keep the expensive post-assembly reality check out of the solver."""
    if (os.environ.get('KWANTGPU_MERGE') == 'real' and xp is cp and retry is not None
            and edges.dtype == cp.complex128 and edges.shape[-1] in (16, 20)
            and edges.shape[1] > 1 and not bool(cp.any(edges.imag))):
        blocks = real_chain.reduce_real(edges, retry, hermitian, not routing.retry_enabled(),
                                        64 if edges.shape[-1] == 16 else 128)
        return compiled._guard_contacts(blocks, retry, cp)
    return _reduce(edges, xp, hermitian=hermitian, retry=retry, **kwargs)


def check_real():
    rng = np.random.default_rng(228)
    for w in (16, 20):
        for n in (2, 3, 6, 17):
            data = .1*rng.normal(size=(7, n, 4, w, w))
            data[:, :, 0] += 4*np.eye(w)
            data[:, 1, 0] = np.roll(4*np.eye(w), 1, axis=0)
            ref = _reduce(data.astype(complex), np)
            gpu = cp.asarray(data.astype(complex))
            for threads in (64, 128, 256):
                flags = cp.zeros(7, cp.int32)
                got = real_chain.reduce_real(gpu, flags, False, False, threads)
                assert not flags.any()
                np.testing.assert_allclose(got.get(), ref, rtol=1e-11, atol=1e-11)
        with patch.dict(os.environ, KWANTGPU_MERGE='real'):
            gpu[2, 1, 0, 0, 0] += .02j
            mask = cp.zeros(7, cp.int32)
            with patch.object(real_chain, 'reduce_real', side_effect=AssertionError):
                got = _experiment(gpu, cp, retry=mask)
            np.testing.assert_allclose(got.get(), _reduce(gpu.get(), np), rtol=1e-11, atol=1e-11)
            a = cp.zeros((7, 3, 4, w, w), cp.complex128)
            a[:, :, 0] = cp.eye(w)
            a[:, :, 1:3] = .1*cp.eye(w)
            a[1, 1, 0, 1, 1] = 1.e-9
            a[3, 1, 0, 1, 1] = 0.
            a[5, 1, 0, 1, 1] = cp.nan
            for raw in (False, True):
                flags = cp.zeros(7, cp.int32)
                flags[6] = 1
                if raw:
                    with routing.no_retry():
                        got = _experiment(a, cp, hermitian=True, retry=flags)
                    assert cp.isfinite(got[1]).all() and cp.isnan(got[3]).all()
                else:
                    got = _experiment(a, cp, hermitian=True, retry=flags)
                    assert cp.isfinite(got).all()
                assert flags.tolist() == [0, 1, 0, 1, 0, 1, 1]
    emit(validation='Real pivots, odd tails, complex fallback, flags passed')


def select(name):
    os.environ['KWANTGPU_CONTACT'] = name.split('+')[0]
    os.environ['KWANTGPU_MERGE'] = name.split('+')[-1].split('-')[0]
    os.environ['TRIAL_THREADS'] = name.split('-')[-1] if '-' in name else '0'


if __name__ == '__main__':
    cp.cuda.Device().synchronize()
    emit(gpu=smi('gpu=name,uuid,driver_version'), job=os.getenv('SLURM_JOB_ID'),
         cupy=cp.__version__, kwant=kwant.__version__, revision=os.getenv('REV'))
    check_real()
    original = real_chain.reduce_real
    seen = set()

    def track(edges, flags, hermitian, raw, threads):
        t = int(os.environ['TRIAL_THREADS']) or threads
        seen.add((edges.shape[-1], t, bool(hermitian)))
        return original(edges, flags, hermitian, raw, t)

    with patch.object(compiled, '_reduce', _experiment), patch.object(real_chain, 'reduce_real', track):
        for device in ('rtd', 'graphene'):
            seen.clear()
            trial(device, None, [128, 512, 2048, 4096],
                  ['default', 'fused+split', 'fused+real-64', 'fused+real-128', 'fused+real-256'],
                  repeats=11, seed=int(os.getenv('TRIAL_SEED', '752310')), select=select)
            emit(device=device, launches=sorted(seen))
            cp.get_default_memory_pool().free_all_blocks()
    emit(complete=True)
