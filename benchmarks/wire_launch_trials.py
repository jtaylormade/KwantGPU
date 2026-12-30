"""Measure block-size sensitivity of the fused width-four reduction on paper inputs."""
import os
from statistics import median
import time
from unittest.mock import patch

import cupy as cp
import numpy as np

from _kwantgpu import merge4
from _kwantgpu.scan import Scan
from .chain_trials import exclusive, emit, smi
from .paper_wire_fused import inputs

_DEFAULT = merge4.kernel


def launch_size(threads):
    """Change only the launch geometry, keeping each four-lane group together."""
    def kernel(fused):
        raw = _DEFAULT(fused)

        def call(grid, block, args):
            assert block == (128,)
            count = int(args[3])
            raw(((4*count+threads-1)//threads,), (threads,), args)
        return call
    return kernel


def measure(n, b):
    fs, kw, x, ref = inputs(n, b, np.random.default_rng(20261219))
    scan = Scan(fs, compile=True, precision='float64', check_hermiticity=False)
    d = cp.asarray(x)
    os.environ['KWANTGPU_MERGE'] = 'fused'
    sync = cp.cuda.Device().synchronize

    def solve():
        return scan.batch_devices(**kw, onsite_deltas=d, precision='float64',
                                  out='cupy', retry=False)

    base = solve()
    assert not scan.stats['flagged_points'] and scan.stats['merge4'] == 'fused'
    err = max(float(np.max(abs(base[int(i)].get()-v))) for i,v in ref.items())
    assert err < 1e-8
    # Keep the production automatic memory budget for every variant.
    choices = [128, 32, 64, 256, 512]
    times = {k: [] for k in choices}
    patches = {k: launch_size(k) for k in choices}
    for k in choices:
        with patch.object(merge4, 'kernel', patches[k]):
            cp.testing.assert_array_equal(solve(), base)
            assert not scan.stats['flagged_points']
    exclusive()
    # A full rotation and its reverse balance position in each group of calls.
    for i in range(20):
        j = i % len(choices)
        order = choices[j:] + choices[:j]
        for k in (order if (i//len(choices)) % 2 == 0 else order[::-1]):
            with patch.object(merge4, 'kernel', patches[k]):
                sync()
                start = time.perf_counter()
                y = solve()
                sync()
                times[k].append(1000*(time.perf_counter()-start))
                assert not scan.stats['flagged_points'] and scan.stats['merge4'] == 'fused'
                del y
    exclusive()
    emit(length=n, batch=b, samples_ms=times, stock_error=err, identical=True,
         median_ms={k: median(v) for k,v in times.items()})


if __name__ == '__main__':
    cp.cuda.Device().synchronize()
    emit(gpu=smi('gpu=name,uuid,driver_version'), job=os.getenv('SLURM_JOB_ID'),
         rev=os.getenv('REV'))
    for n in (100, 300):
        for b in (16384, 32768, 65536):
            measure(n, b)
            cp.get_default_memory_pool().free_all_blocks()
    emit(complete=True)
