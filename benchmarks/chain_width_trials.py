"""Compare launch sizes and constant-stride pivot updates on FP64 chains."""
import os
from unittest.mock import patch

import cupy as cp
import kwant

from _kwantgpu import block_cuda as block
from .chain_trials import trial, emit, smi

original = block.schur_pair
original_kernel = block._schur_pair_kernel


def split(w, threads, is_float, raw):
    assert not is_float
    return original_kernel(w, threads, is_float, raw, split=True)


def tuned(*args, **kwargs):
    variant = os.environ["KWANTGPU_MERGE"]
    if variant == "baseline":
        return original(*args, **kwargs)
    kind, threads = variant.split('-')
    kwargs["threads"] = int(threads)
    with patch.object(block, "_schur_pair_kernel", split if kind == "split" else original_kernel):
        return original(*args, **kwargs)


if __name__ == '__main__':
    cp.cuda.Device().synchronize()
    emit(gpu=smi("gpu=name,uuid,driver_version"), job=os.getenv('SLURM_JOB_ID'),
         cupy=cp.__version__, kwant=kwant.__version__, revision=os.getenv('REV'))
    with patch.object(block, "schur_pair", tuned):
        for device in ('rtd', 'graphene', 'ab_ring'):
            trial(device, None, [512, 128],
                  ['baseline'] + [f'{kind}-{threads}' for kind in ('orig', 'split')
                                  for threads in (32, 64, 128, 256)], repeats=7)
