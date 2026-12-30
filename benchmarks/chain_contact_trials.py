"""Pair small-sector dense transmission products with and without pivot tuning."""
import os
from unittest.mock import patch

import cupy as cp
import kwant

from _kwantgpu import block_cuda, surface
from .chain_trials import trial, emit, smi
from .chain_width_trials import tuned

original = surface.transmissions
seen = set()


def record_sizes(ends, sigma, sizes, xp):
    seen.add(tuple(map(int, sizes)))
    return original(ends, sigma, sizes, xp)


def select(name):
    os.environ['KWANTGPU_CONTACT'] = 'dense' if name.startswith('dense') else 'default'
    os.environ['KWANTGPU_MERGE'] = name.split('+')[-1] if '+' in name else 'baseline'


if __name__ == '__main__':
    cp.cuda.Device().synchronize()
    emit(gpu=smi('gpu=name,uuid,driver_version'), job=os.getenv('SLURM_JOB_ID'),
         cupy=cp.__version__, kwant=kwant.__version__, revision=os.getenv('REV'))
    with patch.object(block_cuda, 'schur_pair', tuned), patch.object(surface, 'transmissions', record_sizes):
        for device, size in [('rtd', 64), ('graphene', 128)]:
            seen.clear()
            trial(device, None, [128, 512, 2048, 4096],
                  ['default', 'dense', f'default+split-{size}', f'dense+split-{size}'],
                  repeats=13, seed=int(os.getenv("TRIAL_SEED", "952715")), select=select)
            emit(device=device, sector_sizes=sorted(seen))
            cp.get_default_memory_pool().free_all_blocks()
    emit(complete=True)
