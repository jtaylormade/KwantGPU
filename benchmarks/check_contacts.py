"""Standalone tests for FP64 contact kernels in a CUDA-only environment."""
import os
from unittest.mock import patch

import cupy as cp

from .chain_trials import emit, smi
from .contact_sectors import check_products
from .direct_chain_trials import check_dispatch, check_injection
from .real_chain_trials import check_real


if __name__ == '__main__':
    cp.cuda.Device().synchronize()
    emit(gpu=smi('gpu=name,uuid,driver_version'), job=os.getenv('SLURM_JOB_ID'),
         revision=os.getenv('REV'))
    with patch.dict(os.environ):
        check_products()
        check_real()
        check_injection()
        check_dispatch()
    emit(complete=True)
