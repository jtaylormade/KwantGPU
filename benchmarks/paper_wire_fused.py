"""Reproduce the historical paired-wire trials. See paper_wire_matched for Fig. 7."""
import json
import os
from pathlib import Path
import time

import cupy as cp
import numpy as np

from _kwantgpu import routing
from _kwantgpu.scan import Scan
from .chain_trials import exclusive, emit, smi
from .integration_check import audit
from .observables import case
from .devices import TAU_Z, build_majorana_1d

NAME = 'majorana_1d'
DATA = Path(__file__).resolve().parents[1] / 'results/chain-zaratan-20261227'
refs = json.loads((DATA/'wire-inputs.json').read_text())


def inputs(n, b, rng):
    if n == 300:
        sys, e, p, check, term, sigma = case(NAME)
        gen = np.random.default_rng(20261219 + 131*sum(map(ord, NAME)))
        return sys, dict(energy=e, params=p, matrix_term=term), sigma*gen.standard_normal((b,n)), dict(enumerate(refs['large']))
    # Only this archived run used a clean background and fixed barriers.
    sys, _ = build_majorana_1d(size="small", n=n, disorder=0.0, points=1)
    sites = [i for i, site in enumerate(sys.sites) if 2 <= site.tag[0] < n-2]
    row = refs[str(b)]
    if 'rng' in row:
        rng = np.random.default_rng()
        rng.bit_generator.state = row['rng']
        assert not row['changes']
    # Supply the identical interior potential, with zero shifts on the barriers.
    x = np.zeros((b, n))
    x[:, sites] = 0.5*rng.standard_normal((b, len(sites)))
    params = dict(mu=0.3, field=0.8, bias=0.0)
    return sys, dict(energy=0.0, params=params, matrix_term=TAU_Z), x, row['refs']


def measure(n, sizes, variant='fused', *, input_factory=inputs):
    rng = np.random.default_rng(20261219)
    rates = {}
    sync = cp.cuda.Device().synchronize
    for b in sizes:
        fs, kw, x, ref = input_factory(n,b,rng)
        d = cp.asarray(x)
        if b == sizes[0]:
            scan = Scan(fs, compile=True, precision='float64', check_hermiticity=False)
        def call():
            return scan.batch_devices(**kw, onsite_deltas=d, precision='float64', out='cupy', retry=False)
        samples = {'baseline': [], variant: []}
        errors = {}
        for mode in samples:
            os.environ['KWANTGPU_MERGE'] = mode
            call()
            y = call()
            assert not scan.stats['flagged_points'], scan.stats
            assert scan.stats.get('merge4') == (None if mode == 'baseline' else mode)
            if mode == 'baseline':
                old = y.copy()
            errors[mode] = max(float(np.max(abs(y[int(i)].get()-v))) for i,v in ref.items())
        diff = float(cp.max(abs(old-y)))
        assert max(errors.values()) < 1e-8 and diff < 1e-8
        exclusive()
        for repeat in range(11):
            for mode in (list(samples) if repeat % 2 == 0 else list(samples)[::-1]):
                os.environ['KWANTGPU_MERGE'] = mode
                sync()
                start = time.perf_counter()
                y = call()
                sync()
                samples[mode].append(1000*(time.perf_counter()-start))
                assert not scan.stats['flagged_points']
        exclusive()
        rates[b] = 1000*b/np.median(samples[variant])
        emit(length=n, batch=b, samples_ms=samples, rate=float(rates[b]), errors=errors,
             max_difference=diff, flags=0)
        del old, d, y, x
    cp.get_default_memory_pool().free_all_blocks()
    b = max(rates, key=rates.get)
    fs, kw, x, ref = input_factory(n,b,np.random.default_rng(20261219))
    assert n == 300 or b >= 16384
    d = cp.asarray(x)
    y = call()
    assert scan.stats['merge4']==variant and not scan.stats['flagged_points']
    with routing.no_retry():
        a = audit(fs,False,kw,d,y,'chain',8*2**30,random=16,worst=8)
    emit(length=n, peak=b, audit=a)
    assert max(a['stock_errors']) < 1.e-8


if __name__ == '__main__':
    cp.cuda.Device().synchronize()
    emit(gpu=smi('gpu=name,uuid,driver_version'),job=os.getenv('SLURM_JOB_ID'),rev=os.getenv('REV'))
    variant = os.environ.get("WIRE_VARIANT", "fused")
    assert variant in ("fused", "paired")
    if variant == "paired":
        from .chain_checks import check_batch, check_pivot_flags, check_random_merge
        check_batch("paired")
        check_pivot_flags(paired=True)
        for n in (*range(2,14), 17, 98, 99):
            check_random_merge(n, paired=True)
        emit(tests="passed", variant=variant)
    measure(100,[1,8,32,128,512,2048,8192,16384,32768,65536], variant)
    measure(300,[512,1024,2048,4096,8192,16384,32768,65536], variant)
    emit(complete=True)
