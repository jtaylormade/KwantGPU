"""Screen eager and CUDA graph execution of the same checked tree batch."""

import os
from statistics import median
from time import perf_counter

import cupy as cp
import kwant
import numpy as np

from _kwantgpu.scan import Scan

from .chain_trials import emit, exclusive, smi
from .observables import case


class Capture:
    def __init__(self, evaluate, sample):
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.pool = cp.cuda.MemoryPool()
        self.pool.set_limit(size=8 * 2**30)
        cp.cuda.get_current_stream().synchronize()
        with self.stream, cp.cuda.using_allocator(self.pool.malloc):
            self.src = sample.copy()
            for _ in range(2):
                evaluate(self.src)
            self.stream.synchronize()
            self.stream.begin_capture()
            try:
                self.result = evaluate(self.src)
            finally:
                self.graph = self.stream.end_capture()

    def __call__(self, d):
        assert d.shape == self.src.shape
        cp.copyto(self.src, d)
        self.graph.launch(cp.cuda.get_current_stream())
        return self.result


def trial(name, b):
    sys, energy, params, check, term, sigma = case(name)
    scan = Scan(sys, compile=True, precision="float64", check_hermiticity=check)
    d = cp.asarray(np.random.default_rng(448771).normal(0, sigma, (2, b, len(sys.sites))))

    def run(i):
        return scan.batch_devices(
            energy, params=params, matrix_term=term, onsite_deltas=d[i], out="cupy"
        )

    ref = [run(i) for i in range(2)]
    st = scan.stats
    emit(device=name, batch=b, kind=st.get("algorithm"), chunk=st.get("chunk_samples"))
    if not st.get("prepared") or st["method"] != "quadtree" or st["chunk_samples"] < b:
        return
    eng = scan._prepared_tree[1][1]
    eager = eng.evaluate
    buf = []

    def save(x):
        buf.append(x)
        return eager(x)

    eng.evaluate = save
    run(0)
    assert len(buf) == 1
    # cuBLAS is bound to the caller stream. Rebind for capture and restore.
    from nvmath.bindings import cublas

    original = eng.blas

    def record(x):
        cublas.set_stream(eng.blas.handle, cp.cuda.get_current_stream().ptr)
        return eager(x)

    sync = cp.cuda.Device().synchronize
    sync()
    start = perf_counter()
    try:
        captured = Capture(record, buf[0])
    finally:
        cublas.set_stream(original.handle, cp.cuda.get_current_stream().ptr)
    sync()
    overhead = 1000 * (perf_counter() - start)
    choices = {"default": eager, "graph": captured}
    times = {k: [] for k in choices}
    err = 0.0
    for k, v in choices.items():
        eng.evaluate = v
        for i in [1, 0, 1]:
            err = max(err, float(cp.max(abs(run(i) - ref[i]))))
            assert err < 1e-8
    exclusive()
    for j in range(12):
        for k in list(choices) if j % 2 == 0 else list(choices)[::-1]:
            eng.evaluate = choices[k]
            sync()
            start = perf_counter()
            y = run(j % 2)
            sync()
            times[k].append(1000 * (perf_counter() - start))
            assert bool(cp.allclose(y, ref[j % 2], rtol=0, atol=1e-8))
    exclusive()
    eng.evaluate = eager
    emit(
        name=name,
        batch=b,
        err=err,
        setup_ms=overhead,
        pool_bytes=captured.pool.total_bytes(),
        samples_ms=times,
        median_ms={k: median(v) for k, v in times.items()},
    )


if __name__ == "__main__":
    import gc

    cp.cuda.Device().synchronize()
    emit(
        gpu=smi("gpu=name,uuid,driver_version"),
        job=os.getenv("SLURM_JOB_ID"),
        cupy=cp.__version__,
        kwant=kwant.__version__,
        revision=os.getenv("REV"),
    )
    for name, b in [
        ("ab_ring", 128),
        ("rashba_spin", 128),
        ("planar_jj", 128),
        ("hall6", 32),
        ("qpc", 32),
        ("strip10", 32),
        ("ab_ring", 512),
    ]:
        trial(name, b)
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    emit(complete=True)
