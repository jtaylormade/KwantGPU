"""Fig. 7 wire with the same disorder law as the large wire in Fig. 1."""
import hashlib
import os
import platform
from pathlib import Path
from time import perf_counter_ns

import kwant
import numpy as np

from .batch_large import DEVICE_CONFIG, _build_perturbed_ref
from .devices import TAU_Z, build_majorana_1d, smatrix_transmission_matrix

NAME = "majorana_1d"
SEED = 20261219 + 131 * sum(map(ord, NAME))
ANCHOR_MS = 17.928471963386983
CONTROL_SHA = "980388ee492fa49f4dc162557de5fd5a76edef62c56ec0643a5898ea62bed5b9"
SIZES = [1, 8, 32, 128, 512, 2048, 8192, 16384, 32768, 65536]


def build(n):
    # The control reproduces the earlier medium benchmark, including its bias.
    system, spec = build_majorana_1d(size="medium" if n == 120 else "large", n=n)
    mid = len(spec["params"]) // 2
    params = spec["params"][mid]
    energy = float(spec["energies"][mid])
    assert not spec["check_hermiticity"] and energy == params["bias"]
    if n != 120:
        assert energy == 0
    return system, {"energy": energy, "params": params, "matrix_term": TAU_Z}


def shifts(n, batch):
    return DEVICE_CONFIG[NAME]["disorder"] * np.random.default_rng(SEED).standard_normal((batch, n))


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def cpu_reference(systems):
    refs, samples, results = {}, {}, {}
    for n, (system, kw) in systems.items():
        x = shifts(n, 8)
        if n == 120:
            assert digest(x) == CONTROL_SHA
        refs[n] = [_build_perturbed_ref(system, kw["params"], row, TAU_Z) for row in x]
        samples[n] = []
        results[n] = {}

    def run(n, i):
        kw = systems[n][1]
        start = perf_counter_ns()
        sm = kwant.smatrix(refs[n][i], kw["energy"], params=kw["params"], check_hermiticity=False)
        t = smatrix_transmission_matrix(sm)
        return (perf_counter_ns() - start) / 1e6, t

    for n in systems:
        run(n, 0)
    for k in range(5):
        for i in range(8):
            for n in ((100, 120) if k % 2 == 0 else (120, 100)):
                ms, t = run(n, i)
                samples[n].append(ms)
                if k:
                    np.testing.assert_allclose(t, results[n][i], atol=1e-10, rtol=0)
                results[n][i] = t
    medians = {n: float(np.median(times)) for n, times in samples.items()}
    return results[100], {
        "samples_ms": samples, "median_ms": medians, "anchor_ms": ANCHOR_MS,
        "normalized_ms": medians[100] * ANCHOR_MS / medians[120],
        "shifts_sha256": {n: digest(shifts(n, 8)) for n in systems},
        "params": {n: kw["params"] for n, (_, kw) in systems.items()},
    }


def main():
    import cupy as cp
    from .chain_trials import emit, exclusive, smi
    from .paper_wire_fused import measure

    cp.cuda.Device().synchronize()
    model = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name"))
    threads = {key: os.getenv(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                               "BLIS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    assert set(threads.values()) == {"1"}
    emit(gpu=smi("gpu=name,uuid,driver_version"), job=os.getenv("SLURM_JOB_ID"),
         rev=os.getenv("REV"), cpu=model, host=platform.node(), threads=threads,
         kwant=kwant.__version__, solver=kwant.solvers.default.smodule.__name__, seed=SEED,
         sigma=DEVICE_CONFIG[NAME]["disorder"], full_input_sha256=digest(shifts(100, max(SIZES))))
    systems = {n: build(n) for n in (100, 120)}
    mask = os.sched_getaffinity(0)
    exclusive()
    try:
        core = min(mask)
        os.sched_setaffinity(0, {core})
        refs, cpu = cpu_reference(systems)
        emit(cpu_reference=cpu, core=core, stock={i: t.tolist() for i, t in refs.items()})
    finally:
        os.sched_setaffinity(0, mask)
    exclusive()

    def inputs(n, b, rng):
        return (*systems[n], shifts(n, b), {i: t for i, t in refs.items() if i < b})

    measure(100, SIZES, "paired", input_factory=inputs)
    emit(complete=True)


if __name__ == "__main__":
    main()
