"""Scheduling, failure and prepared transport tests."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest
from kwant.solvers import mumps

import pipeline
from affine import AffinePlan
from benchmark_pipeline import device
from pipeline import TransportPipeline
from solvers import TransportSolver
from test_transport import gpu


def test_assembly_runs_ahead(monkeypatch):
    solving, second_built = Event(), Event()
    system = device(8)
    original = pipeline.ReusingSolver._solve_linear_sys
    assemble = pipeline._Assembly.smatrix

    def solve(self, *args):
        solving.set()
        assert second_built.wait(timeout=5)
        return original(self, *args)

    def build(self, system, **kwargs):
        if kwargs["params"]["gate"] == 1.0:
            assert solving.wait(timeout=5)
            second_built.set()
        return assemble(self, system, **kwargs)

    monkeypatch.setattr(pipeline.ReusingSolver, "_solve_linear_sys", solve)
    monkeypatch.setattr(pipeline._Assembly, "smatrix", build)
    with TransportPipeline(system, backend="mumps") as pipe:
        first = pipe.submit(0.37, params={"gate": 0., "bond": 0.})
        assert solving.wait(timeout=5)
        assert not first.done()
        second = pipe.submit(0.37, params={"gate": 1., "bond": 0.})
    assert first.result().data.size and second.result().data.size
    assert pipe.analysis_count == 1


def test_failure_resolves_pending_futures(monkeypatch):
    def fail(*args):
        raise RuntimeError("CUDA setup failed")

    monkeypatch.setattr(pipeline, "select_device", fail)
    with pytest.raises(RuntimeError, match="CUDA setup failed"):
        with TransportPipeline(device(8)) as pipe:
            jobs = [pipe.submit(0.37, params=dict(gate=0., bond=0.)) for _ in range(8)]
            for job in jobs:
                with pytest.raises(RuntimeError, match="CUDA setup failed"):
                    job.result(timeout=5)


@pytest.mark.parametrize("backend,streams", [("mumps", 1), pytest.param("cudss", 2, marks=gpu)])
def test_prepared_pipeline(backend, streams):
    sample = device(14).precalculate(0.37)
    sweep = [dict(gate=g, bond=b) for g, b in [(0., 0.), (0.04, 0.02), (0.01, -0.04), (0., 0.)]]
    ref = [mumps.smatrix(sample, 0.37, params=p) for p in sweep]
    plan = AffinePlan(sample, 0.37, params=sweep[0], names=("gate", "bond"))
    with TransportPipeline(plan=plan, backend=backend, streams=streams) as pipe:
        with pytest.raises(ValueError):
            pipe.submit(0.4, params={})
        error = pipe.submit(params={"typo": 1.})
        jobs = [pipe.submit(params=p) for p in sweep]
        with pytest.raises(ValueError, match="Unknown"):
            error.result(timeout=5)
    assert pipe.analysis_count == streams
    for job, expected in zip(jobs, ref, strict=True):
        np.testing.assert_allclose(job.result().data, expected.data, rtol=0, atol=1e-10)


@gpu
def test_two_streams_drain_before_reanalysis():
    system = device(14)
    params = dict(gate=0.1, bond=0.02)
    energies = [0.37, 0.37, 0.82, 0.82, 0.01, 0.37]
    ref = [mumps.smatrix(system, e, params=params) for e in energies]
    with TransportPipeline(system, streams=2) as pipe:
        jobs = [pipe.submit(e, params=params) for e in energies]
    assert pipe.analysis_count == 6
    for job, expected in zip(jobs, ref, strict=True):
        np.testing.assert_allclose(job.result().data, expected.data, rtol=0, atol=1e-10)


def test_cancel_before_assembly_and_restart(monkeypatch):
    entered, release = Event(), Event()
    original = pipeline._Assembly.smatrix

    def blocked(self, *args, **options):
        entered.set()
        assert release.wait(timeout=5)
        return original(self, *args, **options)

    monkeypatch.setattr(pipeline._Assembly, "smatrix", blocked)
    pipe = TransportPipeline(device(8), backend="mumps")
    with pipe:
        try:
            first = pipe.submit(0.37, params=dict(gate=0., bond=0.))
            assert entered.wait(timeout=5)
            canceled = pipe.submit(0.37, params=dict(gate=1., bond=0.))
            assert canceled.cancel()
        finally:
            release.set()
    assert canceled.cancelled() and first.result().data.size
    with pytest.raises(RuntimeError):
        pipe.submit(0.37)
    with pipe:
        second = pipe.submit(0.37, params=dict(gate=0., bond=0.))
    np.testing.assert_allclose(second.result().data, first.result().data)


@gpu
def test_serial_cudss_after_worker_import():
    sample = device(12)
    params = dict(gate=0.01, bond=0.04)
    with TransportPipeline(sample) as pipe:
        reference = pipe.submit(0.37, params=params).result(timeout=10)

    def solve(fresh):
        if fresh:
            return TransportSolver("cudss").smatrix(sample, 0.37, params=params)
        with pipeline.ReusingSolver() as solver:
            return solver.smatrix(sample, 0.37, params=params)

    # Each new thread needs its own nvmath status buffer.
    for fresh in [True, False]:
        with ThreadPoolExecutor(1) as worker:
            got = worker.submit(solve, fresh).result(timeout=10)
        np.testing.assert_allclose(got.data, reference.data, rtol=0, atol=1e-10)


def test_schur_needs_prepared_gpu_and_handles_closed_channels():
    sample = device(8)
    with pytest.raises(ValueError, match="affine"):
        TransportPipeline(sample, schur=True)
    plan = AffinePlan(sample, 0.01, params=dict(gate=0., bond=0.), names=["gate"])
    with pytest.raises(ValueError, match="MUMPS"):
        TransportPipeline(plan=plan, backend="mumps", schur=True)
    with TransportPipeline(plan=plan, schur=True) as pipe:
        assert pipe.submit(params={"gate": 0.1}).result(timeout=5).data.shape == (0, 0)
    assert pipe.analysis_count == 0


def test_schur_output_requires_unitarity():
    from schur import SchurLane
    lane = SchurLane.__new__(SchurLane)
    lane.host = np.array([[0.5j]])
    with pytest.raises(ArithmeticError, match="unitarity"):
        lane.read()


@gpu
@pytest.mark.parametrize("streams", [1, 2, 3, 4])
def test_schur_full_smatrix(streams):
    system = device(12).precalculate(0.37)
    params = [dict(gate=0.04 * np.sin(t), bond=0.08 * np.cos(t)) for t in range(7)]
    reference = [mumps.smatrix(system, 0.37, params=p) for p in params]
    plan = AffinePlan(system, 0.37, params=dict(gate=0., bond=0.), names=["gate", "bond"])
    with TransportPipeline(plan=plan, streams=streams, schur=True) as pipe:
        jobs = [pipe.submit(params=p) for p in params]
    assert pipe.analysis_count == streams
    for job, expected in zip(jobs, reference, strict=True):
        got = job.result()
        np.testing.assert_allclose(got.data, expected.data, rtol=0, atol=1e-10)
        np.testing.assert_allclose(got.conductance_matrix(), expected.conductance_matrix(),
                                   rtol=0, atol=1e-10)
