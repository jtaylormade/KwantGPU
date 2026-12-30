"""Run with KWANT_GPU_TESTS=1 on a machine with the compiled CUDA bridge."""
import os

import numpy as np
import pytest
from kwant.solvers import mumps
from scipy import sparse

from benchmark import wire
from reuse import ReusingSolver
from solvers import TransportSolver
from sweep import systems


gpu = pytest.mark.skipif(os.getenv("KWANT_GPU_TESTS") != "1", reason="requires CUDA")
backends = ["mumps", pytest.param("cudss", marks=gpu)]


@pytest.mark.parametrize("backend", backends)
def test_smatrix_reuse_and_mode_changes(backend):
    sample = wire(12, 24)
    with ReusingSolver(backend) as solver:
        for energy, plans in [(0.36, 1), (0.37, 1), (0.81, 2), (0.02, 2)]:
            expected = mumps.smatrix(sample, energy)
            actual = solver.smatrix(sample, energy)
            np.testing.assert_allclose(actual.data, expected.data, atol=1e-10)
            assert solver.analysis_count == plans


@pytest.mark.parametrize("backend", backends)
def test_same_nnz_different_pattern(backend):
    b = sparse.csc_matrix(np.array([[1j], [2], [3]]))
    with ReusingSolver(backend) as solver:
        for i in [1, 2]:
            a = np.eye(3, dtype=complex)
            a[0, i] = 0.5j
            lhs = solver._factorized(sparse.csr_matrix(a))
            x = solver._solve_linear_sys(lhs, b, slice(None))
            np.testing.assert_allclose(a @ x, b.toarray(), atol=1e-12)
            assert solver.analysis_count == i


def test_sweep_shift_matches_fresh_kwant():
    with ReusingSolver("mumps") as solver:
        for gate, a, b, keep, _ in systems(12, 3, 0.37):
            expected = mumps.smatrix(wire(12, 24, gate=gate), 0.37).data
            actual = solver._solve_linear_sys(solver._factorized(a), b, keep)
            np.testing.assert_allclose(actual, expected, atol=1e-10)


@gpu
@pytest.mark.parametrize("backend", ["mumps-cpu", "mumps-gpu", "cudss"])
def test_fresh_ballistic_wire(backend):
    sample = wire(12, 24, disorder=0)
    s = TransportSolver(backend).smatrix(sample, 0.37, in_leads=[0], out_leads=[1])
    assert s.transmission(1, 0) == pytest.approx(2.0, abs=1e-10)


@pytest.mark.parametrize("energy", [0.37, 0.02])
@pytest.mark.parametrize("cython", [False, True])
def test_uniform_gate(energy, cython):
    from gate import UniformGate
    if cython:
        pytest.importorskip("onsite_kernel")
    with ReusingSolver("mumps") as solver:
        cached = UniformGate(solver, wire(12, 24), energy, cython=cython)
        for gate in (0.05, -0.03, 0.05):
            actual = cached.smatrix(gate)
            expected = mumps.smatrix(wire(12, 24, gate=gate), energy)
            np.testing.assert_allclose(actual.data, expected.data, atol=1e-10)


def test_shift_missing_diagonal_and_unchanged_leads():
    from gate import DiagonalShift
    a = np.array([[0, 2j, 1], [-2j, 3, 0], [1, 0, 7j]])
    shift = DiagonalShift(sparse.csr_matrix(a), 2)
    for gate in (0.04, -0.02, 0):
        np.testing.assert_allclose(shift.update(gate).toarray(), a + np.diag([gate, gate, 0]))


@gpu
@pytest.mark.parametrize("streams", [1, 2])
def test_async_returns_full_results_and_drains(streams):
    from async_gate import AsyncGate
    gates = [0.0, -0.02, 0.1, -0.02]
    sample = wire(14, 28)
    job = AsyncGate(sample, 0.37, streams=streams)
    with job:
        pending = [job.submit(g) for g in gates]
    for g, future in zip(gates, pending):
        assert future.done()
        expected = mumps.smatrix(wire(14, 28, gate=g), 0.37)
        actual = future.result()
        np.testing.assert_allclose(actual.data, expected.data, atol=1e-10)
        np.testing.assert_allclose(actual.conductance_matrix(),
                                   expected.conductance_matrix(), atol=1e-10)
    with pytest.raises(RuntimeError):
        job.submit(0.1)


def test_async_propagates_worker_failure(monkeypatch):
    from async_gate import AsyncGate

    def fail(self, stack):
        raise RuntimeError("GPU setup failed")

    monkeypatch.setattr(AsyncGate, "_prepare", fail)
    with pytest.raises(RuntimeError, match="GPU setup failed"):
        with AsyncGate(wire(8, 16), 0.37) as batch:
            first = batch.submit(0.01)
            second = batch.submit(-0.01)
            for job in (first, second):
                with pytest.raises(RuntimeError, match="GPU setup failed"):
                    job.result(timeout=3)


def test_async_no_propagating_modes():
    from async_gate import AsyncGate

    with AsyncGate(wire(8, 16), 0.02) as batch:
        with pytest.raises(ValueError):
            batch.submit(np.nan)
        result = batch.submit(0.0).result(timeout=3)
        assert result.data.shape == (0, 0)
        assert result.transmission(1, 0) == 0


def test_async_advances_ready_stream(monkeypatch):
    """A busy first stream must not hold up later results on another stream."""
    from threading import Event
    from async_gate import AsyncGate

    release = Event()

    class Lane:
        def factor(self, gate):
            self.gate = gate
            self.solved = False

        def ready(self):
            return self.gate != 0.0 or release.is_set()

        def solve(self):
            assert self.ready()
            self.solved = True

        def collect(self, plan):
            assert self.solved
            return self.gate

    monkeypatch.setattr(AsyncGate, "_prepare", lambda self, stack: [Lane(), Lane()])
    with AsyncGate(wire(8, 16), 0.37, streams=2) as batch:
        first = batch.submit(0.0)
        try:
            second = batch.submit(0.01)
            assert second.result(timeout=3) == 0.01
            assert not first.done()
        finally:
            release.set()
        assert first.result(timeout=3) == 0.0
