"""Compatibility and explicit prepared-wire checks against unmodified Kwant."""
import inspect
import os

import kwant
import numpy as np
import pytest

import kwantgpu as gpu
from benchmark import wire
from benchmark_pipeline import device
from test_wire_sweep import _model, _split_schur
from wire_sweep import WireSession

cuda = pytest.mark.skipif(os.environ.get("KWANT_GPU_TESTS") != "1", reason="needs CUDA")


def _same(out, ref):
    assert isinstance(out, kwant.solvers.common.SMatrix)
    assert out.in_leads == ref.in_leads and out.out_leads == ref.out_leads
    assert out.current_conserving == ref.current_conserving
    np.testing.assert_allclose(out.data, ref.data, atol=1e-9, rtol=0)
    for i in out.in_leads:
        for j in out.out_leads:
            np.testing.assert_allclose(out.transmission(j, i), ref.transmission(j, i),
                                       atol=1e-9, rtol=0)


def _generic():
    system = device(12)
    for options in ({}, dict(in_leads=[1], out_leads=[0]), dict(check_hermiticity=False)):
        for energy in (.37, -1.):
            p = dict(params=dict(gate=.03, bond=.18), **options)
            _same(gpu.smatrix(system, energy, **p), kwant.smatrix(system, energy, **p))
    with pytest.raises(ValueError, match="sorted"):
        gpu.smatrix(system, .37, in_leads=[1, 0])


def test_ordinary_signature_and_cpu(monkeypatch):
    assert gpu.Builder is kwant.Builder
    assert gpu.lattice is kwant.lattice
    assert inspect.signature(gpu.smatrix) == inspect.signature(kwant.smatrix)
    monkeypatch.setattr(gpu, "cuda_available", lambda: False)
    _generic()


def test_extract_rejects_invalid_models():
    with pytest.raises(ValueError, match="two fixed leads"):
        gpu._extract(wire(10, 20), .37)

    def onsite(site, gate):
        return 4 + .3 * gate**2

    def barrier(a, b, bond):
        return -1 + .2j * bond

    with pytest.raises(ValueError, match="affine"):
        gpu._extract(wire(10, 20, onsite=onsite, barrier=barrier), .37)


class _DenseLane:
    analysis_s = 0

    def __init__(self, grid, stack, order, split):
        self.grid = grid
        self.value = None
        self.closed = False
        stack.callback(setattr, self, "closed", True)

    def submit(self, gate, bond):
        assert not self.closed and self.value is None
        self.value = _split_schur(self.grid, gate)

    def read(self):
        out, self.value = self.value, None
        return out


def _prepared():
    _, s = _model()
    original = kwant.smatrix
    with gpu.affine_wire(s, .73, cache_gates=2) as run:
        for b, factors in [(.1, 1), (-.08, 0)]:
            params = dict(gate=.07, bond=b)
            _same(gpu.smatrix(s, .73, params=params), kwant.smatrix(s, .73, params=params))
            assert run.stats["gpu_factors"] == factors
        points = [(.05, .04), (.03, .001), (.07, .02), (.05, -.03)]
        values = run.sweep(points)
        assert run.stats["gpu_factors"] == 2 and run.stats["cached_gates"] == 1
        assert len(run.stats["analysis_s"]) == 1 and run.stats["leads_s"] == 0
        for (g, b), out in zip(points, values):
            _same(out, kwant.smatrix(s, .73, params=dict(gate=g, bond=b)))
        values[0].data[:] = np.nan
        again = run.sweep([points[0]])[0]
        assert not run.stats["analysis_s"] and run.stats["gpu_factors"] == 0
        _same(again, kwant.smatrix(s, .73, params=dict(gate=.05, bond=.04)))
        run.sweep([(.07, .2)])
        assert run.stats["gpu_factors"] == 1  # replaced when .05 and .03 were added
        for e, options in [(.8, {}), (.73, dict(in_leads=[0])), (.73, dict(check_hermiticity=False))]:
            _same(gpu.smatrix(s, e, params=params, **options),
                  kwant.smatrix(s, e, params=params, **options))
        with pytest.raises(TypeError):
            gpu.smatrix(s, .73, params={"gate": .1})
        assert kwant.smatrix is original
    with pytest.raises(RuntimeError, match="open"):
        run.sweep([(.07, 0)])


def test_prepared_cpu(monkeypatch):
    monkeypatch.setattr("wire_sweep.WireLane", _DenseLane)
    _prepared()


def test_session_cleanup(monkeypatch):
    monkeypatch.setattr("wire_sweep.WireLane", _DenseLane)
    grid, _ = _model()
    session = WireSession(grid)
    with pytest.raises(RuntimeError, match="open"):
        session.sweep([(0., 0.)])
    with session:
        session.sweep([(.1, .2), (.3, .4)])
        lanes = list(session._lanes)
        session.sweep([(.01, .2)])
        assert len(session._lanes) == 2
        monkeypatch.setattr(lanes[0], "read", lambda: np.full((1, 1), np.nan))
        with pytest.raises(ArithmeticError):
            session.sweep([(0., 0.)])
        assert all(lane.closed for lane in lanes)
    with pytest.raises(RuntimeError):
        session.sweep([(0., 0.)])


@cuda
def test_cuda_ordinary(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    assert gpu.cuda_available()
    _generic()


@cuda
def test_cuda_prepared():
    _prepared()


def test_sessions_cannot_interleave_cuda_owners(monkeypatch):
    monkeypatch.setattr("wire_sweep.WireLane", _DenseLane)
    grid, _ = _model()
    with WireSession(grid) as first:
        first.sweep([(0., 0.)])
        with WireSession(grid) as second, pytest.raises(RuntimeError, match="already active"):
            second.sweep([(0., 0.)])
        first.sweep([(.05, .2)])
    with WireSession(grid) as fresh:
        fresh.sweep([(0., 0.)])
