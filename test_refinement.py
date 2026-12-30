"""Regression for a multi-orbital system with inaccurate unrefined LU."""
import os

import kwant
import numpy as np
import pytest

import kwantgpu as gpu
from _kwantgpu.reuse import refinement_steps
from benchmark_pipeline import device
from paper_cases import make_case


def test_refinement_selection():
    assert refinement_steps(device(6)) == 0
    assert refinement_steps(make_case("rashba", 8, 1)[0]) == 2
    assert refinement_steps(object()) == 2


@pytest.mark.skipif(os.environ.get("KWANT_GPU_TESTS") != "1", reason="needs CUDA")
def test_spinful_refinement():
    system, calls = make_case("rashba", 48, 6)
    call = calls[3]
    ref = kwant.smatrix(system, **call)
    single = gpu.smatrix(system, **call)
    gpu.clear_cache()
    batch, = gpu.smatrix_batch(system, call["energy"], params=[call["params"]])
    for result in (single, batch):
        np.testing.assert_allclose(result.data, ref.data, atol=1e-8, rtol=0)
        np.testing.assert_allclose(result.data.conj().T @ result.data,
                                   np.eye(len(result.data)), atol=1e-8, rtol=0)


def test_routing(monkeypatch):
    monkeypatch.delenv("KWANTGPU_BACKEND", raising=False)
    monkeypatch.setattr(gpu, "cuda_available", lambda: True)
    small = device(8)
    large = device(50)
    assert not gpu._use_gpu(small)
    assert not gpu._use_gpu(small, 6)
    assert gpu._use_gpu(small, 7)
    assert gpu._use_gpu(large)
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")
    assert not gpu._use_gpu(large)
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    assert gpu._use_gpu(small)
    monkeypatch.setattr(gpu, "cuda_available", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        gpu._use_gpu(large)
    monkeypatch.setenv("KWANTGPU_BACKEND", "typo")
    with pytest.raises(ValueError, match="KWANTGPU_BACKEND"):
        gpu._use_gpu(small)


def test_analysis_reuse_and_pattern_switch(monkeypatch):
    if os.environ.get("KWANT_GPU_TESTS") != "1":
        pytest.skip("needs CUDA")
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    gpu.clear_cache()
    try:
        for w, gate, count in [(8, .01, 1), (8, .05, 1), (9, .02, 2)]:
            system = device(w)
            kw = dict(energy=.37, params=dict(gate=gate, bond=.1))
            ref = kwant.smatrix(system, **kw)
            out = gpu.smatrix(system, **kw)
            assert gpu._cached.analysis_count == count
            np.testing.assert_allclose(out.data, ref.data, rtol=0, atol=1e-8)
    finally:
        gpu.clear_cache()
    assert gpu._cached is None


def test_refinement_follows_numeric_factorization():
    from types import SimpleNamespace
    from _kwantgpu.cuda_lane import set_refinement
    solver = SimpleNamespace(solution_config=SimpleNamespace())
    for pivots, minimum, expected in [(0, 0, 0), (2, 0, 6), (1, 2, 6), (0, 2, 2), (0, 0, 0)]:
        set_refinement(solver, SimpleNamespace(npivots=pivots), minimum)
        assert solver.solution_config.ir_num_steps == expected


@pytest.mark.skipif(os.environ.get("KWANT_GPU_TESTS") != "1", reason="needs CUDA")
def test_perturbed_scalar_pivots(monkeypatch):
    from test_nonlinear_models import _branched_unsupported_case
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    case = _branched_unsupported_case()
    e, point = case.energies[2], case.points[2]
    ref = kwant.smatrix(case.system, e, params=point)
    try:
        single = gpu.smatrix(case.system, e, params=point)
        batch, = gpu.smatrix_batch(case.system, e, params=[point])
        for s in (single, batch):
            np.testing.assert_allclose(s.data, ref.data, atol=1.e-8, rtol=0.)
            np.testing.assert_allclose(s.data.conj().T@s.data, np.eye(len(s.data)),
                                       atol=1.e-8, rtol=0.)
    finally:
        gpu.clear_cache()
