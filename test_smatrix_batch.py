"""Public batch API parity with independent stock Kwant solves."""
from kwant import smatrix as stock_smatrix
import numpy as np
import pytest

import kwantgpu as kwant
from benchmark import wire
from test_kwantgpu import _same, cuda
from test_wire_sweep import _model


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=cuda)])
def backend(request, monkeypatch):
    if request.param == "cpu":
        monkeypatch.setattr(kwant, "cuda_available", lambda: False)
    else:
        monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
        assert kwant.cuda_available(), "CUDA tests requested but backend unavailable"


@pytest.fixture
def nonlinear():
    def onsite(site, voltage):
        return 4 + voltage**2 * (1 + site.tag[0] / 10)

    def barrier(a, b, voltage):
        return -np.exp(1j * voltage * (1 + a.tag[1]))

    return wire(5, 10, onsite=onsite, barrier=barrier)


def compare(results, system, energies, points, **options):
    assert isinstance(results, list)
    assert len(results) == len(points)
    for result, energy, point in zip(results, energies, points, strict=True):
        _same(result, stock_smatrix(system, energy, params=point, **options))


@pytest.mark.parametrize("options", [
    {}, dict(in_leads=[1], out_leads=[0]), dict(check_hermiticity=False),
])
def test_nonlinear(backend, nonlinear, options):
    energies = [1.3, -.5, .67, 1.3]
    points = [dict(voltage=v) for v in (.2, .1, -.15, .35)]
    results = kwant.smatrix_batch(nonlinear, iter(energies), params=iter(points), **options)
    assert results[1].data.size == 0
    compare(results, nonlinear, energies, points, **options)


@pytest.mark.parametrize("use_grid", [False, True], ids=["affine", "grid"])
def test_wire_order_and_reuse(backend, use_grid):
    grid, system = _model()
    assert isinstance(grid, kwant.WireGrid)
    pairs = [(.07, -.1), (-.04, .12), (.07, .08), (.01, 0), (-.04, -.09)]
    points = [dict(gate=g, bond=b) for g, b in pairs]
    target = grid if use_grid else system
    options = {} if use_grid else dict(energy=grid.energy, affine=True)
    first = kwant.smatrix_batch(target, params=iter(points), **options)
    second = kwant.smatrix_batch(target, params=points[::-1], **options)
    energies = [grid.energy] * len(points)
    compare(first, system, energies, points)
    compare(second, system, energies, points[::-1])


def test_failure_then_scalar_energy(backend, nonlinear):
    points = [dict(voltage=.15), dict(voltage=-.25)]
    with pytest.raises(TypeError, match="voltage"):
        kwant.smatrix_batch(nonlinear, .73, params=[points[0], dict(other=0), points[1]])
    results = kwant.smatrix_batch(nonlinear, .73, params=points)
    compare(results, nonlinear, [.73, .73], points)


def test_empty_and_invalid(backend, nonlinear):
    assert kwant.smatrix_batch(nonlinear, params=iter(())) == []
    with pytest.raises(TypeError):
        kwant.smatrix_batch(nonlinear, params=dict(voltage=.1))
    with pytest.raises(ValueError):
        kwant.smatrix_batch(nonlinear, [.73], params=[dict(voltage=.1)] * 2)


@pytest.mark.parametrize("point", [
    dict(gate=.1), dict(gate=.1, bond=0, extra=1),
    dict(gate=np.nan, bond=0), dict(gate=0, bond=.2j),
])
def test_invalid_wire_point(backend, point):
    grid, system = _model()
    points = [dict(gate=.1, bond=0), point]
    with pytest.raises(ValueError):
        kwant.smatrix_batch(grid, params=points)
    with pytest.raises(ValueError):
        kwant.smatrix_batch(system, grid.energy, params=points, affine=True)


@pytest.mark.parametrize("options", [
    dict(energy=.5), dict(energy=[.73]), dict(in_leads=[0]),
    dict(out_leads=[1]), dict(check_hermiticity=False),
])
def test_grid_restrictions(backend, options):
    grid, _ = _model()
    with pytest.raises(ValueError):
        kwant.smatrix_batch(grid, params=[dict(gate=.1, bond=0)], **options)


def test_smatrix_auto_batch(backend, nonlinear):
    points = [dict(voltage=.3), dict(voltage=-.2), dict(voltage=.3)]
    energies = np.array([1.3, -.5, .67])
    for e, p, expected_e, expected_p in (
        (1.3, points, [1.3]*3, points),
        (energies, points[0], energies, [points[0]]*3),
        (energies, iter(points), energies, points),
    ):
        got = kwant.smatrix(nonlinear, e, params=p)
        compare(got, nonlinear, expected_e, expected_p)
    assert kwant.smatrix(nonlinear, 1.3, params=[]) == []
    with pytest.raises(ValueError, match="energy"):
        kwant.smatrix(nonlinear, energies, params=points[:2])
    with pytest.raises(TypeError, match="mapping"):
        kwant.smatrix(nonlinear, 1.3, params=[.3, .1])
    with pytest.raises(TypeError, match="positional"):
        kwant.smatrix(nonlinear, energies, args=(.1,))


def test_array_param_is_not_a_sweep(backend):
    def onsite(site, potential):
        return 4. + potential[site.tag[1]]

    system = wire(5, 10, onsite=onsite)
    params = dict(potential=np.linspace(-.2, .2, 5))
    _same(kwant.smatrix(system, .73, params=params),
          stock_smatrix(system, .73, params=params))


def test_auto_grid(backend):
    grid, system = _model()
    points = [dict(gate=.01, bond=.3), dict(gate=.01, bond=.27)]
    result = kwant.smatrix(grid, grid.energy, params=points)
    compare(result, system, [grid.energy]*2, points)
    _same(kwant.smatrix(grid, grid.energy, params=points[0]), result[0])


def test_auto_scoped(monkeypatch):
    from test_kwantgpu import _DenseLane
    monkeypatch.setattr("wire_sweep.WireLane", _DenseLane)
    grid, system = _model()
    points = [dict(gate=.01, bond=.3), dict(gate=.01, bond=.27)]
    with kwant.affine_wire(system, grid.energy) as session:
        result = kwant.smatrix(system, grid.energy, params=points)
        assert session.stats["gpu_factors"] == 1
    compare(result, system, [grid.energy]*2, points)
