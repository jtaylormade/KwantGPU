"""Compiled affine devices with independent, nonlinear lead parameters."""
import kwant
import numpy as np
import pytest

import kwantgpu
from test_kwantgpu import _same, cuda


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=cuda)])
def backend(request, monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", request.param)
    if request.param == "cuda":
        assert kwantgpu.cuda_available(), "CUDA tests requested but backend unavailable"


@pytest.fixture(scope="module")
def strip():
    lat = kwant.lattice.square(norbs=2)
    eye = np.eye(2)
    spin = np.diag([1., -1.])
    disorder = np.random.default_rng(32).uniform(-.25, .25, (7, 3))

    def onsite(site, gate):
        x, y = site.tag
        return (4 + disorder[x, y] + gate * (1 + .1*x)) * eye + .13 * spin

    def bridge(a, b, bond):
        return bond * np.array([[-1, .17j], [.09j, -.95]])

    def contact(site, offset):
        return (4 + offset**2) * eye + .13 * spin

    def longitudinal(a, b, strain):
        return -np.exp(strain) * eye

    system = kwant.Builder()
    system[(lat(x, y) for x in range(7) for y in range(3))] = onsite
    del system[lat(3, 1)]
    system[lat.neighbors()] = np.array([[-1+.08j, .14j], [.14j, -1-.08j]])
    # An entire block is absent numerically at the compilation point.
    system[lat(3, 0), lat(2, 0)] = bridge

    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(3))] = contact
    lead[kwant.builder.HoppingKind((0, 1), lat)] = -eye
    lead[kwant.builder.HoppingKind((1, 0), lat)] = longitudinal
    system.attach_lead(lead)
    system.attach_lead(lead.reversed())
    return system.finalized()


REFERENCE = dict(gate=.12, bond=0., offset=.2, strain=.03)
POINTS = [
    REFERENCE,
    dict(REFERENCE, bond=.85),
    dict(REFERENCE, offset=1.4),
    dict(REFERENCE, strain=-.22),
    dict(REFERENCE, gate=-.17, bond=.45),
    dict(REFERENCE, bond=.85),
    REFERENCE.copy(),
]
ENERGIES = [1.31, 1.31, 1.31, 1.31, 2.57, 2.57, 1.31]


def test_strip_channels_and_bridge(strip):
    matrices = [kwant.smatrix(strip, e, params=p)
                for e, p in zip(ENERGIES, POINTS, strict=True)]
    assert matrices[0].transmission(1, 0) > 0
    assert not np.allclose(matrices[0].data, matrices[1].data)
    assert matrices[2].data.shape == (0, 0)
    assert matrices[4].num_propagating(0) > matrices[0].num_propagating(0)


@pytest.mark.parametrize("check_hermiticity", [True, False])
def test_compiled_strip_order_and_reuse(backend, strip, check_hermiticity):
    options = dict(check_hermiticity=check_hermiticity)
    plan = kwantgpu.compile_sweep(strip, params=REFERENCE.copy(), **options)
    for energy, points in [(ENERGIES, POINTS), (1.31, POINTS[::-1])]:
        paired = isinstance(energy, list)
        results = kwantgpu.smatrix(plan, iter(energy) if paired else energy,
                                   params=iter(points), **options)
        assert isinstance(results, list)
        assert len(results) == len(points)
        energies = energy if paired else [energy] * len(points)
        for result, e, point in zip(results, energies, points, strict=True):
            _same(result, kwant.smatrix(strip, e, params=point, **options))
