"""Full transmission matrices for partial contacts and wide magnetic strips."""
import kwant
import numpy as np
import pytest

import kwantgpu as kg
from benchmark_strip_gpu import strip
from test_kwantgpu import cuda


@pytest.fixture(params=[False, pytest.param(True, marks=cuda)])
def backend(request, monkeypatch):
    name = "cuda" if request.param else "cpu"
    monkeypatch.setenv("KWANTGPU_BACKEND", name)
    return name


def _device(side):
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()

    def onsite(site, gate, bias):
        x, y = site.tag
        return 4 + gate * np.exp(-((x - 9) / 4)**2) + bias * (y - 4) / 4

    for x in range(21):
        edge = 0 if side else abs(x - 10) // 5
        for y in range(edge, 9 - edge):
            syst[lat(x, y)] = 4 if side else onsite
    if side:
        for xy in [(6, 6), (7, 6), (7, 7)]:
            syst[lat(*xy)] = onsite
    syst[lat.neighbors()] = -1
    for x in range(1, 21):
        for y in range(9):
            if lat(x, y) in syst and lat(x - 1, y) in syst:
                syst[lat(x, y), lat(x - 1, y)] = -np.exp(.12j * y)

    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(3, 6))] = 4
    lead[lat.neighbors()] = -1
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    if side:
        probe = kwant.Builder(kwant.TranslationalSymmetry((0, 1)))
        probe[lat(6, 0)] = probe[lat(7, 0)] = 4
        probe[lat.neighbors()] = -1
        syst.attach_lead(probe)
    return syst.finalized()


def _stock(system, energy, params):
    sm = kwant.smatrix(system, energy, params=params)
    leads = range(len(system.leads))
    return [[sm.num_propagating(i) - sm.transmission(i, i) if i == j
             else sm.transmission(i, j) for j in leads] for i in leads]


@pytest.mark.parametrize("case", ["irregular", "probe", 8, 12, 16])
def test_wide_contacts(backend, case):
    energies = [1.37, 2.43, 3.19, 2.43]
    points = [dict(gate=g, bias=b) for g, b in
              [(0., 0.), (.2, -.1), (-.3, .2), (.5, .3)]]
    if isinstance(case, int):
        system = strip(case, 21)
        points = [dict(gate=p["gate"], bond=p["bias"], shift=.3) for p in points]
    else:
        system = _device(case == "probe")
    expected = [_stock(system, e, p) for e, p in zip(energies, points)]
    scan = kg.Scan(system, affine=True)
    actual = scan.transmissions(energies, params=points)
    assert scan.stats["backend"] == backend
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)


@pytest.mark.parametrize("width,length", [(5, 12), (8, 13), (12, 20), (32, 9), (48, 7), (64, 8)])
def test_wide_smatrix_and_odd_tail(backend, width, length):
    system = strip(width, length)
    points = [dict(shift=.32, gate=g, bond=-.17) for g in (.1, .3)]
    scan = kg.Scan(system, affine=True)
    out = scan(1.78, params=points)
    assert scan.stats["fallbacks"] == 0
    assert scan.stats["method"] == "chain"
    for p, result in zip(points, out):
        ref = kwant.smatrix(system, 1.78, params=p)
        np.testing.assert_allclose(result.data, ref.data, rtol=0., atol=1.e-8)


def test_nonlinear_local(backend):
    from test_scan import device
    # Complex hopping and nonlinear onsite on a strict subset of the sites.
    system = device("local")
    points = [dict(offset=.1, gate=g, phase=.32*g) for g in (.2, .44, .2)]
    scan = kg.Scan(system)
    for es in [[.3, .4, .3], [.4, .3, .4]]:
        actual = scan.transmissions(es, params=points)
        assert scan.stats["reduction"] == "local"
        for x, e, p in zip(actual, es, points):
            np.testing.assert_allclose(x, _stock(system,e,p), rtol=0., atol=1.e-8)


@pytest.mark.parametrize("width", [24, 48])
def test_etched_tag_order(backend, width):
    """The shortest path around the antidot would produce an oversized terminal."""
    from standard_models import make_case
    system, calls = make_case("etched", width, 3)
    scan = kg.Scan(system, affine=True)
    values = scan.transmissions([c["energy"] for c in calls],
                                params=[c["params"] for c in calls])
    assert scan.plan.size == 2*width
    assert scan.stats["reduction"] == "chain"
    for t, c in zip(values, calls):
        np.testing.assert_allclose(t, _stock(system, c["energy"], c["params"]),
                                   rtol=0, atol=1.e-8)


def test_reject_tag_order_long_hop():
    """A coefficient can couple distant tags even if its reference value is zero."""
    from _kwantgpu.compiled import _tag_slices
    from scipy import sparse
    system = strip(8, 21)
    offsets = np.arange(len(system.sites) + 1)
    static = system.hamiltonian_submatrix(
        params=dict(shift=.1, gate=.05, bond=.03), sparse=True)
    assert len(list(_tag_slices(system, offsets, [static]))) == 1
    long_hop = sparse.coo_matrix(([.4j], ([0], [16])), shape=static.shape)
    assert not list(_tag_slices(system, offsets, [static, long_hop]))


def test_mixed_rectangular_and_square_contacts(backend):
    from _kwantgpu.surface import _selfenergies
    if backend == "cuda":
        import cupy as xp
    else:
        xp = np
    h = np.array([[.2, 1j], [-1j, 1.]])
    b = np.array([[1j], [.3]])
    groups = [(h, b, .7), (np.zeros((1, 1)), np.ones((1, 1)), .5), (h, b, .7)]
    stats = dict(unique_blocks=0, spectral_blocks=0, lead_fallbacks=0)
    sigmas = _selfenergies(groups, 1, xp, stats)
    assert stats == dict(unique_blocks=2, spectral_blocks=1, lead_fallbacks=1)
    ref = [kwant.physics.selfenergy(a-e*np.eye(len(a)), v) for a,v,e in groups]
    np.testing.assert_allclose(sigmas if xp is np else sigmas.get(), ref, atol=1e-10, rtol=0)
