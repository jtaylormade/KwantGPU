"""Surface eigenchannels preserve sector probabilities and transmission spectra."""
import kwant
import numpy as np
import pytest

import kwantgpu as kg
from majorana import make_wire, conductance
from test_kwantgpu import cuda
from test_permuted_sectors import _rashba
from test_quadtree import _square_2d


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=cuda)])
def backend(request, monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", request.param)
    return request.param


def compare_channels(actual, ref):
    assert actual.leads_block_sizes == ref.leads_block_sizes
    assert actual.data.shape == ref.data.shape
    for lead, sizes in enumerate(ref.leads_block_sizes):
        assert actual.num_propagating(lead) == ref.num_propagating(lead)
        for other, dest in enumerate(ref.leads_block_sizes):
            for src in range(len(sizes)):
                for dst in range(len(dest)):
                    pair = ((other, dst), (lead, src))
                    np.testing.assert_allclose(
                        np.linalg.svd(actual.submatrix(*pair), compute_uv=False),
                        np.linalg.svd(ref.submatrix(*pair), compute_uv=False),
                        atol=2.e-8, rtol=0)


def test_majorana_surface_smatrix(backend):
    system = make_wire(n=40, physical=True)
    scan = kg.Scan(system, compile=True, check_hermiticity=False)
    energies = [-.11, 0., .065, -.11]
    points = [dict(mu=.3, field=.8, bias=e) for e in energies]
    result = scan.surface_smatrix(energies, params=points)
    assert scan.stats["method"] == "surface_smatrix"
    assert scan.stats["backend"] == backend
    assert scan.stats["reduction"] == "chain"
    assert scan.stats["unique_blocks"] > 0
    assert scan.stats["spectral_blocks"] == scan.stats["lead_fallbacks"] == 0
    assert len(result) == len(points)
    for e, p, s in zip(energies, points, result):
        ref = kwant.smatrix(system, e, params=p, check_hermiticity=False)
        compare_channels(s, ref)
        np.testing.assert_allclose(conductance(s), conductance(ref), atol=1.e-9)
    # The default still returns Kwant's original basis, even after a surface sweep.
    ref = kwant.smatrix(system, 0., params=points[1], check_hermiticity=False)
    np.testing.assert_allclose(scan(0., params=points[1]).data, ref.data, atol=1.e-9)


def test_interleaved_sectors_and_closed_channels(backend):
    system = _rashba(width=3, length=8)
    scan = kg.Scan(system, affine=True)
    p = dict(alpha=.3, vz=.2)
    energies = [1.24, -3., 2.61, 1.24]
    for s, e in zip(scan.surface_smatrix(energies, params=p), energies):
        compare_channels(s, kwant.smatrix(system, e, params=p))
        np.testing.assert_allclose(s.data.conj().T @ s.data, np.eye(len(s.data)),
                                   atol=1.e-9)
    assert scan.surface_smatrix(-3., params=p).data.shape == (0, 0)


def test_quadtree_surface_smatrix(backend, monkeypatch):
    system = _square_2d(8, 10, disorder=.15)
    scan = kg.Scan(system)
    # Exercise the tree on a small CPU fixture without a competing chain plan.
    monkeypatch.setattr(scan, "_prepare", lambda _: None)
    result = scan.surface_smatrix([.38, 1.13, 3.62], params={})
    assert scan.stats["reduction"] == "quadtree"
    for e, s in zip([.38, 1.13, 3.62], result):
        compare_channels(s, kwant.smatrix(system, e))
        assert s.transmission(1, 0) == pytest.approx(
            kwant.smatrix(system, e).transmission(1, 0), abs=1.e-8)


@cuda
def test_surface_retries_only_flagged_points(monkeypatch):
    from _kwantgpu import routing
    from _kwantgpu.quadtree import QuadTreePlan

    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    monkeypatch.delenv("KWANTGPU_LEGACY", raising=False)
    system = _square_2d(8, 10, disorder=.15)
    scan = kg.Scan(system)
    monkeypatch.setattr(scan, "_prepare", lambda _: None)
    es = np.array([.38, 1.13, 3.62, .91])
    expected = scan.surface_smatrix(es)
    tree = scan._quadtree_plan_obj
    assert tree._retry_plan is None
    reduce = QuadTreePlan.reduce_hamiltonians
    retried = []

    def flag(self, energies, **kw):
        ends, growth, piv = reduce(self, energies, **kw)
        if self is tree:
            # Both would have passed the legacy bounds. Keep the wrong
            # matrices finite so only the calibrated thresholds flag them.
            growth[1] = 2 * routing.GROWTH_LIMIT
            piv[3] = routing.PIVOT_LIMIT / 2
            ends[1::2] = 0.
        else:
            retried.append(energies.copy())
        return ends, growth, piv

    monkeypatch.setattr(QuadTreePlan, "reduce_hamiltonians", flag)
    for first in (True, False):
        got = scan.surface_smatrix(es)
        assert scan.stats["tree_retries"] == 2
        assert (scan.stats["retry_build_s"] > 0) == first
        np.testing.assert_array_equal(retried[-1], es[1::2])
        for e, actual, ref in zip(es, got, expected):
            np.testing.assert_allclose(actual.data, ref.data, atol=1e-9, rtol=0)
            compare_channels(actual, kwant.smatrix(system, e))

    with monkeypatch.context() as strict:
        strict.setattr(routing, "PIVOT_LIMIT", 2.)
        all_retried = scan.surface_smatrix(es)
        assert scan.stats["full_retries"] == len(es)
        for actual, ref in zip(all_retried, expected):
            np.testing.assert_allclose(actual.data, ref.data, atol=1.e-9, rtol=0.)

    monkeypatch.setattr(tree._retry_plan, "contact_order", tree.contact_order[::-1])
    with pytest.raises(ArithmeticError, match="contact order"):
        scan.surface_smatrix(es)


def test_local_surface_smatrix_and_scalar(backend):
    system = _square_2d(4, 8, disorder=.3)
    scan = kg.Scan(system)
    single = scan.surface_smatrix(.97)
    assert scan.stats["reduction"] == "local"
    compare_channels(single, kwant.smatrix(system, .97))
    batch = scan.surface_smatrix([.97, 2.31, .97])
    np.testing.assert_allclose(single.data, batch[-1].data)
    compare_channels(batch[1], kwant.smatrix(system, 2.31))


@pytest.mark.parametrize("long_leads", [False, True], ids=["device", "device-and-leads"])
def test_chain_range_two_hopping(backend, long_leads):
    """A direct i -> i+2 bond couples sites that ordinary even/odd removal would drop together."""
    lat = kwant.lattice.chain(norbs=1)
    device = kwant.Builder()

    def onsite(site, gate):
        return gate

    device[(lat(i) for i in range(12))] = onsite
    device[lat.neighbors()] = -1.
    device[lat.neighbors(2)] = -.23
    lead = kwant.Builder(kwant.TranslationalSymmetry((1,)))
    lead[lat(0)] = 0.
    lead[lat(0), lat(1)] = -1.
    if long_leads:
        lead[lat(0), lat(2)] = -.23
    device.attach_lead(lead.reversed())
    device.attach_lead(lead)
    system = device.finalized()
    assert all(lead.cell_size == (2 if long_leads else 1) for lead in system.leads)

    energies = [.15, .28, .61]
    points = [dict(gate=g) for g in (.3, -.2, .45)]
    scan = kg.Scan(system, affine=True)
    result = scan.surface_smatrix(energies, params=points)
    assert scan.stats["backend"] == backend
    assert scan.stats["reduction"] == "chain"
    assert scan.stats["lead_fallbacks"] == 0
    assert scan.plan._chain_width >= 2
    transmissions = scan.transmissions(energies, params=points)
    ordinary = scan(energies, params=points)
    assert len(result) == len(ordinary) == len(transmissions) == len(energies)
    for i, (energy, point) in enumerate(zip(energies, points)):
        ref = kwant.smatrix(system, energy, params=point)
        compare_channels(result[i], ref)
        np.testing.assert_allclose(ordinary[i].data, ref.data, atol=1.e-9, rtol=0)
        assert transmissions[i, 1, 0] == pytest.approx(
            ref.transmission(1, 0), abs=1.e-9, rel=0)


def test_quadtree_range_two_hopping(backend):
    """The cut between columns 5 and 6 also crosses bonds 4 -> 6 and 5 -> 7."""
    lat = kwant.lattice.square(norbs=1)
    device = kwant.Builder()

    def onsite(site, gate):
        return 4. + gate

    device[(lat(x, y) for x in range(12) for y in range(6))] = onsite
    device[lat.neighbors()] = -1.
    device[kwant.builder.HoppingKind((2, 0), lat)] = -.23 + .04j
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(6))] = 4.
    lead[lat.neighbors()] = -1.
    device.attach_lead(lead)
    device.attach_lead(lead.reversed())
    system = device.finalized()

    energies = [.92, 1.54, 2.2]
    points = [dict(gate=g) for g in (.1, -.2, .05)]
    scan = kg.Scan(system)
    result = scan.surface_smatrix(energies, params=points)
    assert scan.stats["backend"] == backend
    assert scan.stats["reduction"] == "quadtree"
    assert len(result) == len(energies)
    for energy, point, actual in zip(energies, points, result):
        compare_channels(actual, kwant.smatrix(system, energy, params=point))


@cuda
@pytest.mark.parametrize("precision", ["float64", "mixed", "float32"])
def test_large_tree_surface_resonance(monkeypatch, precision):
    from benchmarks.integration import bulk
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    fs = bulk(122, 246, 2)
    scan = kg.Scan(fs, precision=precision)
    energies = np.r_[2., 1.317, 4 - 2*np.cos(40*np.pi/123), np.linspace(.52, 1.25, 5)]
    got = scan.surface_smatrix(energies)
    assert scan.stats["reduction"] == "quadtree"
    assert 0 < scan.stats["full_retries"] < len(energies)
    for i in range(3):
        ref = kwant.smatrix(fs, energies[i])
        assert got[i].num_propagating(0) == ref.num_propagating(0)
        tol = 1.e-3 if precision == "float32" else 1.e-9
        np.testing.assert_allclose(got[i].transmission(1, 0), ref.transmission(1, 0),
                                   atol=tol, rtol=0.)
