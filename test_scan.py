"""CPU scan plans and cache lifetime against independent Kwant solves."""
import kwant
import numpy as np
import pytest

import kwantgpu
from test_kwantgpu import _same


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")


def device(kind):
    lat = kwant.lattice.chain(norbs=1)
    system = kwant.Builder()

    def nonlinear(site, gate):
        return gate**2

    def linear(site, gate):
        return gate * (1 + site.tag[0] / 20)

    def hopping(a, b, phase):
        return -np.exp(1j * phase)

    def contact(site, offset):
        return offset**2

    onsite = {"local": 0, "affine": linear, "nonlinear": nonlinear}[kind]
    system[(lat(i) for i in range(16))] = onsite
    system[lat.neighbors()] = -1
    if kind == "local":
        system[lat(7)] = nonlinear
        system[lat(8), lat(7)] = hopping
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1,)))
    lead[lat(0)] = contact
    lead[lat.neighbors()] = -1
    system.attach_lead(lead)
    system.attach_lead(lead.reversed())
    return system.finalized()


def test_local_grid_reuse_and_clear():
    system = device("local")
    scan = kwantgpu.Scan(system)
    gates, phases = [0., .6], [0., -.3, .8]
    points = [dict(gate=g, phase=p, offset=.1) for g in gates for p in phases]
    results = scan.grid(.37, fixed=dict(offset=.1), gate=gates, phase=phases)
    assert scan.stats["method"] == "local"
    assert scan.stats["mode_misses"] == 1
    for result, point in zip(results, points, strict=True):
        _same(result, kwant.smatrix(system, .37, params=point))

    point = dict(gate=.4, phase=.25, offset=.1)
    reference = kwant.smatrix(system, .37, params=point)
    _same(scan(.37, params=point), reference)
    assert scan.stats["mode_misses"] == 0
    scan.clear()
    _same(scan(.37, params=point), reference)
    assert scan.stats["mode_misses"] == 1


@pytest.mark.parametrize("kind, method", [("nonlinear", "general"), ("affine", "chain"),
                                          ("local", "local")])
def test_energy_and_lead_groups(kind, method):
    system = device(kind)
    scan = kwantgpu.Scan(system, affine=kind == "affine")
    energies = [.37, -.2, .37, .37]
    points = [dict(gate=g, offset=o) for g, o in
              [(0., .1), (.2, .1), (.4, .5), (.3, .1)]]
    if kind == "local":
        for point in points:
            point["phase"] = .2
    for misses in (3, 0):
        results = scan(energies, params=points)
        assert scan.stats["method"] == method
        assert scan.stats["mode_misses"] == misses
        for result, energy, point in zip(results, energies, points, strict=True):
            _same(result, kwant.smatrix(system, energy, params=point))


def test_repeated_layout_keeps_independent_results():
    s = device("affine")
    scan = kwantgpu.Scan(s, affine=True)
    p = [dict(gate=g, offset=.12) for g in (.01, .21)]
    a,b = scan(.33, params=p)
    a.in_leads.clear()
    a.data[:] = 0
    a.in_offsets[:] = 999
    a.sizes[:] = 0
    a.leads_block_sizes[0][0] = 21
    a._out_block_offsets[0][0] = 12
    ref = kwant.smatrix(s, .33, params=p[1])
    _same(b, ref)
    np.testing.assert_equal(b.submatrix((1, 0), (0, 0)), b.submatrix(1, 0))
    assert b.leads_block_sizes == ref.leads_block_sizes
    np.testing.assert_equal(b.sizes, ref.sizes)
    np.testing.assert_equal(b._out_block_offsets, ref._out_block_offsets)


def test_local_energy_sweep_promotes_to_chain():
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()

    def barrier(site, vb):
        return 4.0 + vb

    for x in range(16):
        for y in range(4):
            syst[lat(x, y)] = barrier if x in (7, 8) else 4.0
    syst[kwant.builder.HoppingKind((1, 0), lat)] = -1.0
    syst[kwant.builder.HoppingKind((0, 1), lat)] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(4))] = 4.0
    lead[kwant.builder.HoppingKind((1, 0), lat)] = -1.0
    lead[kwant.builder.HoppingKind((0, 1), lat)] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    fsys = syst.finalized()

    scan = kwantgpu.Scan(fsys, compile=True)
    # Fixed energy (<= 8 distinct) stays local.
    t_fixed = scan.transmissions(1.2, params=[dict(vb=0.5), dict(vb=0.8)])
    assert scan.plan.method == "local"
    assert scan.stats["reduction"] == "local"
    for row, vb in zip(t_fixed, (0.5, 0.8), strict=True):
        s = kwant.smatrix(fsys, 1.2, params=dict(vb=vb))
        np.testing.assert_allclose(row[1, 0], s.transmission(1, 0), atol=1e-10, rtol=0)

    # Energy sweep with > 8 distinct energies promotes to chain.
    es = np.linspace(0.4, 1.6, 16)
    pts = [dict(vb=0.5) for _ in es]
    t_sweep = scan.transmissions(es, params=pts)
    assert scan.plan.method == "local"
    assert scan.stats["reduction"] == "chain"
    for row, e in zip(t_sweep, es, strict=True):
        s = kwant.smatrix(fsys, e, params=dict(vb=0.5))
        np.testing.assert_allclose(row[1, 0], s.transmission(1, 0), atol=1e-10, rtol=0)

    # Switching back to a fixed energy stays local and exact.
    t_fixed2 = scan.transmissions(1.2, params=[dict(vb=0.5)])
    assert scan.stats["reduction"] == "local"
    np.testing.assert_allclose(t_fixed2[0], t_fixed[0], atol=1e-12, rtol=0)


def test_local_energy_sweep_keeps_local_when_chain_unavailable():
    from benchmark_compiled import cavity
    fsys = cavity()
    scan = kwantgpu.Scan(fsys)
    es = np.linspace(1.1, 1.3, 12)
    pts = [dict(gate=0.1, bond=0.05) for _ in es]
    t = scan.transmissions(es, params=pts)
    assert scan.plan.method == "local"
    assert scan.stats["reduction"] == "local"
    for row, e in zip(t, es, strict=True):
        s = kwant.smatrix(fsys, e, params=dict(gate=0.1, bond=0.05))
        np.testing.assert_allclose(row[1, 0], s.transmission(1, 0), atol=1e-10, rtol=0)


def test_local_energy_sweep_fp32():
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()

    def barrier(site, vb):
        return 4.0 + vb

    for x in range(16):
        for y in range(4):
            syst[lat(x, y)] = barrier if x in (7, 8) else 4.0
    syst[kwant.builder.HoppingKind((1, 0), lat)] = -1.0
    syst[kwant.builder.HoppingKind((0, 1), lat)] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(4))] = 4.0
    lead[kwant.builder.HoppingKind((1, 0), lat)] = -1.0
    lead[kwant.builder.HoppingKind((0, 1), lat)] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    fsys = syst.finalized()

    es = np.linspace(0.4, 1.6, 16)
    pts = [dict(vb=0.5) for _ in es]
    s64 = kwantgpu.Scan(fsys, compile=True)
    s32 = kwantgpu.Scan(fsys, compile=True, precision="float32")
    t64 = s64.transmissions(es, params=pts)
    t32 = s32.transmissions(es, params=pts)
    assert s32.stats["reduction"] == "chain"
    assert t32.dtype == np.float32
    assert np.isfinite(t32).all()
    assert np.max(np.abs(t32 - t64)) < 1e-4


def gated_square(onsite, lead_onsite=4.):
    lat = kwant.lattice.square(norbs=1)
    system = kwant.Builder()
    system[(lat(x, y) for x in range(24) for y in range(12))] = onsite
    system[lat.neighbors()] = -1
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(12))] = lead_onsite
    lead[lat.neighbors()] = -1
    system.attach_lead(lead)
    system.attach_lead(lead.reversed())
    return system.finalized()


@pytest.mark.parametrize("onsite", [
    lambda s, V0: 4 + V0 * (1 + s.tag[0] / 24),
    lambda s, V0: 4 + V0**2,
    lambda s, V0: 4 + np.sin(V0),
    lambda s, V0: 4 + np.where(V0 > .1, V0, .1),
    lambda s, V0: 4 + abs(V0),
    lambda s, V0, u: 4 + V0 * u,
    lambda s, V0: 4.,
])
def test_surface_traced_gates(onsite):
    system = gated_square(onsite)
    points = [dict(V0=v) for v in (.2, -.3, .4)]
    if "u" in system.parameters:
        for p, u in zip(points, (.3, .6, -.2)):
            p["u"] = u
    scan = kwantgpu.Scan(system)
    matrices = scan.surface_smatrix(1., params=points)
    assert scan.stats["reduction"] == "quadtree"
    for p, matrix in zip(points, matrices):
        ref = kwant.smatrix(system, 1., params=p)
        np.testing.assert_allclose(matrix.transmission(1, 0),
                                   ref.transmission(1, 0), atol=1e-10, rtol=0)


@pytest.mark.parametrize("compile", [False, True])
def test_surface_fixed_gate(compile):
    system = gated_square(lambda s, V0: 4 + (V0 if V0 > .1 else .1))
    scan = kwantgpu.Scan(system, compile=compile)
    points = [dict(V0=v) for v in (.2, -.3)]
    for p in points:
        matrix = scan.surface_smatrix(1., params=p)
        ref = kwant.smatrix(system, 1., params=p)
        np.testing.assert_allclose(matrix.transmission(1, 0),
                                   ref.transmission(1, 0), atol=1e-10, rtol=0)
    with pytest.raises(NotImplementedError):
        scan.surface_smatrix(1., params=points)


def test_tree_parameter_contract():
    from _kwantgpu.quadtree import QuadTreePlan
    system = gated_square(lambda s, V0: 4 + float(V0),
                          lambda s, V0, u: 4 + V0 + u)
    ref = dict(V0=.2, u=.1)
    scan = kwantgpu.Scan(system, affine=True)
    tree = scan._get_quadtree_plan(ref)
    assert tree is not None
    pt = dict(V0=-.3, u=.2)
    result = tree._surface_smatrix(np.array([1.]), [pt], False, "float64")[0]
    assert result.transmission(1, 0) == pytest.approx(
        kwant.smatrix(system, 1., params=pt).transmission(1, 0), abs=1e-10)
    for invalid in [dict(V0=.2), dict(u=.1), dict(ref, extra=1.)]:
        with pytest.raises(ValueError):
            tree._coeffs_for_points([invalid])
    fixed = QuadTreePlan.from_system(system, ref, affine=False)
    fixed._coeffs_for_points([dict(V0=.2, u=.3)])
    with pytest.raises(ValueError):
        fixed._coeffs_for_points([pt])


def test_tree_many_functions():
    from _kwantgpu.quadtree import QuadTreePlan

    def onsite(s, V0):
        return 4 + np.sin(V0 * (1 + (12 * s.tag[0] + s.tag[1]) % 128))

    system = gated_square(onsite)
    points = [dict(V0=.2), dict(V0=-.3)]
    plan = QuadTreePlan.from_system(system, points[0])
    assert plan.n_basis == 129
    assert len(plan.leaf_base) == 1
    matrices = plan._surface_smatrix(np.ones(2), points, False, "float64")
    for p, matrix in zip(points, matrices):
        ref = kwant.smatrix(system, 1., params=p)
        assert matrix.transmission(1, 0) == pytest.approx(
            ref.transmission(1, 0), abs=1e-10)
