"""Multi-terminal side-contact chain reduction and multi-size GPU lead tests."""
import kwant
import numpy as np
import pytest
from kwant.builder import HoppingKind

import kwantgpu as kg
import standard_models as sm
from test_kwantgpu import cuda


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=cuda)])
def backend(monkeypatch, request):
    monkeypatch.setenv("KWANTGPU_BACKEND", request.param)
    return request.param


def _reference_transmissions(system, energy, params, *, check_hermiticity=True):
    ref = kwant.smatrix(system, energy, params=params, check_hermiticity=check_hermiticity)
    n = len(system.leads)
    expected = np.array([[ref.transmission(i, j) for j in range(n)] for i in range(n)])
    diag = np.diag_indices(n)
    expected[diag] = [ref.num_propagating(i) - expected[i, i] for i in range(n)]
    return expected


def _four_terminal_hall(width=12):
    """Four-lead Hall bar with left/right magnetic leads and top/bottom probes."""
    w = int(width)
    length = 2 * w
    lat = kwant.lattice.square(norbs=1)
    cx, cy = (length - 1) / 2, (w - 1) / 2

    def onsite(site, vg):
        x, y = site.pos
        bump = np.exp(-0.5 * (((x - cx - w / 6) / (w / 6)) ** 2 + ((y - cy + w / 8) / (w / 6)) ** 2))
        return 4.0 + vg * bump

    def hop_x(a, b, phi):
        return -np.exp(-1j * phi * b.pos[1])

    def hop_x_top(a, b, phi):
        return -np.exp(-1j * phi * (w - 1))

    def hop_x_bot(a, b, phi):
        return -np.exp(-1j * phi * 0)

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(length) for y in range(w))] = onsite
    syst[HoppingKind((1, 0), lat)] = hop_x
    syst[HoppingKind((0, 1), lat)] = -1.0

    for sym in ((-1, 0), (1, 0)):
        lead = kwant.Builder(kwant.TranslationalSymmetry(sym))
        lead[(lat(0, y) for y in range(w))] = 4.0
        lead[HoppingKind((1, 0), lat)] = hop_x
        lead[HoppingKind((0, 1), lat)] = -1.0
        syst.attach_lead(lead)

    wt = max(5, w // 2)
    x0 = (length - wt) // 2
    top = kwant.Builder(kwant.TranslationalSymmetry((0, 1)))
    top[(lat(x, 0) for x in range(x0, x0 + wt))] = 4.0
    top[HoppingKind((1, 0), lat)] = hop_x_top
    top[HoppingKind((0, 1), lat)] = -1.0
    syst.attach_lead(top)

    # Offset bottom probe slightly to exercise non-coincident side-contact slices.
    xb = max(1, (length - wt) // 2 - 2)
    bot = kwant.Builder(kwant.TranslationalSymmetry((0, -1)))
    bot[(lat(x, 0) for x in range(xb, xb + wt))] = 4.0
    bot[HoppingKind((1, 0), lat)] = hop_x_bot
    bot[HoppingKind((0, 1), lat)] = -1.0
    syst.attach_lead(bot)

    return syst.finalized()


def _absorbing_three_terminal_bar(width=8):
    """Three-terminal Hall-like bar with non-Hermitian absorbing onsite potential."""
    w = int(width)
    length = 2 * w
    lat = kwant.lattice.square(norbs=1)
    cx, cy = (length - 1) / 2, (w - 1) / 2

    def onsite(site, vg, gamma):
        x, y = site.pos
        bump = np.exp(-0.5 * (((x - cx) / (w / 4)) ** 2 + ((y - cy) / (w / 4)) ** 2))
        return 4.0 + vg * bump - 1j * gamma * (0.3 + 0.7 * bump)

    def hop_x(a, b, phi):
        return -np.exp(-1j * phi * b.pos[1])

    def hop_x_top(a, b, phi):
        return -np.exp(-1j * phi * (w - 1))

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(length) for y in range(w))] = onsite
    syst[HoppingKind((1, 0), lat)] = hop_x
    syst[HoppingKind((0, 1), lat)] = -1.0

    for sym in ((-1, 0), (1, 0)):
        lead = kwant.Builder(kwant.TranslationalSymmetry(sym))
        lead[(lat(0, y) for y in range(w))] = 4.0
        lead[HoppingKind((1, 0), lat)] = hop_x
        lead[HoppingKind((0, 1), lat)] = -1.0
        syst.attach_lead(lead)

    wt = max(5, w // 2)
    x0 = (length - wt) // 2
    probe = kwant.Builder(kwant.TranslationalSymmetry((0, 1)))
    probe[(lat(x, 0) for x in range(x0, x0 + wt))] = 4.0
    probe[HoppingKind((1, 0), lat)] = hop_x_top
    probe[HoppingKind((0, 1), lat)] = -1.0
    syst.attach_lead(probe)

    return syst.finalized()


@pytest.mark.parametrize("width,energy", [(12, 1.37), (24, 0.944512)])
def test_hall_three_terminal(backend, width, energy):
    system = sm.hall_system(width)
    phis = np.linspace(0.035, 0.095, 6)
    points = [dict(phi=float(p)) for p in phis]
    scan = kg.Scan(system, compile=True)
    got = scan.transmissions(energy, params=points)

    assert got.shape == (len(points), 3, 3)
    assert scan.stats["compiled"] is True
    assert scan.stats["reduction"] == "chain"
    assert scan.stats["backend"] == backend
    assert scan.plan.side_info is not None
    assert scan.plan.size == 2 * width + (width // 2)
    assert scan.stats["compiled_leads"] == 3
    assert scan.stats["lead_groups"] == len(points)
    if backend == "cuda":
        assert scan.stats["wide_blocks"] == 2 * len(points)
        assert scan.stats["spectral_blocks"] == len(points)
        assert scan.stats["unique_blocks"] == 3 * len(points)
        assert scan.stats["lead_fallbacks"] == 0
        assert scan._transport._wide_gpu_leads is True

    for p, mat in zip(points, got):
        expected = _reference_transmissions(system, energy, p)
        np.testing.assert_allclose(mat, expected, rtol=0.0, atol=1e-8)

    # Verify cached-surface reuse on repeat call.
    got2 = scan.transmissions(energy, params=points)
    assert scan.stats["reused_lead_groups"] == len(points)
    np.testing.assert_allclose(got2, got, rtol=0.0, atol=1e-12)


def test_four_terminal_hall(backend):
    system = _four_terminal_hall(width=12)
    energy = 1.15
    points = [
        dict(phi=float(p), vg=float(v))
        for p, v in zip(np.linspace(0.03, 0.09, 5), np.linspace(0.2, 1.0, 5))
    ]
    scan = kg.Scan(system, compile=True)
    got = scan.transmissions(energy, params=points)

    assert got.shape == (len(points), 4, 4)
    assert scan.stats["compiled"] is True
    assert scan.stats["reduction"] == "chain"
    assert scan.plan.side_info is not None
    assert scan.stats["compiled_leads"] == 4
    if backend == "cuda":
        assert scan.stats["wide_blocks"] == 2 * len(points)
        assert scan.stats["spectral_blocks"] == 2 * len(points)
        assert scan.stats["unique_blocks"] == 4 * len(points)
        assert scan.stats["lead_fallbacks"] == 0

    for p, mat in zip(points, got):
        expected = _reference_transmissions(system, energy, p)
        np.testing.assert_allclose(mat, expected, rtol=0.0, atol=1e-8)

    # Full S-matrix via CompiledSweep.solve should also match stock Kwant.
    full = scan(energy, params=points[:2])
    for p, s in zip(points[:2], full):
        ref = kwant.smatrix(system, energy, params=p)
        np.testing.assert_allclose(s.data, ref.data, rtol=0.0, atol=1e-8)


def test_non_hermitian_absorbing_three_terminal(backend):
    system = _absorbing_three_terminal_bar(width=10)
    energy = 1.35
    points = [
        dict(phi=float(p), vg=float(v), gamma=float(g))
        for p, v, g in [
            (0.04, 0.2, 0.05),
            (0.06, 0.5, 0.12),
            (0.08, 0.1, 0.08),
            (0.05, 0.8, 0.20),
        ]
    ]
    scan = kg.Scan(system, compile=True, check_hermiticity=False)
    got = scan.transmissions(energy, params=points)

    assert got.shape == (len(points), 3, 3)
    assert scan.stats["compiled"] is True
    assert scan.stats["reduction"] == "chain"
    assert scan.plan.side_info is not None
    assert scan.stats["compiled_leads"] == 3
    if backend == "cuda":
        assert scan.stats["wide_blocks"] == 2 * len(points)
        assert scan.stats["spectral_blocks"] == len(points)
        assert scan.stats["lead_fallbacks"] == 0

    for p, mat in zip(points, got):
        expected = _reference_transmissions(system, energy, p, check_hermiticity=False)
        np.testing.assert_allclose(mat, expected, rtol=0.0, atol=1e-8)

    # Full S-matrix parity for non-Hermitian device.
    full = scan(energy, params=points[:2])
    for p, s in zip(points[:2], full):
        ref = kwant.smatrix(system, energy, params=p, check_hermiticity=False)
        np.testing.assert_allclose(s.data, ref.data, rtol=0.0, atol=1e-8)


def _three_terminal_custom_probe(*, width=8, length=12, x0=4, wt=3, diagonal_hop=False):
    """Build a 3-lead square bar with configurable probe placement and optional diagonal hops."""
    lat = kwant.lattice.square(norbs=1)

    def onsite(site, vg):
        x, y = site.pos
        return 4.0 + vg * (0.15 * np.sin(0.5 * x) + 0.1 * np.cos(0.4 * y))

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(length) for y in range(width))] = onsite
    syst[HoppingKind((1, 0), lat)] = -1.0
    syst[HoppingKind((0, 1), lat)] = -1.0
    if diagonal_hop:
        syst[HoppingKind((1, 1), lat)] = -0.15
        syst[HoppingKind((1, -1), lat)] = -0.12

    for sym in ((-1, 0), (1, 0)):
        lead = kwant.Builder(kwant.TranslationalSymmetry(sym))
        lead[(lat(0, y) for y in range(width))] = 4.0
        lead[HoppingKind((1, 0), lat)] = -1.0
        lead[HoppingKind((0, 1), lat)] = -1.0
        if diagonal_hop:
            lead[HoppingKind((1, 1), lat)] = -0.15
            lead[HoppingKind((1, -1), lat)] = -0.12
        syst.attach_lead(lead)

    probe = kwant.Builder(kwant.TranslationalSymmetry((0, 1)))
    probe[(lat(x, 0) for x in range(x0, x0 + wt))] = 4.0
    probe[HoppingKind((1, 0), lat)] = -1.0
    probe[HoppingKind((0, 1), lat)] = -1.0
    syst.attach_lead(probe)
    return syst.finalized()


def _three_terminal_terminal_slices(width=10, length=8):
    """Three leads strictly on terminal slices x=0 and x=length-1 (c == 0, side_info is None)."""
    lat = kwant.lattice.square(norbs=1)

    def onsite(site, vg):
        x, y = site.pos
        return 4.0 + vg * (0.2 * np.cos(0.3 * x + 0.5 * y))

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(length) for y in range(width))] = onsite
    syst[HoppingKind((1, 0), lat)] = -1.0
    syst[HoppingKind((0, 1), lat)] = -1.0

    # Left lead covering all of x=0.
    left = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    left[(lat(0, y) for y in range(width))] = 4.0
    left[HoppingKind((1, 0), lat)] = -1.0
    left[HoppingKind((0, 1), lat)] = -1.0
    syst.attach_lead(left)

    # Two separate right leads splitting x=length-1.
    mid = width // 2
    for ys in (range(0, mid), range(mid, width)):
        right = kwant.Builder(kwant.TranslationalSymmetry((1, 0)))
        right[(lat(0, y) for y in ys)] = 4.0
        right[HoppingKind((1, 0), lat)] = -1.0
        right[HoppingKind((0, 1), lat)] = -1.0
        syst.attach_lead(right)

    return syst.finalized()


def test_hall_48_packed_btri(backend):
    system = sm.hall_system(48)
    energy = sm.energy("hall", 48)
    phis = np.linspace(0.035, 0.095, 4)
    points = [dict(phi=float(p)) for p in phis]
    scan = kg.Scan(system, compile=True)
    got = scan.transmissions(energy, params=points)

    assert got.shape == (len(points), 3, 3)
    assert scan.stats["compiled"] is True
    assert scan.stats["reduction"] == "chain"
    assert scan.plan.basis is None
    assert scan.plan._packed_btri is not None
    assert scan.plan.side_info is not None
    if backend == "cuda":
        assert scan.stats["lead_fallbacks"] == 0

    for p, mat in zip(points, got):
        expected = _reference_transmissions(system, energy, p)
        np.testing.assert_allclose(mat, expected, rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("width", [24, 48])
def test_hall_selected_leads_smatrix(backend, width):
    system = sm.hall_system(width)
    energy = sm.energy("hall", width)
    phis = np.linspace(0.035, 0.095, 3)
    points = [dict(phi=float(p)) for p in phis]
    scan = kg.Scan(system, compile=True)
    got = scan(energy, params=points, in_leads=[0], out_leads=[1, 2])

    assert scan.stats["method"] == "chain"
    assert scan.stats["fallbacks"] == 0
    assert scan.plan.basis is None
    assert scan.plan._packed_btri is not None

    for p, s in zip(points, got):
        ref = kwant.smatrix(system, energy, params=p, in_leads=[0], out_leads=[1, 2])
        assert s.data.shape == ref.data.shape
        assert s.in_leads == ref.in_leads
        assert s.out_leads == ref.out_leads
        np.testing.assert_allclose(s.data, ref.data, rtol=0.0, atol=1e-8)


@pytest.mark.parametrize(
    "name,kwargs,expect_btri,expect_side",
    [
        ("single_slice_probe", dict(width=8, length=10, x0=4, wt=1, diagonal_hop=False), True, True),
        ("left_adjacent_probe", dict(width=8, length=10, x0=1, wt=3, diagonal_hop=False), True, True),
        ("asymmetric_probe", dict(width=8, length=12, x0=2, wt=3, diagonal_hop=False), True, True),
        ("dense_non_btri", dict(width=8, length=10, x0=4, wt=3, diagonal_hop=True), False, True),
    ],
)
def test_side_probe_edge_geometries(backend, name, kwargs, expect_btri, expect_side):
    system = _three_terminal_custom_probe(**kwargs)
    energy = 1.65
    points = [dict(vg=float(v)) for v in (0.0, 0.35, 0.7)]
    scan = kg.Scan(system, compile=True)
    got = scan.transmissions(energy, params=points)

    assert scan.stats["compiled"] is True
    assert scan.stats["reduction"] == "chain"
    assert (scan.plan._packed_btri is not None) is expect_btri
    assert (scan.plan.basis is None) is expect_btri
    assert (scan.plan.side_info is not None) is expect_side

    if name == "single_slice_probe":
        assert scan.plan.side_info[0] == scan.plan.side_info[1]
    elif name == "left_adjacent_probe":
        assert scan.plan.side_info[0] == 1
    elif name == "asymmetric_probe":
        s_min, s_max = scan.plan.side_info[0], scan.plan.side_info[1]
        assert s_min != scan.plan._chain_edges - s_max

    for p, mat in zip(points, got):
        expected = _reference_transmissions(system, energy, p)
        np.testing.assert_allclose(mat, expected, rtol=0.0, atol=1e-8)

    # Selected-lead SMatrix parity as well.
    sel = scan(energy, params=points[:2], in_leads=[0], out_leads=[1, 2])
    assert scan.stats["fallbacks"] == 0
    for p, s in zip(points[:2], sel):
        ref = kwant.smatrix(system, energy, params=p, in_leads=[0], out_leads=[1, 2])
        assert s.data.shape == ref.data.shape
        np.testing.assert_allclose(s.data, ref.data, rtol=0.0, atol=1e-8)


def test_three_terminal_no_interior_packed_btri(backend):
    system = _three_terminal_terminal_slices(width=10, length=8)
    energy = 1.45
    points = [dict(vg=float(v)) for v in (0.0, 0.25, 0.6)]
    scan = kg.Scan(system, compile=True)
    got = scan.transmissions(energy, params=points)

    assert scan.stats["compiled"] is True
    assert scan.stats["reduction"] == "chain"
    assert scan.plan.basis is None
    assert scan.plan._packed_btri is not None
    assert scan.plan.side_info is None
    assert scan.plan.size == 2 * 10

    for p, mat in zip(points, got):
        expected = _reference_transmissions(system, energy, p)
        np.testing.assert_allclose(mat, expected, rtol=0.0, atol=1e-8)

    sel = scan(energy, params=points[:2], in_leads=[0], out_leads=[2])
    assert scan.stats["fallbacks"] == 0
    for p, s in zip(points[:2], sel):
        ref = kwant.smatrix(system, energy, params=p, in_leads=[0], out_leads=[2])
        assert s.data.shape == ref.data.shape
        np.testing.assert_allclose(s.data, ref.data, rtol=0.0, atol=1e-8)
