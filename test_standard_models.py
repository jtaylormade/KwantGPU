"""CPU tests for the stock-Kwant benchmark models in standard_models.py."""
import kwant
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import standard_models as sm

W = 24


@pytest.fixture(scope="module")
def cases():
    return {name: sm.make_case(name, W, 6) for name in sm.NAMES}


def _unitary(S):
    err = abs(S.data.conj().T @ S.data - np.eye(S.data.shape[0])).max()
    assert err < 1e-8


@pytest.mark.parametrize("name", sm.NAMES)
@pytest.mark.parametrize("width", [24, 48])
def test_make_case_contract(name, width):
    system, kwargs = sm.make_case(name, width, 6)
    assert isinstance(system, kwant.system.FiniteSystem)
    assert len(kwargs) == 6
    energies = {kw["energy"] for kw in kwargs}
    assert len(energies) == 1
    for kw in kwargs:
        assert set(kw["params"]) == set(system.parameters)
        assert set(kw) <= {"energy", "params", "in_leads", "out_leads"}
    values = [tuple(kw["params"].items()) for kw in kwargs]
    assert len(set(values)) == 6  # a real sweep
    assert len(sm.make_case(name, width, 1)[1]) == 1
    assert len(sm.make_case(name, width, 9)[1]) == 9


def test_bad_arguments():
    with pytest.raises(ValueError):
        sm.make_case("nope", W, 6)
    with pytest.raises(ValueError):
        sm.make_case("hall", 4, 6)
    with pytest.raises(ValueError):
        sm.make_case("hall", W, 0)


def test_hall_geometry_and_gauge(cases):
    system, kwargs = cases["hall"]
    assert len(system.leads) == 3
    assert [len(i) for i in system.lead_interfaces] == [W, W, W // 2]
    assert len(system.sites) == 2 * W * W
    assert all(lead.parameters == {"phi"} for lead in system.leads)
    assert system.sites[0].family.norbs == 1
    # Peierls phase: flux phi through a bulk plaquette, none through the
    # interface plaquette of the field-free probe.
    phi = 0.07
    H = system.hamiltonian_submatrix(params=dict(phi=phi), sparse=True).tocsr()
    idx = {s.tag: i for i, s in enumerate(system.sites)}
    a, b, c, d = (idx[t] for t in ((10, 8), (11, 8), (11, 9), (10, 9)))
    loop = H[b, a] * H[c, b] * H[d, c] * H[a, d]
    assert loop.real > 0 and np.angle(loop) == pytest.approx(phi)
    assert abs(H[a, b]) == pytest.approx(1.0)
    probe = system.leads[2]
    h = probe.cell_hamiltonian(params=dict(phi=phi))
    assert abs(h[0, 1]) == pytest.approx(1.0)
    # constant top-row phase exp(-+i phi (W-1)): the interface plaquettes carry no flux
    assert min(abs(-h[0, 1] - np.exp(sign * 1j * phi * (W - 1))) for sign in (1, -1)) < 1e-12
    # in_leads/out_leads selection on every point
    assert all(kw["in_leads"] == [0] and kw["out_leads"] == [1, 2] for kw in kwargs)


def test_hall_physics(cases):
    system, kwargs = cases["hall"]
    first, last = kwargs[0], kwargs[-1]
    full = kwant.smatrix(system, first["energy"], params=first["params"])
    _unitary(full)
    n0 = full.num_propagating(0)
    assert full.transmission(1, 0) + full.transmission(2, 0) + full.transmission(0, 0) == pytest.approx(n0)
    s1 = kwant.smatrix(system, **first)
    s2 = kwant.smatrix(system, **last)
    assert s1.data.shape == (s1.num_propagating(1) + s1.num_propagating(2), s1.num_propagating(0))
    assert s1.transmission(2, 0) == pytest.approx(full.transmission(2, 0))
    assert s1.transmission(1, 0) == pytest.approx(full.transmission(1, 0))
    for s in (s1, s2):
        assert s.transmission(1, 0) > 1 and s.transmission(2, 0) > 0.05
    # field changes the lead modes and strongly redistributes the current
    assert s1.num_propagating(0) != s2.num_propagating(0)
    assert abs(s1.transmission(2, 0) - s2.transmission(2, 0)) > 0.5


def test_rashba_geometry_and_hamiltonian(cases):
    system, kwargs = cases["rashba"]
    assert len(system.leads) == 2
    assert system.sites[0].family.norbs == 4
    assert len(system.sites) == W * W
    assert [len(i) for i in system.lead_interfaces] == [W, W]
    assert all(lead.parameters == {"alpha"} for lead in system.leads)
    assert system.parameters == {"alpha", "vg"}
    params = kwargs[0]["params"]
    H = system.hamiltonian_submatrix(params=params, sparse=True)
    assert abs(H - H.getH()).max() < 1e-12
    # non-diagonal orbital structure, both spin-conserving and spin-flip
    tx, ty = sm._rashba_hops(0.5)
    for t in (tx, ty):
        block = t.reshape(2, 2, 2, 2)  # orbital, spin, orbital', spin'
        assert abs(block[0, :, 1, :]).max() > 0.05
        assert abs(block[1, :, 0, :]).max() > 0.05
        assert abs(block[0, 0, 0, 1]) > 0.05  # spin flip within an orbital
    # Rashba Fourier structure: alpha*(sin ky sx - sin kx sy) (x) R
    alpha = 0.5
    t0x, t0y = sm._rashba_hops(0.0)
    for kx, ky in ((0.4, 0.0), (0.0, 1.1), (0.7, -0.9)):
        fx = lambda t, k: t * np.exp(-1j * k) + t.conj().T * np.exp(1j * k)
        hr = fx(tx - t0x, kx) + fx(ty - t0y, ky)
        want = alpha * (np.sin(ky) * np.kron(sm._R, sm._SX) - np.sin(kx) * np.kron(sm._R, sm._SY))
        np.testing.assert_allclose(hr, want, atol=1e-12)


def test_rashba_physics(cases):
    system, kwargs = cases["rashba"]
    first, last = kwargs[0], kwargs[-1]
    s1 = kwant.smatrix(system, **first)
    s2 = kwant.smatrix(system, **last)
    for s in (s1, s2):
        _unitary(s)
        n = s.num_propagating(0)
        assert 0.1 * n < s.transmission(1, 0) < 0.99 * n  # scattered, not blocked
        assert s.transmission(1, 0) + s.transmission(0, 0) == pytest.approx(n)
    # the Rashba coupling alters the lead modes (momenta) and the conductance
    k1, k2 = (np.sort(system.leads[0].modes(kw["energy"], params=dict(alpha=kw["params"]["alpha"]))[0].momenta)
              for kw in (first, last))
    assert len(k1) == len(k2) and abs(k1 - k2).max() > 0.05
    assert abs(s1.transmission(1, 0) - s2.transmission(1, 0)) > 0.5


def test_etched_geometry(cases):
    system, kwargs = cases["etched"]
    keep = sm.etched_mask(W)
    length = keep.shape[0]
    assert length == 3 * W // 2 and keep.shape[1] == W
    assert len(system.sites) == keep.sum() < keep.size
    assert [len(i) for i in system.lead_interfaces] == [W, W]
    assert keep[0].all() and keep[-1].all()  # open ends match the clean leads
    columns = keep.sum(axis=1)
    neck = columns.min()
    assert W // 4 <= neck <= W // 2 and columns[length // 2] in (neck, neck + 1)
    # antidot: missing sites enclosed by present ones, behind the neck
    ys, xs = np.nonzero(~keep.T)
    interior = [(x, y) for x, y in zip(xs, ys)
                if 0 < y < W - 1 and keep[x, :y].any() and keep[x, y + 1:].any()]
    assert len(interior) >= 4 and all(x > length // 2 for x, _ in interior)
    # one connected piece, hopping graph of the finalized system
    g = system.graph
    edges = [(t, h) for t in range(g.num_nodes) for h in g.out_neighbors(t)]
    rows, cols = zip(*edges)
    n, _ = connected_components(csr_matrix(
        (np.ones(len(edges)), (rows, cols)), shape=(g.num_nodes,) * 2))
    assert n == 1
    # a hard-wall model: gate acts on the device only, leads are fixed
    assert all(not lead.parameters for lead in system.leads)
    assert system.parameters == {"vg"}


def test_etched_physics(cases):
    system, kwargs = cases["etched"]
    t = []
    for kw in (kwargs[0], kwargs[2], kwargs[-1]):
        s = kwant.smatrix(system, **kw)
        _unitary(s)
        n = s.num_propagating(0)
        assert s.transmission(1, 0) + s.transmission(0, 0) == pytest.approx(n)
        t.append(s.transmission(1, 0))
    n = kwant.smatrix(system, **kwargs[0]).num_propagating(0)
    assert t[0] < 0.5 * n  # constriction blocks most channels
    assert t[0] > t[1] > t[2] > 0.3  # the gate closes it down monotonically here
    assert t[0] - t[2] > 1.0


@pytest.mark.parametrize("name", sm.NAMES)
def test_energy_is_away_from_thresholds(name, cases):
    system, kwargs = cases[name]
    e = kwargs[0]["energy"]
    margin = 0.02
    for kw in kwargs:
        for lead in range(len(system.leads)):
            if name == "rashba" and lead:
                continue  # lead 1 is lead 0 reversed
            t = sm.thresholds(system, lead, kw["params"], nk=256)
            assert abs(t - e).min() > margin
    # mode counts are therefore stable under +-margin shifts
    for kw in (kwargs[0], kwargs[-1]):
        for lead in range(len(system.leads)):
            if name == "rashba" and lead:
                continue
            counts = {sm.num_modes(system, lead, e + d, kw["params"]) for d in (-margin, 0, margin)}
            assert len(counts) == 1 and counts.pop() > 0


def test_width_48_solves():
    for name in ("hall", "etched"):
        system, kwargs = sm.make_case(name, 48, 6)
        s = kwant.smatrix(system, **kwargs[0])
        assert s.transmission(1, 0) > 0.5
        if name == "hall":
            assert s.transmission(2, 0) > 0.05
