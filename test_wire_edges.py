"""Full S near clean-lead channel openings and across a sharp double-barrier resonance.

CPU cases compare a dense oracle (and ``wire_sweep`` with a dense stand-in for the
CUDA lane) with independent ``mumps.smatrix`` references to 1e-8 absolute error.
``KWANT_GPU_TESTS=1`` runs the same public ``wire_sweep`` checks on the GPU.
At a threshold zero group velocity can make mode normalization ill-defined.
Use offsets of 1e-6 and 1e-9.
"""
import os

import numpy as np
import pytest
from kwant.solvers import mumps

from benchmark import wire
from test_wire_sweep import _model, _split_schur
from wire_contacts import wire_contacts
from wire_grid import WireGrid
from wire_split import SplitJoin
from wire_sweep import wire_sweep

ATOL = 1e-8
gpu = pytest.mark.skipif(os.environ.get("KWANT_GPU_TESTS") != "1", reason="needs CUDA")
BACKENDS = ["cpu", pytest.param("gpu", marks=gpu)]

WIDTH = 5
OFFSETS = [1e-6, 1e-9]


def _opening(n, width=WIDTH):
    """Energy at which transverse channel ``n`` of the clean lead opens."""
    return 2 - 2*np.cos(n*np.pi/(width + 1))


def _end_schur(grid, gate, bond):
    """Dense Schur complement of H - E onto the first and last columns."""
    a = grid.matrix(gate, bond).toarray()
    w = grid.width
    keep = np.r_[np.arange(w), np.arange((grid.length - 1)*w, grid.length*w)]
    inside = np.setdiff1d(np.arange(len(a)), keep)
    edges = a[np.ix_(keep, inside)]
    return a[np.ix_(keep, keep)] - edges @ np.linalg.solve(
        a[np.ix_(inside, inside)], a[np.ix_(inside, keep)])


def _assert_unitary(data):
    assert abs(data.conj().T @ data - np.eye(len(data))).max(initial=0.) < 1e-12


@pytest.fixture(params=BACKENDS)
def backend(request, monkeypatch):
    """CPU: dense stand-in for the CUDA lane. GPU: the real lane."""
    if request.param == "cpu":
        class DenseLane:
            analysis_s = 0

            def __init__(self, grid, stack, order, split):
                self.grid, self.split, self.s = grid, split, None

            def submit(self, gate, bond):
                assert self.s is None
                self.s = (_split_schur(self.grid, gate) if self.split
                          else _end_schur(self.grid, gate, bond))

            def read(self):
                out, self.s = self.s, None
                return out

        monkeypatch.setattr("wire_sweep.WireLane", DenseLane)
    return request.param


def _check_sweep(grid, system, points, split, reuse=True, expect=None):
    """Public ``wire_sweep`` against Kwant, full S and transmission to ATOL."""
    results, stats = wire_sweep(grid, iter(points), split=split, reuse_gates=reuse)
    factors = len({g for g, _ in points}) if split and reuse else len(points)
    assert stats["gpu_factors"] == factors
    assert len(results) == len(points)
    assert stats["max_unitarity_error"] < 1e-8
    for (g, b), result, t in zip(points, results, stats["transmissions"]):
        ref = mumps.smatrix(system, grid.energy, params=dict(gate=g, bond=b))
        assert result.data.shape == ref.data.shape
        if expect is not None:
            assert result.num_propagating(0) == ref.num_propagating(0) == expect
        np.testing.assert_allclose(result.data, ref.data, atol=ATOL, rtol=0)
        np.testing.assert_allclose(t, ref.transmission(1, 0), atol=ATOL, rtol=0)
        for i in range(2):
            np.testing.assert_array_equal(result.lead_info[i].momenta, ref.lead_info[i].momenta)


# --- clean-lead channel openings ------------------------------------------------

THRESHOLDS = [(n, s*d) for n in (1, 2, 3) for d in OFFSETS for s in (-1, 1)]


@pytest.mark.parametrize("n,offset", THRESHOLDS)
def test_threshold_dense_oracle(n, offset):
    energy = _opening(n) + offset
    grid, system = _model(12, WIDTH, energy)
    open_channels = n if offset > 0 else n - 1
    c = wire_contacts(WIDTH, energy)
    for gate, bond in [(0.02, 0.), (-0.04, 0.1)]:
        ref = mumps.smatrix(system, energy, params=dict(gate=gate, bond=bond))
        assert ref.num_propagating(0) == ref.num_propagating(1) == open_channels
        data = c.solve(_end_schur(grid, gate, bond))
        _assert_unitary(data)
        np.testing.assert_allclose(data, ref.data, atol=ATOL, rtol=0)
        # split halves rejoined at the complex central bond
        joined = SplitJoin(c, _split_schur(grid, gate)).solve(-1 + bond*grid.profile)
        np.testing.assert_allclose(joined, ref.data, atol=ATOL, rtol=0)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("offset", [-1e-6, 1e-6, -1e-9, 1e-9])
def test_threshold_sweep(backend, split, offset):
    energy = _opening(2) + offset
    points = [(0.01, -0.06), (-0.04, 0.08), (0.01, 0.1), (0.02, 0.)]
    _check_sweep(*_model(12, WIDTH, energy), points, split, expect=2 if offset > 0 else 1)


# --- sharp resonance --------------------------------------------------------------
# Width-3 wire, four columns of height 6 on each side of a five-column cavity. The
# quasi-bound state near E=1.517 has widths of ~2e-7 in energy and ~3e-6 in gate.
# Sharper ones (5 columns, 6e-9) amplify rounding beyond 1e-8: see conditioning test.

COLUMNS, CAVITY, RES_WIDTH = 4, 5, 3
RES_ENERGY, RES_FWHM = 1.5172523657, 1.9e-7
GATE_ENERGY, GATE_PEAK, GATE_FWHM = 1.5, -0.295079721703, 2.946e-6


def _cavity(columns=COLUMNS):
    length = 2*columns + CAVITY + 4
    rng = np.random.default_rng(3)
    base = 4. + rng.normal(scale=0.05, size=(length, RES_WIDTH))
    for x in [*range(2, 2 + columns), *range(length - 2 - columns, length - 2)]:
        base[x] += 6
    env = rng.uniform(-1, 1, base.shape)*0.3
    profile = rng.normal(size=RES_WIDTH) + 1j*rng.normal(size=RES_WIDTH)

    def onsite(site, gate):
        x, y = site.tag
        return base[x, y] + gate*env[x, y]

    def barrier(a, b, bond):
        return -1 + bond*profile[a.tag[1]]

    return base, env, profile, wire(RES_WIDTH, length, onsite=onsite, barrier=barrier)


def _transmission(grid, gate, bond=0.):
    data = wire_contacts(grid.width, grid.energy).solve(_end_schur(grid, gate, bond))
    return abs(data[1, 0])**2


def test_resonance_is_where_claimed():
    base, env, profile, _ = _cavity()
    peak = _transmission(WireGrid(base, env, profile, RES_ENERGY), 0.)
    assert peak > 0.99
    for f, low, high in [(0.5, 0.3, 0.7), (-0.5, 0.3, 0.7), (10, 0, 0.01), (-10, 0, 0.01)]:
        t = _transmission(WireGrid(base, env, profile, RES_ENERGY + f*RES_FWHM), 0.)
        assert low < t < high
    for f, low, high in [(0, 0.99, 1), (0.5, 0.3, 0.7), (-0.5, 0.3, 0.7), (10, 0, 0.01)]:
        t = _transmission(WireGrid(base, env, profile, GATE_ENERGY), GATE_PEAK + f*GATE_FWHM)
        assert low < t < high


@pytest.mark.parametrize("f", [0, 0.5, -0.5, 2, -2, 10, 1000])
def test_resonance_energy_dense_oracle(f):
    energy = RES_ENERGY + f*RES_FWHM
    base, env, profile, system = _cavity()
    grid = WireGrid(base, env, profile, energy)
    c = wire_contacts(RES_WIDTH, energy)
    ref = mumps.smatrix(system, energy, params=dict(gate=0., bond=0.))
    data = c.solve(_end_schur(grid, 0., 0.))
    _assert_unitary(data)
    np.testing.assert_allclose(data, ref.data, atol=ATOL, rtol=0)
    np.testing.assert_allclose(abs(data[1, 0])**2, ref.transmission(1, 0), atol=ATOL, rtol=0)
    joined = SplitJoin(c, _split_schur(grid, 0.)).solve(-1 + 0.*profile)
    np.testing.assert_allclose(joined, ref.data, atol=ATOL, rtol=0)


@pytest.mark.parametrize("split", [False, True])
def test_resonance_gate_sweep(backend, split):
    base, env, profile, system = _cavity()
    grid = WireGrid(base, env, profile, GATE_ENERGY)
    # Same gate for several bonds exercises the reused-gate join across the peak.
    points = [(GATE_PEAK + f*GATE_FWHM, 0.) for f in (0, 0.5, -0.5, 3, -3)]
    points += [(GATE_PEAK, b) for b in (1e-6, -1e-6, 1e-5)]
    _check_sweep(grid, system, points, split)
    _check_sweep(grid, system, points, split, reuse=False)


def test_resonance_conditioning_limit():
    """Documents the limit: a 6e-9-wide resonance is as sensitive as one ulp of E.

    The dense oracle and Kwant differ by about the change in S caused by moving
    the energy by one ulp, so no 1e-8 agreement is promised there. The wider
    1.9e-7 resonance above is checked separately at the original tolerance.
    """
    base, env, profile, system = _cavity(columns=5)
    energy = 1.5290169685
    ulp = np.nextafter(energy, 2) - energy
    grids = [WireGrid(base, env, profile, e) for e in (energy, energy + ulp)]
    a, b = [wire_contacts(RES_WIDTH, g.energy).solve(_end_schur(g, 0., 0.)) for g in grids]
    ref = mumps.smatrix(system, energy, params=dict(gate=0., bond=0.)).data
    sensitivity = min(abs(a - b).max(), abs(a + b).max())  # modes may flip sign
    assert abs(a - ref).max() < 1e-6
    assert abs(a - ref).max() < 20*max(sensitivity, 1e-12)


def test_split_warns_at_ultranarrow_resonance(backend):
    from wire_split import WireConditionWarning
    base, env, profile, _ = _cavity(columns=5)
    grid = WireGrid(base, env, profile, np.nextafter(1.5290169685, 2.))
    # Near this pole a unitary answer can still disagree beyond 1e-8.
    with pytest.warns(WireConditionWarning, match="Sensitive contact solve"):
        results, stats = wire_sweep(grid, [(0., 0.)])
    assert stats["max_unitarity_error"] < 1e-8
    assert np.isfinite(results[0].data).all()
