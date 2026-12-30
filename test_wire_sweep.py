"""Check the separator contract, phase-sensitive joins, ordering and batching."""
import os

import numpy as np
import pytest
from kwant.solvers import mumps

from benchmark import wire
from benchmark_pipeline import device, sweep_points
from wire_contacts import wire_contacts
from wire_grid import WireGrid, benchmark_grid
from wire_order import wire_order
from wire_split import SplitJoin
from wire_sweep import wire_sweep

gpu = pytest.mark.skipif(os.environ.get("KWANT_GPU_TESTS") != "1", reason="needs CUDA")
POINTS = [(0.01, -0.06), (-0.04, 0.08), (0.01, 0.1), (0.02, 0.), (-0.04, -0.1)]


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("length,width,levels", [(7, 1, 8), (12, 6, 10), (29, 11, 9),
                                                 (512, 256, 10), (512, 256, 11)])
def test_order(length, width, levels, split):
    p, sizes = wire_order(length, width, levels, split=split)
    assert p.dtype == sizes.dtype == np.int32
    assert len(sizes) == 2**levels - 1
    assert sizes.sum() == length * width
    np.testing.assert_array_equal(np.sort(p), np.arange(len(p)))
    cols = [0, length//2-1, length//2, length-1] if split else [0, length-1]
    end = np.concatenate([np.arange(width) + width*x for x in cols])
    np.testing.assert_array_equal(p[-len(end):], end)
    assert sizes[-1] >= len(end)
    # Every edge must be intra-node or point to an ancestor. A wrong tree
    # can cause an illegal memory access in cuDSS, well before numeric checks.
    nodes = np.empty(len(p), dtype=int)
    nodes[p] = np.repeat(np.arange(len(sizes)), sizes)
    view = nodes.reshape(length, width)
    for depth in reversed(range(1, levels)):
        offset = 2**levels - 2**(depth + 1)
        parent = 2**levels - 2**depth
        for a, b in ((view[1:], view[:-1]), (view[:, 1:], view[:, :-1])):
            assert not np.any((a < parent) & (b < parent) & (a != b))
        mask = nodes < parent
        nodes[mask] = parent + (nodes[mask] - offset) // 2


def _model(length=19, width=9, energy=0.73):
    rng = np.random.default_rng(100)
    base = 4. + rng.normal(scale=0.13, size=(length, width))
    env = rng.uniform(-1, 1, base.shape)
    profile = rng.normal(size=width) + 1j*rng.normal(size=width)

    def onsite(site, gate):
        x, y = site.tag
        return base[x, y] + gate * env[x, y]

    def barrier(a, b, bond):
        return -1 + bond * profile[a.tag[1]]

    return WireGrid(base, env, profile, energy), wire(width, length, onsite=onsite, barrier=barrier)


def _split_schur(grid, gate):
    a = grid.matrix(gate, 0).toarray().real
    w = grid.width
    mid = grid.length // 2
    a[:mid*w, mid*w:] = a[mid*w:, :mid*w] = 0
    cols = [0, mid-1, mid, grid.length-1]
    keep = np.concatenate([np.arange(w) + x*w for x in cols])
    inside = np.setdiff1d(np.arange(len(a)), keep)
    edges = a[np.ix_(keep, inside)]
    return a[np.ix_(keep, keep)] - edges @ np.linalg.solve(a[np.ix_(inside, inside)], edges.T)


def test_join():
    grid, system = _model()
    c = wire_contacts(grid.width, grid.energy)
    join = SplitJoin(c, _split_schur(grid, 0.02))
    for bond in [0., 0.15, -0.05, 0.]:
        actual = join.solve(-1 + bond * grid.profile)
        expected = mumps.smatrix(system, grid.energy, params=dict(gate=0.02, bond=bond))
        np.testing.assert_allclose(actual, expected.data, atol=1e-10, rtol=0)


def _check(grid, system, points, split, reuse=True):
    results, stats = wire_sweep(grid, iter(points), split=split, reuse_gates=reuse)
    factors = len(set(g for g, _ in points)) if split and reuse else len(points)
    assert stats["gpu_factors"] == factors
    assert stats["streams"] == min(factors, 2)
    assert len(results) == len(points)
    for (g, b), result in zip(points, results):
        ref = mumps.smatrix(system, grid.energy, params=dict(gate=g, bond=b))
        np.testing.assert_allclose(result.data, ref.data, atol=1e-9, rtol=0)
        np.testing.assert_allclose(result.transmission(1, 0), ref.transmission(1, 0), atol=1e-9)
        for i in range(2):
            np.testing.assert_array_equal(result.lead_info[i].momenta, ref.lead_info[i].momenta)


def test_cpu_mock_pipeline(monkeypatch):
    class DenseLane:
        analysis_s = 0

        def __init__(self, grid, stack, order, split):
            assert split
            self.grid = grid
            self.s = None

        def submit(self, gate, bond):
            assert self.s is None
            self.s = _split_schur(self.grid, gate)

        def read(self):
            out, self.s = self.s, None
            return out

    monkeypatch.setattr("wire_sweep.WireLane", DenseLane)
    _check(*_model(), POINTS, True)
    _check(*_model(), POINTS, True, reuse=False)
    _check(*_model(), list(zip(*sweep_points(24, 3))), True)
    _check(*_model(), [(0.1, i * 0.01) for i in range(16)], True)


@gpu
@pytest.mark.parametrize("split", [False, True])
def test_gpu_sweep(split):
    _check(*_model(), POINTS, split)
    _check(benchmark_grid(12), device(12), POINTS, split)


@gpu
def test_gpu_one_gate_and_closed_channels():
    _check(*_model(), [(0.02, i * 0.03) for i in range(4)], True)
    _check(*_model(energy=-1.), POINTS, True)


@pytest.mark.parametrize("points", [[], [(np.nan, 0)], [(0, np.inf)], [(0.1j, 0.1)]])
def test_invalid_points(points):
    with pytest.raises(ValueError):
        wire_sweep(benchmark_grid(10), points)


def test_cartesian_points():
    gates, bonds = sweep_points(48, 6)
    assert len(np.unique(gates)) == 8
    assert len(np.unique(bonds)) == 6
    assert len(set(zip(gates, bonds))) == 48
    with pytest.raises(ValueError):
        sweep_points(48, 5)


def test_bad_contact_blocks():
    c = wire_contacts(8)
    with pytest.raises(ArithmeticError):
        SplitJoin(c, np.full((32, 32), np.nan))
    with pytest.raises(ArithmeticError):
        SplitJoin(c, np.ones((16, 16)))
