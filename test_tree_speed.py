"""Packing, invalidation and numerical checks for prepared-tree optimizations."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from _kwantgpu import tree_graph, tree_tile
from _kwantgpu.quadtree import QuadTreePlan
from _kwantgpu.replay_fused import _maps
from test_quadtree import _square_2d, _square_2d_magnetic

cuda = pytest.mark.skipif(os.environ.get("KWANT_GPU_TESTS") != "1", reason="needs CUDA")


@pytest.mark.parametrize("make", [_square_2d, _square_2d_magnetic])
def test_packed_schur(make):
    system = make(6, 24)
    tree = QuadTreePlan.from_system(system, {}, affine=False, leaf_max=24)
    delta = np.random.default_rng(845).normal(0, 0.2, len(system.sites))
    energy = 1.37
    child = None
    for s, b, n, stride, base, code, entries in _maps(tree, energy):
        assert entries is None
        if child is None:
            assert stride == len(delta)
            packed = base + np.where(code >= 0, delta[code], 0)
        else:
            assert child.size == stride
            packed = np.empty_like(code, dtype=complex)
            packed[code >= 0] = child.ravel()[code[code >= 0]]
            packed[code < 0] = base[-1 - code[code < 0]]
        d = s + b
        i, j = np.indices((d, d))
        pos = np.where(
            i < s, j * s + i, s * d + np.where(j < s, (i - s) * s + j, b * s + (i - s) * b + j - s)
        )
        a = packed.reshape(n, -1)[:, pos]
        child = a[:, s:, s:] - a[:, s:, :s] @ np.linalg.solve(a[:, :s, :s], a[:, :s, s:])
    full = system.hamiltonian_submatrix() + np.diag(delta - energy)
    contact = tree.contact_order
    np.testing.assert_allclose(
        np.linalg.inv(child[0]), np.linalg.inv(full)[np.ix_(contact, contact)], atol=2.0e-11, rtol=0
    )


def test_tile_bounds():
    assert tree_tile.eligible(32, 18)
    for s, b in [(0, 17), (10, 0), (33, 4), (25, 26)]:
        assert not tree_tile.eligible(s, b)


def test_capture_reuse_and_fallback(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "cupy",
        SimpleNamespace(cuda=SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=MemoryError))),
    )
    captures = []

    class Graph:
        def __init__(self, engine, sample, budget):
            if budget < 2:
                raise MemoryError()
            captures.append(sample.shape)
            self.pool = SimpleNamespace(total_bytes=lambda: 2)

        def run(self, shifts):
            return shifts.copy()

    monkeypatch.setattr(tree_graph, "TreeGraph", Graph)
    engine = SimpleNamespace(evaluate=lambda x: x.copy(), fuse_channels=False, use_tiles=True)
    a = np.arange(12.0).reshape(4, 3)
    for shifts in (a, a[::-1], a[:2]):
        got, used = tree_graph.evaluate(engine, shifts, 3)
        assert used == 2
        np.testing.assert_array_equal(got, shifts)
    assert captures == [(4, 3), (2, 3)]
    engine.fuse_channels = True
    tree_graph.evaluate(engine, a[:2], 3)
    engine.use_tiles = False
    tree_graph.evaluate(engine, a[:2], 3)
    assert len(captures) == 4
    got, used = tree_graph.evaluate(engine, a[:2], 1)
    assert engine._chunk_graph is None and used == 0
    np.testing.assert_array_equal(got, a[:2])


@cuda
def test_tile_cuda():
    from benchmarks.tree_tile_checks import check_tile

    check_tile()


@cuda
def test_tile_singular_replay(monkeypatch):
    from benchmarks.tree_tile_checks import check_replay

    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    check_replay()


def test_small_contacts_require_both_options(monkeypatch):
    from _kwantgpu import routing

    site = SimpleNamespace(pos=(0, 0), family=SimpleNamespace(norbs=1))
    system = SimpleNamespace(sites=[site] * 956, leads=[1, 2], lead_interfaces=[range(7)] * 2)
    for early, tiles in [("0", "0"), ("1", "0"), ("0", "1"), ("1", "1")]:
        monkeypatch.setenv("KWANTGPU_EARLY_TREE", early)
        monkeypatch.setenv("KWANTGPU_TREE_TILES", tiles)
        assert routing.fixed_tree(system, 31) is None
        assert routing.fixed_tree(system, 32) == ("fused" if early == tiles == "1" else None)
        assert routing.fixed_tree(system, 128) == "fused"
        with routing.skip_tree():
            assert routing.fixed_tree(system, 32) is None
    system._entry_map = {}
    assert routing.fixed_tree(system, 32) is None
