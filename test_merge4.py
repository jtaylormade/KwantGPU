"""Full four-orbital FP64 edge merges, including pivot and disorder handling."""
from types import SimpleNamespace

import numpy as np
import pytest

from _kwantgpu import merge4
from benchmarks.devices import TAU_Z
from test_kwantgpu import cuda


def test_layout_requirements():
    plan = SimpleNamespace(_chain_edges=6, _norb=np.full(7, 4),
                           _level=np.repeat(np.arange(7), 4), _slot=np.tile(np.arange(4), 7))
    def accepts(term=TAU_Z, sites=None, mode='scalar_site'):
        return merge4.can_fuse(plan, term, sites, mode)

    assert accepts()
    assert not accepts(sites=np.arange(7)[::-1])
    assert not accepts(mode='entries')
    assert not accepts(np.roll(TAU_Z, 1, axis=0))
    assert not accepts(np.ones((4, 4)))
    assert not accepts(np.diag([1, 0, 0, -1]))
    plan._slot[[0, 1]] = [1, 0]
    assert not accepts()
    plan._slot[[0, 1]] = [0, 1]
    plan._level = plan._level[::-1]
    assert not accepts()


@cuda
@pytest.mark.parametrize('n', [2, 3, 4, 5, 8, 17, 98, 99])
@pytest.mark.parametrize('paired', [False, True])
def test_random_merge(n, paired):
    from benchmarks.chain_checks import check_random_merge
    check_random_merge(n, paired=paired)


@cuda
@pytest.mark.parametrize('paired', [False, True])
def test_pivot_flags(paired):
    from benchmarks.chain_checks import check_pivot_flags
    check_pivot_flags(paired=paired)


@cuda
@pytest.mark.parametrize('variant', ['fused', 'paired'])
def test_batch(monkeypatch, variant):
    from benchmarks.chain_checks import check_batch
    monkeypatch.setenv('KWANTGPU_BACKEND', 'cuda')
    check_batch(variant)
