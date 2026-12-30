"""Exercise the same vertex partition contract used for GPU ordering trials."""
from importlib import import_module
import pytest
from test_fronts import _check_schur
from test_quadtree import _ab_ring_flux, _bdg_four_sector, _cross_three_lead, _square_3d_guard

@pytest.mark.parametrize("name", "diamond flow padding bfs lookahead nd refine slab patches fill".split())
@pytest.mark.parametrize("make", [_ab_ring_flux, _bdg_four_sector, _cross_three_lead, _square_3d_guard])
def test_separator_orders(name, make):
    if name == 'nd':
        pytest.importorskip('pymetis')
    _check_schur(make, import_module('benchmarks.order_' + name).splitter)
