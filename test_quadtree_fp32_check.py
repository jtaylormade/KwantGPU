"""A pole of a closed tree node persists when the repeat uses FP64."""
import numpy as np
import pytest

from _kwantgpu import routing
from _kwantgpu.quadtree import QuadTreePlan
from benchmarks.integration import bulk
from test_kwantgpu import cuda


@cuda
@pytest.mark.parametrize("devices", [True, False])
def test_tree_repeat(devices):
    fs = bulk(71, 141, 2)
    tree = QuadTreePlan.from_system(fs)
    es = np.array([1.317, 2., 4 - 2*np.cos(23*np.pi/72)])
    if devices:
        d = np.zeros((2, len(fs.sites)))
        def run(prec):
            return tree.batch_devices(es, onsite_deltas=d, precision=prec)
    else:
        def run(prec):
            return tree.transmissions(es, precision=prec)
    expected = run("float64")
    got = run("float32")
    assert tree.stats["fp32_fp64_retries"] >= 1
    np.testing.assert_allclose(got, expected, atol=1.e-3, rtol=0.)
    with routing.no_retry() as flags:
        run("float32")
    assert (0, 1) in flags
