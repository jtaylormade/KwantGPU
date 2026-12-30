"""A failed single-point chain search is reusable only at that reference."""
import os
from unittest.mock import patch

import kwant
import numpy as np
import pytest

import kwantgpu as kg
from _kwantgpu import cudss_batch


def _shortcut_chain():
    # The end-to-end hopping collapses the graph-distance ordering into
    # two layers, one wider than 160. Lattice order works only at link=0.
    lat = kwant.lattice.chain(norbs=1)
    device = kwant.Builder()
    device[(lat(i) for i in range(181))] = 0.
    device[lat.neighbors()] = -1.
    device[lat(0), lat(180)] = lambda a, b, link: link
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1,)))
    lead[lat(0)] = 0.
    lead[lat.neighbors()] = -1.
    device.attach_lead(lead)
    device.attach_lead(lead.reversed())
    return device.finalized()


def test_chain_search_retries_at_new_point(monkeypatch):
    system = _shortcut_chain()
    scan = kg.Scan(system)
    delta = np.zeros((1, len(system.sites)))
    params = dict(link=.2)
    # Exercise the actual chain builders without requiring a GPU in CPU CI.
    monkeypatch.setattr(kg, "_use_gpu", lambda *args, **kwargs: True)
    monkeypatch.setattr(scan, "_cudss_general_ready", lambda gpu: gpu)
    with patch.object(cudss_batch, "batch_devices_cudss",
                      return_value=(np.zeros((1, 1, 2, 2)), {})) as general, \
            patch.object(scan, "_fixed_chain", wraps=scan._fixed_chain) as search:
        for e in (.17, .24):
            scan.batch_devices(e, params=params, onsite_deltas=delta)
        assert search.call_count == 1 and general.call_count == 2
        scan.clear()
        scan.batch_devices(.17, params=params, onsite_deltas=delta)
        assert search.call_count == 2
        params["link"] = 0.
        # Stop after dispatch and verify the changed point built a real chain.
        with patch.object(scan, "_device_transport_for") as transport:
            transport.return_value.batch_devices.return_value = np.zeros((1, 1, 2, 2))
            transport.return_value.stats = {}
            scan.batch_devices(.17, params=params, onsite_deltas=delta)
        assert search.call_count == 3 and general.call_count == 3
        assert transport.call_args.args[0].method == "chain"


@pytest.mark.skipif(os.environ.get("KWANT_GPU_TESTS") != "1", reason="needs CUDA")
def test_cached_miss_revalidates_disorder_and_energy(monkeypatch):
    from test_cudss_batch import _perturbed_ref, _square_2d, _stock_t

    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    system = _square_2d(81, 3, norb=2)
    scan = kg.Scan(system, compile=True)
    shifts = np.array([[.3, -.2]])
    with patch.object(scan, "_prepare_chain", wraps=scan._prepare_chain) as search:
        for e, sites, term in ((1.32, [0, 2], np.eye(2)),
                               (1.41, [13, 89], np.diag([1., -1.]))):
            y = scan.batch_devices(e, onsite_deltas=shifts, sites=sites, matrix_term=term)
            ref = _perturbed_ref(system, {}, delta=shifts[0], sites=sites, matrix_term=term)
            np.testing.assert_allclose(y[0], _stock_t(ref, e), atol=1.e-10, rtol=0)
            shifts *= -1
        assert scan.stats["solver"] == "cudss_batch"
        with pytest.raises(ValueError, match="not Hermitian"):
            scan.batch_devices(e, onsite_deltas=1j*shifts, sites=sites)
        with pytest.raises(ValueError, match="not Hermitian"):
            scan.batch_devices(e, onsite_deltas=shifts, sites=sites, matrix_term=1j*term)
        with pytest.raises(ValueError, match="duplicate"):
            scan.batch_devices(e, onsite_deltas=shifts, sites=[2, 2])
        with pytest.raises(ValueError, match="Nonfinite"):
            scan.batch_devices(e, onsite_deltas=shifts*np.nan, sites=sites)
        assert search.call_count == 1
