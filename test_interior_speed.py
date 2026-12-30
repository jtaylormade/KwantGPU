"""Numerical checks for the contact source and the reverse tree."""
import kwant
import numpy as np
import pytest

import kwantgpu as kg
from _kwantgpu.model import wire
from test_kwantgpu import cuda
from test_observables import _close, _data


@pytest.fixture(autouse=True)
def require_cuda(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")


@cuda
@pytest.mark.parametrize("side", [-1, 1])
def test_band_edge(side):
    """At a channel threshold both backends must use Kwant's channel count."""
    sys = wire(4, 12)
    e = 2 - 2*np.cos(2*np.pi/5) + side*1.e-9
    for kind in ["wave_function", "ldos"]:
        ref = getattr(kwant, kind)(sys, e)
        _close(_data(kind, getattr(kg, kind)(sys, e)), _data(kind, ref))


@cuda
def test_unequal_contacts_and_real_reverse(monkeypatch):
    from _kwantgpu import interior
    monkeypatch.setattr(interior, "_candidates", lambda *a: ("quadtree",))
    sys = wire(4, 24)
    sys.leads[1] = wire(1, 5).leads[1]
    sys.lead_interfaces[1] = sys.lead_interfaces[1][:1]
    e = 2.55
    ref = kwant.wave_function(sys, e)
    assert len(ref(0)) != len(ref(1))
    scan = kg.Scan(sys)
    wf = scan.wave_function(e)
    assert scan.stats["real"]
    for lead in [0, 1]:
        _close(wf(lead), ref(lead))
    _close(scan.ldos(e), kwant.ldos(sys, e))
    assert scan.stats["real"] and not scan.stats["retries"]


@cuda
def test_scan_leads_and_fresh_callbacks():
    gate = [0.]
    sys = wire(4, 9, onsite=lambda site: 4 + gate[0])
    for v in (.1, .8):
        gate[0] = v
        _close(kg.wave_function(sys, 1.75)(0), kwant.wave_function(sys, 1.75)(0))
        _close(kg.ldos(sys, 1.75), kwant.ldos(sys, 1.75))
    scan = kg.Scan(sys)
    scan.ldos([1.2, 1.5])
    assert scan._observable_leads
    scan.clear_leads()
    assert not scan._observable_leads


@cuda
def test_constant_lead_cache(monkeypatch):
    sys = wire(4, 12)
    cls = type(sys.leads[0])
    modes = cls.modes
    calls = []

    def observe(lead, *a, **kw):
        calls.append(lead)
        return modes(lead, *a, **kw)

    monkeypatch.setattr(cls, "modes", observe)
    first = kg.wave_function(sys, 1.45)
    _close(first(0), kg.wave_function(sys, 1.45)(0))
    assert calls == sys.leads
    sys.leads[0].onsites[0] = (4.125, None)
    new = kg.wave_function(sys, 1.45)
    assert calls == [*sys.leads, sys.leads[0]]
    _close(new(0), kwant.wave_function(sys, 1.45)(0))
    calls.clear()
    kg.clear_cache()
    _close(kg.wave_function(sys, 1.45)(0), new(0))
    assert calls == sys.leads


@cuda
def test_large_host_and_device_outputs_do_not_alias():
    import cupy as cp
    sys = wire(8, 40)
    scan = kg.Scan(sys)
    delta = np.zeros((40, len(sys.sites)))
    ref = _data("wave_function", kwant.wave_function(sys, 1.67))
    host = scan.wave_function(1.67, onsite_deltas=delta)
    dev = scan.wave_function(1.67, onsite_deltas=delta, out="cupy")
    assert host.nbytes >= 2**20 and isinstance(dev, cp.ndarray)
    scan.wave_function(1.67, onsite_deltas=delta+.15, out="cupy")
    _close(host[20], ref)
    _close(dev[20].get(), ref)


@cuda
@pytest.mark.parametrize("name", ["s65", "s100"])
def test_known_strip_poles(monkeypatch, name):
    from _kwantgpu import cudss_residual, interior
    from benchmarks.tree_outliers import CASES, device, disorder
    from benchmarks.batch_large import _build_perturbed_ref

    monkeypatch.setattr(interior, "_candidates", lambda *a: ("quadtree",))
    sys, _, params, b, _ = device(name)
    e, seed, i = CASES[name]
    delta = disorder(name, seed, len(sys.sites), b)[i]
    stock = _build_perturbed_ref(sys, params, delta, None)
    scan = kg.Scan(sys)
    for kind in ["wave_function", "ldos"]:
        result = getattr(scan, kind)(e, params=params, onsite_deltas=delta[None])
        assert scan.stats["retry_devices"] == [0]
        assert scan.stats["residual"] <= cudss_residual.LIMIT
        _close(result[0], _data(kind, getattr(kwant, kind)(stock, e, params=params)))
        scan.clear()
