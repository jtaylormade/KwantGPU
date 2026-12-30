"""Retain poles of the invariant interior through the batched contact solve."""
import kwant
import numpy as np
import pytest

from _kwantgpu.scan import Scan
from _kwantgpu.surface import TransmissionBatch
from benchmarks.integration import bulk
from test_kwantgpu import cuda


def gated(w, square=False):
    lat = kwant.lattice.square(norbs=1)
    sys = kwant.Builder()
    length = w+2 if square else 2*w+1
    sys[(lat(x, y) for x in range(length) for y in range(w))] = 4.
    sys[lat(length//2, w//3 if square else 0)] = lambda site, vg: 4. + vg
    sys[lat.neighbors()] = -1.
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(w))] = 4.
    lead[lat.neighbors()] = -1.
    sys.attach_lead(lead)
    sys.attach_lead(lead.reversed())
    return sys.finalized()


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=cuda)])
@pytest.mark.parametrize("n", [1, 8])
@pytest.mark.parametrize("w", [8, 33])
def test_local_pole(monkeypatch, gpu, n, w):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda" if gpu else "cpu")
    fs = bulk(w, 2*w+1, 2)
    pole = 4. - 2*np.cos(np.pi/(w+1))
    es = np.r_[pole, np.linspace(1.31, 1.41, 7)][:n]
    pts = [{}]*len(es)
    expected = kwant.smatrix(fs, pole).transmission(1, 0)
    scan = Scan(fs)
    with pytest.warns(RuntimeWarning, match="1 flagged"):
        raw = scan.transmissions(es, params=pts, retry=False)
    assert scan.stats["flagged_indices"] == [(0, 0)]
    assert np.isfinite(raw).all()
    t = scan.transmissions(es, params=pts)
    assert scan.stats["reduction"] == "local"
    assert scan.stats["order_retries"] == 1
    assert not scan.stats.get("stock_retries")
    a = scan.surface_smatrix(es, params=pts)
    np.testing.assert_allclose([t[0, 1, 0], a[0].transmission(1, 0)],
                               expected, rtol=0., atol=1.e-9)
    np.testing.assert_array_equal(t[1:], raw[1:])


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=cuda)])
@pytest.mark.parametrize("compile", [False, True])
def test_gate_pole(monkeypatch, gpu, compile):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda" if gpu else "cpu")
    fs = gated(8)
    e = 4. - 2*np.cos(np.pi/9)
    pts = [dict(vg=g) for g in np.linspace(-1., 1., 32)]
    expected = [kwant.smatrix(fs, e, params=p).transmission(1, 0) for p in pts]
    def forbidden(*args, **kw):
        pytest.fail("A shared pole must stay batched")
    monkeypatch.setattr(TransmissionBatch, "_stock_retry", forbidden)
    scan = Scan(fs, compile=compile)
    t = scan.transmissions(e, params=pts)
    assert scan.stats["order_retries"] == len(pts)
    a = scan.surface_smatrix(e, params=pts)
    np.testing.assert_allclose(t[:, 1, 0], expected, rtol=0., atol=1.e-9)
    np.testing.assert_allclose([m.transmission(1, 0) for m in a],
                               expected, rtol=0., atol=1.e-9)
    # A cached repair cannot silently satisfy a diagnostic call.
    with pytest.warns(RuntimeWarning, match="32 flagged"):
        raw = scan.transmissions(e, params=pts, retry=False)
    assert np.isfinite(raw).all()
    assert scan.stats["flagged_indices"] == [(0, i) for i in range(32)]
    with pytest.warns(RuntimeWarning, match="32 flagged"):
        uncached = Scan(fs, compile=compile).transmissions(e, params=pts, retry=False)
    np.testing.assert_array_equal(raw, uncached)
    np.testing.assert_array_equal(scan.transmissions(e, params=pts), t)


def test_exact_singular_interior(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")
    fs = bulk(2, 9, 2)
    scan = Scan(fs, compile=True)
    values = scan.transmissions([3.], params=[{}])
    assert scan.stats["order_retries"] == 1
    assert not scan.stats.get("stock_retries")
    with pytest.warns(RuntimeWarning, match="1 flagged"):
        raw = scan.transmissions([3., 1.317], params=[{}, {}], retry=False)
    assert scan.stats["flagged_indices"] == [(0, 0)]
    assert np.isnan(raw[0]).all() and np.isfinite(raw[1]).all()
    rank = kwant.smatrix(fs, 3.).num_propagating(0)
    np.testing.assert_allclose(values[0], rank, atol=1.e-7, rtol=0.)


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=cuda)])
def test_coincident_levels(monkeypatch, gpu):
    from _kwantgpu import compiled
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda" if gpu else "cpu")
    fs = gated(40, square=True)
    pts = [dict(vg=g) for g in np.linspace(-1., 1., 32)]
    count = []
    factor = compiled.splu

    def record(a):
        count.append(a.shape[0])
        return factor(a)

    monkeypatch.setattr(compiled, "splu", record)
    scan = Scan(fs)
    got = scan.transmissions(4., params=pts)
    assert scan.stats["order_retries"] == len(pts)
    assert not scan.stats.get("stock_retries")
    # A square with one gate has 39 independent interior zero modes.
    assert len(count) <= 4 and count[0] - count[-1] >= 39
    for i in [0, 9, 31]:
        expected = kwant.smatrix(fs, 4., params=pts[i]).transmission(1, 0)
        np.testing.assert_allclose(got[i, 1, 0], expected, atol=1.e-9, rtol=0.)


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=cuda)])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_spinful_interior(monkeypatch, gpu, precision):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda" if gpu else "cpu")
    lat = kwant.lattice.square(norbs=2)
    w, length = 4, 9
    sys = kwant.Builder()
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    for obj, n in [(sys, length), (lead, 1)]:
        obj[(lat(x, y) for x in range(n) for y in range(w))] = np.diag([4.23, 3.77])
        obj[kwant.HoppingKind((1, 0), lat)] = np.array([[-1., .31], [-.31, -1.]])
        obj[kwant.HoppingKind((0, 1), lat)] = np.array([[-1., -.31j], [-.31j, -1.]])
    sys.attach_lead(lead)
    sys.attach_lead(lead.reversed())
    fs = sys.finalized()
    h = fs.hamiltonian_submatrix()
    levels = np.linalg.eigvalsh(h[2*w:-2*w, 2*w:-2*w])
    pole = levels[np.argmin(abs(levels - 2.03))]
    grid = pole + np.array([0., 1.e-9, 1.e-6, 1.e-4])
    scan = Scan(fs, precision=precision)
    tx = scan.transmissions(grid, params=[{}]*len(grid))
    assert scan.stats["order_retries"] >= 1
    amp = scan.surface_smatrix(grid)
    expected = [kwant.smatrix(fs, e).transmission(1, 0) for e in grid]
    for values in (tx[:, 1, 0], [a.transmission(1, 0) for a in amp]):
        np.testing.assert_allclose(values, expected, rtol=0.,
                                   atol=1.e-9 if precision == "float64" else 1.e-3)


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=cuda)])
def test_fp32_close_to_pole(monkeypatch, gpu):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda" if gpu else "cpu")
    w = 36
    fs = bulk(w, 2*w+1, 2)
    x = 2*np.cos(np.pi*np.arange(1, 2*w)/(2*w))
    y = 2*np.cos(np.pi*np.arange(1, w+1)/(w+1))
    levels = (4 - x[:, None] - y).ravel()
    e = levels[np.argmin(abs(levels - 2.9))]
    grid = np.r_[e, e+1.e-6, np.linspace(.51, 3.47, 38)]
    expected = [kwant.smatrix(fs, t).transmission(1, 0) for t in grid[:2]]
    for n in (2, 40):
        scan = Scan(fs, precision="float32")
        tx = scan.transmissions(grid[:n], params=[{}]*n)
        mats = scan.surface_smatrix(grid[:n])
        for values in (tx[:2, 1, 0], [a.transmission(1, 0) for a in mats[:2]]):
            np.testing.assert_allclose(values, expected, rtol=0., atol=1.e-3)
