import kwant
import numpy as np
import pytest
import kwantgpu as kg

from benchmark_strip_gpu import strip
from _kwantgpu.surface import TransmissionBatch, surface
from test_kwantgpu import cuda


@pytest.fixture(params=[False, pytest.param(True, marks=cuda)])
def gpu(request):
    return request.param


@pytest.mark.parametrize("w", [1,2,3,4])
def test_random_complex_leads(gpu, w):
    if gpu:
        import cupy as xp
    else:
        xp = np
    rng = np.random.default_rng(422)
    shape = (18,w,w)
    h = rng.normal(size=shape)+1j*rng.normal(size=shape)
    h = .16*(h+h.conj().swapaxes(1,2))
    b = .1*(rng.normal(size=shape)+1j*rng.normal(size=shape))-np.eye(w)
    h[-1] += 8*np.eye(w)  # evanescent modes
    actual, fallbacks = surface(h, b, xp)
    assert fallbacks < len(h)//2
    ref = np.stack([kwant.physics.selfenergy(x,y) for x,y in zip(h,b)])
    np.testing.assert_allclose(actual.get() if gpu else actual, ref, atol=1e-9, rtol=0.)


def test_threshold_fallback(gpu):
    if gpu:
        import cupy as xp
    else:
        xp = np
    h = np.array([1.999999, 2.000001]).reshape(-1,1,1).astype(complex)
    b = -np.ones_like(h)
    actual, count = surface(h,b,xp)
    assert count == 2
    ref = np.stack([kwant.physics.selfenergy(x,y) for x,y in zip(h,b)])
    np.testing.assert_allclose(actual.get() if gpu else actual, ref, atol=1e-10, rtol=0.)


@pytest.mark.parametrize("width", [2, 4, 6])
def test_disordered_strip(gpu, width):
    s = strip(width, 21)
    es = [-.5,.9,1.73,2.31,3.33,3.33]
    p = [dict(shift=.5, gate=.1*i, bond=-.12*i) for i in range(len(es))]
    batch = TransmissionBatch(kg.compile_sweep(s, params=p[0]), cuda=gpu)
    tr = batch(es,p)
    assert batch.stats["lead_groups"] == 5
    for x,e,q in zip(tr,es,p):
        ref = kwant.smatrix(s,e,params=q)
        for i in range(2):
            for j in range(2):
                v = ref.transmission(i,j)
                if i == j:
                    v = ref.num_propagating(i)-v
                assert abs(x[i,j]-v) < 1e-8


def test_scan_direct_probabilities(gpu, monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda" if gpu else "cpu")
    s = strip(3, 17)
    scan = kg.Scan(s, affine=True)
    p = [dict(shift=.3, gate=.15*j, bond=-.11*j) for j in range(5)]
    for points in (p, p[::-1]):
        t = scan.transmissions(1.64, params=points)
        assert scan.stats["backend"] == ("cuda" if gpu else "cpu")
        for a,q in zip(t, points):
            ref = kwant.smatrix(s, 1.64, params=q)
            assert a[1,0] == pytest.approx(ref.transmission(1,0), abs=1.e-9)


def test_general_uniform_contact(gpu):
    """Arbitrary Hermitian cell, complex hopping phase and closed sectors."""
    from _kwantgpu.surface import _uniform_lead
    if gpu:
        import cupy as xp
    else:
        xp = np
    rng = np.random.default_rng(1922)
    w = 11
    a = rng.normal(size=(w,w)) + 1j*rng.normal(size=(w,w))
    h = .35*(a+a.conj().T)
    hs = np.stack([h, h, h, h+np.eye(w)*.1])
    ts = np.array([-.91+.18j, -.91-.18j, -.2j, 1.1])
    es = np.array([0., 1., -3., 8.])
    sigma, count = _uniform_lead(hs, ts, es, xp)
    assert count == 0
    ref = np.stack([kwant.physics.selfenergy(cell-e*np.eye(w), t*np.eye(w))
                    for cell,t,e in zip(hs,ts,es)])
    np.testing.assert_allclose(sigma.get() if gpu else sigma, ref, atol=1e-9, rtol=0.)


def test_mixed_contact_types(gpu):
    from _kwantgpu.surface import _selfenergies
    if gpu:
        import cupy as xp
    else:
        xp = np
    h = np.diag(np.linspace(-.8,.8,7)).astype(complex)
    b = -np.eye(7, dtype=complex)
    nonuniform = b.copy()
    nonuniform[3, 1] = .08j
    items = [(h, b, .2), (h, nonuniform, .2), (h, b, .2)]
    stats = dict(lead_fallbacks=0, spectral_blocks=0, unique_blocks=0)
    values = _selfenergies(items,7,xp,stats)
    expected = dict(lead_fallbacks=0 if gpu else 1, spectral_blocks=1, unique_blocks=2)
    if gpu:
        expected["wide_blocks"] = 1
    assert stats == expected
    ref = np.stack([kwant.physics.selfenergy(x-e*np.eye(7), y) for x,y,e in items])
    np.testing.assert_allclose(values.get() if gpu else values, ref, atol=1e-9, rtol=0.)


@pytest.mark.parametrize("overlap", [False, True])
def test_fixed_lead_energy_sweep(gpu, overlap):
    from _kwantgpu.surface import _selfenergies
    if gpu:
        import cupy as xp
    else:
        xp = np
    h = np.array([[.3, .1j], [-.1j, -.5]])
    b = (-.8 + .2j) * np.eye(2)
    items = [(h, b, e) for e in (.2, -.1, .2, 3.)]
    stats = dict(unique_blocks=0, lead_fallbacks=0, spectral_blocks=0)
    result = _selfenergies(items, 2, xp, stats, overlap=overlap)
    if overlap:
        result = result()
    ref = [kwant.physics.selfenergy(h - e*np.eye(2), b) for _, _, e in items]
    np.testing.assert_allclose(result.get() if gpu else result, ref, atol=1e-10, rtol=0)
    assert stats == dict(unique_blocks=3, lead_fallbacks=0, spectral_blocks=3)


def test_uniform_lead_host_option(monkeypatch):
    from _kwantgpu.surface import _uniform_sigma

    class Upload:
        @staticmethod
        def asarray(a):
            return np.asarray(a)

    monkeypatch.setenv("KWANTGPU_UNIFORM_LEADS", "cpu")
    monkeypatch.delenv("KWANTGPU_LEGACY", raising=False)
    h = np.array([[[.1]], [[.1]]], dtype=complex)
    t = np.array([-.9, -.9])
    es = np.array([.2, 3.])
    sigma, bad = _uniform_sigma(h, t, es, Upload)
    ref = [kwant.physics.selfenergy(a-e, np.array([[b]])) for a, b, e in zip(h, t, es)]
    np.testing.assert_allclose(sigma, ref, atol=1e-12, rtol=0)
    assert bad == 0
