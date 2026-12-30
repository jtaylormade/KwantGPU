"""Physical inputs, cache behavior and failure modes of the expression compiler."""
import math

import kwant
import numpy as np
import pytest

import kwantgpu as kg
from majorana import ZEEMAN_PER_TESLA, make_wire, point
from test_kwantgpu import cuda
from test_scan import device


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=cuda)])
def backend(request, monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", request.param)
    return request.param


def test_physical_self_energy(backend):
    physical = make_wire(n=32, physical=True)
    reference = make_wire(n=32)
    points = [dict(mu=m, field=b, bias=e) for m, b, e in [
        (.2, .4, 0.), (.27, .2, -.24), (.11, .3, .11), (.12, .2, .24),
        (.3, 2.9, -.01), (.4, 2.9, 0.), (.2, .4, 0.)]]
    energies = [p["bias"] for p in points]
    scan = kg.Scan(physical, compile=True, check_hermiticity=False)
    results = scan(energies, params=points)
    assert scan.stats["compiled"] and scan.stats["coefficient_count"] == 6
    assert scan.stats["backend"] == backend
    assert scan.stats["fallbacks"] == 0
    tr = scan.transmissions(energies, params=points)
    assert scan.stats["lead_groups"] == 6
    assert scan.stats["compiled"]
    for x, matrix, p in zip(tr, results, points):
        e = p["bias"]
        old = point(p["mu"], p["field"]*ZEEMAN_PER_TESLA, e)
        ref = kwant.smatrix(reference, e, params=old, check_hermiticity=False)
        np.testing.assert_allclose(physical.hamiltonian_submatrix(params=p),
                                   reference.hamiltonian_submatrix(params=old),
                                   atol=2.e-13, rtol=0.)
        np.testing.assert_allclose(matrix.data, ref.data, rtol=0, atol=1.e-8)
        blocks = [(0,0), (0,1), (1,0), (1,1)]
        expected = np.array([[ref.transmission(a,b) for b in blocks] for a in blocks])
        d = np.diag_indices(4)
        expected[d] = np.concatenate(ref.leads_block_sizes) - expected[d]
        np.testing.assert_allclose(x, expected, rtol=0, atol=1.e-8)


def _wire(onsite, length=20):
    lat = kwant.lattice.chain(norbs=1)
    wire = kwant.Builder()
    wire[(lat(i) for i in range(length))] = onsite
    wire[lat.neighbors()] = -1.
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1,)))
    lead[lat(0)] = 0.
    lead[lat.neighbors()] = -1.
    wire.attach_lead(lead)
    wire.attach_lead(lead.reversed())
    return wire.finalized()


def test_cached_program_and_clear(backend):
    count = 0

    def foo(site, x, y):
        nonlocal count
        count += 1
        z = np.exp(1j*x*y)
        return z.real + np.imag(z) * .2 * site.tag[0] / 20

    s = _wire(foo)
    p = [dict(x=0., y=0.), dict(x=.5, y=-.7)]
    expected = kwant.smatrix(s, .8, params=p[1]).transmission(1,0)
    scan = kg.Scan(s, compile=True)
    scan.transmissions(.8, params=p[:1])
    called = count
    assert called > 0 and scan.stats['compiled']
    t = scan.transmissions(.8, params=p)
    assert count == called
    np.testing.assert_allclose(t[1,1,0], expected, rtol=0., atol=1.e-9)
    scan.clear()
    assert scan.stats == {}
    scan.transmissions(.8, params=p)
    assert count > called


def test_local_expression_reuse(backend):
    s = device("local")
    scan = kg.Scan(s, compile=True)
    p = [dict(gate=g, offset=.1, phase=-g) for g in (0, .2, -.7)]
    tr = scan.transmissions(.33, params=p)
    assert scan.stats['compiled'] and scan.stats['reduction'] == 'local'
    assert scan.stats['backend'] == backend
    full = scan(.33, params=p)
    for x, y, q in zip(tr, full, p):
        ref = kwant.smatrix(s, .33, params=q)
        np.testing.assert_allclose(x[1,0], ref.transmission(1,0), rtol=0, atol=1e-9)
        np.testing.assert_allclose(y.data, ref.data, rtol=0, atol=1e-9)


def test_math_fallback_and_closed_channels(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")
    s = _wire(lambda site, x: math.sin(x))
    points = [dict(x=.15), dict(x=.4)]
    scan = kg.Scan(s, compile=True)
    ts = scan.transmissions([.2, 3.], params=points)
    assert scan.stats['compiled'] is False and scan.stats['compile_reason']
    np.testing.assert_equal(ts[1], np.zeros((2,2)))
    np.testing.assert_allclose(ts[0,1,0], kwant.smatrix(
        s, .2, params=points[0]).transmission(1,0), rtol=0, atol=1.e-10)


def test_expression_limit_fallback(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")

    def many(site, x):
        return .05*np.cos(site.tag[0]*x)

    s = _wire(many, length=140)
    scan = kg.Scan(s, compile=True)
    p = dict(x=.123)
    ans = scan(.7, params=p)
    assert not scan.stats["compiled"]
    assert "128" in scan.stats["compile_reason"]
    np.testing.assert_allclose(ans.data, kwant.smatrix(s, .7, params=p).data,
                               rtol=0., atol=1.e-10)


def test_validate_inputs_and_nonfinite(backend):
    s = _wire(lambda site, x: np.sqrt(x))
    with pytest.raises(ValueError, match="affine"):
        kg.Scan(s, affine=True, compile=True)
    scan = kg.Scan(s, compile=True)
    scan.transmissions(.39, params=[dict(x=.1)])
    with pytest.raises(ValueError, match="real parameters"):
        scan.transmissions(.39, params=[dict(y=0.)])
    with np.errstate(invalid="ignore"), pytest.raises(ValueError, match="Nonfinite"):
        scan.transmissions(.39, params=[dict(x=-1.)])


def test_hermiticity_check_survives_zero_reference(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")
    s = _wire(lambda site, x: .1j*x**2)
    scan = kg.Scan(s, compile=True)
    scan(.33, params=dict(x=0.))
    assert not scan.stats["compiled"]
    with pytest.raises(ValueError, match="Hermitian"):
        scan(.33, params=dict(x=.1))
