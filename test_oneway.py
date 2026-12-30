"""Opt-in chain orders against stock Kwant, with CPU and optional CUDA coverage."""
import kwant
import numpy as np
import pytest

import kwantgpu as kg
from _kwantgpu import oneway
from _kwantgpu.surface import TransmissionBatch
from benchmarks.batch_large import _build_perturbed_ref
from benchmarks.devices import TAU_Z, build_majorana_3d, smatrix_transmission_matrix
from test_kwantgpu import cuda


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=cuda)])
def backend(monkeypatch, request):
    monkeypatch.setenv("KWANTGPU_BACKEND", request.param)
    return request.param


@pytest.mark.parametrize("order", ["oneway", "sparse"])
@pytest.mark.parametrize("length", [5, 6])
def test_wide_disorder(monkeypatch, backend, order, length):
    monkeypatch.setenv("KWANTGPU_CHAIN_ORDER", order)
    f, spec = build_majorana_3d("large", length=length, width_y=3, width_z=3)
    params = spec["params"][12:14]
    es = [.2499, .31]
    deltas = np.random.default_rng(8).normal(0, .1, (3, len(f.sites)))
    scan = kg.Scan(f, compile=True)
    tb = TransmissionBatch(scan._prepare_chain(params[0]), cuda=backend == "cuda")
    assert tb.chain_order == order and tb.bond_width == 2
    batch = tb.batch_devices(es, params, onsite_deltas=deltas, matrix_term=TAU_Z,
                             chunk_bytes=2 * tb.order_basis[0].nbytes)
    assert tb.order_retries == 0
    sweep = scan.transmissions(es, params=params)
    for j, (e, p) in enumerate(zip(es, params)):
        ref = smatrix_transmission_matrix(kwant.smatrix(f, e, params=p))
        np.testing.assert_allclose(sweep[j], ref, rtol=0, atol=1e-10)
        for i, row in enumerate(deltas):
            dis = _build_perturbed_ref(f, p, row, TAU_Z)
            ref = smatrix_transmission_matrix(kwant.smatrix(dis, e, params=p))
            np.testing.assert_allclose(batch[i, j], ref, rtol=0, atol=1e-10)


def test_unequal_interfaces_and_closed_sector(monkeypatch, backend):
    monkeypatch.setenv("KWANTGPU_CHAIN_ORDER", "oneway")
    lat = kwant.lattice.square(norbs=2)
    f = kwant.Builder()
    f[(lat(x, y) for x in range(7) for y in range(4))] = np.array([[4., .2], [.2, 4.]])
    f[lat.neighbors()] = -np.eye(2)
    for step, width in [(-1, 4), (1, 2)]:
        lead = kwant.Builder(kwant.TranslationalSymmetry((step, 0)),
                             conservation_law=np.diag([-1, 1]))
        lead[(lat(0, y) for y in range(width))] = np.diag([4., 10. if step < 0 else 4.])
        lead[lat.neighbors()] = -np.eye(2)
        f.attach_lead(lead)
    f = f.finalized()
    tb = TransmissionBatch(kg.Scan(f, compile=True)._prepare_chain({}), cuda=backend == "cuda")
    assert tb.chain_order == "oneway"
    s = kwant.smatrix(f, 1.7)
    assert s.leads_block_sizes[0][1] == 0
    np.testing.assert_allclose(tb([1.7], [{}])[0], smatrix_transmission_matrix(s),
                               rtol=0, atol=1e-10)
    assert tb.order_retries == 0


@pytest.mark.parametrize("failure", ["pivot", "nan"])
def test_retry_only_failed(monkeypatch, failure):
    monkeypatch.setenv("KWANTGPU_CHAIN_ORDER", "oneway")
    f, spec = build_majorana_3d("large", length=5, width_y=3, width_z=3)
    p = spec["params"][12]
    tb = TransmissionBatch(kg.Scan(f, compile=True)._prepare_chain(p), cuda=False)
    es = [.17, .21, .31]
    expected = tb(es, [p]*3)
    original = oneway._oneway
    target = tb.plan.weights([p], np, [.21]) @ tb.order_basis.reshape(len(tb.order_basis), -1)

    def faulty(tb, edges, sigma, bs):
        hit = np.isclose(edges[:, 0, 0, 0, 0], target[0, 0])
        if failure == "pivot" and hit.any():
            raise np.linalg.LinAlgError("singular")
        values = original(tb, edges, sigma, bs)
        values[hit] = np.nan
        return values

    monkeypatch.setattr(oneway, "_oneway", faulty)
    np.testing.assert_allclose(tb(es, [p]*3), expected, atol=1e-10)
    assert tb.order_retries == 1


def test_singular_end_slice(backend):
    """An evanescent orbital has a zero pivot until its neighbor is included."""
    from types import SimpleNamespace
    if backend == "cuda":
        import cupy as xp
    else:
        xp = np
    tb = SimpleNamespace(xp=xp, order=None, sizes=[2, 2], real_dtype=xp.float64,
                         blocks=[(0, None), (1, None)], chain_order="oneway",
                         bond_width=1, order_retries=0,
                         plan=SimpleNamespace(interfaces=[range(2), range(2, 4)]))
    edges = xp.zeros((3, 2, 4, 2, 2), dtype=complex)
    edges[:, :, 0] = 2 * xp.eye(2)
    edges[:, :, 1:3] = -xp.eye(2)
    edges[:, -1, 3] = 2 * xp.eye(2)
    edges[1, 0, 0, 1, 1] = 0
    sigma = xp.diag(xp.asarray([-1j, 0, -1j, 0]))[None]
    expected = oneway._cyclic(tb, edges, sigma)
    actual = oneway.evaluate(tb, edges, sigma)
    xp.testing.assert_allclose(actual, expected, atol=1e-12)
    assert tb.order_retries == 1


@pytest.mark.parametrize("width,edges,batch,packed,low,gib,choice", [
    (20, 79, 512, False, True, 8, "cyclic"),
    (36, 39, 64, False, True, 2, "oneway"),
    (36, 39, 64, False, False, 8, "cyclic"),
    (36, 39, 512, False, False, 2, "oneway"),
    (48, 63, 256, True, True, 2, "cyclic"),
    (48, 63, 256, True, True, 8, "oneway"),
    (64, 127, 512, True, True, 2, "cyclic"),
    (64, 127, 512, True, True, 8, "oneway"),
    (64, 127, 512, True, False, 8, "oneway"),
    (48, 63, 512, True, False, 8, "oneway"),
    (48, 63, 256, True, False, 8, "cyclic"),
    (68, 39, 512, True, False, 8, "oneway"),
    (100, 99, 64, False, False, 2, "oneway"),
    (144, 39, 64, False, True, 2, "oneway"),
    (196, 39, 64, False, True, 2, "cudss"),
    (196, 39, 64, False, True, 8, "oneway"),
    (196, 39, 64, False, False, 2, "oneway"),
])
def test_auto_selection(width, edges, batch, packed, low, gib, choice):
    assert oneway.select_order(width, edges, batch, 2, packed, low, gib * 2**30) == choice
    assert oneway.select_order(width, edges, batch, width, packed, low, gib * 2**30) == "cyclic"


def test_auto_clean_and_disorder(monkeypatch, backend):
    monkeypatch.setenv("KWANTGPU_CHAIN_ORDER", "auto")
    f, spec = build_majorana_3d("large", length=8, width_y=3, width_z=3)
    p = spec["params"][12]
    scan = kg.Scan(f, compile=True)
    tb = TransmissionBatch(scan._prepare_chain(p), cuda=backend == "cuda")
    expected = smatrix_transmission_matrix(kwant.smatrix(f, .05, params=p))
    # Sweep with identical slices must keep cyclic powering.
    def unexpected(*args):
        pytest.fail("clean sweep selected one-way")
    with monkeypatch.context() as m:
        m.setattr(oneway, "_oneway", unexpected)
        np.testing.assert_allclose(tb([.05], [p])[0], expected, atol=1e-10)
        zero = np.zeros((64, len(f.sites)))
        out = tb.batch_devices([.05], [p], onsite_deltas=zero, matrix_term=TAU_Z)
        np.testing.assert_allclose(out[0, 0], expected, atol=1e-10)
    delta = np.random.default_rng(42).normal(0., .1, (256, len(f.sites)))
    out = scan.batch_devices(.05, params=p, onsite_deltas=delta, matrix_term=TAU_Z)
    assert scan.stats.get("chain_order", "cyclic") == ("oneway" if backend == "cuda" else "cyclic")
    ref = _build_perturbed_ref(f, p, delta[0], TAU_Z)
    np.testing.assert_allclose(out[0], smatrix_transmission_matrix(kwant.smatrix(
        ref, .05, params=p)), atol=1e-10)


def test_chain_width_limit(monkeypatch):
    f, spec = build_majorana_3d("large", length=4, width_y=7, width_z=7)
    p = spec["params"][12]
    monkeypatch.delenv("KWANTGPU_CHAIN_ORDER", raising=False)
    with pytest.raises(NotImplementedError, match="chain reduction"):
        kg.Scan(f, compile=True)._prepare_chain(p)
    monkeypatch.setenv("KWANTGPU_CHAIN_ORDER", "auto")
    with pytest.raises(NotImplementedError, match="chain reduction"):
        kg.Scan(f, compile=True)._prepare_chain(p)
