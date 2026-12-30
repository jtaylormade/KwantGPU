"""Collective FP64 recovery of device/point pairs."""
import numpy as np
import pytest

from _kwantgpu import oneway, surface
from _kwantgpu.compiled import CompiledSweep
from _kwantgpu.surface import TransmissionBatch
from test_batch_devices import _make_strip, _reference_transmissions, _strip_delta_by_pos
from test_kwantgpu import cuda
from test_multiterminal_chain import _three_terminal_terminal_slices


def _transport(gpu, width=3):
    fs = _make_strip(width, 17, parameterized=True)
    plan = CompiledSweep(fs, dict(vg=.01), True, force_chain=True, expressions=True)
    return TransmissionBatch(plan, cuda=gpu)


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=cuda)])
@pytest.mark.parametrize("single,all_bad,capacity,width", [
    (False, False, 50, 3), (True, True, 5, 3), (False, True, 50, 6)])
def test_paired_retries(monkeypatch, gpu, single, all_bad, capacity, width):
    tb = _transport(gpu, width)
    energies = [1.21] * 4 if single else [1.41, 1.31, 1.41, 1.77]
    points = [dict(vg=v) for v in (.12, .03, .09, -.04)]
    sites = np.array([9, 2, 17, 4, 8])
    delta = np.random.default_rng(23).normal(0, .4, (3, len(sites)))
    mask = np.array([[1, 0, 1, 1], [0, 1, 0, 0], [1, 1, 0, 0]], dtype=np.int32)
    if all_bad:
        mask.fill(1)
    monkeypatch.setattr(tb, "_retry_mask", lambda shape: tb.xp.asarray(mask.copy()))
    shifted, paired, stock = [], [], []
    original, second = tb._shifted_values, oneway._oneway
    fallback = tb._stock_retry

    def watch(edges, sigma, hermitian):
        shifted.append(len(edges))
        assert len(sigma) == (1 if single else len(edges))
        vals, bad = original(edges, sigma, hermitian)
        assert not bad.any()
        # Reject every other pair so the second method sees different
        # points, energy indices and device indices in one call.
        bad[::2] = True
        return vals, bad

    def retry(obj, edges, sigma, bond):
        paired.append(len(edges))
        assert len(sigma) == (1 if single else len(edges))
        values = second(obj, edges, sigma, bond)
        if len(paired) == 1:
            values[0, 0, 0] = np.nan
        return values

    def last(*args, **kwargs):
        stock.append(args[1])
        return fallback(*args, **kwargs)

    monkeypatch.setattr(tb, "_shifted_values", watch)
    monkeypatch.setattr(oneway, "_oneway", retry)
    monkeypatch.setattr(tb, "_stock_retry", last)
    size = tb.plan._dense_basis_array(np)[0].nbytes
    got = tb.batch_devices(energies, points, onsite_deltas=delta, sites=sites,
                           matrix_term=np.array([[1.2]]), chunk_bytes=capacity*size)
    expected = [min(capacity, mask.sum()-i) for i in range(0, mask.sum(), capacity)]
    if gpu and width <= 4:
        assert shifted == expected
        assert paired == [(n+1)//2 for n in expected]
    else:
        assert not shifted
        assert paired == expected
    assert stock == [energies[0]]
    assert tb.stats["order_retries"] == mask.sum()
    assert tb.stats["stock_retries"] == 1
    assert tb.stats["lead_groups"] == (1 if single else 3)
    for b, row in enumerate(delta):
        by_pos = _strip_delta_by_pos(tb.plan.system, dict(zip(sites, 1.2*row)))
        fs = _make_strip(width, 17, parameterized=True, delta_by_pos=by_pos)
        for m, (energy, point) in enumerate(zip(energies, points)):
            ref = _reference_transmissions(fs, energy, point)
            np.testing.assert_allclose(got[b, m], ref, atol=1.e-9, rtol=0)


def test_shifted_partial_failure(monkeypatch):
    tb = _transport(False)
    points = [dict(vg=.01)] * 4
    energies = [1.1, 1.2, 1.3, 1.4]
    sigma, ids = tb._leads(points, energies)
    coeff = tb.plan.weights(points, np, energies)
    formed = coeff @ tb.basis.reshape(len(tb.basis), -1)
    edges = formed.reshape(-1, *tb.basis.shape[1:])
    solve, contact = surface._reduce, surface.transmissions
    calls = []

    def guard(edges, xp, retry):
        if not calls:
            retry[1] = 1
        return solve(edges, xp, retry=retry)

    def checked(*args):
        values = contact(*args)
        calls.append(len(values))
        if len(calls) == 2:
            values[1] += 1.e-6  # conserving but disagrees
            values[2, 0, 0] += 1.e-4  # nonconserving
        return values

    monkeypatch.setattr(surface, "_reduce", guard)
    monkeypatch.setattr(surface, "transmissions", checked)
    values, rejected = tb._shifted_values(edges, sigma[ids], True)
    assert calls == [3, 3]
    np.testing.assert_array_equal(rejected, [False, True, True, True])
    ref = _reference_transmissions(tb.plan.system, energies[0], points[0])
    np.testing.assert_allclose(values[0], ref, atol=1.e-9, rtol=0)


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=cuda)])
@pytest.mark.parametrize("width", [3, 8, 33])
@pytest.mark.parametrize("batch", [False, True])
def test_grid_without_disorder(monkeypatch, gpu, width, batch):
    tb = _transport(gpu, width)
    pole = 4 - 2*np.cos(np.pi/(width+1))
    points = [dict(vg=v) for v in (0., .03, 0., -.04)]
    energies = [pole, 1.42, pole, 1.32]
    original, calls = tb._fold_values, []

    def watch(edges, sigma):
        calls.append(len(edges))
        return original(edges, sigma)

    monkeypatch.setattr(tb, "_fold_values", watch)
    values = tb.batch_devices(energies, points)[0] if batch else tb(energies, points)
    assert calls == [2] and tb.stats["order_retries"] == 2
    assert tb.stats["stock_retries"] == 0
    for v, e, p in zip(values, energies, points):
        ref = _reference_transmissions(tb.plan.system, e, p)
        np.testing.assert_allclose(v, ref, atol=1.e-9, rtol=0)


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=cuda)])
def test_absorbing_strip_pole(gpu):
    # The first three interior slices have an exact eigenvalue at this
    # energy. Absorption starts at the next slice, so shifted cuts work.
    loss = {(x, y): -.03j for x in range(4, 21) for y in range(8)}
    fs = _make_strip(8, 21, delta_by_pos=loss)
    e = 4 - 2*np.cos(np.pi/9) - np.sqrt(2.)
    tb = TransmissionBatch(CompiledSweep(fs, {}, False, force_chain=True), cuda=gpu)
    ref = _reference_transmissions(fs, e, {}, check_hermiticity=False)
    np.testing.assert_allclose(tb([e], [{}])[0], ref, atol=1.e-10, rtol=0)
    assert tb.stats["order_retries"] == 1 and not tb.stats["stock_retries"]
    batch = tb.batch_devices([e], [{}], onsite_deltas=np.zeros((2, len(fs.sites))))
    np.testing.assert_allclose(batch[:, 0], [ref, ref], atol=1.e-10, rtol=0)
    assert tb.stats["order_retries"] == 2 and not tb.stats["stock_retries"]


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=cuda)])
def test_three_end_leads(monkeypatch, gpu):
    fs = _three_terminal_terminal_slices(width=8, length=21)
    p = dict(vg=.03)
    tb = TransmissionBatch(CompiledSweep(fs, p, True, force_chain=True), cuda=gpu)
    assert tb.plan.side_info is None
    monkeypatch.setattr(tb, "_retry_mask", lambda shape: tb.xp.ones(shape, np.int32))
    ref = _reference_transmissions(fs, 1.33, p)
    np.testing.assert_allclose(tb([1.33], [p])[0], ref, atol=1.e-10, rtol=0)
    assert tb.stats["order_retries"] == 1 and not tb.stats["stock_retries"]
