"""Public FP64 observables and independently assembled disorder references."""
import inspect

import kwant
import numpy as np
import pytest

import kwantgpu as kg
from _kwantgpu.model import wire
from benchmarks.devices import DEVICES, build_device
from test_cudss_batch import _perturbed_ref, _square_2d, _square_2d_magnetic
from test_kwantgpu import cuda

KINDS = ("wave_function", "ldos", "greens_function")


def _close(actual, reference):
    assert actual.shape == reference.shape
    error = np.max(abs(actual - reference), initial=0.)
    scale = np.max(abs(reference), initial=0.)
    assert error <= 1e-9 * scale, (error, scale)


def _data(kind, result):
    if kind == "wave_function":
        assert isinstance(result, kwant.solvers.common.WaveFunction)
        return np.concatenate([result(i) for i in result.modes_leads])
    if kind == "greens_function":
        assert isinstance(result, kwant.solvers.common.GreensFunction)
        return result.data
    return result


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=cuda)])
def backend(request, monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", request.param)
    return request.param


@pytest.mark.parametrize("kind", KINDS)
def test_signatures_and_sweeps(backend, kind):
    fn, stock = getattr(kg, kind), getattr(kwant, kind)
    assert inspect.signature(fn) == inspect.signature(stock)

    def onsite(site, gate):
        return 4 + np.sin(gate) * site.tag[0]

    sys = wire(5, 10, onsite=onsite)
    params = [dict(gate=.1), dict(gate=.2)]
    scan = kg.Scan(sys)
    for energies, points in [(1.2, params), ([1.2, 1.3], params), ([.8, 1.7], params[0])]:
        a = fn(sys, energies, params=points)
        b = getattr(scan, kind)(energies, params=points)
        for i in range(2):
            e = energies[i] if isinstance(energies, list) else energies
            p = points[i] if isinstance(points, list) else points
            ref = _data(kind, stock(sys, e, params=p))
            _close(_data(kind, a[i]), ref)
            _close(_data(kind, b[i]), ref)
    with pytest.warns(kwant.KwantDeprecationWarning):
        _close(_data(kind, fn(sys, 1.2, (.1,))),
               _data(kind, stock(sys, 1.2, params=params[0])))
    assert fn(sys, [], params=[]) == []
    with pytest.raises(ValueError, match="one energy"):
        fn(sys, [1.], params=params)
    with pytest.raises(TypeError, match="params"):
        fn(sys, [1., 2.], (.2,))
    with pytest.raises(ValueError, match="precision"):
        getattr(kg.Scan(sys, precision="mixed"), kind)(1.2, params=params[0])


def test_backend_and_validation(monkeypatch):
    sys = wire(3, 5)
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    monkeypatch.setattr(kg, "cuda_available", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        kg.ldos(sys, .9)
    monkeypatch.setenv("KWANTGPU_BACKEND", "auto")
    _close(kg.ldos(sys, .9), kwant.ldos(sys, .9))
    scan = kg.Scan(sys)
    with pytest.raises(ValueError, match="Hermitian"):
        scan.ldos(1., onsite_deltas=np.full((2, 15), 1j))
    with pytest.raises(ValueError, match="unique"):
        scan.ldos(1., onsite_deltas=np.ones((2, 2)), sites=[0, 0])
    with pytest.raises(RuntimeError, match="CUDA"):
        scan.ldos(1., out="cupy")
    with pytest.raises(ValueError, match="finite"):
        scan.ldos(1., onsite_deltas=np.full((2, 15), np.nan))


@pytest.mark.parametrize("name", DEVICES)
def test_devices(backend, name):
    sys, spec = build_device(name, "small", **({"mu": 2.6} if name == "majorana_3d" else {}))
    check = spec["check_hermiticity"]
    params = spec["params"][1:3]
    energies = spec["energies"][1:3]
    scan = kg.Scan(sys, check_hermiticity=check)
    for kind in KINDS:
        if kind == "ldos" and not check:
            with pytest.raises(NotImplementedError, match="non-Hermitian"):
                scan.ldos(energies, params=params)
            continue
        results = getattr(scan, kind)(energies, params=params)
        assert scan.stats["backend"] == backend
        for result, e, p in zip(results, energies, params):
            ref = getattr(kwant, kind)(sys, e, params=p, check_hermiticity=check)
            _close(_data(kind, result), _data(kind, ref))
            if kind == "greens_function":
                _close(result.submatrix(1, 0), ref.submatrix(1, 0))
                _close(result.conductance_matrix(), ref.conductance_matrix())
                sm = kwant.smatrix(sys, e, params=p, check_hermiticity=check)
                assert abs(result.transmission(1, 0) - sm.transmission(1, 0)) < 1e-9


@pytest.mark.parametrize("adjacent", [False, True])
def test_same_and_neighboring_contacts(backend, adjacent):
    sys = wire(3, 8)
    sys.leads.append(sys.leads[0])
    sys.lead_interfaces.append(sys.lead_interfaces[0] + 3 * int(adjacent))
    for kind in KINDS:
        _close(_data(kind, getattr(kg, kind)(sys, .91)),
               _data(kind, getattr(kwant, kind)(sys, .91)))


def test_self_energy(backend):
    sys = wire(3, 8)
    def sigma(energy, args=(), *, params=None):
        return -.1j * np.eye(1)

    sys.leads.append(kwant.builder.SelfEnergyLead(sigma, [sys.sites[2]], []))
    sys.lead_interfaces.append(np.array([2]))
    wf = kg.wave_function(sys, 1.21)
    _close(wf(0), kwant.wave_function(sys, 1.21)(0))
    with pytest.raises(ValueError, match="self-energy"):
        wf(2)
    with pytest.raises(NotImplementedError, match="self-energy"):
        kg.ldos(sys, 1.21)
    opts = dict(out_leads=[1, 2], in_leads=[0, 2])
    g = kg.greens_function(sys, 1.21, **opts)
    ref = kwant.greens_function(sys, 1.21, **opts)
    _close(g.data, ref.data)
    _close(g.submatrix(2, 0), ref.submatrix(2, 0))
    with pytest.raises(ValueError, match="sorted"):
        kg.greens_function(sys, 1.2, in_leads=[1, 0])
    with pytest.raises(ValueError, match="No output"):
        kg.greens_function(sys, 1.2, out_leads=[])
    with pytest.raises(IndexError, match="out of bounds"):
        kg.greens_function(sys, 1.2, in_leads=[3])
    _close(kg.greens_function(sys, 1.2, in_leads=[-1]).data,
           kwant.greens_function(sys, 1.2, in_leads=[-1]).data)


def test_closed_channels_and_operators(backend):
    sys = _square_2d_magnetic(9, 18, .051)
    rho, closed = kg.ldos(sys, [1.32, -2.])
    assert np.array_equal(closed, np.zeros(len(sys.sites)))
    waves, empty = kg.wave_function(sys, [1.32, -2.])
    assert empty(0).shape == (0, len(sys.sites))
    density = kwant.operator.Density(sys)
    current = kwant.operator.Current(sys, where=lambda a, b: a.tag[0] == 9 and b.tag[0] == 8,
                                     sum=True)
    _close(sum(density(psi) for i in [0, 1] for psi in waves(i)) / (2*np.pi), rho)
    flux = sum(current(psi) for psi in waves(0))
    assert abs(flux - kg.smatrix(sys, 1.32).transmission(1, 0)) < 1e-9


def test_degenerate_projector_and_wide_contacts(backend):
    sys = _square_2d(34, 8, norb=2)
    a = kg.wave_function(sys, 1.43)(0)
    b = kwant.wave_function(sys, 1.43)(0)
    _close(a, b)
    _close(a.T @ a.conj(), b.T @ b.conj())
    _close(kg.ldos(sys, 1.43), kwant.ldos(sys, 1.43))
    _close(kg.greens_function(sys, 1.43).data, kwant.greens_function(sys, 1.43).data)


@pytest.mark.parametrize("mode", ["site", "orbital", "matrix"])
def test_disorder(backend, mode):
    sys = _square_2d(3, 9, norb=2)
    scan = kg.Scan(sys)
    sites = [0, 1, 6, 11, 26]
    rng = np.random.default_rng(54)
    if mode == "site":
        term = np.array([[1., 1j], [-1j, -1.]])
        d = .2 * rng.normal(size=(3, len(sites)))
        kw = dict(sites=sites, matrix_term=term)
        ref = [_perturbed_ref(sys, {}, delta=row, **kw) for row in d]
    elif mode == "orbital":
        d = .2 * rng.normal(size=(3, 2 * len(sys.sites)))
        kw = {}
        ref = [_perturbed_ref(sys, {}, diag_delta=row) for row in d]
    else:
        d = .2 * rng.normal(size=(3, len(sites), 2, 2))
        d = d + d.swapaxes(-2, -1)
        kw = dict(sites=sites)
        ref = [_perturbed_ref(sys, {}, matrix_delta=row, **kw) for row in d]
    energies = [.93, .99]
    for kind in KINDS:
        value = getattr(scan, kind)(energies, onsite_deltas=d, out="dlpack",
                                    chunk_bytes=200000, **kw)
        if backend == "cuda":
            import cupy as cp
            value = cp.from_dlpack(value).get()
        else:
            value = np.from_dlpack(value)
        for i, syst in enumerate(ref):
            for j, e in enumerate(energies):
                _close(value[i, j], _data(kind, getattr(kwant, kind)(syst, e)))


@cuda
@pytest.mark.parametrize("method", ["cudss", "chain", "quadtree"])
def test_cuda_routes_and_chunking(monkeypatch, method):
    import cupy as cp
    from _kwantgpu import interior

    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    monkeypatch.setattr(interior, "_candidates", lambda *a: () if method == "cudss" else (method,))
    sys = wire(7, 21)
    scan = kg.Scan(sys)
    shifts = np.random.default_rng(9).normal(size=(5, len(sys.sites))) * .2
    ref = _perturbed_ref(sys, {}, delta=shifts[3])
    for kind in KINDS:
        call = getattr(scan, kind)
        d = cp.asarray(shifts)
        out = call(1.53, onsite_deltas=d, out="cupy", chunk_bytes=28000)
        assert scan.stats["method"] == method and scan.stats["chunk_samples"] == 1
        assert scan.stats["cpu_retries"] == 0
        _close(out[3].get(), _data(kind, getattr(kwant, kind)(ref, 1.53)))
        full = call(1.53, onsite_deltas=d, out="cupy")
        _close(full.get(), out.get())


@cuda
def test_retry_near_separator_pole(monkeypatch):
    from _kwantgpu import interior
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    monkeypatch.setattr(interior, "_candidates", lambda *a: ("chain",))
    sys = wire(1, 9, disorder=0)
    scan = kg.Scan(sys)
    # One odd slice is nearly singular in the first elimination round.
    shifts = np.full((3, 9), .19)
    shifts[1, 3] = 1.e-13
    for kind in KINDS:
        result = getattr(scan, kind)(4., onsite_deltas=shifts)
        assert scan.stats["retries"] == 1
        assert scan.stats["cpu_retries"] == 0
        for k, d in enumerate(shifts):
            sys_d = _perturbed_ref(sys, {}, delta=d)
            _close(result[k], _data(kind, getattr(kwant, kind)(sys_d, 4.)))


@cuda
def test_nonblocking_dlpack_and_one_factor_per_chunk(monkeypatch):
    import cupy as cp
    from _kwantgpu import cudss_batch, interior

    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    monkeypatch.setattr(interior, "_candidates", lambda *a: ())
    factors = []
    factor = cudss_batch._Session.factor

    def record(session, count):
        factors.append(count)
        return factor(session, count)

    monkeypatch.setattr(cudss_batch._Session, "factor", record)
    sys = wire(7, 21)
    scan = kg.Scan(sys)
    with cp.cuda.Stream(non_blocking=True):
        shifts = cp.zeros((2, len(sys.sites)))
        result = scan.ldos(1.42, onsite_deltas=shifts, out="dlpack", chunk_bytes=14000)
        rho = cp.from_dlpack(result).get()
    assert factors == [1, 1]
    _close(rho[1], kwant.ldos(sys, 1.42))


@cuda
def test_quadtree_onsite_order_and_ragged_waves(monkeypatch):
    from _kwantgpu import interior

    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    monkeypatch.setattr(interior, "_candidates", lambda *a: ("quadtree",))
    sys, spec = build_device("hall6", "small")
    scan = kg.Scan(sys)
    params = spec["params"][1]
    shifts = np.random.default_rng(234).normal(size=(2, len(sys.sites))) * .1
    waves = scan.wave_function([-.5, .95], params=params, onsite_deltas=shifts)
    assert isinstance(waves, list)
    assert waves[0].shape == (2, 0, len(sys.sites))
    assert scan.stats["method"] == "quadtree"
    for i, row in enumerate(shifts):
        ref = _perturbed_ref(sys, params, delta=row)
        _close(waves[1][i], _data("wave_function", kwant.wave_function(ref, .95, params=params)))


@cuda
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("persistent", [False, True])
def test_reject_inaccurate_cudss_solution(monkeypatch, kind, persistent):
    """A wrong interior entry leaves the outgoing flux unchanged."""
    from _kwantgpu import cudss_batch, interior

    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    monkeypatch.setattr(interior, "_candidates", lambda *a: ())
    original = cudss_batch._Session.solve_only
    calls = []

    def corrupt(session, count):
        original(session, count)
        calls.append(count)
        if len(calls) == 1 or persistent:
            session.x[-1, 0, 22] += .1j

    monkeypatch.setattr(cudss_batch._Session, "solve_only", corrupt)
    sys = wire(4, 11)
    scan = kg.Scan(sys)
    shifts = np.random.default_rng(10).normal(size=(3, len(sys.sites))) * .1
    result = getattr(scan, kind)(1.51, onsite_deltas=shifts)
    assert calls == [3, 1]
    assert scan.stats["initial_residual"] > .01
    assert scan.stats["residual_retries"] == scan.stats["cudss_refinements"] == 1
    assert scan.stats["cpu_retries"] == int(persistent)
    for row, shift in zip(result, shifts):
        ref = _perturbed_ref(sys, {}, delta=shift)
        _close(row, _data(kind, getattr(kwant, kind)(ref, 1.51)))


@cuda
def test_cudss_refinement_failure(monkeypatch):
    from _kwantgpu import cudss_batch, interior

    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    monkeypatch.setattr(interior, "_candidates", lambda *a: ())
    original = cudss_batch._Session.solve_only
    calls = []

    def fail(session, count):
        calls.append(count)
        if len(calls) <= 2:
            raise RuntimeError("CUDSS_STATUS_IR_FAILED")
        original(session, count)

    monkeypatch.setattr(cudss_batch._Session, "solve_only", fail)
    sys = wire(4, 11)
    scan = kg.Scan(sys)
    shifts = np.zeros((2, len(sys.sites)))
    ref = kwant.ldos(sys, 1.51)
    result = scan.ldos(1.51, onsite_deltas=shifts)
    assert calls == [2, 1, 1]
    assert scan.stats["cpu_retries"] == 1
    assert scan.stats["cudss_refinements"] == 2
    _close(result, np.stack([ref, ref]))
    _close(scan.ldos(1.51, onsite_deltas=shifts), result)


@cuda
def test_wide_disordered_strip_refinement(monkeypatch):
    """A small flux defect alone cannot validate a near-pole sparse solve."""
    from benchmarks.integration import bulk
    from benchmarks.batch_large import _build_perturbed_ref
    from _kwantgpu import cudss_residual, interior

    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    monkeypatch.setattr(interior, "_candidates", lambda *a: ())
    sys = bulk(180, 360, 2)
    e = np.linspace(.5, 2.5, 64)[32]
    row = np.random.default_rng(32).uniform(-.15, .15, (11, len(sys.sites)))[10]
    ref = _build_perturbed_ref(sys, {}, row, None)
    scan = kg.Scan(sys)
    for kind in KINDS:
        result = getattr(scan, kind)(e, onsite_deltas=row[None], chunk_bytes=2**30)
        assert scan.stats["method"] == "cudss"
        assert scan.stats["residual"] <= cudss_residual.LIMIT
        assert scan.stats["cpu_retries"] == 0
        _close(result[0], _data(kind, getattr(kwant, kind)(ref, e)))
        scan.clear()
