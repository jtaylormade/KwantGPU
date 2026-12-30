"""Per-device Kwant parameters, checked against independent stock solves."""
import kwant
import numpy as np
import pytest

import kwantgpu as kg
from _kwantgpu import routing
from benchmarks import smatrix_transmission_matrix as transmissions
from majorana import SIGMA_X, TAU_X, TAU_Z, TAU_Z_SIGMA_Y
from test_cudss_batch import _perturbed_ref
from test_kwantgpu import cuda


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=cuda)])
def backend(request, monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", request.param)
    return request.param


def strip(length, width, hop, onsite=4., *, hole=False, hall=False):
    lat = kwant.lattice.square(norbs=1)
    system = kwant.Builder()
    system[(lat(x, y) for x in range(length) for y in range(width)
            if not hole or (x-length//2)**2+(y-width//2)**2 > 2)] = onsite
    system[lat.neighbors()] = -1.
    system[kwant.builder.HoppingKind((1, 0), lat)] = hop
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = 4.
    lead[lat.neighbors()] = -1.
    system.attach_lead(lead)
    system.attach_lead(lead.reversed())
    if hall:
        top = kwant.Builder(kwant.TranslationalSymmetry((0, 1)))
        top[(lat(x, 0) for x in range(length//2-2, length//2+2))] = 4.
        top[lat.neighbors()] = -1.
        system.attach_lead(top)
        system.attach_lead(top.reversed())
    return system.finalized()


def hopping(a, b, dt):
    return -1 + dt[tuple(a.tag)]


def compare(scan, energy, cols, shared=None, *, shifts=None, retry=True, budget=256 << 20):
    t = scan.batch_devices(energy, params=shared, device_params=cols,
                           onsite_deltas=shifts, chunk_bytes=budget, retry=retry)
    points = shared if isinstance(shared, list) else [shared or {}]
    energies = np.broadcast_to(energy, len(points))
    shaped = t.reshape(len(t), len(points), *t.shape[-2:])
    errors, through = [], []
    for i, row in enumerate(shaped):
        for p, e, actual in zip(points, energies, row):
            point = dict(p, **{k: v[i] for k, v in cols.items()})
            system = scan.system
            if shifts is not None:
                system = _perturbed_ref(system, point, delta=shifts[i])
            expected = transmissions(kwant.smatrix(system, e, params=point))
            errors.append(np.max(abs(expected-actual)))
            through.append(np.max(abs(expected-np.diag(np.diag(expected)))))
    print("parity", scan.stats.get("backend"), scan.stats.get("reduction"),
          scan.stats.get("algorithm", scan.stats.get("solver")), scan.precision,
          list(cols), len(errors), "median/max", np.median(errors), max(errors),
          "median T", np.median(through), "compiled", scan.stats.get("compiled"))
    assert np.median(through) > .01
    assert max(errors) < 1e-10
    return t


@pytest.mark.parametrize("compile,count", [(False, 8), (True, 1), (True, 64), (True, 1024)])
def test_wire(backend, compile, count):
    lat = kwant.lattice.chain(norbs=1)
    wire = kwant.Builder()
    calls = 0

    def hop(a, b, t, dt):
        nonlocal calls
        calls += 1
        return -t + dt[a.tag[0]]

    wire[(lat(i) for i in range(12))] = 2.
    wire[lat.neighbors()] = hop
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1,)))
    lead[lat(0)] = 2.
    lead[lat.neighbors()] = -1.
    wire.attach_lead(lead)
    wire.attach_lead(lead.reversed())
    scan = kg.Scan(wire.finalized(), compile=compile)
    rng = np.random.default_rng(73)
    cols = dict(dt=rng.normal(0, .04, (count, 12)), t=rng.uniform(.98, 1.02, count))
    if count > 2:
        cols["dt"][:2, 3] = cols["t"][:2]
    a = compare(scan, 1.37, cols, retry=False)
    if compile:
        assert calls == 11 * (count + 1)
    assert scan.stats["compiled"] == compile
    if compile:
        before = calls
        cols["dt"][:, 3] = .48
        b = scan.batch_devices(1.37, device_params=cols)
        assert before == calls
        assert not np.allclose(a, b)
        ref = kwant.smatrix(scan.system, 1.37, params={k: v[0] for k, v in cols.items()})
        np.testing.assert_allclose(b[0], transmissions(ref), atol=1.e-10, rtol=0)


@pytest.mark.parametrize("shape", ["strip", "hole", "hall"])
@pytest.mark.parametrize("precision", ["float64", "mixed"])
def test_disorder(backend, shape, precision):
    def hop(a, b, dt, phase):
        x, y = a.tag
        return (-1 + dt[x, y]) * np.exp(1j*phase[x, y])

    def onsite(s, u, gate):
        return 4 + u[tuple(s.tag)] + .1*np.exp(gate*s.tag[0]/20)

    system = strip(20, 8, hop, onsite, hole=shape == "hole", hall=shape == "hall")
    scan = kg.Scan(system, compile=True, precision=precision)
    rng = np.random.default_rng(91)
    u, a, b, phase = rng.normal(0, .05, (4, 8, 20, 8))
    cols = dict(dt=a+1j*b, phase=phase, u=u)
    points = [dict(gate=g) for g in (-.1, .2)]
    compare(scan, [1.37, 1.48], cols, points, shifts=rng.normal(0, .01, (8, len(system.sites))),
            budget=200 << 10)
    assert scan.stats["compiled"]
    indices = tuple(np.array([site.tag for site in system.sites]).T)
    via_delta = scan.batch_devices(1.37, params=points[0], device_params=dict(cols, u=u*0),
                                   onsite_deltas=u[(slice(None), *indices)])
    via_array = compare(scan, 1.37, cols, points[0])
    np.testing.assert_allclose(via_delta, via_array, atol=1.e-10, rtol=0)


def test_majorana(backend):
    lat = kwant.lattice.chain(norbs=4)
    wire = kwant.Builder()

    def onsite(site, pairing, noise):
        i = site.tag[0]
        return .5*TAU_Z + .13*SIGMA_X + pairing[i]*TAU_X + noise[i, :, :]

    def hop(a, b, dt):
        return (-1+dt[a.tag[0]])*TAU_Z - .17j*TAU_Z_SIGMA_Y

    wire[(lat(i) for i in range(16))] = onsite
    wire[lat.neighbors()] = hop
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1,)), conservation_law=-TAU_Z)
    lead[lat(0)] = .5*TAU_Z + .13*SIGMA_X
    lead[lat.neighbors()] = -TAU_Z
    wire.attach_lead(lead)
    wire.attach_lead(lead.reversed())
    scan = kg.Scan(wire.finalized(), compile=True)
    rng = np.random.default_rng(70)
    z = rng.normal(0, .012, (8, 16, 4, 4)) + 1j*rng.normal(0, .012, (8, 16, 4, 4))
    cols = dict(pairing=rng.normal(.1, .03, (8, 16)), dt=rng.normal(0, .03, (8, 16)),
                noise=z+z.conj().swapaxes(-1, -2))
    compare(scan, .22, cols)
    assert scan.stats["compiled"]
    cols["noise"][3, 1, 1, 2] += .3j
    with pytest.raises(ValueError, match="Hermitian"):
        scan.batch_devices(.22, device_params=cols)


@cuda
@pytest.mark.parametrize("kind", ["real", "fused", "apf", "quadtree"])
def test_tree(monkeypatch, kind):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    if kind == "quadtree":
        n, w, count = 128, 64, 8
    else:
        monkeypatch.setattr(routing, "fixed_tree", lambda *_: kind)
        n, w, count = 26, 7, 32
    system = strip(n, w, hopping)
    scan = kg.Scan(system, compile=True)
    rng = np.random.default_rng(19)
    a = rng.normal(0, .027, (count, n, w))
    if kind in ("fused", "apf"):
        a = a + 1j*rng.normal(0, .02, a.shape)
    a[:2, n//2, 2] = 1.
    compare(scan, 1.37, dict(dt=a))
    assert scan.stats["reduction"] == "quadtree"
    if kind != "quadtree":
        assert scan.stats["algorithm"] == kind


@cuda
@pytest.mark.parametrize("precision,count", [("float64", 8), ("mixed", 8), ("float64", 32)])
def test_cube(monkeypatch, precision, count):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    lat = kwant.lattice.cubic(norbs=1)
    wire = kwant.Builder()
    wire[(lat(x, y, z) for x in range(12) for y in range(12) for z in range(12))] = 6.
    wire[lat.neighbors()] = hopping
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0, 0)))
    lead[(lat(0, y, z) for y in range(12) for z in range(12))] = 6.
    lead[lat.neighbors()] = -1.
    wire.attach_lead(lead)
    wire.attach_lead(lead.reversed())
    scan = kg.Scan(wire.finalized(), compile=True, precision=precision)
    dt = np.random.default_rng(0).normal(0, .03, (count, 12, 12, 12))
    dt[0, 2, 3, 6] = 1.
    compare(scan, 1.51, dict(dt=dt))
    if count == 8:
        assert scan.stats["solver"] == "cudss_batch"
    else:
        assert scan.stats["reduction"] == "quadtree" and scan.stats["prepared"]


def test_objects_and_cache(backend):
    def onsite(site, salt, lookup, func, u, branch):
        x, y = site.tag
        value = func(u[x, y]) if branch else -.1
        return 4. + lookup[site] + value + .1*kwant.digest.uniform(repr(site), salt)

    system = strip(8, 3, -1., onsite)
    scan = kg.Scan(system, compile=True)
    rng = np.random.default_rng(26)
    cols = dict(salt=["a", "b", "c"], lookup=[dict.fromkeys(system.sites, t)
                for t in (.03, .12, -.1)], func=[np.sin, abs, np.cos],
                branch=np.array([True, False, True]), u=rng.normal(0, .1, (3, 8, 3)))
    compare(scan, 1.4, cols)
    assert not scan.stats["compiled"]
    p = {k: v[0] for k, v in cols.items()}
    a = scan.transmissions(1.4, params=[p])
    p["u"][5, 1] += .7
    p["lookup"][system.sites[0]] += .25
    b = scan.transmissions(1.4, params=[p])
    assert not np.allclose(a, b)
    np.testing.assert_allclose(b[0], transmissions(kwant.smatrix(system, 1.4, params=p)),
                               atol=1e-10, rtol=0)
    compare(scan, 1.4, cols)


def test_shared_and_varying(backend):
    def hop(a, b, dt, gate):
        return -1 + dt[tuple(a.tag)]*np.exp(gate)

    system = strip(12, 4, hop)
    scan = kg.Scan(system, compile=True)
    dt = np.random.default_rng(5).normal(0, .04, (8, 12, 4))
    for shared in (True, False):
        common = dt[0]
        pts = [dict(dt=common if shared else x, gate=i/40) for i, x in enumerate(dt)]
        es = np.linspace(1.32, 1.49, len(pts))
        matrices = scan(es, params=pts)
        stats = scan.stats.copy()
        if shared:
            assert stats["compiled"]
        surface = scan.surface_smatrix(es, params=pts)
        ts = scan.transmissions(es, params=pts)
        grid = scan.grid(1.32, fixed=dict(gate=0.), dt=[p["dt"] for p in pts])
        errors = []
        for e, p, s, z, t, g in zip(es, pts, matrices, surface, ts, grid):
            stock = kwant.smatrix(system, e, params=p)
            stock_grid = kwant.smatrix(system, 1.32, params=dict(p, gate=0.))
            errors.append([np.max(abs(stock.data-s.data)), np.max(abs(transmissions(stock)-t)),
                           abs(stock.transmission(1, 0)-z.transmission(1, 0)),
                           np.max(abs(stock_grid.data-g.data))])
        print("amplitudes/T/surface/grid", backend, stats["method"], shared, len(es),
              np.max(errors, axis=0))
        assert np.max(errors) < 1e-10


def test_lead_and_observables(backend):
    lat = kwant.lattice.chain(norbs=1)
    wire = kwant.Builder()
    wire[(lat(i) for i in range(12))] = lambda site, u: 2. + u[site.tag[0]]
    wire[lat.neighbors()] = -1.
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1,)))
    lead[lat(0)] = lambda site, v: 2. + v[0]
    lead[lat.neighbors()] = -1.
    wire.attach_lead(lead)
    wire.attach_lead(lead.reversed())
    system = wire.finalized()
    scan = kg.Scan(system, compile=True)
    cols = dict(v=np.arange(8)[:, None]*.05, u=np.random.default_rng(0).normal(0, .08, (8, 12)))
    compare(scan, 1.37, cols)
    points = [dict(v=v, u=u) for v, u in zip(cols["v"], cols["u"])]
    for _ in range(2):
        sols = scan(1.37, params=points)
        for s, p in zip(sols, points):
            stock = kwant.smatrix(system, 1.37, params=p)
            np.testing.assert_allclose(s.data, stock.data, atol=1.e-10, rtol=0)
        p = points[0]
        for name in ("wave_function", "ldos", "greens_function"):
            def data(result):
                if name == "wave_function":
                    return result(0)
                return result.data if name == "greens_function" else result
            actual = getattr(scan, name)(1.37, params=p)
            expected = getattr(kwant, name)(system, 1.37, params=p)
            np.testing.assert_allclose(data(actual), data(expected), atol=1e-10, rtol=0)
        cols["v"][0, 0] += .3
        cols["u"][0, 7] -= .2


def test_inputs(backend):
    scan = kg.Scan(strip(8, 3, hopping), compile=True)
    a = np.ones((8, 8, 3))*.05
    for kwargs, message in [
        (dict(device_params=dict(dt=a, other=a[:2])), "first axis"),
        (dict(device_params=dict(dt=a), onsite_deltas=np.zeros((2, 24))), "axis"),
        (dict(device_params=dict(dt=a), params=dict(dt=a[0])), "both"),
        (dict(device_params=dict(wrong=a)), "Missing.*dt.*unknown.*wrong"),
        (dict(device_params=dict(dt=a[:0])), "nonempty"),
        (dict(device_params=dict(dt=.3)), "axis"),
    ]:
        with pytest.raises(ValueError, match=message):
            scan.batch_devices(1.37, **kwargs)
    a[-1, 3, 2] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        scan.batch_devices(1.37, device_params=dict(dt=a))


def test_int_bool(backend):
    system = strip(12, 5, lambda a, b, mask, v: -1. + mask[a.tag[0]]*.05*v[a.tag[1]])
    scan = kg.Scan(system, compile=True)
    rng = np.random.default_rng(51)
    cols = dict(mask=rng.random((8, 12)) > .5, v=rng.integers(-2, 3, size=(8, 5)))
    compare(scan, 1.37, cols)
    assert scan.stats["compiled"]


@cuda
def test_device_arrays(monkeypatch):
    import cupy as cp
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    system = strip(16, 5, hopping)
    scan = kg.Scan(system, compile=True)
    a = np.random.default_rng(61).normal(0, .07, (8, 16, 5))
    expected = compare(scan, 1.37, dict(dt=a))

    class Tensor:
        def __dlpack__(self, **kw):
            return gpu.__dlpack__(**kw)

        def __dlpack_device__(self):
            return gpu.__dlpack_device__()

    gpu = cp.asarray(a)
    for col in (gpu, Tensor()):
        value = scan.batch_devices(1.37, device_params=dict(dt=col), out="cupy")
        np.testing.assert_allclose(value.get(), expected, atol=1.e-10, rtol=0)


def test_numeric_branch(backend):
    def hop(a, b, dt):
        x, y = a.tag
        return -1+dt[x, y] if dt[x, y] > 0 else -.98

    scan = kg.Scan(strip(9, 4, hop), compile=True)
    dt = np.random.default_rng(7).normal(0, .07, (8, 9, 4))
    compare(scan, 1.37, dict(dt=dt))
    assert not scan.stats["compiled"]


def test_chunk_retries(backend, monkeypatch):
    from _kwantgpu.surface import TransmissionBatch
    scan = kg.Scan(strip(8, 3, hopping), compile=True)
    dt = np.random.default_rng(0).normal(0, .07, (4, 8, 3))
    options = dict(device_params=dict(dt=dt), chunk_bytes=12000)
    es = [1.31, 1.42]
    expected = np.asarray([[transmissions(kwant.smatrix(scan.system, e, params=dict(dt=v)))
                            for e in es] for v in dt])
    monkeypatch.setattr(TransmissionBatch, "_retry_mask",
                        lambda self, shape: self.xp.ones(shape, self.xp.int32))
    with pytest.warns(RuntimeWarning, match="8 flagged"):
        scan.batch_devices(es, **options, retry=False)
    assert scan.stats["flagged_indices"] == [(i, j) for i in range(4) for j in range(2)]
    with pytest.warns(RuntimeWarning, match="8 flagged"):
        scan.batch_devices(es, device_params=dict(dt=[dt[0]]*4), retry=False)
    assert scan.stats["flagged_indices"] == [(i, j) for i in range(4) for j in range(2)]

    def fail(*args):
        raise ArithmeticError("force stock recovery")

    monkeypatch.setattr(TransmissionBatch, "_fold_values", fail)
    monkeypatch.setattr(TransmissionBatch, "_shifted_values", fail)
    got = scan.batch_devices(es, **options)
    assert scan.stats["stock_retries"] == 8
    np.testing.assert_allclose(got, expected, atol=1.e-10, rtol=0)


@cuda
def test_spatial_tree(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    scan = kg.Scan(strip(128, 64, hopping), compile=True)
    dt = np.random.default_rng(7).normal(0, .02, (32, 128, 64))
    compare(scan, 1.37, dict(dt=dt), budget=768 << 20)
    assert scan.stats["algorithm"] == "real"


def test_shared_object_and_gate(backend):
    system = strip(10, 3, lambda a, b, dt, gate: -1+dt[tuple(a.tag)]*np.exp(gate))
    scan = kg.Scan(system, compile=True)
    common = np.random.default_rng(7).normal(0, .05, (10, 3))
    gates = np.linspace(-.08, .07, 8)
    a = compare(scan, 1.37, dict(gate=gates), dict(dt=common))
    assert scan.stats["compiled"]
    common[2, 1] += .4
    b = compare(scan, 1.37, dict(gate=gates, dt=[common]*len(gates)))
    assert not np.allclose(a, b)
    assert scan.stats["compiled"]


def test_shared_key_types():
    from _kwantgpu.expressions import point_key

    a = np.arange(6, dtype=np.int64)
    key = point_key(dict(x=a))
    assert key == point_key(dict(x=a.copy()))
    assert key != point_key(dict(x=a.view(np.float64)))
    assert key != point_key(dict(x=a.reshape(2, 3)))
    for value in ("salt", b"salt", False, 1j, None):
        assert point_key(dict(x=value)) is not None
    for value in (dict(), [], object(), np.sin, a.astype(object)):
        assert point_key(dict(x=value)) is None


@pytest.mark.parametrize("mode", ["devices", "shifts", "sweep"])
def test_shared_snapshot(backend, mode):
    def onsite(site, u, gate):
        return 4 + gate + u[tuple(site.tag)]

    system = strip(9, 4, hopping, onsite)
    scan = kg.Scan(system, compile=True)
    rng = np.random.default_rng(16)
    a, b, dt, dt2 = rng.normal(0, .05, (4, 9, 4))
    shifts = rng.normal(0, .02, (2, len(system.sites)))

    def run(u):
        shared = dict(u=u, gate=.03)
        if mode == "sweep":
            points = [dict(shared, dt=dt, gate=g) for g in (.03, -.05)]
            t = scan.transmissions(1.37, params=points)
            plan = scan.plan
            matrices = scan.grid(1.37, fixed=dict(u=u.copy(), dt=dt), gate=[.03, -.05])
            assert scan.plan is plan
        else:
            options = dict(device_params=dict(dt=np.stack([dt, dt2]))) if mode == "devices" else {}
            if not options:
                shared["dt"] = dt
            t = scan.batch_devices(1.37, params=shared, onsite_deltas=shifts, **options)
            points = [dict(shared, dt=h) for h in (dt, dt2 if options else dt)]
            plan = scan._device_batch[1] if options else scan.plan
        assert plan is not None
        for i, p in enumerate(points):
            f = system if mode == "sweep" else _perturbed_ref(system, p, delta=shifts[i])
            ref = kwant.smatrix(f, 1.37, params=p)
            np.testing.assert_allclose(t[i], transmissions(ref), atol=1e-10, rtol=0)
            if mode == "sweep":
                np.testing.assert_allclose(matrices[i].data, ref.data, atol=1e-10, rtol=0)
        return plan

    saved = a.copy()
    first = run(a)
    assert run(a) is first
    assert run(a.copy(order="F")) is first
    a[4, 2] += .45
    assert run(saved) is first
    second = run(a)
    assert second is not first
    assert run(b) is not second
    run(a)
    a[4, 2] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        run(a)


def test_object_sweep_with_shifts(backend):
    def hop(a, b, dt, gate):
        return (-1 if gate < 0 else -.98) + dt[tuple(a.tag)]

    system = strip(10, 4, hop)
    scan = kg.Scan(system, compile=True)
    rng = np.random.default_rng(7)
    shifts = rng.normal(0, .04, (4, len(system.sites)))
    a, b = rng.normal(0, .02, (2, 10, 4))
    for second in (a, b):
        points = [dict(gate=-1, dt=a), dict(gate=1, dt=second)]
        surface = scan.surface_smatrix(1.37, params=points)
        t = scan.batch_devices(1.37, params=points, onsite_deltas=shifts)
        assert t.shape == (4, 2, 2, 2)
        for j, point in enumerate(points):
            ref = kwant.smatrix(system, 1.37, params=point)
            assert abs(surface[j].transmission(1, 0) - ref.transmission(1, 0)) < 1.e-10
            for i, shift in enumerate(shifts):
                shifted = _perturbed_ref(system, point, delta=shift)
                expected = kwant.smatrix(shifted, 1.37, params=point)
                np.testing.assert_allclose(t[i, j], transmissions(expected), atol=1e-10, rtol=0)


def test_cpu_general(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")
    from _kwantgpu import compiled
    monkeypatch.setattr(compiled, "_chain_layout", lambda *a: None)
    scan = kg.Scan(strip(12, 5, hopping), compile=True)
    compare(scan, 1.37, dict(dt=np.random.default_rng(3).normal(0, .05, (8, 12, 5))))
    assert scan.stats["solver"] == "kwant"


def test_complex_slices_and_oneway(backend, monkeypatch):
    monkeypatch.setenv("KWANTGPU_CHAIN_ORDER", "oneway")

    def hop(a, b, noise):
        x, y = a.tag
        row = noise[x, :]
        return -1 + np.sin(row.real)[y] + .5j * np.imag(row)[y]

    scan = kg.Scan(strip(18, 7, hop), compile=True)
    a, b = np.random.default_rng(9).normal(0, .04, (2, 8, 18, 7))
    compare(scan, 1.37, dict(noise=a+1j*b))
    assert scan.stats["compiled"] and scan.stats["chain_order"] == "oneway"
