"""Tests for opt-in FP32 (complex64 / float32) Scan and batch_devices support."""
import kwant
import numpy as np
import pytest

import kwantgpu as kg
import majorana
import standard_models as sm
from benchmark_compiled import cavity
from qpc import qpc_points, qpc_system
from test_kwantgpu import cuda


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=cuda)])
def backend(monkeypatch, request):
    monkeypatch.setenv("KWANTGPU_BACKEND", request.param)
    return request.param


def _make_strip(width=8, length=12):
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(length) for y in range(width))] = 4.0
    syst[lat.neighbors()] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = 4.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def test_precision_normalization():
    wire = majorana.make_wire(n=10, disorder=0.0, eta=1e-4)
    assert kg.Scan(wire).precision == "float64"
    for spec in ("float64", "FLOAT64", "fp64", "FP64", np.float64, np.dtype(np.float64)):
        assert kg.Scan(wire, precision=spec).precision == "float64"
    for spec in ("float32", "FLOAT32", "fp32", "FP32", np.float32, np.dtype(np.float32)):
        assert kg.Scan(wire, precision=spec).precision == "float32"
    for bad in ("float16", "complex64", "fp16", float, np.complex64, None, 32, True):
        with pytest.raises(ValueError):
            kg.Scan(wire, precision=bad)


def test_fp32_majorana_wire(backend):
    wire = majorana.make_wire(n=20, disorder=0.0, eta=1e-4)
    pts = [majorana.point(mu=mu, vz=0.8, energy=0.0) for mu in np.linspace(0.0, 1.0, 12)]
    s64 = kg.Scan(wire, affine=True, check_hermiticity=False)
    s32 = kg.Scan(wire, affine=True, check_hermiticity=False, precision="float32")
    t64 = s64.transmissions(0.0, params=pts)
    t32 = s32.transmissions(0.0, params=pts)
    assert t64.dtype == np.float64
    assert t32.dtype == np.float32
    assert s32.stats["precision"] == "float32"
    assert np.isfinite(t32).all()
    assert np.max(np.abs(t32 - t64)) < 1e-2


def test_fp32_qpc_diagonal(backend):
    sys = qpc_system(12)
    pts = [dict(gate=g, bond=b) for g, b in qpc_points(12, points=12)]
    s64 = kg.Scan(sys, affine=True)
    s32 = kg.Scan(sys, affine=True, precision="float32")
    t64 = s64.transmissions(0.37, params=pts)
    t32 = s32.transmissions(0.37, params=pts)
    assert t64.dtype == np.float64
    assert t32.dtype == np.float32
    assert np.isfinite(t32).all()
    assert np.max(np.abs(t32 - t64)) < 1e-2


def test_fp32_cavity_local(backend):
    sys = cavity()
    pts = [dict(gate=g, bond=0.6 * np.cos(4 * g)) for g in np.linspace(-0.5, 1.5, 8)]
    s64 = kg.Scan(sys)
    s32 = kg.Scan(sys, precision="float32")
    t64 = s64.transmissions(1.2, params=pts)
    t32 = s32.transmissions(1.2, params=pts)
    assert t64.dtype == np.float64
    assert t32.dtype == np.float32
    assert s64.plan.method == "local"
    assert s32.plan.method == "local"
    assert np.isfinite(t32).all()
    assert np.max(np.abs(t32 - t64)) < 1e-2


def test_fp32_rashba12_btri(backend):
    sys = sm.rashba_system(12)
    pts = [dict(alpha=float(a), vg=2.0) for a in np.linspace(0.2, 0.9, 8)]
    s64 = kg.Scan(sys, compile=True)
    s32 = kg.Scan(sys, compile=True, precision="float32")
    t64 = s64.transmissions(-2.6399, params=pts)
    t32 = s32.transmissions(-2.6399, params=pts)
    assert t64.dtype == np.float64
    assert t32.dtype == np.float32
    assert np.isfinite(t32).all()
    assert np.max(np.abs(t32 - t64)) < 1e-2


def test_fp32_hall12_btri_side(backend):
    sys = sm.hall_system(12)
    pts = [dict(phi=float(p)) for p in np.linspace(0.035, 0.095, 8)]
    e = sm.energy("hall", 12)
    s64 = kg.Scan(sys, compile=True)
    s32 = kg.Scan(sys, compile=True, precision="float32")
    t64 = s64.transmissions(e, params=pts)
    t32 = s32.transmissions(e, params=pts)
    assert t64.dtype == np.float64
    assert t32.dtype == np.float32
    assert np.isfinite(t32).all()
    assert np.max(np.abs(t32 - t64)) < 1e-2


def test_fp32_batch_devices_cpu_and_cuda(backend):
    rng = np.random.default_rng(123)
    strip = _make_strip(8, 12)
    V = (0.3 * rng.standard_normal((16, len(strip.sites)))).astype(np.float32)
    s64 = kg.Scan(strip, affine=True)
    s32 = kg.Scan(strip, affine=True, precision="float32")
    t64 = s64.batch_devices(1.5, onsite_deltas=V)
    t32 = s32.batch_devices(1.5, onsite_deltas=V)
    assert t64.dtype == np.float64
    assert t32.dtype == np.float32
    assert np.isfinite(t32).all()
    assert np.max(np.abs(t32 - t64)) < 1e-2

    # Override precision on an existing Scan instance cleanly.
    t32_ov = s64.batch_devices(1.5, onsite_deltas=V, precision="float32")
    assert t32_ov.dtype == np.float32
    assert np.max(np.abs(t32_ov - t32)) == 0.0
    t64_again = s64.batch_devices(1.5, onsite_deltas=V)
    assert t64_again.dtype == np.float64
    assert np.max(np.abs(t64_again - t64)) == 0.0


def test_fp32_batch_devices_majorana_and_complex_deltas(backend):
    rng = np.random.default_rng(7)
    n_maj = 20
    wire = majorana.make_wire(n=n_maj, disorder=0.0, eta=1e-4)
    interior = np.array([i for i, s in enumerate(wire.sites) if 2 <= s.tag[0] < n_maj - 2], dtype=np.intp)
    p = majorana.point(mu=0.5, vz=0.8, energy=0.0)
    V_r = (0.4 * rng.standard_normal((16, len(interior)))).astype(np.float32)
    V_c = (V_r + 1j * 0.01 * rng.standard_normal(V_r.shape)).astype(np.complex64)
    s64 = kg.Scan(wire, affine=True, check_hermiticity=False)
    s32 = kg.Scan(wire, affine=True, check_hermiticity=False, precision="float32")
    t64_r = s64.batch_devices(0.0, params=p, onsite_deltas=V_r, sites=interior, matrix_term=majorana.TAU_Z)
    t32_r = s32.batch_devices(0.0, params=p, onsite_deltas=V_r, sites=interior, matrix_term=majorana.TAU_Z)
    assert t32_r.dtype == np.float32 and np.isfinite(t32_r).all()
    assert np.max(np.abs(t32_r - t64_r)) < 1e-2

    t64_c = s64.batch_devices(0.0, params=p, onsite_deltas=V_c, sites=interior, matrix_term=majorana.TAU_Z)
    t32_c = s32.batch_devices(0.0, params=p, onsite_deltas=V_c, sites=interior, matrix_term=majorana.TAU_Z)
    assert t32_c.dtype == np.float32 and np.isfinite(t32_c).all()
    assert np.max(np.abs(t32_c - t64_c)) < 1e-2


@cuda
def test_fp32_zero_copy_cupy_and_dlpack(monkeypatch):
    import cupy as cp
    from _kwantgpu.surface import _to_backend_array

    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    rng = np.random.default_rng(42)
    strip = _make_strip(8, 12)
    V_np = (0.3 * rng.standard_normal((16, len(strip.sites)))).astype(np.float32)
    V_cp = cp.asarray(V_np, dtype=cp.float32)

    # Verify _to_backend_array preserves exact GPU pointer for CuPy and DLPack.
    v_conv = _to_backend_array(V_cp, cp)
    assert v_conv.data.ptr == V_cp.data.ptr
    assert v_conv.dtype == cp.float32

    scan32 = kg.Scan(strip, affine=True, precision="float32")
    scan64 = kg.Scan(strip, affine=True, precision="float64")
    out_cp = scan32.batch_devices(1.5, onsite_deltas=V_cp, out="cupy")
    assert isinstance(out_cp, cp.ndarray)
    assert out_cp.dtype == cp.float32
    assert bool(cp.isfinite(out_cp).all())

    out_dl = scan32.batch_devices(1.5, onsite_deltas=V_cp, out="dlpack")
    assert out_dl.dtype == cp.float32
    roundtrip = cp.from_dlpack(out_dl)
    assert roundtrip.data.ptr == out_dl.data.ptr
    assert roundtrip.dtype == cp.float32

    # Pass DLPack float32 tensor back as input (zero-copy).
    class _DLWrap:
        def __init__(self, arr):
            self._arr = arr
        def __dlpack__(self, **kw):
            return self._arr.__dlpack__(**kw)
        def __dlpack_device__(self):
            return self._arr.__dlpack_device__()

    V_dl = _DLWrap(V_cp)
    v_from_dl = _to_backend_array(V_dl, cp)
    assert v_from_dl.data.ptr == V_cp.data.ptr
    assert v_from_dl.dtype == cp.float32

    out_from_dl = scan32.batch_devices(1.5, onsite_deltas=V_dl, out="cupy")
    assert out_from_dl.dtype == cp.float32
    assert np.max(np.abs(cp.asnumpy(out_from_dl) - cp.asnumpy(out_cp))) == 0.0

    ref64 = scan64.batch_devices(1.5, onsite_deltas=V_cp, out="numpy")
    assert ref64.dtype == np.float64
    assert np.max(np.abs(cp.asnumpy(out_cp) - ref64)) < 1e-2


@cuda
def test_fp32_cuda_kernels_preserve_dtype():
    import cupy as cp
    from _kwantgpu.block_cuda import (
        block_tridiag_join,
        diagonal_join,
        inject_device_deltas,
        reduce_edges,
    )
    from _kwantgpu.surface import transmissions

    rng = np.random.default_rng(99)
    # 1. reduce_edges (w=4)
    edges = cp.asarray(
        (rng.standard_normal((8, 7, 4, 4, 4)) + 1j * rng.standard_normal((8, 7, 4, 4, 4))).astype(np.complex64)
    )
    edges[:, :, 0] += 5.0 * cp.eye(4, dtype=cp.complex64)
    edges[:, :, 3] += 5.0 * cp.eye(4, dtype=cp.complex64)
    r = reduce_edges(edges)
    assert r.dtype == cp.complex64 and r.shape == (8, 4, 4, 4) and bool(cp.isfinite(r).all())

    # 2. diagonal_join (w=8, n=5)
    n, w, b = 5, 8, 4
    packed = cp.asarray(
        (rng.standard_normal((b, (n + 1) * w * w + 2 * n * w)) * 0.1).astype(np.complex64)
    )
    diag = packed[:, :(n + 1) * w * w].reshape(b, n + 1, w, w)
    diag += 4.0 * cp.eye(w, dtype=cp.complex64)
    d_out = diagonal_join(packed, n, w)
    assert d_out.dtype == cp.complex64 and d_out.shape == (b, (n + 1) // 2, 4, w, w)

    # 3. block_tridiag_join (w=8, bs=2, n=5)
    bs = 2
    nb = w // bs
    b2 = bs * bs
    stride = (n + 1) * (nb * b2 + 2 * (nb - 1) * b2) + n * 2 * nb * b2
    p_btri = cp.asarray((rng.standard_normal((b, stride)) * 0.05).astype(np.complex64))
    sl_d = p_btri[:, :(n + 1) * nb * b2].reshape(b, n + 1, nb, bs, bs)
    sl_d += 4.0 * cp.eye(bs, dtype=cp.complex64)
    b_out, ok = block_tridiag_join(p_btri, n, w, bs)
    assert b_out.dtype == cp.complex64 and bool(cp.all(ok == 1))

    # 4. inject_device_deltas (complex64 + float32 / complex64)
    base = cp.ones((2, 16), dtype=cp.complex64)
    dst_off = cp.asarray([0, 3, 7], dtype=np.int64)
    src_idx = cp.asarray([0, 1, 2], dtype=np.int32)
    d_r = cp.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=cp.float32).reshape(2, 3)
    d_c = d_r.astype(cp.complex64) + 1j * np.float32(0.5)
    coef = cp.asarray([1.0, -1.0, 1j], dtype=cp.complex64)
    o_r = inject_device_deltas(base, d_r, dst_off, src_idx, coef, b_count=2, m_count=2)
    o_c = inject_device_deltas(base, d_c, dst_off, src_idx, coef, b_count=2, m_count=2)
    assert o_r.dtype == cp.complex64 and o_c.dtype == cp.complex64

    # 5. transmissions (complex64 -> float32)
    ends = cp.asarray(
        (4.0 * np.eye(8)[None] + 0.1 * rng.standard_normal((4, 8, 8))).astype(np.complex64)
    )
    sigma = cp.asarray((-0.5j * np.eye(8)[None] * np.ones((4, 1, 1))).astype(np.complex64))
    tx = transmissions(ends, sigma, [4, 4], xp=cp)
    assert tx.dtype == cp.float32 and bool(cp.isfinite(tx).all())


@cuda
def test_fp32_nonfinite_batch_retries_only_failed_devices_in_fp64(monkeypatch):
    from _kwantgpu import surface as surface_mod

    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    rng = np.random.default_rng(123)
    strip = _make_strip(8, 12)
    V = (0.3 * rng.standard_normal((4, len(strip.sites)))).astype(np.float32)
    orig = surface_mod.transmissions
    calls = []

    def fake_transmissions(ends, sigma, sizes, xp=np):
        res = orig(ends, sigma, sizes, xp)
        calls.append((int(ends.shape[0]), str(ends.dtype)))
        if np.dtype(ends.dtype) == np.dtype(np.complex64):
            res = res.copy()
            res[1] = np.nan
        return res

    monkeypatch.setattr(surface_mod, "transmissions", fake_transmissions)
    scan32 = kg.Scan(strip, affine=True, precision="float32")
    got = scan32.batch_devices(1.5, onsite_deltas=V)
    assert got.dtype == np.float32
    assert np.isfinite(got).all()
    assert scan32.stats["fp32_fp64_retries"] == 1
    assert any(n == 1 and "complex128" in dt for n, dt in calls)
    ref = kg.Scan(strip, affine=True, precision="float64").batch_devices(
        1.5, onsite_deltas=V[1:2])
    np.testing.assert_array_equal(got[1:2], ref.astype(np.float32))


@cuda
def test_fp32_majorana_10000_nonfinite_retries_in_fp64(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    from benchmarks.devices import build_majorana_1d

    fsys, spec = build_majorana_1d(size="small", n=10000, points=64)
    mid = len(spec["params"]) // 2
    e0 = float(spec["energies"][mid])
    p0 = dict(spec["params"][mid])
    B = 128
    rng = np.random.default_rng(42)
    deltas = rng.uniform(-0.15, 0.15, size=(B, len(fsys.sites))).astype(np.float32)
    scan = kg.Scan(fsys, compile=True, precision="float32",
                   check_hermiticity=bool(spec["check_hermiticity"]))
    got = scan.batch_devices(e0, params=p0, onsite_deltas=deltas)
    assert got.dtype == np.float32
    assert np.isfinite(got).all()
    assert scan.stats["fp32_fp64_retries"] >= 1


@cuda
def test_wide_surface_decimate_fp32_cuda():
    import cupy as cp
    from _kwantgpu.block_cuda import block_tridiag_lead0
    from _kwantgpu.wide_surface import start_wide_surface

    # 1. block_tridiag_lead0 in complex64 matches complex128 to FP32 precision.
    n, w, bs = 8, 12, 2
    lat_h = np.zeros((n, w, w), dtype=np.complex128)
    lat_b = np.zeros((n, w, w), dtype=np.complex128)
    energies = np.linspace(0.5, 2.7, n)
    for k, e in enumerate(energies):
        h = (4.0 - e) * np.eye(w, dtype=np.complex128)
        for i in range(w - 1):
            h[i, i + 1] = -1.0
            h[i + 1, i] = -1.0
        lat_h[k] = h
        lat_b[k] = -np.eye(w, dtype=np.complex128)
    h64, b64 = cp.asarray(lat_h), cp.asarray(lat_b)
    l64, r64, a64, d64, ok64 = block_tridiag_lead0(h64, b64, bs)
    l32, r32, a32, d32, ok32 = block_tridiag_lead0(
        h64.astype(cp.complex64), b64.astype(cp.complex64), bs
    )
    assert l32.dtype == cp.complex64 and d32.dtype == cp.complex64
    assert bool(cp.all(ok64 == 1)) and bool(cp.all(ok32 == 1))
    assert float(cp.max(cp.abs(l32.astype(cp.complex128) - l64))) < 1e-4
    assert float(cp.max(cp.abs(r32.astype(cp.complex128) - r64))) < 1e-4
    assert float(cp.max(cp.abs(a32.astype(cp.complex128) - a64))) < 1e-4
    assert float(cp.max(cp.abs(d32.astype(cp.complex128) - d64))) < 1e-4

    # 2. start_wide_surface(decimate_fp32=True) matches FP64 with 0 fallbacks and finite outputs.
    sig64, fb64 = start_wide_surface(
        h64, b64, cp, hermitian=True, btri_bs=bs, decimate_fp32=False
    ).result()
    sig32, fb32 = start_wide_surface(
        h64, b64, cp, hermitian=True, btri_bs=bs, decimate_fp32=True
    ).result()
    assert fb64 == 0 and fb32 == 0
    assert bool(cp.isfinite(sig32).all())
    assert float(cp.max(cp.abs(sig32 - sig64))) < 5e-4

    # 3. Non-block-tridiagonal dense perturbation falls back cleanly with finite outputs.
    rng = np.random.default_rng(7)
    pert = rng.standard_normal((n, w, w)) + 1j * rng.standard_normal((n, w, w))
    pert = 0.05 * (pert + pert.swapaxes(-1, -2).conj())
    h_dense = cp.asarray(lat_h + pert)
    sig64_d, fb64_d = start_wide_surface(
        h_dense, b64, cp, hermitian=True, btri_bs=0, decimate_fp32=False
    ).result()
    sig32_d, fb32_d = start_wide_surface(
        h_dense, b64, cp, hermitian=True, btri_bs=0, decimate_fp32=True
    ).result()
    assert bool(cp.isfinite(sig32_d).all())
    assert float(cp.max(cp.abs(sig32_d - sig64_d))) < 5e-4


@cuda
def test_fp32_hall48_decimate_end_to_end(monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    sys, calls = sm.make_case("hall", 48, 96)
    es = [c["energy"] for c in calls]
    pts = [c["params"] for c in calls]
    s64 = kg.Scan(sys, compile=True, precision="float64")
    s32 = kg.Scan(sys, compile=True, precision="float32")
    t64 = s64.transmissions(es, params=pts)
    t32 = s32.transmissions(es, params=pts)
    assert t32.dtype == np.float32
    assert np.isfinite(t32).all()
    assert s32.stats["lead_fallbacks"] == 0
    assert np.max(np.abs(t32 - t64)) < 5e-2
