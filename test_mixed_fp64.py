"""Opt-in FP64-via-FP32 ("mixed") precision: Ozaki INT8 GEMM, FP32-LU refinement, Scan wiring.

Every end-to-end check compares against unmodified stock Kwant FP64 with
``atol=1e-8, rtol=0``. The default ``precision="float64"`` path must stay
bit-identical to the native kernels.
"""
import kwant
import numpy as np
import pytest

import benchmark_standard as bs
import kwantgpu as kg
import standard_models as sm
from _kwantgpu.precision import is_low_fp64_gpu, normalize_precision
from test_kwantgpu import cuda

ATOL = 1e-8


# ---------------------------------------------------------------- normalization
def test_precision_aliases():
    for spec in ("mixed", "MIXED", "fp64_fp32", "fp64_emulated", "emulated"):
        assert normalize_precision(spec) == "mixed"
    for spec in ("float64", "fp64", np.float64):
        assert normalize_precision(spec) == "float64"
    for spec in ("float32", "fp32", np.float32):
        assert normalize_precision(spec) == "float32"
    expect = "mixed" if is_low_fp64_gpu() else "float64"
    assert normalize_precision("auto_fp64") == expect
    for bad in ("float16", "auto", None, 32, True, "mixed64"):
        with pytest.raises(ValueError):
            normalize_precision(bad)


def test_scan_precision_attribute():
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(4) for y in range(3))] = 1.0
    syst[lat.neighbors()] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(3))] = 1.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    fsys = syst.finalized()
    assert kg.Scan(fsys).precision == "float64"
    assert kg.Scan(fsys, precision="mixed").precision == "mixed"
    assert kg.Scan(fsys, precision="fp64_emulated").precision == "mixed"
    auto = kg.Scan(fsys, precision="auto_fp64").precision
    assert auto == ("mixed" if is_low_fp64_gpu() else "float64")


def test_device_gating_table():
    # Datacenter capabilities never auto-select the emulated path.
    from _kwantgpu import precision as P
    assert {"75", "86", "89", "120"} <= P.LOW_FP64_CC
    assert {"70", "80", "90"} <= P.DATACENTER_CC and not (P.LOW_FP64_CC & P.DATACENTER_CC)


# -------------------------------------------------------------- kernel accuracy
def _rand(rng, *shape):
    import cupy as cp
    return cp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


@cuda
@pytest.mark.parametrize("shape", [(5, 96, 48, 96), (3, 128, 64, 128), (4, 200, 100, 200),
                                   (2, 2, 74, 37, 74), (6, 33, 33, 66)])
def test_zgemm_ozaki_accuracy(shape):
    import cupy as cp
    from _kwantgpu.block_cuda import zgemm_ozaki
    rng = np.random.default_rng(7)
    *lead, m, k, n = shape
    a = _rand(rng, *lead, m, k)
    b = _rand(rng, *lead, k, n)
    ref = a @ b
    out = zgemm_ozaki(a, b)
    assert out.dtype == cp.complex128 and out.shape == ref.shape
    assert float(cp.max(abs(out - ref)) / cp.max(abs(ref))) < 1e-12


@cuda
def test_zgemm_ozaki_scaling_and_special_values():
    import cupy as cp
    from _kwantgpu.block_cuda import zgemm_ozaki
    rng = np.random.default_rng(3)
    a = _rand(rng, 4, 64, 64) * cp.asarray(10.0 ** rng.integers(-6, 6, (4, 64, 1)))
    b = _rand(rng, 4, 64, 64) * cp.asarray(10.0 ** rng.integers(-6, 6, (4, 1, 64)))
    ref = a @ b
    out = zgemm_ozaki(a, b)
    rel = abs(out - ref) / (abs(a).max(axis=-1, keepdims=True) * abs(b).max(axis=-2, keepdims=True) * 64)
    assert float(rel.max()) < 1e-12
    z = cp.zeros((2, 8, 8), dtype=cp.complex128)
    assert float(abs(zgemm_ozaki(z, z)).max()) == 0.0
    bad = a.copy()
    bad[1, 3, 5] = np.nan
    res = zgemm_ozaki(bad, b)
    assert not bool(cp.isfinite(res[1, 3]).all()) and bool(cp.isfinite(res[0]).all())


def _well_conditioned(rng, bs, n, nrhs):
    import cupy as cp
    a = _rand(rng, bs, n, n) + 3.0 * np.sqrt(n) * cp.eye(n)
    return a, _rand(rng, bs, n, nrhs)


@cuda
@pytest.mark.parametrize("n", [48, 64, 96, 100, 128])
def test_batched_solve_mixed_accuracy(n):
    import cupy as cp
    from _kwantgpu.block_cuda import MIXED_STATS, batched_solve_mixed, batched_solve_native
    rng = np.random.default_rng(n)
    a, b = _well_conditioned(rng, 12, n, 2 * n)
    before = MIXED_STATS["fallback_slices"]
    x = batched_solve_mixed(a, b)
    ref = batched_solve_native(a, b)
    assert float(cp.max(abs(x - ref)) / cp.max(abs(ref))) < 1e-12
    assert float(cp.max(abs(a @ x - b)) / cp.max(abs(b))) < 1e-11
    assert MIXED_STATS["fallback_slices"] == before     # no needless native fallback


@cuda
def test_batched_solve_mixed_leading_dims():
    import cupy as cp
    from _kwantgpu.block_cuda import batched_solve_mixed, batched_solve_native
    rng = np.random.default_rng(11)
    a, b = _well_conditioned(rng, 6, 64, 128)
    a, b = a.reshape(2, 3, 64, 64), b.reshape(2, 3, 64, 128)
    x = batched_solve_mixed(a, b)
    assert x.shape == b.shape
    assert float(cp.max(abs(x - batched_solve_native(a, b)))) < 1e-11


@cuda
def test_batched_solve_mixed_ill_conditioned_and_singular_fallback():
    import cupy as cp
    from _kwantgpu.block_cuda import MIXED_STATS, batched_solve_mixed, batched_solve_native
    rng = np.random.default_rng(5)
    n = 64
    a, b = _well_conditioned(rng, 8, n, 2 * n)
    # Slices 2 and 5: condition number ~1e9 (FP32 LU cannot converge).
    for i, kappa in ((2, 1e9), (5, 1e12)):
        q1, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        q2, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        sv = np.logspace(0, -np.log10(kappa), n)
        a[i] = cp.asarray((q1 * sv) @ q2.conj().T)
    before = MIXED_STATS["fallback_slices"]
    x = batched_solve_mixed(a, b)
    ref = batched_solve_native(a, b)
    assert MIXED_STATS["fallback_slices"] - before >= 2
    # Fallback slices are bit-identical to the native FP64 solve.
    for i in (2, 5):
        assert bool(cp.all(x[i] == ref[i]))
    good = [0, 1, 3, 4, 6, 7]
    assert float(cp.max(abs(x[good] - ref[good])) / cp.max(abs(ref[good]))) < 1e-12

    # Exactly singular slice: same behavior as native (error, or bad_flag).
    sing = a.copy()
    sing[3] = 0
    with pytest.raises(np.linalg.LinAlgError):
        batched_solve_mixed(sing, b)
    flag = cp.zeros((1,), dtype=cp.int32)
    batched_solve_mixed(sing, b, bad_flag=flag)
    assert int(flag[0]) == 1
    flag = cp.zeros((1,), dtype=cp.int32)
    batched_solve_mixed(a, b, bad_flag=flag)
    assert int(flag[0]) == 0

    # Non-finite input falls back and keeps the finite slices correct.
    nan = a.copy()
    nan[6, 0, 0] = np.nan
    flag = cp.zeros((1,), dtype=cp.int32)
    xn = batched_solve_mixed(nan, b, bad_flag=flag)
    assert float(cp.max(abs(xn[0] - ref[0]))) < 1e-11


@cuda
def test_default_path_untouched():
    import cupy as cp
    from _kwantgpu.block_cuda import (batched_solve, batched_solve_native, fp64_matmul,
                                      mixed_active, mixed_fp64, zgemm_3m)
    rng = np.random.default_rng(1)
    a, b = _well_conditioned(rng, 6, 96, 192)
    assert not mixed_active()
    assert bool(cp.all(batched_solve(a, b) == batched_solve_native(a, b)))
    assert bool(cp.all(fp64_matmul(a, b) == a @ b))
    with mixed_fp64():
        assert mixed_active()
        assert float(cp.max(abs(batched_solve(a, b) - batched_solve_native(a, b)))) < 1e-11
        # Below the measured crossover widths native FP64 is used.
        small_a, small_b = _well_conditioned(rng, 6, 24, 48)
        assert bool(cp.all(batched_solve(small_a, small_b) == batched_solve_native(small_a, small_b)))
        assert bool(cp.all(fp64_matmul(small_a, small_b) == small_a @ small_b))
        assert float(cp.max(abs(zgemm_3m(a, b[..., :96]) - a @ b[..., :96]))) < 1e-10
    assert not mixed_active()


# -------------------------------------------------------------------- end to end
def _stock_columns(system, calls, targets):
    return np.array([[kwant.smatrix(system, **c).transmission(j, 0) for j in targets]
                     for c in calls], dtype=float)


@pytest.fixture(params=["mixed", "auto_fp64"])
def mixed_precision(request, monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    return request.param


@cuda
@pytest.mark.parametrize("name,n", [("rashba12", 3), ("rashba", 3), ("qpc", 4)])
def test_scan_mixed_transmissions_match_stock(mixed_precision, name, n):
    system, calls = bs.problem(name, n)
    es = [c["energy"] for c in calls]
    ps = [c["params"] for c in calls]
    targets = list(range(1, len(system.leads)))
    ref = _stock_columns(system, calls, targets)
    affine, compiled_ = (name == "qpc"), (name != "qpc")
    scan = kg.Scan(system, affine=affine, compile=compiled_, precision=mixed_precision)
    out = scan.transmissions(es, params=ps)
    np.testing.assert_allclose(out[:, targets, 0], ref, atol=ATOL, rtol=0)
    assert out.dtype == np.float64
    assert scan.stats["precision"] == scan.precision
    if mixed_precision == "mixed":
        assert scan.stats["precision"] == "mixed"


@cuda
def test_scan_mixed_hall48_matches_stock(mixed_precision):
    system, calls = sm.make_case("hall", 48, 2)
    es = [c["energy"] for c in calls]
    ps = [c["params"] for c in calls]
    ref = _stock_columns(system, calls, [1, 2])
    scan = kg.Scan(system, compile=True, precision=mixed_precision)
    out = scan.transmissions(es, params=ps)
    np.testing.assert_allclose(out[:, [1, 2], 0], ref, atol=ATOL, rtol=0)


@cuda
def test_majorana_3d_large_chain_matches_stock(mixed_precision, monkeypatch):
    """w = 100 (1,000 sites x 4 orbitals): compiles to the chain path, no lead fallbacks."""
    from benchmarks.devices import build_device, smatrix_transmission_matrix
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda")
    fsys, spec = build_device("majorana_3d", size="large")
    assert spec["orbitals"] == 4000
    idx = [0, len(spec["params"]) // 2, len(spec["params"]) - 1]
    es = [float(spec["energies"][i]) for i in idx]
    ps = [spec["params"][i] for i in idx]
    for prec in ("float64", mixed_precision):
        scan = kg.Scan(fsys, compile=True, check_hermiticity=spec["check_hermiticity"],
                       precision=prec)
        out = scan.transmissions(es, params=ps)
        assert scan.stats["reduction"] == "chain"
        assert scan.stats["lead_fallbacks"] == 0
        if prec == "float64":
            ref = np.array([smatrix_transmission_matrix(kwant.smatrix(
                fsys, e, params=p, check_hermiticity=spec["check_hermiticity"]))
                for e, p in zip(es, ps)])
        np.testing.assert_allclose(out, ref, atol=ATOL, rtol=0)


def _batch_case_rashba(width, batch, seed):
    import benchmark_batch_devices as bbd

    system = sm.rashba_system(width)
    rng = np.random.default_rng(seed)
    V = 0.4 * rng.standard_normal((batch, len(system.sites)))
    p = dict(alpha=0.5, vg=1.5)
    e = -2.4 if width == 12 else sm.energy("rashba", width)

    def ref(i):
        by = {(int(round(system.sites[k].pos[0])), int(round(system.sites[k].pos[1]))): V[i, k]
              for k in range(len(system.sites))}
        return bbd._reference_transmissions(bbd._make_rashba_ref(width, p["vg"], by), e, p)

    return system, e, p, V, ref


@cuda
@pytest.mark.parametrize("width,batch", [(12, 4), (24, 2)])
def test_batch_devices_rashba_mixed_matches_stock(mixed_precision, width, batch):
    system, e, p, V, ref = _batch_case_rashba(width, batch, seed=width)
    scan = kg.Scan(system, compile=True, precision=mixed_precision)
    out = scan.batch_devices(e, params=p, onsite_deltas=V, out="numpy")
    refs = np.array([ref(i) for i in range(batch)])
    np.testing.assert_allclose(out, refs, atol=ATOL, rtol=0)
    assert out.dtype == np.float64


@cuda
@pytest.mark.parametrize("dev", ["planar_jj", "majorana_3d", "qpc"])
def test_batch_devices_medium_mixed_matches_stock(mixed_precision, dev):
    import kwant as _kwant
    from benchmarks.batch_medium import DEVICE_CONFIG, _build_perturbed_ref
    from benchmarks.devices import TAU_Z, build_device, smatrix_transmission_matrix
    cfg = DEVICE_CONFIG[dev]
    fsys, spec = build_device(dev, size="medium")
    mid = len(spec["params"]) // 2
    e0, p0 = float(spec["energies"][mid]), dict(spec["params"][mid])
    check_h = bool(spec["check_hermiticity"])
    mat = TAU_Z if cfg["bdg"] else None
    batch = 3
    V = cfg["disorder"] * np.random.default_rng(99).standard_normal((batch, int(spec["sites"])))
    refs = []
    for i in range(batch):
        ref_sys = _build_perturbed_ref(fsys, p0, V[i], mat)
        sm_ = _kwant.smatrix(ref_sys, e0, params=p0, in_leads=spec["in_leads"],
                             out_leads=spec["out_leads"], check_hermiticity=check_h)
        refs.append(smatrix_transmission_matrix(sm_))
    scan = kg.Scan(fsys, compile=True, check_hermiticity=check_h, precision=mixed_precision)
    out = scan.batch_devices(e0, params=p0, onsite_deltas=V, matrix_term=mat,
                             check_hermiticity=check_h, out="numpy")
    np.testing.assert_allclose(out, np.array(refs), atol=ATOL, rtol=0)


# ------------------------------------------------------- FP32 pair reduction paths
@cuda
@pytest.mark.parametrize("w,ne,herm", [(24, 33, False), (36, 64, True), (44, 17, False),
                                       (48, 64, False), (48, 33, True), (64, 16, True),
                                       (100, 9, False)])
def test_fp32_reduce_matches_fp64(w, ne, herm):
    """Fused (w <= 44) and copy-free cuBLAS (even levels) complex64 reductions."""
    import cupy as cp
    from _kwantgpu.compiled import _reduce
    rng = np.random.default_rng(w * 100 + ne)
    e = (rng.standard_normal((4, ne, 4, w, w)) + 1j * rng.standard_normal((4, ne, 4, w, w))) * 0.05
    e[:, :, 3] += 3 * np.eye(w)
    e[:, :, 0] += 3 * np.eye(w)
    if herm:
        for i in (0, 3):
            e[:, :, i] = 0.5 * (e[:, :, i] + e[:, :, i].swapaxes(-1, -2).conj())
        e[:, :, 2] = e[:, :, 1].swapaxes(-1, -2).conj()
    ref = _reduce(cp.asarray(e), cp, hermitian=herm)
    out = _reduce(cp.asarray(e).astype(cp.complex64), cp, hermitian=herm)
    assert out.dtype == cp.complex64 and out.shape == ref.shape
    scale = float(cp.max(abs(ref)))
    assert float(cp.max(abs(out.astype(cp.complex128) - ref))) / scale < 2e-3
    # An FP64 reduce is not affected by the FP32 routing.
    ref2 = _reduce(cp.asarray(e), cp, hermitian=herm)
    assert bool(cp.all(ref2 == ref))


@cuda
def test_schur_pair_fp32_singular_pivot_flagged():
    import cupy as cp
    from _kwantgpu.block_cuda import check_bad_flag, schur_pair
    w = 24
    e = cp.zeros((2, 2, 4, w, w), dtype=cp.complex64)       # singular pivot
    flag = cp.zeros((1,), dtype=cp.int32)
    schur_pair(e, bad_flag=flag)
    with pytest.raises(np.linalg.LinAlgError):
        check_bad_flag(flag)
