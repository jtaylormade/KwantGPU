"""CPU (and optional CUDA) validation tests for the 9-device benchmark suite.

Run locally on CPU::

    python -m pytest test_paper_devices.py -v -s

Optionally include CUDA backend checks::

    KWANT_GPU_TESTS=1 python -m pytest test_paper_devices.py -v -s
"""
from __future__ import annotations

import os
from pathlib import Path

import kwant
import numpy as np
import pytest

import kwantgpu as kg
from benchmarks import (
    DEVICES,
    build_device,
    hall_resistances,
    majorana_conductances,
    smatrix_transmission_matrix,
    topological_visibility,
)
from benchmarks.runner import run_suite

_BACKENDS = ["cpu"]
if os.environ.get("KWANT_GPU_TESTS") == "1" and kg.cuda_available():
    _BACKENDS.append("cuda")


# Devices whose leads run entirely through the batched GPU surface solver.
_GPU_LEADS = ("hall6", "rashba_spin", "majorana_1d", "planar_jj", "majorana_3d")


def _stock_transmissions(system, spec):
    sms = [
        kwant.smatrix(
            system,
            float(e),
            params=p,
            in_leads=spec["in_leads"],
            out_leads=spec["out_leads"],
            check_hermiticity=spec["check_hermiticity"],
        )
        for e, p in zip(spec["energies"], spec["params"])
    ]
    mats = np.stack([smatrix_transmission_matrix(s) for s in sms], axis=0)
    return mats, sms


def _scan_transmissions(system, spec, backend: str):
    prev = os.environ.get("KWANTGPU_BACKEND")
    os.environ["KWANTGPU_BACKEND"] = backend
    try:
        scan = kg.Scan(
            system,
            compile=True,
            check_hermiticity=spec["check_hermiticity"],
        )
        # Every paper device, including the conservation-law ones with
        # site-interleaved sectors, must run through Scan.transmissions.
        mats = scan.transmissions(spec["energies"], params=spec["params"])
        api = "transmissions"
        sms = None
        stats = dict(scan.stats)
    finally:
        if prev is None:
            os.environ.pop("KWANTGPU_BACKEND", None)
        else:
            os.environ["KWANTGPU_BACKEND"] = prev
    return mats, sms, stats, api


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("name", list(DEVICES))
def test_device_matches_stock_kwant(name: str, backend: str):
    system, spec = build_device(name, size="small")
    for key in (
        "name",
        "dim",
        "norb",
        "n_leads",
        "sites",
        "orbitals",
        "energies",
        "params",
        "observables",
        "description",
    ):
        assert key in spec

    ref_t, _ = _stock_transmissions(system, spec)
    got_t, _, stats, api = _scan_transmissions(system, spec, backend)

    assert got_t.shape == ref_t.shape
    assert np.all(np.isfinite(got_t))
    max_err = float(np.max(np.abs(got_t - ref_t)))
    reduction = stats.get("reduction", stats.get("method", "unknown"))
    print(
        f"[{name:12s} | {backend:4s}] api={api:13s} reduction={reduction:7s} "
        f"compiled={stats.get('compiled')} lead_fb={stats.get('lead_fallbacks')} "
        f"max|dT|={max_err:.2e}"
    )
    np.testing.assert_allclose(got_t, ref_t, atol=1e-8, rtol=0.0)
    assert api == "transmissions"
    assert stats.get("compiled") is True
    if backend == "cuda" and name in _GPU_LEADS:
        # Lead self-energies stay on the GPU (no per-point Kwant mode solve).
        assert stats.get("lead_fallbacks") == 0


def test_qpc_conductance_steps():
    system, spec = build_device("qpc", size="small")
    ref_t, _ = _stock_transmissions(system, spec)
    t = ref_t[:, 1, 0]
    assert t[0] < 0.1
    assert t[-1] >= 2.0
    # Allow tiny numerical tolerance on monotonicity across smooth step sweep.
    assert np.all(np.diff(t) >= -1e-2)


def test_rtd_sharp_resonance_peak():
    system, spec = build_device("rtd", size="small")
    ref_t, _ = _stock_transmissions(system, spec)
    t = ref_t[:, 1, 0]
    assert float(np.min(t)) < 0.2
    assert float(np.max(t)) > 0.7


def test_ab_ring_flux_oscillation_and_periodicity():
    system, spec = build_device("ab_ring", size="small", n_periods=2.0, points=41)
    ref_t, _ = _stock_transmissions(system, spec)
    t = ref_t[:, 1, 0]
    # Non-trivial Aharonov-Bohm interference modulation.
    assert float(np.max(t) - np.min(t)) > 0.3
    # Periodicity check: T(phi=0) ~ T(phi=2*pi/area) ~ T(phi=4*pi/area).
    assert abs(t[20] - t[0]) < 0.05
    assert abs(t[40] - t[0]) < 0.05


@pytest.mark.parametrize("edge", ["armchair", "zigzag"])
def test_graphene_edges_with_disorder_and_vacancies(edge: str):
    system, spec = build_device(
        "graphene", size="small", edge=edge, disorder=0.1, vacancy_frac=0.02, disorder_seed=7
    )
    ref_t, _ = _stock_transmissions(system, spec)
    got_t, _, stats, _ = _scan_transmissions(system, spec, "cpu")
    assert stats.get("reduction", stats.get("method")) in ("chain", "local", "general")
    np.testing.assert_allclose(got_t, ref_t, atol=1e-8, rtol=0.0)


def test_hall6_resistances_and_quantized_plateaus():
    system, spec = build_device("hall6", size="small")
    ref_t, _ = _stock_transmissions(system, spec)
    got_t, _, _, _ = _scan_transmissions(system, spec, "cpu")

    rh_ref = hall_resistances(ref_t)
    rh_got = hall_resistances(got_t)
    assert np.all(np.isfinite(rh_ref["R_xx"]))
    assert np.all(np.isfinite(rh_ref["R_xy"]))
    np.testing.assert_allclose(rh_got["R_xx"], rh_ref["R_xx"], atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(rh_got["R_xy"], rh_ref["R_xy"], atol=1e-8, rtol=0.0)

    # Verify single-matrix helper matches batched output.
    rh0 = hall_resistances(ref_t[0])
    np.testing.assert_allclose(rh0["R_xx"], rh_ref["R_xx"][0], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(rh0["R_xy"], rh_ref["R_xy"][0], atol=1e-12, rtol=0.0)

    # Quantized Hall plateaus: R_xx ~ 0 and |R_xy| = 1/nu (nu = 1, 2).
    assert np.any((np.abs(rh_ref["R_xx"]) < 1e-3) & (np.abs(np.abs(rh_ref["R_xy"]) - 1.0) < 1e-3))
    assert np.any((np.abs(rh_ref["R_xx"]) < 1e-3) & (np.abs(np.abs(rh_ref["R_xy"]) - 0.5) < 1e-3))


def test_rashba_spin_resolved_sectors_and_precession():
    system, spec = build_device("rashba_spin", size="small")
    ref_t, _ = _stock_transmissions(system, spec)
    assert ref_t.shape[1:] == (4, 4)
    # Spin-flip transmission T(R_dn <- L_up) vanishes at alpha=0 and modulates for alpha>0.
    t_flip = ref_t[:, 3, 0]
    assert t_flip[0] < 1e-12
    assert float(np.max(t_flip)) > 0.2


def test_majorana_1d_conductances_and_tv():
    system, spec = build_device("majorana_1d", size="small")
    ref_t, ref_sms = _stock_transmissions(system, spec)
    got_t, _, _, _ = _scan_transmissions(system, spec, "cpu")
    assert ref_t.shape[1:] == (4, 4)
    g_ref = majorana_conductances(ref_t)
    g_got = majorana_conductances(got_t)
    np.testing.assert_allclose(g_got, g_ref, atol=1e-8, rtol=0.0)
    tv = topological_visibility(ref_sms[len(ref_sms) // 2])
    assert np.isfinite(tv)


def test_planar_jj_phase_dependence():
    system, spec = build_device("planar_jj", size="small")
    ref_t, _ = _stock_transmissions(system, spec)
    g = majorana_conductances(ref_t)
    assert float(np.max(g[:, 1]) - np.min(g[:, 1])) > 0.05


def test_majorana_3d_bdg_shape_and_zeeman_dependence():
    system, spec = build_device("majorana_3d", size="small")
    ref_t, _ = _stock_transmissions(system, spec)
    assert ref_t.shape[1:] == (4, 4)
    g = majorana_conductances(ref_t)
    assert float(np.max(g[:, 0]) - np.min(g[:, 0])) > 0.05


def test_runner_smoke(tmp_path: Path):
    out_dir = tmp_path / "bench_out"
    report = run_suite(
        ["qpc", "majorana_1d"],
        size="small",
        precisions=["fp64"],
        backend="cpu",
        repeats=1,
        warmup=0,
        points=4,
        out_dir=out_dir,
    )
    assert len(report["results"]) == 2
    assert (out_dir / "results.json").exists()
    assert (out_dir / "results.csv").exists()
    assert (out_dir / "summary.md").exists()


def test_fig7_wire_disorder_matches_large_wire():
    from benchmarks.observables import case
    from benchmarks.paper_scaling import _build_batch_target
    from benchmarks.paper_wire_matched import CONTROL_SHA, NAME, build, digest, shifts

    short = _build_batch_target(NAME, compact=False)
    assert short["sites"] is None and short["delta_width"] == 100
    assert digest(shifts(120, 8)) == CONTROL_SHA
    large, energy, params, check, term, sigma = case(NAME)
    assert short["energy"] == energy == params["bias"] == 0
    assert short["params"] == params and short["check_hermiticity"] == check
    assert short["sigma"] == sigma == 0.5
    np.testing.assert_array_equal(short["matrix_term"], term)
    for n, reference in [(100, short["system"]), (300, large)]:
        wire, kw = build(n)
        assert kw["energy"] == energy and kw["params"] == params
        np.testing.assert_array_equal(kw["matrix_term"], term)
        np.testing.assert_array_equal(wire.hamiltonian_submatrix(params=params),
                                      reference.hamiltonian_submatrix(params=params))
        x = shifts(n, 8)
        assert x.shape == (8, n) and np.all(x.std(axis=0) > 0)
        np.testing.assert_array_equal(shifts(n, 1), x[:1])
    # With the same seed and smoothing kernel, the common interior has
    # identical background disorder. Both end barriers exclude that field.
    for i in range(2, 98):
        np.testing.assert_array_equal(short["system"].hamiltonian(i, i, params=params),
                                      large.hamiltonian(i, i, params=params))
