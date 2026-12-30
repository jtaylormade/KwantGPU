"""Tests for the graphene nanoribbon gated p-n junction benchmark."""
import kwant
import numpy as np
import pytest

import kwantgpu
from graphene_case import ENERGY, GATE_RANGE, make_graphene


@pytest.fixture(scope="module")
def graphene():
    return make_graphene(points=96)


def test_geometry_leads_and_sweep_contract(graphene):
    system, calls = graphene
    assert isinstance(system, kwant.builder.FiniteSystem)
    assert 400 <= len(system.sites) <= 800
    assert len(system.leads) == 2
    assert len(calls) == 96

    # Fixed energy, no lead parameters, continuous sweep of one affine onsite gate.
    assert system.parameters == frozenset({"gate"})
    for lead in system.leads:
        assert lead.parameters == frozenset()
        cell = lead.cell_hamiltonian()
        inter = lead.inter_cell_hopping()
        assert cell.shape[0] == cell.shape[1]
        assert inter.shape[0] == cell.shape[0]
        assert inter.shape[1] < cell.shape[0]
        assert np.linalg.matrix_rank(inter) < cell.shape[0]

    energies = [c["energy"] for c in calls]
    gates = np.array([c["params"]["gate"] for c in calls])
    assert all(e == ENERGY for e in energies)
    assert all(set(c.keys()) == {"energy", "params"} for c in calls)
    assert all(set(c["params"].keys()) == {"gate"} for c in calls)
    assert np.isclose(gates[0], GATE_RANGE[0])
    assert np.isclose(gates[-1], GATE_RANGE[1])
    assert np.all(np.diff(gates) > 0)


def test_energy_away_from_lead_band_edges(graphene):
    system, _ = graphene
    bands = kwant.physics.Bands(system.leads[0])
    ks = np.linspace(-np.pi, np.pi, 2001)
    energies = np.array([bands(k) for k in ks])
    extrema = []
    for col in energies.T:
        d = np.diff(col)
        turns = np.where(d[:-1] * d[1:] <= 0)[0] + 1
        extrema.extend(col[turns])
        extrema.extend((col[0], col[-1]))
    margin = float(np.min(np.abs(np.asarray(extrema) - ENERGY)))
    assert margin > 0.08


def test_stock_smatrix_nontrivial_pn_transmission(graphene):
    system, calls = graphene
    sample_idx = np.linspace(0, len(calls) - 1, 12, dtype=int)
    matrices = [kwant.smatrix(system, **calls[i]) for i in sample_idx]
    transmissions = np.array([m.transmission(1, 0) for m in matrices])

    nmodes = matrices[0].num_propagating(0)
    assert nmodes == 4
    assert all(m.num_propagating(0) == nmodes and m.num_propagating(1) == nmodes for m in matrices)
    # Unitary S-matrices and nontrivial conductance dip + bipolar recovery.
    for m in matrices:
        np.testing.assert_allclose(m.data.conj().T @ m.data, np.eye(m.data.shape[0]), atol=1e-11)
    assert transmissions.min() < 0.6
    assert transmissions.max() > 3.5
    assert transmissions.max() - transmissions.min() > 3.0
    # Unipolar high conductance -> Dirac-point minimum -> bipolar p-n recovery.
    assert transmissions[0] > transmissions.min() + 2.0
    assert transmissions[-1] > transmissions.min() + 1.0


def test_kwantgpu_scan_full_smatrix_and_observed_limits(graphene, monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")
    system, calls = graphene
    sample_idx = np.linspace(0, len(calls) - 1, 16, dtype=int)
    params = [calls[i]["params"] for i in sample_idx]
    refs = [kwant.smatrix(system, ENERGY, params=p) for p in params]

    # Default Scan uses general sparse solver with single lead-mode computation.
    scan_general = kwantgpu.Scan(system)
    res_general = scan_general(ENERGY, params=params)
    assert scan_general.stats["method"] == "general"
    assert scan_general.stats["mode_misses"] == 1
    for got, ref in zip(res_general, refs, strict=True):
        np.testing.assert_allclose(got.data, ref.data, rtol=1e-12, atol=1e-12)

    # Affine Scan compiles the block-chain reduction for full S-matrices.
    scan_affine = kwantgpu.Scan(system, affine=True)
    res_affine = scan_affine(ENERGY, params=params)
    assert scan_affine.stats["method"] == "chain"
    assert scan_affine.stats["mode_misses"] == 1
    assert scan_affine.stats["fallbacks"] == 0
    for got, ref in zip(res_affine, refs, strict=True):
        np.testing.assert_allclose(got.data, ref.data, rtol=1e-10, atol=1e-10)
        assert np.isclose(got.transmission(1, 0), ref.transmission(1, 0), rtol=1e-10, atol=1e-10)

    probabilities = scan_affine.transmissions(ENERGY, params=params)
    assert 1 <= scan_affine.stats["lead_fallbacks"] <= 2
    np.testing.assert_allclose(probabilities[:, 1, 0],
                               [s.transmission(1, 0) for s in refs], rtol=0, atol=1e-8)


def test_make_graphene_validation():
    _, one = make_graphene(points=1)
    assert len(one) == 1
    with pytest.raises(ValueError):
        make_graphene(points=0)
    with pytest.raises(ValueError):
        make_graphene(points=True)
