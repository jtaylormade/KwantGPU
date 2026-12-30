"""CPU tests for the 1D Majorana nanowire model in majorana.py."""
import math
from numbers import Real

import kwant
import numpy as np
import pytest
from scipy import constants as const

import majorana as mj


@pytest.fixture(scope="module")
def wire_default():
    return mj.make_wire()


@pytest.fixture(scope="module")
def wire_clean():
    return mj.make_wire(300, disorder=0.0, eta=1.0e-4)


def _smatrix(syst, energy, params):
    return kwant.smatrix(syst, energy, params=params, check_hermiticity=False)


def _passive(s, atol=1e-10):
    eigs = np.linalg.eigvalsh(np.eye(s.data.shape[0]) - s.data.conj().T @ s.data)
    assert np.all(np.isfinite(s.data))
    assert eigs.min() >= -atol
    return eigs


def test_constants_and_geometry(wire_default):
    t_expected = (const.hbar ** 2 / (2.0 * 0.01519 * const.m_e * (10e-9) ** 2)) / (const.e * 1e-3)
    assert mj.T_MEV == pytest.approx(t_expected, rel=1e-12)
    assert mj.ALPHA_R == pytest.approx(2.5, rel=1e-12)

    assert isinstance(wire_default, kwant.system.FiniteSystem)
    assert len(wire_default.sites) == 300
    assert wire_default.sites[0].family.norbs == 4
    positions = sorted(s.pos[0] for s in wire_default.sites)
    np.testing.assert_allclose(positions, 10.0 * np.arange(300))

    assert len(wire_default.leads) == 2
    assert [len(iface) for iface in wire_default.lead_interfaces] == [1, 1]
    assert {wire_default.sites[i].tag[0] for i in wire_default.lead_interfaces[0]} == {0}
    assert {wire_default.sites[i].tag[0] for i in wire_default.lead_interfaces[1]} == {299}
    assert set(wire_default.parameters) == set(mj.PARAMS)
    assert all(set(lead.parameters) == {"vz"} for lead in wire_default.leads)


def test_hamiltonian_blocks_and_leads():
    n = 12
    eta = 3.0e-4
    syst = mj.make_wire(n, disorder=0.8, correlation_nm=30.0, seed=7, eta=eta)
    pot = mj.correlated_disorder(n, disorder=0.8, correlation_nm=30.0, seed=7)
    params = dict(mu=0.7, vz=0.9, s0r=-0.05, s0i=-0.12, sxr=-0.21, sxi=-0.03)
    H = syst.hamiltonian_submatrix(params=params, sparse=False)
    idx = {s.tag[0]: k for k, s in enumerate(syst.sites)}

    sigma0 = params["s0r"] + 1j * params["s0i"]
    sigmax = params["sxr"] + 1j * params["sxi"]
    barrier_ref = (2.0 * mj.T_MEV - params["mu"] + 10.0) * mj.TAU_Z + params["vz"] * mj.SIGMA_X
    for i in (0, 1, n - 2, n - 1):
        k = idx[i]
        np.testing.assert_allclose(H[4 * k:4 * k + 4, 4 * k:4 * k + 4], barrier_ref, atol=1e-12)
    for i in range(2, n - 2):
        k = idx[i]
        interior_ref = (
            (2.0 * mj.T_MEV - params["mu"] + pot[i]) * mj.TAU_Z
            + params["vz"] * mj.SIGMA_X
            - 1j * eta * mj.I4
            + sigma0 * mj.I4
            + sigmax * mj.TAU_X
        )
        np.testing.assert_allclose(H[4 * k:4 * k + 4, 4 * k:4 * k + 4], interior_ref, atol=1e-12)

    # Hopping lat.neighbors() sets H[lat(i+1), lat(i)] = HOP.
    hop_ref = -mj.T_MEV * mj.TAU_Z - 1j * 2.5 * mj.TAU_Z_SIGMA_Y
    for i in range(n - 1):
        a, b = idx[i], idx[i + 1]
        np.testing.assert_allclose(H[4 * b:4 * b + 4, 4 * a:4 * a + 4], hop_ref, atol=1e-12)
        np.testing.assert_allclose(H[4 * a:4 * a + 4, 4 * b:4 * b + 4], hop_ref.conj().T, atol=1e-12)

    # Normal leads: onsite depends only on vz, hopping lat(0),lat(1) = hop_ref,
    # and conservation_law = -tau_z puts electrons in block 0, holes in block 1.
    lead_onsite_ref = (2.0 * mj.T_MEV - 25.0) * mj.TAU_Z + params["vz"] * mj.SIGMA_X
    for lead_idx, lead in enumerate(syst.leads):
        np.testing.assert_allclose(lead.cell_hamiltonian(params={"vz": params["vz"]}), lead_onsite_ref, atol=1e-12)
        v = lead.inter_cell_hopping(params={"vz": params["vz"]})
        expected_v = hop_ref if lead_idx == 0 else hop_ref.conj().T
        np.testing.assert_allclose(v, expected_v, atol=1e-12)
        pm, _ = lead.modes(0.0, params={"vz": params["vz"]})
        assert list(pm.block_nmodes) == [2, 2]
        # Block 0 modes live on tau_z = +1 (first 2 orbitals); block 1 on tau_z = -1.
        wf = pm.wave_functions
        assert np.linalg.norm(wf[2:, :2]) < 1e-12
        assert np.linalg.norm(wf[:2, 2:4]) < 1e-12


def test_affine_parameter_dependence(wire_default):
    p0 = mj.point(0.4, 0.7, energy=0.05)
    p1 = mj.point(1.3, 1.4, energy=0.28)
    H0 = wire_default.hamiltonian_submatrix(params=p0, sparse=True)
    H1 = wire_default.hamiltonian_submatrix(params=p1, sparse=True)
    for weight in (0.25, 0.63):
        pm = {k: (1.0 - weight) * p0[k] + weight * p1[k] for k in mj.PARAMS}
        Hm = wire_default.hamiltonian_submatrix(params=pm, sparse=True)
        assert abs(Hm - ((1.0 - weight) * H0 + weight * H1)).max() < 1e-12


def test_point_self_energy():
    # Subgap (|E| < Delta): purely real SE (up to 1e-9j regulator).
    p_zero = mj.point(0.5, 0.0, energy=0.0)
    assert set(p_zero) == set(mj.PARAMS)
    assert all(isinstance(v, Real) and math.isfinite(v) for v in p_zero.values())
    assert p_zero["s0r"] == pytest.approx(0.0, abs=1e-12)
    assert p_zero["s0i"] == pytest.approx(0.0, abs=1e-12)
    assert p_zero["sxr"] == pytest.approx(-0.2, rel=1e-12)
    assert abs(p_zero["sxi"]) < 1e-8

    # Above parent gap (|E| > Delta): retarded causal Im(sigma0) < 0 for both +/- E.
    for energy in (0.3, -0.3):
        p = mj.point(0.5, 0.5, energy=energy)
        delta = 0.2 * math.sqrt(1.0 - (0.5 / 2.0) ** 2)
        expected_im = -0.2 * abs(energy) / math.sqrt(energy ** 2 - delta ** 2)
        assert abs(p["s0r"]) < 1e-7
        assert p["s0i"] == pytest.approx(expected_im, rel=1e-7)
        assert p["s0i"] < 0.0

    # Above critical Zeeman field (|vz| >= 2): Delta = 0 -> sigmax = 0, finite at E = 0.
    p_crit0 = mj.point(0.5, 2.5, energy=0.0)
    assert all(math.isfinite(v) for v in p_crit0.values())
    assert p_crit0["sxr"] == pytest.approx(0.0, abs=1e-12)
    assert p_crit0["sxi"] == pytest.approx(0.0, abs=1e-12)
    for energy in (0.1, -0.1):
        p_crit = mj.point(0.5, 2.5, energy=energy)
        assert p_crit["s0i"] == pytest.approx(-0.2, rel=1e-7)
        assert p_crit["sxr"] == pytest.approx(0.0, abs=1e-12)
        assert p_crit["sxi"] == pytest.approx(0.0, abs=1e-12)


def test_correlated_disorder_statistics():
    v1 = mj.correlated_disorder(300, disorder=1.0, correlation_nm=30.0, seed=42)
    v2 = mj.correlated_disorder(300, disorder=1.0, correlation_nm=30.0, seed=42)
    v3 = mj.correlated_disorder(300, disorder=1.0, correlation_nm=30.0, seed=99)
    np.testing.assert_array_equal(v1, v2)
    assert not np.allclose(v1, v3)
    np.testing.assert_array_equal(mj.correlated_disorder(50, disorder=0.0), np.zeros(50))
    np.testing.assert_allclose(
        mj.correlated_disorder(300, disorder=2.5, correlation_nm=30.0, seed=42), 2.5 * v1
    )

    # Large sample verifies RMS and Gaussian correlation exp(-r^2 / (2 * xi^2)).
    xi = 30.0
    sample = mj.correlated_disorder(100_000, disorder=1.3, correlation_nm=xi, seed=123)
    assert abs(sample.mean()) < 0.03
    assert np.sqrt(np.mean(sample ** 2)) == pytest.approx(1.3, rel=0.03)
    for lag in (1, 2, 3, 5):
        r = lag * mj.A_NM
        emp = np.corrcoef(sample[:-lag], sample[lag:])[0, 1]
        assert emp == pytest.approx(math.exp(-0.5 * (r / xi) ** 2), abs=0.015)

    # Uncorrelated white-noise limit when correlation_nm == 0.
    white = mj.correlated_disorder(50_000, disorder=0.7, correlation_nm=0.0, seed=5)
    assert np.sqrt(np.mean(white ** 2)) == pytest.approx(0.7, rel=0.03)
    assert abs(np.corrcoef(white[:-1], white[1:])[0, 1]) < 0.02


def test_clean_wire_phases_and_unitarity(wire_clean):
    # Hermitian limit (eta=0, real subgap SE): exact S-matrix unitarity and normal-metal identity.
    w0 = mj.make_wire(60, disorder=0.0, eta=0.0)
    p_norm = dict(mu=12.0, vz=0.3, s0r=0.0, s0i=0.0, sxr=0.0, sxi=0.0)
    s_norm = _smatrix(w0, 0.0, p_norm)
    assert s_norm.data.shape == (8, 8)
    assert np.max(np.abs(s_norm.data.conj().T @ s_norm.data - np.eye(8))) < 1e-11
    g_norm = mj.conductance(s_norm)
    t_ee = s_norm.transmission((1, 0), (0, 0))
    assert t_ee > 0.2
    assert s_norm.transmission((0, 1), (0, 0)) < 1e-12
    assert s_norm.transmission((1, 1), (0, 0)) < 1e-12
    np.testing.assert_allclose(g_norm, [t_ee, t_ee, t_ee, t_ee], atol=1e-11)

    # Trivial gapped phase (vz = 0 < sqrt(mu^2 + gamma^2)): suppressed zero-bias conductance.
    s_triv = _smatrix(wire_clean, 0.0, mj.point(0.5, 0.0, 0.0))
    assert s_triv.data.shape == (8, 8)
    _passive(s_triv)
    g_triv = mj.conductance(s_triv)
    assert g_triv[0] == pytest.approx(g_triv[2], abs=1e-10)
    assert g_triv[1] == pytest.approx(g_triv[3], abs=1e-10)
    assert 0.0 <= g_triv[0] < 0.1
    assert abs(g_triv[1]) < 1e-3

    # Topological phase (vz = 1.0 > sqrt(0.5^2 + 0.2^2)): quantized ~2 e^2/h Majorana ZBP.
    s_topo = _smatrix(wire_clean, 0.0, mj.point(0.5, 1.0, 0.0))
    _passive(s_topo)
    g_topo = mj.conductance(s_topo)
    assert g_topo[0] == pytest.approx(g_topo[2], abs=1e-10)
    assert 1.9 < g_topo[0] <= 2.001
    assert abs(g_topo[1]) < 0.01
    # Peak drops sharply away from zero bias.
    g_off = mj.conductance(_smatrix(wire_clean, 0.02, mj.point(0.5, 1.0, 0.02)))
    assert g_off[0] < 0.5

    # Near topological transition (vz = 0.54): finite-energy antisymmetric nonlocal conductance.
    g_pos = mj.conductance(_smatrix(wire_clean, 0.04, mj.point(0.5, 0.54, 0.04)))
    g_neg = mj.conductance(_smatrix(wire_clean, -0.04, mj.point(0.5, 0.54, -0.04)))
    assert g_pos[1] > 5e-3 and g_neg[1] < -5e-3

    # Above parent SC gap (|E| > Delta): Im(sigma0) < 0 produces strict dissipation (I - S+S > 0).
    s_above = _smatrix(wire_clean, 0.25, mj.point(0.5, 1.0, 0.25))
    eigs = _passive(s_above)
    assert eigs.min() > 1e-3


def test_default_disordered_wire_full_s_and_conductance(wire_default):
    for energy in (0.0, 0.05, 0.25):
        s = _smatrix(wire_default, energy, mj.point(0.5, 1.0, energy))
        assert s.data.shape == (8, 8)
        assert s.lead_info[0].block_nmodes == [2, 2]
        assert s.lead_info[1].block_nmodes == [2, 2]
        _passive(s)

        g = mj.conductance(s)
        assert g.shape == (4,) and g.dtype == np.float64 and np.all(np.isfinite(g))
        # Direct submatrix check of [G_LL, G_RL, G_RR, G_LR].
        frob2 = lambda o, i: float(np.sum(np.abs(s.submatrix(o, i)) ** 2))
        expected = np.array([
            2.0 - frob2((0, 0), (0, 0)) + frob2((0, 1), (0, 0)),
            frob2((1, 0), (0, 0)) - frob2((1, 1), (0, 0)),
            2.0 - frob2((1, 0), (1, 0)) + frob2((1, 1), (1, 0)),
            frob2((0, 0), (1, 0)) - frob2((0, 1), (1, 0)),
        ])
        np.testing.assert_allclose(g, expected, atol=1e-12)
        assert 0.0 <= g[0] <= 4.0 and 0.0 <= g[2] <= 4.0
        assert abs(g[1]) <= 2.0 and abs(g[3]) <= 2.0

    # Disorder breaks left-right symmetry.
    g_dis = mj.conductance(_smatrix(wire_default, 0.05, mj.point(0.5, 1.0, 0.05)))
    assert abs(g_dis[0] - g_dis[2]) > 1e-3


def test_bad_arguments():
    with pytest.raises(ValueError):
        mj.make_wire(4)
    with pytest.raises(ValueError):
        mj.make_wire(10, disorder=-0.1)
    with pytest.raises(ValueError):
        mj.make_wire(10, correlation_nm=-1.0)
    with pytest.raises(ValueError):
        mj.make_wire(10, eta=-1e-4)
