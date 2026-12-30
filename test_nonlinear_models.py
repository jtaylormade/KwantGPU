"""Independent regression tests for compiled nonlinear kwantgpu.Scan models."""
from dataclasses import dataclass

import kwant
import numpy as np
import pytest

import kwantgpu
from test_kwantgpu import cuda


_S0 = np.eye(2, dtype=complex)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
_SY = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

_ORBITAL_DIAG = np.array([[0.3, 0.18], [0.18, 0.9]], dtype=complex)
_ORBITAL_MIX = np.array([[0.0, 0.25], [0.25, 0.0]], dtype=complex)
_HOP_X_BASE = -np.array([[1.0, 0.12], [0.12, 0.75]], dtype=complex)
_HOP_Y_BASE = -np.array([[0.9, 0.10], [-0.08, 0.7]], dtype=complex)
_SPIN_ORBIT_R = np.array([[1.0, 0.2], [0.2, 0.65]], dtype=complex)

_MAT_EYE4 = np.kron(_S0, _S0)
_MAT_ORB_EPS = np.kron(_ORBITAL_DIAG, _S0)
_MAT_ZEEMAN = np.kron(_S0, _SZ)
_MAT_ORB_SPIN = np.kron(_ORBITAL_MIX, _SX)
_MAT_HOP_X = np.kron(_HOP_X_BASE, _S0)
_MAT_SOC_X = np.kron(_SPIN_ORBIT_R, _SY)
_MAT_HOP_Y = np.kron(_HOP_Y_BASE, _S0)
_MAT_SOC_Y = np.kron(_SPIN_ORBIT_R, _SX)


@dataclass(frozen=True)
class ModelCase:
    name: str
    system: kwant.builder.FiniteSystem
    energies: tuple[float, ...]
    points: tuple[dict[str, float], ...]
    compiled: bool


def _attach_square_leads(system, lat, width):
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = 4.0
    lead[lat.neighbors()] = -1.0
    system.attach_lead(lead)
    system.attach_lead(lead.reversed())


def _nonlinear_onsite_case():
    length, width = 10, 4
    lat = kwant.lattice.square(norbs=1)
    disorder = np.random.default_rng(101).uniform(-0.25, 0.25, (length, width))

    def onsite(site, gate, bias):
        x, y = site.tag
        return (
            4.0
            + disorder[x, y]
            + 0.35 * np.sin(gate + 0.25 * x)
            + 0.2 * np.exp(-0.4 * bias - 0.15 * y)
            + 0.18 * gate * bias * (1.0 + 0.05 * x)
            + 0.12 * gate**2
        )

    system = kwant.Builder()
    system[(lat(x, y) for x in range(length) for y in range(width))] = onsite
    system[lat.neighbors()] = -1.0
    _attach_square_leads(system, lat, width)

    energies = (0.91, 1.97, 3.11, 1.97, 0.91)
    points = (
        dict(gate=0.0, bias=0.0),
        dict(gate=0.65, bias=-0.4),
        dict(gate=-0.85, bias=0.55),
        dict(gate=1.1, bias=0.75),
        dict(gate=-0.35, bias=-0.6),
    )
    return ModelCase("nonlinear_onsite", system.finalized(), energies, points, True)


def _complex_hopping_case():
    length, width = 10, 4
    lat = kwant.lattice.square(norbs=1)
    disorder = np.random.default_rng(202).uniform(-0.15, 0.15, (length, width))

    def onsite(site):
        x, y = site.tag
        return 4.0 + disorder[x, y]

    def hop_x_fwd(a, b, phi, drive):
        return -(1.0 + 0.12 * np.cos(drive)) * np.exp(-1j * phi * (b.tag[1] + 0.5))

    def hop_x_rev(a, b, phi, drive):
        return -(1.0 + 0.12 * np.cos(drive)) * np.exp(1j * phi * (a.tag[1] + 0.5))

    def hop_y(a, b, phi, drive):
        return -np.exp(1j * (0.3 * drive + 0.18 * phi * (a.tag[0] + 1)))

    def hop_diag(a, b, phi, drive):
        return -0.15 * np.exp(-1j * (0.4 * phi - 0.25 * drive))

    system = kwant.Builder()
    system[(lat(x, y) for x in range(length) for y in range(width))] = onsite
    for x in range(length - 1):
        for y in range(width):
            if y % 2 == 0:
                system[lat(x + 1, y), lat(x, y)] = hop_x_fwd
            else:
                # Reversed builder orientation tests Hermitian conjugation in both directions.
                system[lat(x, y), lat(x + 1, y)] = hop_x_rev
    system[kwant.builder.HoppingKind((0, 1), lat)] = hop_y
    system[kwant.builder.HoppingKind((-1, 1), lat)] = hop_diag
    _attach_square_leads(system, lat, width)

    energies = (0.91, 1.97, 3.11, 1.97, 0.91)
    points = (
        dict(phi=0.18, drive=0.0),
        dict(phi=-0.27, drive=0.55),
        dict(phi=0.41, drive=-0.7),
        dict(phi=-0.12, drive=1.05),
        dict(phi=0.33, drive=-0.35),
    )
    return ModelCase("complex_hopping", system.finalized(), energies, points, True)


def _spin_orbital_matrix_case():
    length, width = 8, 3
    lat = kwant.lattice.square(norbs=4)

    def onsite(site, gate, zeeman):
        x, y = site.tag
        return (
            (3.5 + 0.3 * np.sin(gate + 0.2 * x)) * _MAT_EYE4
            + _MAT_ORB_EPS
            + (0.25 * np.exp(0.35 * zeeman) + 0.1 * gate * zeeman) * _MAT_ZEEMAN
            + (0.15 * np.cos(gate - zeeman) * (1.0 + 0.1 * y)) * _MAT_ORB_SPIN
        )

    def hop_x(a, b, alpha, gate):
        return (
            (1.0 + 0.08 * gate**2) * _MAT_HOP_X
            - (0.35j * np.sin(alpha)) * _MAT_SOC_X
        )

    def hop_y(a, b, alpha):
        return _MAT_HOP_Y + (0.35j * np.sin(alpha)) * _MAT_SOC_Y

    system = kwant.Builder()
    system[(lat(x, y) for x in range(length) for y in range(width))] = onsite
    system[kwant.builder.HoppingKind((1, 0), lat)] = hop_x
    system[kwant.builder.HoppingKind((0, 1), lat)] = hop_y

    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = (
        3.5 * _MAT_EYE4 + _MAT_ORB_EPS + 0.12 * _MAT_ZEEMAN
    )
    lead[kwant.builder.HoppingKind((1, 0), lat)] = _MAT_HOP_X
    lead[kwant.builder.HoppingKind((0, 1), lat)] = _MAT_HOP_Y
    system.attach_lead(lead)
    system.attach_lead(lead.reversed())

    energies = (1.13, 2.41, 4.70, 2.41, 1.13)
    points = (
        dict(gate=0.0, zeeman=0.1, alpha=0.35),
        dict(gate=0.55, zeeman=-0.45, alpha=0.8),
        dict(gate=-0.7, zeeman=0.6, alpha=-0.5),
        dict(gate=0.9, zeeman=0.35, alpha=1.15),
        dict(gate=-0.3, zeeman=-0.65, alpha=0.2),
    )
    return ModelCase("spin_orbital_matrix", system.finalized(), energies, points, True)


def _branched_unsupported_case():
    length, width = 10, 4
    lat = kwant.lattice.square(norbs=1)
    disorder = np.random.default_rng(404).uniform(-0.2, 0.2, (length, width))

    def onsite(site, gate, bias):
        x, y = site.tag
        if gate > 0:
            shift = 0.45 * np.sin(gate) + 0.15 * gate**2
        else:
            shift = -0.3 * np.exp(gate) + 0.2 * gate
        return 4.0 + disorder[x, y] + shift + 0.1 * bias * (1.0 + 0.1 * y)

    system = kwant.Builder()
    system[(lat(x, y) for x in range(length) for y in range(width))] = onsite
    system[lat.neighbors()] = -1.0
    _attach_square_leads(system, lat, width)

    energies = (0.91, 1.97, 3.11, 1.97, 0.91)
    points = (
        dict(gate=0.45, bias=0.2),
        dict(gate=-0.55, bias=-0.3),
        dict(gate=0.0, bias=0.15),
        dict(gate=0.85, bias=-0.45),
        dict(gate=-0.25, bias=0.5),
    )
    return ModelCase("branched_unsupported", system.finalized(), energies, points, False)


_BUILDERS = {
    "nonlinear_onsite": _nonlinear_onsite_case,
    "complex_hopping": _complex_hopping_case,
    "spin_orbital_matrix": _spin_orbital_matrix_case,
    "branched_unsupported": _branched_unsupported_case,
}


@pytest.fixture(scope="module")
def all_cases():
    return {name: builder() for name, builder in _BUILDERS.items()}


@pytest.fixture(params=list(_BUILDERS))
def case(request, all_cases):
    return all_cases[request.param]


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=cuda)])
def backend(request, monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", request.param)
    if request.param == "cuda":
        assert kwantgpu.cuda_available(), "CUDA tests requested but backend unavailable"
    return request.param


def _assert_smatrix_close(actual, expected):
    assert isinstance(actual, kwant.solvers.common.SMatrix)
    assert actual.in_leads == expected.in_leads
    assert actual.out_leads == expected.out_leads
    assert actual.current_conserving == expected.current_conserving
    np.testing.assert_allclose(actual.data, expected.data, atol=1e-8, rtol=0)
    for i in actual.in_leads:
        for j in actual.out_leads:
            np.testing.assert_allclose(
                actual.transmission(j, i),
                expected.transmission(j, i),
                atol=1e-8,
                rtol=0,
            )


def _reference_smatrices(system, energies, points):
    return [
        kwant.smatrix(system, e, params=dict(p))
        for e, p in zip(energies, points, strict=True)
    ]


def _sector_transmissions(smatrix, n_leads):
    out = np.empty((n_leads, n_leads), dtype=float)
    for i in range(n_leads):
        for j in range(n_leads):
            val = smatrix.transmission(i, j)
            out[i, j] = smatrix.num_propagating(i) - val if i == j else val
    return out


def _reference_transmissions(system, energies, points):
    n_leads = len(system.leads)
    refs = _reference_smatrices(system, energies, points)
    return np.stack([_sector_transmissions(sm, n_leads) for sm in refs])


def _dynamic_site_count(system):
    sites = {i for i, (_, names) in enumerate(system.onsites) if names}
    for edge, (_, names) in enumerate(system.hoppings):
        if names:
            sites.update((system.graph.tail(edge), system.graph.head(edge)))
    return len(sites)


def _lead_band_margin(lead, energy):
    bands = kwant.physics.Bands(lead)
    ks = np.linspace(-np.pi, np.pi, 1001)
    vals = np.array([bands(k) for k in ks])
    extrema = []
    for col in vals.T:
        d = np.diff(col)
        turns = np.where(d[:-1] * d[1:] <= 0)[0] + 1
        extrema.extend(col[turns])
        extrema.extend((col[0], col[-1]))
    return float(np.min(np.abs(np.asarray(extrema) - energy)))


def test_reference_fixtures_well_conditioned_and_global(case):
    """Validate all local Kwant fixtures independently of kwantgpu.Scan."""
    system = case.system
    assert isinstance(system, kwant.builder.FiniteSystem)
    assert len(system.leads) == 2
    assert _dynamic_site_count(system) == len(system.sites)

    for energy in set(case.energies):
        for lead in system.leads:
            assert _lead_band_margin(lead, energy) > 0.1

    refs = _reference_smatrices(system, case.energies, case.points)
    transmissions = []
    for sm, point in zip(refs, case.points, strict=True):
        h = system.hamiltonian_submatrix(params=point, sparse=True).tocsr()
        assert np.max(np.abs((h - h.getH()).data), initial=0.0) < 1e-12
        eye = np.eye(sm.data.shape[0])
        np.testing.assert_allclose(sm.data.conj().T @ sm.data, eye, atol=1e-11, rtol=0)
        assert sm.num_propagating(0) >= 1
        assert sm.num_propagating(1) >= 1
        t10 = sm.transmission(1, 0)
        assert 0.0 < t10 < sm.num_propagating(0)
        transmissions.append(t10)

    assert len({round(t, 6) for t in transmissions}) == len(transmissions)


def test_reference_fixture_model_properties(all_cases):
    """Verify nonlinearity, complex conjugation, spin-orbital blocks, and branch jump."""
    # 1. Global nonlinear onsite: nonzero cross-derivative and site-tag disorder.
    onsite_case = all_cases["nonlinear_onsite"]
    h00 = onsite_case.system.hamiltonian_submatrix(params=dict(gate=0.0, bias=0.0)).diagonal()
    h10 = onsite_case.system.hamiltonian_submatrix(params=dict(gate=0.7, bias=0.0)).diagonal()
    h01 = onsite_case.system.hamiltonian_submatrix(params=dict(gate=0.0, bias=0.7)).diagonal()
    h11 = onsite_case.system.hamiltonian_submatrix(params=dict(gate=0.7, bias=0.7)).diagonal()
    cross = h11 - h10 - h01 + h00
    assert np.min(np.abs(cross)) > 0.05
    assert np.std(h00.real) > 0.05

    # 2. Complex hopping phases + Hermitian conjugation sensitivity.
    hop_case = all_cases["complex_hopping"]
    p_pos = dict(phi=0.35, drive=0.4)
    p_neg = dict(phi=-0.35, drive=0.4)
    h_hop = hop_case.system.hamiltonian_submatrix(params=p_pos)
    np.testing.assert_allclose(h_hop, h_hop.conj().T, atol=1e-12, rtol=0)
    upper = np.triu(h_hop, 1)
    lower = np.tril(h_hop, -1)
    assert np.max(np.abs(upper.imag)) > 0.2
    assert np.max(np.abs(lower.imag)) > 0.2
    sm_pos = kwant.smatrix(hop_case.system, 1.97, params=p_pos)
    sm_neg = kwant.smatrix(hop_case.system, 1.97, params=p_neg)
    assert not np.allclose(sm_pos.data, sm_neg.data, atol=1e-3)

    # 3. Matrix-valued spin/orbital callback: 4 orbitals/site, non-symmetric hoppings.
    mat_case = all_cases["spin_orbital_matrix"]
    assert mat_case.system.sites[0].family.norbs == 4
    h_mat = mat_case.system.hamiltonian_submatrix(params=mat_case.points[1])
    np.testing.assert_allclose(h_mat, h_mat.conj().T, atol=1e-12, rtol=0)
    assert np.max(np.abs(h_mat - h_mat.T)) > 0.05
    h_a = mat_case.system.hamiltonian_submatrix(params=dict(gate=0.0, zeeman=0.0, alpha=0.4))
    h_b = mat_case.system.hamiltonian_submatrix(params=dict(gate=0.5, zeeman=0.0, alpha=0.4))
    h_c = mat_case.system.hamiltonian_submatrix(params=dict(gate=1.0, zeeman=0.0, alpha=0.4))
    assert np.max(np.abs(h_c - 2 * h_b + h_a)) > 0.05

    # 4. Branched unsupported model spans both sides of gate > 0 with a jump at 0.
    branch_case = all_cases["branched_unsupported"]
    gates = [p["gate"] for p in branch_case.points]
    assert any(g > 0 for g in gates)
    assert any(g <= 0 for g in gates)
    h_above = branch_case.system.hamiltonian_submatrix(params=dict(gate=1e-6, bias=0.1)).diagonal()
    h_below = branch_case.system.hamiltonian_submatrix(params=dict(gate=-1e-6, bias=0.1)).diagonal()
    assert np.min(np.abs(h_above - h_below)) > 0.25


def test_scan_smatrix_and_reversed_reuse(backend, case):
    """Test compiled Scan(system, compile=True) S-matrix sweeps and reversed reuse."""
    scan = kwantgpu.Scan(case.system, compile=True)
    energies = list(case.energies)
    points = [dict(p) for p in case.points]

    expected = _reference_smatrices(case.system, energies, points)
    results = scan(energies, params=points)
    assert scan.stats["compiled"] is case.compiled
    assert len(results) == len(points)
    for got, ref in zip(results, expected, strict=True):
        _assert_smatrix_close(got, ref)

    # Reversed paired energy + parameter reuse on the same Scan instance.
    rev_results = scan(energies[::-1], params=points[::-1])
    assert scan.stats["compiled"] is case.compiled
    assert len(rev_results) == len(points)
    for got, ref in zip(rev_results, expected[::-1], strict=True):
        _assert_smatrix_close(got, ref)

    # Reversed scalar-energy reuse on the same Scan instance.
    scalar_energy = energies[1]
    expected_scalar = _reference_smatrices(
        case.system, [scalar_energy] * len(points), points[::-1]
    )
    scalar_results = scan(scalar_energy, params=points[::-1])
    assert scan.stats["compiled"] is case.compiled
    assert len(scalar_results) == len(points)
    for got, ref in zip(scalar_results, expected_scalar, strict=True):
        _assert_smatrix_close(got, ref)


def test_scan_transmissions_and_reversed_reuse(backend, case):
    """Test Scan(system, compile=True).transmissions(...) and reversed reuse."""
    scan = kwantgpu.Scan(case.system, compile=True)
    energies = list(case.energies)
    points = [dict(p) for p in case.points]

    expected = _reference_transmissions(case.system, energies, points)
    actual = scan.transmissions(energies, params=points)
    assert scan.stats["compiled"] is case.compiled
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)

    # Reversed paired energy + parameter reuse on the same Scan instance.
    rev_actual = scan.transmissions(energies[::-1], params=points[::-1])
    assert scan.stats["compiled"] is case.compiled
    assert rev_actual.shape == expected.shape
    np.testing.assert_allclose(rev_actual, expected[::-1], atol=1e-8, rtol=0)

    # Reversed scalar-energy reuse on the same Scan instance.
    scalar_energy = energies[1]
    expected_scalar = _reference_transmissions(
        case.system, [scalar_energy] * len(points), points[::-1]
    )
    scalar_actual = scan.transmissions(scalar_energy, params=points[::-1])
    assert scan.stats["compiled"] is case.compiled
    assert scalar_actual.shape == expected_scalar.shape
    np.testing.assert_allclose(scalar_actual, expected_scalar, atol=1e-8, rtol=0)


def test_scan_mixed_smatrix_and_transmissions_reuse(backend, case):
    """Reuse one Scan(system, compile=True) across smatrix and transmissions calls."""
    scan = kwantgpu.Scan(case.system, compile=True)
    energies = list(case.energies)
    points = [dict(p) for p in case.points]

    expected_sm = _reference_smatrices(case.system, energies, points)
    expected_tr = np.stack(
        [_sector_transmissions(sm, len(case.system.leads)) for sm in expected_sm]
    )

    sm_fwd = scan(energies, params=points)
    assert scan.stats["compiled"] is case.compiled
    for got, ref in zip(sm_fwd, expected_sm, strict=True):
        _assert_smatrix_close(got, ref)

    tr_rev = scan.transmissions(energies[::-1], params=points[::-1])
    assert scan.stats["compiled"] is case.compiled
    np.testing.assert_allclose(tr_rev, expected_tr[::-1], atol=1e-8, rtol=0)

    sm_rev = scan(energies[::-1], params=points[::-1])
    assert scan.stats["compiled"] is case.compiled
    for got, ref in zip(sm_rev, expected_sm[::-1], strict=True):
        _assert_smatrix_close(got, ref)
