"""Independent public-API tests for compiled two-terminal recursive transport."""
import kwant
import numpy as np
import pytest

import kwantgpu as kg
from test_kwantgpu import cuda

_S0 = np.eye(2, dtype=complex)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
_SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=cuda)])
def backend(request, monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", request.param)
    return request.param


def _stock_probabilities(system, energies, points, *, check_hermiticity=True, min_channels=2):
    es = np.broadcast_to(np.asarray(energies, dtype=float), (len(points),))
    expected = np.empty((len(points), 2, 2), dtype=float)
    channels = []
    for idx, (energy, point) in enumerate(zip(es, points, strict=True)):
        ref = kwant.smatrix(
            system,
            float(energy),
            params=point,
            check_hermiticity=check_hermiticity,
        )
        n0, n1 = ref.num_propagating(0), ref.num_propagating(1)
        assert n0 >= min_channels and n1 >= min_channels
        channels.append((n0, n1))
        mat = np.array(
            [[ref.transmission(out_lead, in_lead) for in_lead in range(2)] for out_lead in range(2)],
            dtype=float,
        )
        mat[0, 0] = n0 - mat[0, 0]
        mat[1, 1] = n1 - mat[1, 1]
        expected[idx] = mat
    return expected, channels


def _assert_scan_matches_stock(
    system,
    energies,
    points,
    backend,
    *,
    scan=None,
    check_hermiticity=True,
    min_channels=2,
):
    if scan is None:
        scan = kg.Scan(system, compile=True, check_hermiticity=check_hermiticity)
    got = scan.transmissions(energies, params=points)
    assert scan.stats["compiled"] is True
    assert scan.stats["backend"] == backend
    assert got.shape == (len(points), 2, 2)
    expected, channels = _stock_probabilities(
        system,
        energies,
        points,
        check_hermiticity=check_hermiticity,
        min_channels=min_channels,
    )
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-8)
    return got, expected, channels, scan


def _dense_nonreciprocal_chain(width, length, *, x_symmetric, absorbing=False, seed=101):
    rng = np.random.default_rng(seed)

    def hermitian(scale):
        raw = rng.normal(size=(width, width)) + 1j * rng.normal(size=(width, width))
        return (scale / np.sqrt(width)) * (raw + raw.conj().T)

    h0 = hermitian(0.32)
    v1 = hermitian(0.95)
    v2 = hermitian(0.75)
    v_fix = hermitian(0.9)
    loss_prof = np.diag(np.linspace(0.35, 1.0, width))

    phases = np.exp(1j * rng.uniform(-0.85, 0.95, size=width))
    b0 = -np.diag(phases) + (0.22 / np.sqrt(width)) * (
        rng.normal(size=(width, width)) + 1j * rng.normal(size=(width, width))
    )
    b1 = (0.2 / np.sqrt(width)) * (
        rng.normal(size=(width, width)) + 1j * rng.normal(size=(width, width))
    )
    # Verify inter-slice hopping is genuinely non-Hermitian and non-transpose-symmetric.
    assert np.linalg.norm(b0 - b0.conj().T) > 0.5
    assert np.linalg.norm(b0 - b0.T) > 0.5

    lat = kwant.lattice.chain(norbs=width)
    syst = kwant.Builder()
    mid = 0.5 * (length - 1)

    if absorbing:
        def onsite(site, gate, shift, loss):
            x = site.tag[0]
            if x_symmetric:
                f = np.cos(0.45 * (x - mid))
                g = np.exp(-0.22 * (x - mid) ** 2)
                c = 0.85 * np.exp(-0.25 * (x - mid) ** 2)
                abs_x = np.exp(-0.18 * (x - mid) ** 2)
            else:
                f = (x - mid) / mid
                g = np.sin(0.65 * (x + 1))
                c = 1.15 * np.exp(-0.5 * x)
                abs_x = np.exp(-0.45 * x)
            return (
                h0
                + c * v_fix
                + (gate * f) * v1
                + (0.35 * np.tanh(shift) * g) * v2
                - 1j * (loss * abs_x) * loss_prof
            )
    else:
        def onsite(site, gate, shift):
            x = site.tag[0]
            if x_symmetric:
                f = np.cos(0.45 * (x - mid))
                g = np.exp(-0.22 * (x - mid) ** 2)
                c = 0.85 * np.exp(-0.25 * (x - mid) ** 2)
            else:
                f = (x - mid) / mid
                g = np.sin(0.65 * (x + 1))
                c = 0.9 * ((x + 1) / length)
            return h0 + c * v_fix + (gate * f) * v1 + (0.35 * np.tanh(shift) * g) * v2

    def hopping(a, b, phase):
        return b0 * np.exp(1j * phase) + (0.18 * np.sin(phase)) * b1

    for x in range(length):
        syst[lat(x)] = onsite
    for x in range(length - 1):
        syst[lat(x + 1), lat(x)] = hopping

    lead = kwant.Builder(kwant.TranslationalSymmetry((-1,)))
    lead[lat(0)] = h0
    lead[lat(1), lat(0)] = hopping
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _magnetic_flux_strip(width, length, *, x_symmetric, diagonal_hop=False):
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    mid = 0.5 * (length - 1)
    y0 = 0.5 * (width - 1)

    def onsite(site, gate, bias):
        x, y = site.tag
        y_mod = 0.22 * np.cos(0.55 * (y - y0))
        if x_symmetric:
            pot = gate * np.exp(-0.16 * (x - mid) ** 2) * (1.0 + 0.2 * np.sin(0.45 * y))
            pot = pot + 0.18 * np.cos(bias) * np.cos(0.5 * (x - mid))
        else:
            pot = gate * (0.25 + x / (length - 1)) * (1.0 + 0.2 * y / (width - 1))
            pot = pot + 0.25 * np.sin(0.55 * x + 0.35 * y) + 0.2 * np.tanh(bias) * ((x - mid) / mid)
        return 4.0 + y_mod + pot

    def hop_x(a, b, flux):
        return -np.exp(1j * flux * (a.tag[1] - y0))

    def hop_diag(a, b, flux):
        y_mid = 0.5 * (a.tag[1] + b.tag[1]) - y0
        return -0.16 * np.exp(1j * flux * y_mid)

    for x in range(length):
        for y in range(width):
            syst[lat(x, y)] = onsite
    for x in range(length):
        for y in range(width - 1):
            syst[lat(x, y + 1), lat(x, y)] = -1.0
    for x in range(length - 1):
        for y in range(width):
            syst[lat(x + 1, y), lat(x, y)] = hop_x
        if diagonal_hop:
            for y in range(width - 1):
                syst[lat(x + 1, y + 1), lat(x, y)] = hop_diag

    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    for y in range(width):
        lead[lat(0, y)] = 4.0
    for y in range(width - 1):
        lead[lat(0, y + 1), lat(0, y)] = -1.0
    for y in range(width):
        lead[lat(1, y), lat(0, y)] = hop_x
    if diagonal_hop:
        for y in range(width - 1):
            lead[lat(1, y + 1), lat(0, y)] = hop_diag
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _spin_flux_strip(ny, length, *, x_symmetric):
    lat = kwant.lattice.square(norbs=2)
    syst = kwant.Builder()
    mid = 0.5 * (length - 1)
    y0 = 0.5 * (ny - 1)

    def onsite(site, gate, zeeman):
        x, y = site.tag
        if x_symmetric:
            profile = np.exp(-0.18 * (x - mid) ** 2)
            base = 0.2 * np.cos(0.5 * (x - mid)) * np.cos(0.4 * (y - y0))
        else:
            profile = 0.3 + 0.7 * (x / (length - 1))
            base = 0.25 * np.sin(0.6 * x + 0.35 * y)
        return (4.0 + base + gate * profile) * _S0 + zeeman * _SZ + 0.08 * _SX

    def hop_x(a, b, flux, alpha):
        return np.exp(1j * flux * (a.tag[1] - y0)) * (-_S0 - 1j * alpha * _SY)

    def hop_y(a, b, alpha):
        return -_S0 + 1j * alpha * _SX

    for x in range(length):
        for y in range(ny):
            syst[lat(x, y)] = onsite
    for x in range(length):
        for y in range(ny - 1):
            syst[lat(x, y + 1), lat(x, y)] = hop_y
    for x in range(length - 1):
        for y in range(ny):
            syst[lat(x + 1, y), lat(x, y)] = hop_x

    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    for y in range(ny):
        lead[lat(0, y)] = lambda site, zeeman: 4.0 * _S0 + zeeman * _SZ
    for y in range(ny - 1):
        lead[lat(0, y + 1), lat(0, y)] = hop_y
    for y in range(ny):
        lead[lat(1, y), lat(0, y)] = hop_x
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _absorbing_flux_strip(width, length, *, x_symmetric):
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    mid = 0.5 * (length - 1)
    y0 = 0.5 * (width - 1)

    def onsite(site, gate, loss):
        x, y = site.tag
        if x_symmetric:
            real_pot = 4.0 + gate * np.exp(-0.18 * (x - mid) ** 2) + 0.25 * np.cos(0.45 * (y - y0))
            abs_prof = np.exp(-0.2 * (x - mid) ** 2) * (0.25 + 0.75 * (y / (width - 1)))
        else:
            real_pot = 4.0 + gate * (0.2 + x / (length - 1)) + 0.35 * np.sin(0.5 * x + 0.4 * y)
            abs_prof = np.exp(-0.28 * x) * (0.35 + 0.65 * (y / (width - 1)))
        return real_pot - 1j * loss * abs_prof

    def hop_x(a, b, flux):
        return -np.exp(1j * flux * (a.tag[1] - y0))

    def hop_diag(a, b, flux):
        return -0.18 * np.exp(1j * flux * (a.tag[1] - y0))

    for x in range(length):
        for y in range(width):
            syst[lat(x, y)] = onsite
    for x in range(length):
        for y in range(width - 1):
            syst[lat(x, y + 1), lat(x, y)] = -1.0
    for x in range(length - 1):
        for y in range(width):
            syst[lat(x + 1, y), lat(x, y)] = hop_x
        for y in range(width - 1):
            syst[lat(x + 1, y + 1), lat(x, y)] = hop_diag

    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    for y in range(width):
        lead[lat(0, y)] = 4.0
    for y in range(width - 1):
        lead[lat(0, y + 1), lat(0, y)] = -1.0
    for y in range(width):
        lead[lat(1, y), lat(0, y)] = hop_x
    for y in range(width - 1):
        lead[lat(1, y + 1), lat(0, y)] = hop_diag
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _nearly_mirrored_strip(width, length):
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    mid = 0.5 * (length - 1)
    y0 = 0.5 * (width - 1)

    def onsite(site, gate, tilt, quad):
        x, y = site.tag
        barrier = 1.15 * np.exp(-0.28 * (x - mid) ** 2) * (0.7 + 0.3 * np.cos(0.45 * (y - y0)))
        sym = 4.0 + barrier + gate * np.exp(-0.18 * (x - mid) ** 2)
        anti_lin = tilt * ((x - mid) / mid) * (0.7 + 0.3 * np.cos(0.5 * y))
        anti_quad = (quad ** 2) * np.sin(0.65 * (x - mid)) * (0.6 + 0.4 * (y / (width - 1)))
        return sym + anti_lin + anti_quad

    def hop_x(a, b, flux):
        return -np.exp(1j * flux * (a.tag[1] - y0))

    for x in range(length):
        for y in range(width):
            syst[lat(x, y)] = onsite
    for x in range(length):
        for y in range(width - 1):
            syst[lat(x, y + 1), lat(x, y)] = -1.0
    for x in range(length - 1):
        for y in range(width):
            syst[lat(x + 1, y), lat(x, y)] = hop_x

    left = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    for y in range(width):
        left[lat(0, y)] = 4.0
    for y in range(width - 1):
        left[lat(0, y + 1), lat(0, y)] = -1.0
    for y in range(width):
        left[lat(1, y), lat(0, y)] = hop_x

    right = kwant.Builder(kwant.TranslationalSymmetry((1, 0)))
    for y in range(width):
        right[lat(0, y)] = lambda site, lead_bias: 4.0 + lead_bias
    for y in range(width - 1):
        right[lat(0, y + 1), lat(0, y)] = -1.0
    for y in range(width):
        right[lat(1, y), lat(0, y)] = hop_x

    syst.attach_lead(left)
    syst.attach_lead(right)
    return syst.finalized()


@pytest.mark.parametrize(
    "width, length, x_symmetric, seed",
    [
        (12, 8, True, 101),
        (12, 9, False, 102),
        (16, 9, True, 103),
        (16, 8, False, 104),
    ],
)
def test_dense_complex_nonreciprocal_chain(backend, width, length, x_symmetric, seed):
    system = _dense_nonreciprocal_chain(width, length, x_symmetric=x_symmetric, seed=seed)
    points = [
        dict(gate=0.12, shift=-0.25, phase=0.08),
        dict(gate=-0.38, shift=0.45, phase=-0.22),
        dict(gate=0.27, shift=0.15, phase=0.31),
        dict(gate=-0.11, shift=-0.40, phase=0.08),
    ]
    energies = [0.15, -0.28, 0.34, 0.15]
    got, _, channels, scan = _assert_scan_matches_stock(system, energies, points, backend, min_channels=4)
    for row, (n0, n1) in zip(got, channels, strict=True):
        assert 0.5 < row[1, 0] < min(n0, n1) - 0.5
    # Scalar energy reuse on the same Scan with reversed parameter order.
    _assert_scan_matches_stock(system, 0.15, points[::-1], backend, scan=scan, min_channels=4)


@pytest.mark.parametrize("x_symmetric", [True, False])
@pytest.mark.parametrize("diagonal_hop", [False, True])
def test_magnetic_flux_strip_w14(backend, x_symmetric, diagonal_hop):
    length = 10 if x_symmetric else 9
    system = _magnetic_flux_strip(14, length, x_symmetric=x_symmetric, diagonal_hop=diagonal_hop)
    points = [
        dict(gate=0.18, bias=0.15, flux=0.09),
        dict(gate=-0.32, bias=-0.42, flux=-0.13),
        dict(gate=0.45, bias=0.33, flux=0.16),
        dict(gate=-0.12, bias=0.21, flux=0.09),
    ]
    energies = [1.55, 1.82, 2.05, 1.55]
    _assert_scan_matches_stock(system, energies, points, backend, min_channels=3)


@pytest.mark.parametrize("x_symmetric, length", [(True, 8), (False, 9)])
def test_magnetic_flux_spin_strip_w20(backend, x_symmetric, length):
    # 10 transverse sites x 2 spin orbitals = 20 orbitals per slice.
    system = _spin_flux_strip(10, length, x_symmetric=x_symmetric)
    points = [
        dict(gate=0.22, zeeman=0.14, flux=0.11, alpha=0.24),
        dict(gate=-0.35, zeeman=0.28, flux=-0.15, alpha=0.18),
        dict(gate=0.41, zeeman=-0.19, flux=0.07, alpha=0.31),
    ]
    energies = [1.65, 1.95, 2.15]
    _assert_scan_matches_stock(system, energies, points, backend, min_channels=4)


@pytest.mark.parametrize("x_symmetric", [False, True])
def test_non_hermitian_absorbing_flux_strip(backend, x_symmetric):
    system = _absorbing_flux_strip(16, 10, x_symmetric=x_symmetric)
    # First point is Hermitian (loss=0); subsequent points are non-Hermitian absorbing.
    points = [
        dict(gate=0.12, loss=0.0, flux=0.11),
        dict(gate=0.25, loss=0.18, flux=0.14),
        dict(gate=-0.18, loss=0.32, flux=-0.13),
        dict(gate=0.05, loss=0.24, flux=0.14),
    ]
    energies = [1.6, 1.78, 1.92, 1.78]
    got, _, _, _ = _assert_scan_matches_stock(
        system,
        energies,
        points,
        backend,
        check_hermiticity=False,
        min_channels=4,
    )
    # Hermitian limit at loss=0 conserves probability.
    np.testing.assert_allclose(got[0], np.full((2, 2), got[0, 1, 0]), rtol=0.0, atol=1e-10)
    # Absorbing points strictly lose current and break reciprocity.
    for row in got[1:]:
        assert row[0, 0] > row[1, 0] + 1e-2
        assert row[1, 1] > row[0, 1] + 1e-2
        assert abs(row[1, 0] - row[0, 1]) > 1e-3
        if not x_symmetric:
            assert abs(row[0, 0] - row[1, 1]) > 1e-2


def test_non_hermitian_absorbing_dense_chain(backend):
    system = _dense_nonreciprocal_chain(12, 8, x_symmetric=False, absorbing=True, seed=205)
    points = [
        dict(gate=0.1, shift=-0.2, phase=0.09, loss=0.0),
        dict(gate=0.45, shift=0.35, phase=-0.19, loss=0.35),
        dict(gate=-0.55, shift=-0.25, phase=0.24, loss=0.55),
    ]
    energies = [0.12, -0.18, 0.25]
    got, _, _, _ = _assert_scan_matches_stock(
        system,
        energies,
        points,
        backend,
        check_hermiticity=False,
        min_channels=4,
    )
    np.testing.assert_allclose(got[0], np.full((2, 2), got[0, 1, 0]), rtol=0.0, atol=1e-10)
    for row in got[1:]:
        assert row[0, 0] > row[1, 0] + 1e-2
        assert row[1, 1] > row[0, 1] + 1e-2
        assert abs(row[0, 0] - row[1, 1]) > 1e-2
        assert abs(row[1, 0] - row[0, 1]) > 1e-3


@pytest.mark.parametrize("length", [9, 10])
def test_nearly_mirrored_breaks_symmetry_away_from_first_point(backend, length):
    width = 18
    system = _nearly_mirrored_strip(width, length)

    # Verify exact x-mirror symmetry of the device Hamiltonian at points[0].
    p0 = dict(gate=0.35, tilt=0.0, quad=0.0, flux=0.0, lead_bias=0.0)
    h0 = system.hamiltonian_submatrix(params=p0, sparse=False)
    coords = {site.tag: i for i, site in enumerate(system.sites)}
    mirror = np.array([coords[length - 1 - site.tag[0], site.tag[1]] for site in system.sites])
    np.testing.assert_allclose(h0[np.ix_(mirror, mirror)], h0, rtol=0.0, atol=1e-14)

    points = [
        p0,
        dict(p0, tilt=0.65),
        dict(p0, quad=0.85),
        dict(p0, flux=0.14),
        dict(p0, lead_bias=0.55),
        dict(gate=-0.25, tilt=-0.5, quad=0.7, flux=-0.12, lead_bias=0.45),
    ]
    energies = [1.65, 1.65, 1.65, 1.65, 1.65, 1.88]

    # Confirm the perturbed device Hamiltonians genuinely break x-mirror symmetry.
    for p in points[1:4]:
        hk = system.hamiltonian_submatrix(params=p, sparse=False)
        assert np.max(np.abs(hk[np.ix_(mirror, mirror)] - hk)) > 0.1

    # Path A: compile and evaluate first on ONLY the exactly-mirrored point,
    # then reuse the same Scan on symmetry-breaking points.
    scan = kg.Scan(system, compile=True)
    got0, _, _, _ = _assert_scan_matches_stock(system, energies[:1], points[:1], backend, scan=scan, min_channels=4)
    got_all, _, channels, _ = _assert_scan_matches_stock(system, energies, points, backend, scan=scan, min_channels=4)

    # Confirm lead_bias actually creates asymmetric open channel counts.
    assert channels[0][0] == channels[0][1]
    assert channels[4][0] != channels[4][1]
    # Confirm every symmetry-breaking perturbation noticeably shifts transport.
    for idx in (1, 2, 3, 4):
        assert abs(got_all[idx, 1, 0] - got0[0, 1, 0]) > 1e-2

    # Path B: fresh Scan compiled directly on the full batch whose first point is mirrored.
    _assert_scan_matches_stock(system, energies, points, backend, min_channels=4)
