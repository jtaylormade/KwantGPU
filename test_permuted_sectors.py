"""Conservation sectors whose orbitals are interleaved site by site.

On a multi-site lead with an onsite ``conservation_law`` (``sigma_z``, ``tau_z``)
the orbitals run ``[s0_up, s0_dn, s1_up, s1_dn, ...]``. The stacked sector
projectors are then a permutation matrix instead of the identity.
"""
import os

import kwant
import numpy as np
import pytest
from kwant.builder import HoppingKind

import kwantgpu as kg
from _kwantgpu import lead_blocks
from benchmarks import smatrix_transmission_matrix

_S0 = np.eye(2, dtype=complex)
_SX = np.array([[0, 1], [1, 0]], dtype=complex)
_SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
_SZ = np.array([[1, 0], [0, -1]], dtype=complex)

_BACKENDS = ["cpu"]
if os.environ.get("KWANT_GPU_TESTS") == "1" and kg.cuda_available():
    _BACKENDS.append("cuda")


def _rashba(width=6, length=5, *, sign=-1, parameterized=True, leads=2, rashba_lead=False):
    """Spinful strip with spin-conserving, Zeeman-split leads."""
    lat = kwant.lattice.square(norbs=2)
    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(length) for y in range(width))] = 4. * _S0 + .1 * _SX
    syst[HoppingKind((1, 0), lat)] = lambda a, b, alpha: -_S0 - .5j * alpha * _SY
    syst[HoppingKind((0, 1), lat)] = lambda a, b, alpha: -_S0 + .5j * alpha * _SX

    if parameterized:
        def lead_onsite(site, vz):
            return (4. + .03 * site.pos[1]) * _S0 + vz * _SZ
    else:
        def lead_onsite(site):
            return (4. + .03 * site.pos[1]) * _S0 + .3 * _SZ
    for sym in [(-1, 0), (1, 0)][:leads]:
        lead = kwant.Builder(kwant.TranslationalSymmetry(sym), conservation_law=sign * _SZ)
        lead[(lat(0, y) for y in range(width))] = lead_onsite
        # A y-dependent hopping keeps B != t*I, so sectors need the wide solver.
        lead[HoppingKind((1, 0), lat)] = lambda a, b: -(1. + .05 * a.pos[1]) * _S0
        lead[HoppingKind((0, 1), lat)] = -_S0
        syst.attach_lead(lead)
    return syst.finalized()


def _points(system, n=6):
    names = [x for x in ("alpha", "vz") if x in _names(system)]
    return [dict(alpha=.1 + .05 * i, **({"vz": .25 + .02 * i} if "vz" in names else {}))
            for i in range(n)]


def _names(system):
    out = {"alpha"}
    for lead in system.leads:
        out |= set(lead.parameters or ())
    return out


def _stock(system, energy, points):
    mats = [smatrix_transmission_matrix(kwant.smatrix(system, energy, params=p)) for p in points]
    return np.stack(mats)


@pytest.fixture(params=_BACKENDS)
def backend(request, monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", request.param)
    return request.param


def test_permuted_sectors_are_index_arrays():
    system = _rashba(parameterized=False)
    for lead in system.leads:
        sectors = lead_blocks.sectors(lead, {"alpha": 0.})
        assert len(sectors) == 2
        assert all(isinstance(x, np.ndarray) for x in sectors)
        # Orbitals alternate up/down site by site.
        np.testing.assert_array_equal(np.sort(np.concatenate(sectors)), np.arange(12))
        np.testing.assert_array_equal(sectors[0], np.arange(0, 12, 2))
        np.testing.assert_array_equal(sectors[1], np.arange(1, 12, 2))


def test_canonical_sectors_stay_slices():
    lat = kwant.lattice.square(norbs=2)
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)), conservation_law=-_SZ)
    lead[lat(0, 0)] = _S0 + .2 * _SZ
    lead[HoppingKind((1, 0), lat)] = -_S0
    sectors = lead_blocks.sectors(lead.finalized(), {})
    assert sectors == [slice(0, 1), slice(1, 2)]
    assert lead_blocks.size(sectors[1]) == 1


@pytest.mark.parametrize("sign", [-1, 1])
def test_permuted_modes_match_kwant(sign):
    system = _rashba(sign=sign, parameterized=False)
    for lead in system.leads:
        blocks = lead_blocks.sectors(lead, {"alpha": 0.})
        for energy in (-.4, 0.1, 1.3):
            ours = lead_blocks.modes(lead, blocks, energy, {"alpha": 0.})
            ref = lead.modes(energy, params={"alpha": 0.})
            np.testing.assert_array_equal(ours[0].block_nmodes, ref[0].block_nmodes)
            np.testing.assert_allclose(ours[0].wave_functions, ref[0].wave_functions, atol=1e-12, rtol=0)
            np.testing.assert_allclose(ours[0].velocities, ref[0].velocities, atol=1e-12, rtol=0)
            np.testing.assert_allclose(ours[0].momenta, ref[0].momenta, atol=1e-12, rtol=0)
            for name in ("vecs", "vecslmbdainv", "sqrt_hop"):
                np.testing.assert_allclose(getattr(ours[1], name), getattr(ref[1], name),
                                           atol=1e-12, rtol=0)


@pytest.mark.parametrize("parameterized", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_scan_transmissions_permuted_sectors(backend, parameterized, sign):
    system = _rashba(parameterized=parameterized, sign=sign)
    points = _points(system)
    scan = kg.Scan(system, compile=True)
    for energy in (0.35, np.linspace(.2, .5, len(points))):
        got = scan.transmissions(energy, params=points)
        ref = np.stack([smatrix_transmission_matrix(kwant.smatrix(system, e, params=p))
                        for e, p in zip(np.broadcast_to(energy, len(points)), points)])
        assert got.shape == (len(points), 4, 4)
        np.testing.assert_allclose(got, ref, atol=1e-8, rtol=0)
    assert scan.stats["backend"] == backend
    if backend == "cuda":
        assert scan.stats["lead_fallbacks"] == 0
    if backend == "cuda" and parameterized:
        # Every conservation sector is a compiled square sub-lead on the GPU.
        assert scan._transport._wide_gpu_leads
        assert scan.stats["wide_blocks"] > 0


def test_scan_smatrix_permuted_sectors(backend):
    system = _rashba(parameterized=True)
    points = _points(system, 3)
    scan = kg.Scan(system, compile=True)
    for got, p in zip(scan(.35, params=points), points):
        ref = kwant.smatrix(system, .35, params=p)
        np.testing.assert_allclose(got.data, ref.data, atol=1e-8, rtol=0)
        np.testing.assert_allclose(smatrix_transmission_matrix(got),
                                   smatrix_transmission_matrix(ref), atol=1e-8, rtol=0)
        assert got.transmission((1, 0), (0, 1)) == pytest.approx(
            ref.transmission((1, 0), (0, 1)), abs=1e-8)


def test_scan_three_terminal_permuted_sectors(backend):
    """A third, differently sized permuted lead exercises sector-major ordering."""
    lat = kwant.lattice.square(norbs=2)
    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(6) for y in range(6))] = 4. * _S0
    syst[HoppingKind((1, 0), lat)] = lambda a, b, alpha: -_S0 - .5j * alpha * _SY
    syst[HoppingKind((0, 1), lat)] = -_S0
    for sym, sites in (((-1, 0), [lat(0, y) for y in range(6)]),
                       ((1, 0), [lat(0, y) for y in range(6)]),
                       ((0, 1), [lat(x, 0) for x in range(1, 5)])):
        lead = kwant.Builder(kwant.TranslationalSymmetry(sym), conservation_law=-_SZ)
        lead[sites] = 4. * _S0 + .2 * _SZ
        lead[HoppingKind((1, 0), lat)] = -_S0
        lead[HoppingKind((0, 1), lat)] = -_S0
        syst.attach_lead(lead)
    system = syst.finalized()
    points = [{"alpha": .1 * i} for i in range(1, 4)]
    got = kg.Scan(system, compile=True).transmissions(.4, params=points)
    ref = _stock(system, .4, points)
    np.testing.assert_allclose(got, ref, atol=1e-8, rtol=0)


def test_noncanonical_rotated_sectors_still_use_kwant():
    """Sectors that are not a permutation of the orbitals keep the old behaviour."""
    lat = kwant.lattice.square(norbs=2)
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)), conservation_law=_SX)
    lead[(lat(0, y) for y in range(3))] = _S0 + .2 * _SX
    lead[HoppingKind((1, 0), lat)] = -_S0
    lead[HoppingKind((0, 1), lat)] = -_S0
    assert lead_blocks.sectors(lead.finalized(), {}) is None
