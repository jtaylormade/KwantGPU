"""Periodic callback tracing, orientation and public transmission parity."""
import kwant
import numpy as np
import pytest

import kwantgpu as kg
from _kwantgpu.expressions import LeadProgram, Unsupported
from benchmark_standard import problem
from test_kwantgpu import cuda


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=cuda)])
def backend(monkeypatch, request):
    monkeypatch.setenv("KWANTGPU_BACKEND", request.param)
    return request.param


def periodic_wire():
    lat = kwant.lattice.square(norbs=1)

    def onsite(site, gate):
        return 4. + gate * np.sin(.43 * site.tag[0])

    def contact(site, shift):
        return 4. + .12 * np.cos(shift + site.tag[1])

    def hopping(a, b, flux):
        return -np.exp(1j * flux * a.tag[1])

    def branched(site, shift):
        return 4. + (.2 if shift > 0. else -.12)

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(10) for y in range(6))] = onsite
    syst[lat.neighbors()] = -1.
    for side in (-1, 1):
        lead = kwant.Builder(kwant.TranslationalSymmetry((side, 0)))
        lead[(lat(0, y) for y in range(6))] = contact if side == -1 else branched
        lead[kwant.builder.HoppingKind((0, 1), lat)] = -1.
        lead[kwant.builder.HoppingKind((1, 0), lat)] = hopping
        syst.attach_lead(lead)
    return syst.finalized()


def test_symbolic_cell_and_intercell():
    system = periodic_wire()
    points = [dict(gate=.1, flux=.04*i, shift=i-.3) for i in range(4)]
    left, right = system.leads
    program = LeadProgram(left, points[0])
    h, b = program.evaluate(points)
    for p, a, v in zip(points, h, b):
        np.testing.assert_allclose(a, left.cell_hamiltonian(params=p), atol=1e-14, rtol=0)
        np.testing.assert_allclose(v, left.inter_cell_hopping(params=p), atol=1e-14, rtol=0)
    with pytest.raises(Unsupported):
        LeadProgram(right, points[0])


def check_all(system, scan, energies, points):
    got = scan.transmissions(energies, params=points)
    for e, p, value in zip(energies, points, got):
        ref = kwant.smatrix(system, e, params=p)
        expected = np.array([[ref.transmission(i, j) for j in range(2)] for i in range(2)])
        diag = np.diag_indices(2)
        expected[diag] = [ref.num_propagating(i) - expected[i, i] for i in range(2)]
        np.testing.assert_allclose(value, expected, rtol=0., atol=1e-8)


def test_compiled_lead_and_callback_in_same_scan(backend):
    system = periodic_wire()
    scan = kg.Scan(system, compile=True)
    for offset in (0., .015):
        ps = [dict(gate=g, flux=f+offset, shift=s) for g, f, s in
              [(.2, .05, -.3), (.3, .07, .1), (-.4, .05, -.3), (.2, .05, -.3)]]
        check_all(system, scan, [1.27, 1.41, 1.27, 1.36], ps)
        assert scan.stats["compiled_leads"] == 1
        assert scan.stats["compiled"]
        assert scan.stats["lead_groups"] == 3
        assert scan.stats["backend"] == backend


@pytest.mark.parametrize("case", ["rashba12", "rashba"])
def test_spin_mixing_and_fresh_values(backend, case):
    system, calls = problem(case, 3)
    scan = kg.Scan(system, compile=True)
    energies = [c["energy"] for c in calls]
    for delta in (0., .013):
        ps = [dict(alpha=c["params"]["alpha"]+delta, vg=2.-delta) for c in calls]
        check_all(system, scan, energies, ps)
        assert scan.stats["compiled_leads"] == 2
        assert scan.stats["lead_groups"] == 3
        assert scan.stats["reduction"] == "chain"
        if backend == "cuda":
            assert scan.stats["wide_blocks"] == 6
            assert scan.stats["lead_fallbacks"] == 0
    # The amplitude path must retain Kwant's mode ordering and phases.
    actual = scan(energies[:1], params=ps[:1])[0]
    expected = kwant.smatrix(system, energies[0], params=ps[0])
    np.testing.assert_allclose(actual.data, expected.data, atol=1e-8, rtol=0)


def test_gate_only_reuse_and_eviction(backend, monkeypatch):
    from _kwantgpu import surface
    system = periodic_wire()
    scan = kg.Scan(system, compile=True)
    points = [dict(gate=g, flux=f, shift=s) for g, f, s in
              [(.2, .05, -.3), (.3, .07, .1), (-.4, .05, -.3)]]
    energies = [1.27, 1.41, 1.27]
    check_all(system, scan, energies, points)
    changed = [dict(p, gate=p["gate"]+.13) for p in points]
    check_all(system, scan, energies[::-1], changed[::-1])
    assert scan.stats["reused_lead_groups"] == 2
    check_all(system, scan, energies[1:2], changed[1:2])
    assert scan.stats["reused_lead_groups"] == 1
    for name in ("shift", "flux"):
        changed[0][name] += .03
        check_all(system, scan, energies, changed)
        assert "reused_lead_groups" not in scan.stats
    energies[2] += .08
    check_all(system, scan, energies, changed)
    assert "reused_lead_groups" not in scan.stats
    plan = scan.plan
    scan.clear_leads()
    assert scan.plan is plan
    monkeypatch.setattr(surface, "_SURFACE_BUDGET", 1)
    for _ in range(2):
        check_all(system, scan, energies, changed)
        assert "reused_lead_groups" not in scan.stats


def test_amplitude_cache_tracks_bytes_and_clears(monkeypatch):
    from _kwantgpu import compiled
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")
    system = periodic_wire()
    p = dict(gate=.3, flux=.07, shift=.1)
    scan = kg.Scan(system, compile=True)
    scan(1.27, params=p)
    cost = scan.plan._mode_bytes
    assert cost > 0
    monkeypatch.setattr(compiled, "_MODE_BUDGET", cost)
    for shift in (.2, .1):
        q = dict(p, shift=shift)
        s = scan(1.27, params=q)
        assert scan.stats["mode_misses"] == 1
        assert scan.plan._mode_bytes <= cost
        np.testing.assert_allclose(s.data, kwant.smatrix(system, 1.27, params=q).data,
                                   rtol=0., atol=1e-8)
    scan.clear_leads()
    assert scan.plan._mode_bytes == 0 and not scan.plan._modes
    monkeypatch.setattr(compiled, "_MODE_BUDGET", 1)
    scan(1.27, params=p)
    assert scan.plan._mode_bytes == 0 and not scan.plan._modes
