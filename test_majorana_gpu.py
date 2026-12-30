"""Cross-check both lead roots and four-terminal responses against stock Kwant."""
import kwant
import numpy as np
import pytest
from scipy.linalg import block_diag

from majorana import conductance, paper_point, paper_wire
from majorana_gpu import MajoranaConductance, _surface
from _kwantgpu import lead_blocks
from test_kwantgpu import cuda
import kwantgpu


@pytest.mark.parametrize("energy,field", [(-.04, .8), (0., 0.), (.023, .37), (.04, -.8)])
def test_surface_and_sector_modes(energy, field):
    model = MajoranaConductance(cuda=False)
    p = paper_point(.2, field, energy)
    sigma = _surface(np, *model.lead, np.array([p["vz"]]), np.array([energy]))[0]
    for i, lead in enumerate(model.system.leads):
        actual = block_diag(*sigma[2*i:2*i+2])
        # The mode-resolved solver enforces charge conservation. The separate
        # lead.selfenergy call mixes degenerate sectors at roundoff level.
        expected, stable = lead.modes(energy, params=p)
        np.testing.assert_allclose(actual, stable.selfenergy(), rtol=0, atol=2e-12)
        h = lead.cell_hamiltonian(params=p)
        b = lead.inter_cell_hopping(params=p)
        residual = actual - b.T.conj() @ np.linalg.solve(energy*np.eye(4)-h-actual, b)
        np.testing.assert_allclose(residual, 0, rtol=0, atol=1e-13)
        np.testing.assert_allclose(actual, lead.selfenergy(energy, params=p),
                                   rtol=0, atol=1e-10)
        assert np.linalg.eigvalsh(1j*(actual-actual.conj().T)).min() > 0
        blocks = lead_blocks.sectors(lead, p)
        prop, stab = lead_blocks.modes(lead, blocks, energy, p)
        assert prop.block_nmodes == expected.block_nmodes
        for name in ("wave_functions", "velocities", "momenta"):
            np.testing.assert_allclose(getattr(prop, name), getattr(expected, name), atol=1e-12)
        for name in ("vecs", "vecslmbdainv", "sqrt_hop"):
            np.testing.assert_allclose(getattr(stab, name), getattr(stable, name), atol=1e-12)


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=cuda)])
def test_changed_disorder_bias_and_field(gpu, monkeypatch):
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda" if gpu else "cpu")
    model = MajoranaConductance(cuda=gpu)
    fields = np.array([0., .35, .8])
    mus = np.array([.18, .52])[:, None]
    energies = np.array([-.04, 0., .034])
    plan = kwantgpu.Scan(model.system, affine=True)
    for d in (0., 1., .3):
        g = model(mus, fields, energies, disorder_mix=d)
        assert g.shape == (2, 3, 4)
        points = [dict(paper_point(mu, b, e), disorder_mix=d)
                  for mu in mus.ravel() for b, e in zip(fields, energies)]
        es = np.tile(energies, 2)
        matrices = plan(es, params=points)
        assert plan.stats["mode_misses"] == (3 if d == 0 else 0)
        assert plan.stats["fallbacks"] == 0
        for s, e, p, row in zip(matrices, es, points, g.reshape(-1, 4)):
            ref = kwant.smatrix(model.system, e, params=p)
            np.testing.assert_allclose(s.data, ref.data, atol=1e-8, rtol=0.)
            np.testing.assert_allclose(row, conductance(ref), atol=1e-8, rtol=0.)
    with pytest.raises(ValueError):
        model(.2, .1, .15)


def test_general_nonhermitian_plan(monkeypatch):
    from majorana import make_wire, point
    monkeypatch.setenv("KWANTGPU_BACKEND", "cpu")
    wire = make_wire(33)
    scan = kwantgpu.Scan(wire, affine=True, check_hermiticity=False)
    p = point(.4, .62, .018)
    result = scan(.018, params=p)
    expected = kwant.smatrix(wire, .018, params=p, check_hermiticity=False)
    np.testing.assert_allclose(result.data, expected.data, rtol=0., atol=1e-9)


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=cuda)])
def test_general_changing_self_energy(gpu, monkeypatch):
    from majorana import point
    monkeypatch.setenv("KWANTGPU_BACKEND", "cuda" if gpu else "cpu")
    m = MajoranaConductance(model="self_energy", cuda=gpu)
    scan = kwantgpu.Scan(m.system, affine=True, check_hermiticity=False)
    es = np.array([-.24, -.03, 0., .07, .24])
    fields = np.array([0., .5, .7, 1.9, 2.9])
    ps = [point(.3, .5 * 25 * m.mu_B * b, e) for e,b in zip(es, fields)]
    t = scan.transmissions(es, params=ps)
    control = m(.3, fields, es)
    for a,g,e,p in zip(t, control, es, ps):
        ref = conductance(kwant.smatrix(m.system,e,params=p,check_hermiticity=False))
        actual = [a[0,0]+a[1,0], a[2,0]-a[3,0], a[2,2]+a[3,2], a[0,2]-a[1,2]]
        np.testing.assert_allclose(actual,ref,atol=1e-8,rtol=0.)
        np.testing.assert_allclose(g,ref,atol=1e-8,rtol=0.)
