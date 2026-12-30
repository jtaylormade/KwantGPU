"""GPU conductance test for the two disordered wire fixtures in majorana.py.

The contact self-energies use the outgoing solutions of the exact spinful
lattice dispersion. Both electron and hole sectors must each have two open
channels. This optional observable path does not construct phased modes.
"""
import numpy as np
from scipy import constants

import kwantgpu
from majorana import make_wire, point, paper_point, paper_wire
from _kwantgpu.compiled import _errors


def _adjoint(a):
    return a.swapaxes(-1, -2).conj()


def _surface(xp, h0, b, a, vz, energies):
    """Retarded surface self-energy for independent normal spin blocks.

    H0 = h0 I + vz sigma_x, B = b I + i a sigma_y (Kwant's intercell
    hopping). For c = cos(k), (h0-E + 2 b c)^2 = vz^2 + 4 a^2(1-c^2).
    Both solutions propagate outwards on the branch used here. Given the
    two Bloch factors, Cayley-Hamilton replaces F^2 in
    B^dag F^2 + (H0-E) F + B = 0. The self-energy is B^dag F.
    """
    d = h0 - energies[:, None]
    v = vz[:, None]
    r = b*b + a*a
    root = xp.sqrt(r*v*v + a*a*(4*r-d*d))
    c1, c2 = (-b*d+root)/(2*r), (-b*d-root)/(2*r)
    sign = -1j * xp.sign(b)
    z1 = c1 + sign*xp.sqrt(1-c1*c1)
    z2 = c2 + sign*xp.sqrt(1-c2*c2)
    tr, det = z1+z2, z1*z2
    # Invert the 2x2 matrix analytically, with no mode vectors or sorting.
    x, y, z = d+b*tr, v-a*tr, v+a*tr
    u, w = b*(det-1), a*(det+1)
    den = x*x-y*z
    f00, f01 = (x*u-y*w)/den, (-x*w-y*u)/den
    f10, f11 = (-z*u+x*w)/den, (z*w+x*u)/den
    entries = [b*f00-a*f10, b*f01-a*f11, a*f00+b*f10, a*f01+b*f11]
    return xp.stack(entries, axis=-1).reshape(-1, 4, 2, 2)


class MajoranaConductance:
    """Evaluate G_LL, G_RL, G_RR, G_LR in e²/h for the same two disorder seeds."""

    def __init__(self, *, seed=42, second_seed=43, cuda=True, model="paper"):
        self.model = model
        if model == "paper":
            self.system = paper_wire(seed, second_seed=second_seed)
            p = dict(paper_point(0., 0.), disorder_mix=0.)
        elif model == "self_energy":
            self.system = make_wire(seed=seed)
            p = point(0., 0.)
        else:
            raise ValueError("Use paper or self_energy")
        self.plan = kwantgpu.compile_sweep(self.system, params=p, check_hermiticity=model=="paper")
        if cuda:
            import cupy as xp
        else:
            xp = np
        self.xp = xp
        self.basis = xp.asarray(self.plan.basis)
        h0, b, a = [], [], []
        for lead in self.system.leads:
            h = lead.cell_hamiltonian(params=p)
            hop = lead.inter_cell_hopping(params=p)
            for j in (0, 2):
                h0.append(h[j, j].real)
                b.append(hop[j, j].real)
                a.append(hop[j, j+1].real)
        self.lead = tuple(xp.asarray(arr) for arr in (h0, b, a))
        self.index = xp.arange(8)
        self.mu_B = 1000*constants.physical_constants["Bohr magneton in eV/T"][0]

    def __call__(self, mu, field, energy=0., *, disorder_mix=0.):
        """Broadcast scalar or array inputs, yielding shape (..., 4) on the host."""
        xp = self.xp
        mu, field, e, mix = np.broadcast_arrays(
            *[np.asarray(a, dtype=float) for a in (mu, field, energy, disorder_mix)])
        if (not all(np.isfinite(x).all() for x in (mu, field, e, mix))
                or np.any(abs(e) > (.04 if self.model == "paper" else .4))
                or np.any(abs(field) > (.8 if self.model == "paper" else 3.))):
            raise ValueError("Outside the tested bias or field range")
        if self.model == "self_energy" and np.any(mix):
            raise ValueError("Use seed to set the disorder in the self-energy fixture")
        if not mu.size:
            return np.empty((*mu.shape, 4))
        shape = mu.shape
        mu, field, e, mix = (xp.asarray(x.ravel()) for x in (mu, field, e, mix))
        vz = .5 * 25 * self.mu_B * field
        if self.model == "paper":
            fac = -.15 / xp.sqrt(.12**2 - e*e)
            values = dict(vz=vz, mu=mu, disorder_mix=mix, s0r=e*fac, sxr=.12*fac)
        else:
            delta = .2 * xp.sqrt(xp.maximum(0., 1. - (vz/2.)**2))
            fac = -.2 / xp.sqrt(delta**2 - e**2 - xp.where(e >= 0., 1j, -1j)*1e-9)
            values = dict(mu=mu, vz=vz, s0r=e*fac.real, s0i=e*fac.imag,
                          sxr=delta*fac.real, sxi=delta*fac.imag)
        coeff = xp.stack([xp.ones_like(e),
                          *(values[k] - self.plan.reference[k] for k in self.plan.device_names),
                          e], axis=1).astype(complex)
        h = self.plan.reduce_coefficients(coeff, self.basis, xp)
        sigma = _surface(xp, *self.lead, vz, e)
        gamma = 1j * (sigma - _adjoint(sigma))
        # h is the Schur complement of H-E. The retarded denominator is -h-Sigma.
        n = self.index
        h[:, n, n] += sigma.diagonal(axis1=2, axis2=3).reshape(-1, 8)
        h[:, n, n ^ 1] += sigma[:, :, [0, 1], [1, 0]].reshape(-1, 8)
        with _errors(xp):
            g = xp.linalg.inv(-h).reshape(-1, 4, 2, 4, 2).transpose(0, 1, 3, 2, 4)
        # Caroli probabilities for electron injection from the left and right.
        ge = g[:, :, ::2]
        probs = ((gamma[:, :, None] @ ge @ gamma[:, None, ::2])
                 * ge.conj()).sum(axis=(-2, -1)).real
        # Include interference with the incident wave in normal reflection.
        # This expression remains valid with dissipation and above-gap loss.
        def local(i, j):
            trace = (gamma[:, i] @ ge[:, i, j]).trace(axis1=1, axis2=2)
            return -2*trace.imag - probs[:, i, j] + probs[:, i+1, j]
        ll = local(0, 0)
        rl = probs[:, 2, 0] - probs[:, 3, 0]
        rr = local(2, 1)
        lr = probs[:, 0, 1] - probs[:, 1, 1]
        result = xp.stack([ll, rl, rr, lr], axis=-1)
        result = result if xp is np else xp.asnumpy(result)
        if not np.isfinite(result).all():
            raise ArithmeticError("Singular reduction. Retry with kwant.smatrix")
        return result.reshape(*shape, 4)
