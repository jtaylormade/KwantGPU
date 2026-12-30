"""Two zero-bias Majorana maps. Run with a KwantGPU install or PYTHONPATH=.

PRL 132, 206602, supplemental Eq. S1, with the public code's field-dependent
normal leads and two-site tunnel barriers. Zero temperature, units meV and nm.
The ten disorder coefficients are independent inputs. No model helpers needed.
"""
from time import perf_counter

import numpy as np
from scipy import constants
from scipy.fft import dct
from scipy.ndimage import gaussian_filter1d

import kwantgpu as kwant

n, a = 300, 10.
t = constants.hbar**2 / (2 * .03 * constants.m_e * (a * 1e-9)**2) / (constants.e * 1e-3)
mu_B = constants.physical_constants["Bohr magneton in eV/T"][0] * 1000
sx = np.array([[0., 1.], [1., 0.]])
sy = np.array([[0., -1j], [1j, 0.]])
sz = np.diag([1., -1.])
tau_z = np.kron(sz, np.eye(2))
tau_x = np.kron(sx, np.eye(2))
spin_x = np.kron(np.eye(2), sx)
hop = -t * tau_z - 1j * (8. / (2*a)) * np.kron(sz, sy)
# Rows of the orthonormal DCT-II matrix are the spatial basis functions.
cosines = dct(np.eye(n), axis=0, norm="ortho")[:10]


def onsite(site, mu, vz, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9):
    x = site.tag[0]
    disorder = cosines[:, x] @ [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9]
    # At E = 0, the subgap self-energy is -gamma * tau_x.
    return (2*t - mu - disorder)*tau_z + vz*spin_x - .15*tau_x


def barrier(site, mu, vz):
    return (2*t - mu + 10.)*tau_z + vz*spin_x


def normal_contact(site, vz):
    return (2*t - 25.)*tau_z + vz*spin_x


lat = kwant.lattice.chain(a, norbs=4)
wire = kwant.Builder()
wire[(lat(i) for i in range(2, n-2))] = onsite
wire[(lat(i) for i in [0, 1, n-2, n-1])] = barrier
wire[lat.neighbors()] = hop
for direction in [-a, a]:
    lead = kwant.Builder(kwant.TranslationalSymmetry((direction,)), conservation_law=-tau_z)
    lead[lat(0)] = normal_contact
    lead[lat(0), lat(1)] = hop
    wire.attach_lead(lead)

# Build once. Only numbers inside the parameter dictionaries change below.
system = wire.finalized()
scan = kwant.Scan(system, affine=True)
fields = np.linspace(0., .8, 20)
mus = np.linspace(0., .6, 20)
maps = []
for seed in [42, 43]:
    start = perf_counter()
    noise = np.random.default_rng(seed).normal(scale=1.5, size=n)
    coeffs = dct(gaussian_filter1d(noise, 3.), norm="ortho")[:10]
    disorder = {f"c{i}": c for i, c in enumerate(coeffs)}
    matrices = scan.grid(energy=0., vz=.5*25*mu_B*fields, mu=mus, fixed=disorder)
    G = np.empty((len(matrices), 4))
    for i, s in enumerate(matrices):
        T = s.transmission
        nL, nR = (s.submatrix((j, 0), (j, 0)).shape[1] for j in (0, 1))
        G[i] = [nL - T((0, 0), (0, 0)) + T((0, 1), (0, 0)),
                T((1, 0), (0, 0)) - T((1, 1), (0, 0)),
                nR - T((1, 0), (1, 0)) + T((1, 1), (1, 0)),
                T((0, 0), (1, 0)) - T((0, 1), (1, 0))]
    maps.append(G.reshape(len(fields), len(mus), 4))
    print(seed, perf_counter() - start, scan.stats)
    # Check a point per map independently using stock Kwant.
    import kwant as stock
    p = dict(disorder, vz=.5*25*mu_B*fields[9], mu=mus[11])
    ref = stock.smatrix(system, 0., params=p)
    np.testing.assert_allclose(matrices[9*len(mus)+11].data, ref.data, atol=1e-8, rtol=0.)
