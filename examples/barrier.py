"""Nonlinear barrier sweep with automatic compression of the unchanged chain."""
import numpy as np
import kwantgpu as kwant

lat = kwant.lattice.chain(norbs=1)
wire = kwant.Builder()
wire[(lat(i) for i in range(100))] = 2.
wire[lat.neighbors()] = -1.


def barrier(site, gate):
    return 2. + gate**2


wire[lat(50)] = barrier
lead = kwant.Builder(kwant.TranslationalSymmetry((-1,)))
lead[lat(0)] = 2.
lead[lat(0), lat(1)] = -1.
wire.attach_lead(lead)
wire.attach_lead(lead.reversed())

scan = kwant.Scan(wire.finalized())
gates = np.linspace(0, 2, 200)
matrices = scan.grid(energy=.37, gate=gates)
G = [s.transmission(1, 0) for s in matrices]
# Single-impurity scattering on a nearest-neighbor chain.
v2 = 4 - (2 - .37)**2
np.testing.assert_allclose(G, v2 / (v2 + gates**4), rtol=1e-10)
print(scan.stats)
