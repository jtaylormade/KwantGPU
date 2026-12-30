"""Use the general solver on a finalized two-terminal Kwant device.

Run with PYTHONPATH=. ./run.sh examples/strip_scan.py on the CUDA host.
"""
import numpy as np
import kwantgpu as kwant

# Build and finalize once, just as in ordinary Kwant.
width, length = 16, 129
lat = kwant.lattice.square(norbs=1)
system = kwant.Builder()
disorder = np.random.default_rng(42).uniform(-.2, .2, (length, width))


def onsite(site, gate):
    x, y = site.tag
    return 4 + disorder[x, y] + gate * np.exp(-((x-64)/24)**2)


system[(lat(x, y) for x in range(length) for y in range(width))] = onsite
system[lat.neighbors()] = -1.
lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
lead[(lat(0, y) for y in range(width))] = 4.
lead[lat.neighbors()] = -1.
system.attach_lead(lead)
system.attach_lead(lead.reversed())
system = system.finalized()

# The device is affine in gate. Each entry of the energy array is paired
# with the corresponding dictionary. Reuse the scan for subsequent grids.
scan = kwant.Scan(system, affine=True)
energies = np.linspace(.91, 3.23, 16)
gates = np.linspace(-.3, .5, 192)
points = [dict(gate=g) for e in energies for g in gates]
es = np.repeat(energies, len(gates))
T = scan.transmissions(es, params=points)
G = T[:, 1, 0].reshape(len(energies), len(gates))
print("G in e^2/h", G.shape, scan.stats)

# Check one result independently with stock Kwant.
import kwant as stock
ref = stock.smatrix(system, energies[-1], params=points[-1])
np.testing.assert_allclose(G[-1, -1], ref.transmission(1, 0), rtol=0., atol=1.e-8)
