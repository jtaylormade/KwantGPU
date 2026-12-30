"""Kwant square-lattice construction for clean leads and CPU fallback."""
import kwant
import numpy as np


def wire(width, length, disorder=0.4, gate=0.0, *, onsite=None, barrier=None):
    lat = kwant.lattice.square(norbs=1)
    rng = np.random.default_rng(42)
    device = kwant.Builder()
    for x in range(length):
        for y in range(width):
            device[lat(x, y)] = (4 + disorder * (rng.random() - 0.5) + gate
                                 if onsite is None else onsite)
    device[lat.neighbors()] = -1
    if barrier is not None:
        x = length // 2
        for y in range(width):
            device[lat(x - 1, y), lat(x, y)] = barrier
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = 4
    lead[lat.neighbors()] = -1
    device.attach_lead(lead)
    device.attach_lead(lead.reversed())
    return device.finalized()
