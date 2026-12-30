"""Fixed energies for reproducible timing, with no energy search in the timer."""
import numpy as np
import standard_models as models


def make_case(name, width, points):
    builder, energy = {
        "hall": (models.hall_system, 1.37),
        "rashba": (models.rashba_system, -3.0),
        "etched": (models.etched_system, .77),
    }[name]
    # Pin the Gaussian width used for the archived Table II matrices.
    system = builder(width, sigma=width / 8) if name == "rashba" else builder(width)
    if name == "hall":
        calls = [dict(energy=energy, params=dict(phi=float(u)), in_leads=[0], out_leads=[1, 2])
                 for u in np.linspace(.035, .095, points)]
    elif name == "rashba":
        calls = [dict(energy=energy, params=dict(alpha=float(u), vg=.9))
                 for u in np.linspace(.15, .55, points)]
    else:
        calls = [dict(energy=energy, params=dict(vg=float(u)))
                 for u in np.linspace(0., 1.5, points)]
    return system, calls
