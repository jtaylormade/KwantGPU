"""Standard armchair graphene nanoribbon gated p-n junction benchmark.

Uses Kwant's stock ``kwant.lattice.honeycomb`` lattice with actual graphene
leads whose unit-cell hopping matrix is non-square / rank-deficient
(44x44 cell Hamiltonian, 44x11 inter-cell hopping of rank 11).

``make_graphene(points=96) -> (finalized_system, calls)`` returns a plain
finalized ``kwant.Builder`` (616 sites, 2 leads, no lead parameters) and a
list of ``dict(energy=ENERGY, params=dict(gate=...))`` dictionaries sweeping
one affine onsite top-gate smoothly from the unipolar (n-n-n) regime across
charge neutrality (gate ~ ENERGY) into the bipolar (n-p-n) p-n junction regime.
"""
import kwant
import numpy as np

WIDTH = 11.0
LENGTH = 24.0
GATE_START = 0.25 * LENGTH
GATE_END = 0.75 * LENGTH
GATE_SMOOTHNESS = 0.08 * LENGTH

# Fixed energy centered in the widest positive subband gap [0.3651, 0.5514]
# of the clean armchair graphene leads (4 propagating modes, margin ~0.091).
ENERGY = 0.46
GATE_RANGE = (0.05, 1.15)


def _gate_profile(y):
    return 0.5 * (
        np.tanh((y - GATE_START) / GATE_SMOOTHNESS)
        - np.tanh((y - GATE_END) / GATE_SMOOTHNESS)
    )


def graphene_system():
    """Return a finalized 616-site armchair graphene nanoribbon p-n junction."""
    lat = kwant.lattice.honeycomb(a=1.0, norbs=1)

    def shape(pos):
        x, y = pos
        return 0.0 <= x < WIDTH and 0.0 <= y < LENGTH

    def lead_shape(pos):
        x, _ = pos
        return 0.0 <= x < WIDTH

    def onsite(site, gate):
        return gate * _gate_profile(site.pos[1])

    system = kwant.Builder()
    system[lat.shape(shape, (WIDTH / 2.0, LENGTH / 2.0))] = onsite
    system[lat.neighbors()] = -1.0
    system.eradicate_dangling()

    # Armchair transport direction along y: primitive vector (-1, 2) = (0, sqrt(3)).
    lead = kwant.Builder(kwant.TranslationalSymmetry(lat.vec((-1, 2))))
    lead[lat.shape(lead_shape, (WIDTH / 2.0, 0.0))] = 0.0
    lead[lat.neighbors()] = -1.0
    lead.eradicate_dangling()

    system.attach_lead(lead)
    system.attach_lead(lead.reversed())
    return system.finalized()


def make_graphene(points=96):
    """Return ``(system, calls)`` for a continuous affine gate sweep."""
    if isinstance(points, bool) or int(points) != points or points < 1:
        raise ValueError("points must be a positive integer")
    points = int(points)
    system = graphene_system()
    gates = np.linspace(GATE_RANGE[0], GATE_RANGE[1], points)
    calls = [dict(energy=ENERGY, params=dict(gate=float(g))) for g in gates]
    return system, calls
