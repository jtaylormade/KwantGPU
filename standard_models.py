"""Stock Kwant 1.5 benchmark models: Hall junction, Rashba wire, etched constriction.

``make_case(name, width, points) -> (finalized_system, kwargs_list)`` with
``name`` in ``NAMES``; run as ``[kwant.smatrix(system, **kw) for kw in kwargs_list]``.
Each ``kw`` holds ``energy``, ``params`` (and ``in_leads``/``out_leads`` for
``hall``).  Systems are plain finalized ``kwant.Builder`` systems (value
functions of sweep parameters, translational-symmetry leads, no solver hooks).

Units: ``t = 1``, lattice constant 1.  ``width`` W = transverse sites of the
leads.  The energy is fixed per (model, width) and chosen by
:func:`quiet_energy` as the centre of the widest gap between lead band extrema
(thresholds) over all leads and all points of the 6-point sweep; the
tabulated margins (distance to the nearest extremum) are 0.04 (hall 24),
0.03 (hall 48), 0.12/0.06 (etched 24/48), 0.04/0.01 (rashba 24/48).  Widths
other than 24/48 are computed on first use (minutes for large Rashba).

hall -- 3 leads, 1 orbital/site, sites 2W x W
    On-site 4 (+ Gaussian bump 0.8, sigma W/6, off centre), hopping -1 along y
    and -exp(-i phi y) along x (Landau-gauge Peierls phase; phi = flux per
    plaquette in units of Phi_0/2pi).  Leads 0 (left) and 1 (right) have width
    W and carry the same field, so phi changes their modes (Landau levels /
    edge channels).  Lead 2 is a field-free probe of width W//2 on the top
    edge, centred, with the constant top-row phase (no flux at its interface).
    Sweep: phi = linspace(0.035, 0.095, points) at E = 0.9445 (W=24) /
    1.0725 (W=48); kwargs ``in_leads=[0], out_leads=[1, 2]`` (partial lead
    selection: inject from lead 0, S-blocks into leads 1 and 2 only).  The
    lead-0 mode count falls 7 -> 5 (W=24) and 14 -> 6 (W=48) along the sweep.

rashba -- 2 leads, 4 orbitals/site (2 spatial orbitals x spin), sites W x W
    Orbital 2x2 matrices (all non-diagonal): on-site [[.3,.2],[.2,1.1]],
    x-hop -[[1,.15],[.15,.7]], y-hop -[[.9,.12],[-.08,.65]] (non-symmetric),
    each kron'd with sigma_0; Zeeman 0.12 sigma_z on both orbitals.  Rashba
    alpha*(k_y sigma_x - k_x sigma_y) enters the hoppings as
    -i alpha/2 R sigma_y (x) and +i alpha/2 R sigma_x (y), with the
    non-diagonal orbital matrix R = [[1,.25],[.25,.6]].  Leads and device
    share alpha (so it changes the lead modes: 16 modes at W=24 throughout,
    24 -> 28 at W=48, different momenta/wavefunctions everywhere).  A Gaussian
    barrier vg = 2.0 (sigma W/6, off axis by W/6, identical on all orbitals)
    scatters and mixes channels.  Sweep: alpha = linspace(0.2, 0.9, points)
    at E = -2.6399 (W=24) / -2.9731 (W=48); full S-matrix.  T(1<-0) rises
    6.9 -> 8.9 (W=24) of 16 modes.

etched -- 2 leads, 1 orbital/site, hard-wall missing sites
    On-site 4, hopping -1.  Rectangle 1.5W x W with every site outside
    |y - y_c| <= h(x) removed (h quadratic from half-width ~W/6 at the centre
    to W/2 at x = L/6 and L - L/6: a constriction ~W/3 wide) and a circular
    antidot of radius W/8 removed at (x_c + L/4, y_c + W/6).  A smooth gate
    bump vg (sigma_x = W/5, uniform in y) acts on the device only; the clean
    width-W leads do not depend on any parameter (contrast with the two other
    cases).  Sweep: vg = linspace(0, 1.5, points) at E = 1.7498 (W=24) /
    1.8719 (W=48); full S-matrix.  T(1<-0) falls 2.6 -> 1.0 (11 modes, W=24)
    and 5.3 -> 2.5 (23 modes, W=48).

Sweeps of other lengths keep the same endpoints and energy; the quoted margins
hold exactly only for the 6-point sweep.
"""
import functools

import kwant
import numpy as np
from kwant.builder import HoppingKind

NAMES = ("hall", "rashba", "etched")

_SIGMA = [np.eye(2), np.array([[0, 1], [1, 0]], complex),
          np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0]).astype(complex)]
_S0, _SX, _SY, _SZ = _SIGMA

# Rashba wire orbital-space (2x2) matrices: non-diagonal and non-symmetric.
_EPS = np.array([[0.3, 0.2], [0.2, 1.1]])
_TX = -np.array([[1.0, 0.15], [0.15, 0.7]])
_TY = -np.array([[0.9, 0.12], [-0.08, 0.65]])
_R = np.array([[1.0, 0.25], [0.25, 0.6]])
_ZEEMAN = 0.12

HALL_PHI = (0.035, 0.095)
RASHBA_ALPHA = (0.2, 0.9)
RASHBA_BARRIER = 2.0
HALL_BUMP = 0.8


def _check(width, points):
    if int(width) != width or width < 8:
        raise ValueError("width must be an integer >= 8")
    if int(points) != points or points < 1:
        raise ValueError("points must be a positive integer")
    return int(width), int(points)


def _bump(x, y, cx, cy, sx, sy):
    return np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))


# ---------------------------------------------------------------- hall

def hall_system(width):
    """Three-lead square-lattice Hall junction with a Peierls phase."""
    w = int(width)
    length = 2 * w
    lat = kwant.lattice.square(norbs=1)
    cx, cy = (length - 1) / 2, (w - 1) / 2

    def onsite(site):
        x, y = site.pos
        return 4.0 + HALL_BUMP * _bump(x, y, cx + w / 6, cy - w / 8, w / 6, w / 6)

    def hop_x(a, b, phi):
        return -np.exp(-1j * phi * b.pos[1])

    def hop_x_probe(a, b, phi):  # field-free probe: constant top-row phase
        return -np.exp(-1j * phi * (w - 1))

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(length) for y in range(w))] = onsite
    syst[HoppingKind((1, 0), lat)] = hop_x
    syst[HoppingKind((0, 1), lat)] = -1.0

    for sym in ((-1, 0), (1, 0)):  # left lead 0, right lead 1: same field
        lead = kwant.Builder(kwant.TranslationalSymmetry(sym))
        lead[(lat(0, y) for y in range(w))] = 4.0
        lead[HoppingKind((1, 0), lat)] = hop_x
        lead[HoppingKind((0, 1), lat)] = -1.0
        syst.attach_lead(lead)

    wt = w // 2
    x0 = (length - wt) // 2
    probe = kwant.Builder(kwant.TranslationalSymmetry((0, 1)))
    probe[(lat(x, 0) for x in range(x0, x0 + wt))] = 4.0
    probe[HoppingKind((1, 0), lat)] = hop_x_probe
    probe[HoppingKind((0, 1), lat)] = -1.0
    syst.attach_lead(probe)
    return syst.finalized()


def _hall_points(points):
    phis = np.linspace(*HALL_PHI, points)
    return [dict(params=dict(phi=float(p)), in_leads=[0], out_leads=[1, 2])
            for p in phis]


# -------------------------------------------------------------- rashba

def _rashba_hops(alpha):
    tx = np.kron(_TX, _S0) - 0.5j * alpha * np.kron(_R, _SY)
    ty = np.kron(_TY, _S0) + 0.5j * alpha * np.kron(_R, _SX)
    return tx, ty


def rashba_system(width, *, sigma=None):
    """Two-terminal spinful Rashba wire, 2 orbitals x 2 spins per site."""
    w = int(width)
    length = w
    if sigma is None:
        sigma = w / 6
    lat = kwant.lattice.square(norbs=4)
    base = np.kron(_EPS, _S0) + _ZEEMAN * np.kron(np.eye(2), _SZ)
    eye = np.eye(4)
    cx, cy = (length - 1) / 2, (w - 1) / 2

    def onsite(site, vg):
        x, y = site.pos
        return base + vg * _bump(x, y, cx, cy - w / 6, sigma, sigma) * eye

    def hop_x(a, b, alpha):
        return _rashba_hops(alpha)[0]

    def hop_y(a, b, alpha):
        return _rashba_hops(alpha)[1]

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(length) for y in range(w))] = onsite
    syst[HoppingKind((1, 0), lat)] = hop_x
    syst[HoppingKind((0, 1), lat)] = hop_y
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(w))] = base
    lead[HoppingKind((1, 0), lat)] = hop_x
    lead[HoppingKind((0, 1), lat)] = hop_y
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _rashba_points(points):
    alphas = np.linspace(*RASHBA_ALPHA, points)
    return [dict(params=dict(alpha=float(a), vg=RASHBA_BARRIER)) for a in alphas]


# -------------------------------------------------------------- etched

def etched_mask(width):
    """Boolean array ``keep[x, y]`` of the etched constriction (True = site present)."""
    w = int(width)
    length = (3 * w) // 2
    x = np.arange(length)[:, None]
    y = np.arange(w)[None, :]
    yc, xc = (w - 1) / 2, (length - 1) / 2
    half_full = (w - 1) / 2
    half_neck = max(w / 6, 1.5)
    s = np.clip(np.abs(x - xc) / (length / 3), 0.0, 1.0)  # smooth (quadratic) opening
    half = half_neck + (half_full - half_neck) * s ** 2
    keep = np.abs(y - yc) <= half + 1e-9
    keep &= (x - (xc + length / 4)) ** 2 + (y - (yc + w / 6)) ** 2 > (w / 8) ** 2
    return keep


def etched_system(width):
    """Two-terminal square-lattice constriction with hard-wall missing sites."""
    w = int(width)
    keep = etched_mask(w)
    length = keep.shape[0]
    lat = kwant.lattice.square(norbs=1)
    xc = (length - 1) / 2
    yc = (w - 1) / 2

    def onsite(site, vg):
        x, y = site.pos
        return 4.0 + vg * _bump(x, y, xc, yc, w / 5, 1e9)

    syst = kwant.Builder()
    syst[(lat(int(x), int(y)) for x, y in zip(*np.nonzero(keep)))] = onsite
    syst[lat.neighbors()] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(w))] = 4.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


ETCHED_VG = (0.0, 1.5)


def _etched_points(points):
    return [dict(params=dict(vg=float(v))) for v in np.linspace(*ETCHED_VG, points)]


# ------------------------------------------------------------ front end

_BUILD = {"hall": (hall_system, _hall_points),
          "rashba": (rashba_system, _rashba_points),
          "etched": (etched_system, _etched_points)}


def num_modes(system, lead, energy, params):
    """Number of propagating modes of ``system.leads[lead]`` at ``energy``."""
    lead_sys = system.leads[lead]
    p = {k: params[k] for k in lead_sys.parameters}
    return int(np.count_nonzero(lead_sys.modes(energy, params=p)[0].velocities > 0))


def thresholds(system, lead, params, nk=2048):
    """Band extrema (mode-count change energies) of ``system.leads[lead]``.

    Local extrema of the sorted bands of ``H(k) = h + v e^{ik} + v^+ e^{-ik}``
    on a periodic k grid.  Sorted-band kinks (band crossings) are included,
    which is conservative.
    """
    lead_sys = system.leads[lead]
    p = {k: params[k] for k in lead_sys.parameters}
    h = lead_sys.cell_hamiltonian(params=p)
    v = lead_sys.inter_cell_hopping(params=p)
    k = np.linspace(0, 2 * np.pi, nk, endpoint=False)[:, None, None]
    bands = np.linalg.eigvalsh(h + v * np.exp(1j * k) + v.conj().T * np.exp(-1j * k))
    prev, nxt = np.roll(bands, 1, axis=0), np.roll(bands, -1, axis=0)
    ext = ((bands >= prev) & (bands >= nxt)) | ((bands <= prev) & (bands <= nxt))
    return np.unique(bands[ext])


def quiet_energy(system, params_list, lo, hi):
    """Energy in ``[lo, hi]`` farthest from every lead threshold at every sweep point.

    The midpoint of the widest gap between band extrema (over all leads and
    sweep points) inside the window; independent of the energy of the
    propagating-mode count by construction.
    """
    edges = [lo, hi]
    for params in params_list:
        for lead in range(len(system.leads)):
            t = thresholds(system, lead, params)
            edges.extend(t[(t > lo) & (t < hi)])
    edges = np.sort(edges)
    gap = np.argmax(np.diff(edges))
    return float(0.5 * (edges[gap] + edges[gap + 1])), float(np.diff(edges)[gap] / 2)


ENERGY_WINDOW = {"hall": (0.8, 2.0), "rashba": (-3.45, -2.6), "etched": (1.0, 2.0)}

# quiet_energy(system, sweep params, *ENERGY_WINDOW[name]) for the 6-point
# sweeps, evaluated offline (the Rashba scan takes minutes at width 48).
# Margin = distance to the nearest band extremum at any sweep point.
ENERGY = {("hall", 24): 0.944512, ("hall", 48): 1.072481,
          ("etched", 24): 1.749828, ("etched", 48): 1.871925,
          ("rashba", 24): -2.639905, ("rashba", 48): -2.973135}


def energy(name, width):
    """Fixed in-band energy of a case (tabulated for 24/48, else computed)."""
    if (name, width) in ENERGY:
        return ENERGY[name, width]
    system, pts = _BUILD[name][0](width), _BUILD[name][1](6)
    return quiet_energy(system, [p["params"] for p in pts], *ENERGY_WINDOW[name])[0]


def make_case(name, width, points):
    """Return ``(finalized_system, kwargs_list)`` with ``len(kwargs_list) == points``.

    Use as ``[kwant.smatrix(system, **kw) for kw in kwargs_list]``; each
    ``kw`` holds ``energy``, ``params`` and (hall only) ``in_leads``/``out_leads``.
    """
    if name not in _BUILD:
        raise ValueError(f"unknown case {name!r}; choose from {NAMES}")
    width, points = _check(width, points)
    build, sweep = _BUILD[name]
    e = energy(name, width)
    return build(width), [dict(energy=e, **kw) for kw in sweep(points)]
