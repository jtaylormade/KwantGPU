"""Publication-grade 9-device physical benchmark suite for Kwant / KwantGPU.

Every builder returns ``(finalized_system, sweep_spec)`` using identical plain
finalized ``kwant.Builder`` definitions for both stock ``kwant.smatrix`` and
``kwantgpu.Scan`` (no solver-specific hooks).

Devices
-------
1. ``qpc``          -- 2D quantum point contact (quantized conductance steps)
2. ``rtd``          -- Resonant tunneling diode (narrow Lorentzian peaks)
3. ``ab_ring``      -- 2D Aharonov-Bohm ring (Landau-gauge flux oscillations)
4. ``graphene``     -- Honeycomb graphene nanoribbon (zigzag/armchair, disorder, vacancies)
5. ``hall6``        -- 6-terminal quantum Hall bar (Landauer-Buttiker R_xx, R_xy)
6. ``rashba_spin``  -- Spinful 2D Rashba spin transistor (spin-resolved 4x4 sectors)
7. ``majorana_1d``  -- Disordered 1D BdG Majorana nanowire (nonlinear retarded self-energy)
8. ``planar_jj``    -- 2D BdG planar Josephson junction (superconducting phase sweep)
9. ``majorana_3d``  -- 3D cubic BdG Majorana nanowire (orbital Peierls field + subbands)
"""
from __future__ import annotations

import math

import kwant
import numpy as np
from kwant.builder import HoppingKind
from scipy import constants as const

# Pauli matrices and 4x4 Nambu (tau) x spin (sigma) basis.
_S0 = np.eye(2, dtype=complex)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
_SY = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

I4 = np.kron(_S0, _S0)
TAU_X = np.kron(_SX, _S0)
TAU_Y = np.kron(_SY, _S0)
TAU_Z = np.kron(_SZ, _S0)
SIGMA_X = np.kron(_S0, _SX)
SIGMA_Y = np.kron(_S0, _SY)
SIGMA_Z = np.kron(_S0, _SZ)
TAU_Z_SIGMA_X = np.kron(_SZ, _SX)
TAU_Z_SIGMA_Y = np.kron(_SZ, _SY)

# Physical constants for the 1D Majorana nanowire (meV, nm, T).
_M_A_NM = 10.0
_M_EFF = 0.01519 * const.m_e
_M_T_MEV = (const.hbar ** 2 / (2.0 * _M_EFF * (_M_A_NM * 1e-9) ** 2)) / (const.e * 1e-3)
_M_ALPHA_R = (0.5 * 1e3 * 0.1) / (2.0 * _M_A_NM)  # 2.5 meV
_M_ZEEMAN_PER_T = 0.5 * 25.0 * const.physical_constants["Bohr magneton in eV/T"][0] * 1000.0


def _resolve_preset(name: str, presets: dict[str, dict], size: str) -> tuple[str, dict]:
    key = size.lower()
    if key == "paper":
        key = "large"
    if key not in presets:
        raise ValueError(
            f"Unknown preset {size!r} for device {name!r}; "
            f"expected one of {sorted(set(presets) | {'paper'})}"
        )
    return key, dict(presets[key])


def _system_counts(system: kwant.builder.FiniteSystem) -> tuple[int, int]:
    """Return ``(n_sites, n_orbitals)`` for a finalized Kwant FiniteSystem."""
    n_sites = int(system.graph.num_nodes)
    ranges = getattr(system, "site_ranges", None)
    if ranges is not None and len(ranges):
        n_orb = int(ranges[-1][2])
    else:
        n_orb = int(sum(system.site_value(i).shape[0] for i in range(n_sites)))
    return n_sites, n_orb


def _make_spec(
    system: kwant.builder.FiniteSystem,
    *,
    name: str,
    dim: int,
    norb: int,
    energies,
    params: list[dict],
    observables: list[str],
    description: str,
    size: str,
    in_leads: list[int] | None = None,
    out_leads: list[int] | None = None,
    check_hermiticity: bool = True,
    sector_labels: list[str] | None = None,
    extra: dict | None = None,
) -> dict:
    sites, orbitals = _system_counts(system)
    spec = {
        "name": name,
        "dim": int(dim),
        "norb": int(norb),
        "n_leads": len(system.leads),
        "sites": sites,
        "orbitals": orbitals,
        "energies": energies,
        "params": params,
        "in_leads": in_leads,
        "out_leads": out_leads,
        "check_hermiticity": bool(check_hermiticity),
        "observables": list(observables),
        "description": description,
        "size": size,
        "points": len(params),
    }
    if sector_labels is not None:
        spec["sector_labels"] = list(sector_labels)
    if extra:
        spec.update(extra)
    return spec


def smatrix_transmission_matrix(smatrix) -> np.ndarray:
    """Convert a Kwant ``SMatrix`` to Scan's sector transmission matrix.

    Matches ``kwantgpu.Scan.transmissions``: off-diagonal ``(a, b)`` is
    ``T(a <- b)`` and diagonal ``(a, a)`` is ``N_a - R_aa``.
    """
    block_sizes = getattr(smatrix, "leads_block_sizes", None)
    if block_sizes is not None:
        sectors = [(i, j) for i, sizes in enumerate(block_sizes) for j in range(len(sizes))]
        counts = np.concatenate(block_sizes)
    else:
        n_leads = len(smatrix.lead_info)
        sectors = list(range(n_leads))
        counts = np.array([smatrix.submatrix(i, i).shape[1] for i in sectors], dtype=float)
    t = np.array([[smatrix.transmission(a, b) for b in sectors] for a in sectors], dtype=float)
    idx = np.diag_indices(len(sectors))
    t[idx] = counts - t[idx]
    return t


def _dls_corner(u: np.ndarray, v: np.ndarray, depth: float) -> np.ndarray:
    return np.arctan2(u * v, depth * np.sqrt(u * u + v * v + depth * depth)) / (2.0 * np.pi)


def _split_gate_potential(x, y, gate_length, throat_gap, depth):
    u1 = x + 0.5 * gate_length
    u2 = x - 0.5 * gate_length
    v_top = y - 0.5 * throat_gap
    v_bot = -y - 0.5 * throat_gap
    return (
        _dls_corner(u1, v_top, depth) - _dls_corner(u2, v_top, depth)
        + _dls_corner(u1, v_bot, depth) - _dls_corner(u2, v_bot, depth)
    )


def _strip_gate_potential(x, saddle_length, depth):
    return (
        np.arctan((x + 0.5 * saddle_length) / depth)
        - np.arctan((x - 0.5 * saddle_length) / depth)
    ) / np.pi


# ---------------------------------------------------------------------------
# 1. Quantum point contact (qpc)
# ---------------------------------------------------------------------------

_QPC_PRESETS = {
    "small": dict(width=16, length=32, energy=0.55, points=14, vg_range=(2.0, 0.40)),
    "medium": dict(width=32, length=64, energy=0.45, points=24, vg_range=(1.8, 0.10)),
    "large": dict(width=64, length=128, energy=0.37, points=48, vg_range=(1.6, 0.05)),
}


def build_qpc(
    size: str = "medium",
    *,
    width: int | None = None,
    length: int | None = None,
    energy: float | None = None,
    points: int | None = None,
    vg_range: tuple[float, float] | None = None,
    split_voltage: float = 0.85,
):
    """Build a smooth 2D square-lattice quantum point contact."""
    preset_name, cfg = _resolve_preset("qpc", _QPC_PRESETS, size)
    w = int(cfg["width"] if width is None else width)
    L = int(cfg["length"] if length is None else length)
    e = float(cfg["energy"] if energy is None else energy)
    pts = int(cfg["points"] if points is None else points)
    vg_lo, vg_hi = cfg["vg_range"] if vg_range is None else vg_range

    xc = 0.5 * (L - 1)
    yc = 0.5 * (w - 1)
    xs = np.arange(L, dtype=float)[:, None] - xc
    ys = np.arange(w, dtype=float)[None, :] - yc

    # Smooth raised-cosine taper to clean leads at x = 0 and x = L - 1.
    half_len = 0.5 * (L - 1)
    taper_start = 0.60 * half_len
    dist = np.abs(xs)
    frac = np.clip((dist - taper_start) / max(half_len - taper_start, 1e-12), 0.0, 1.0)
    taper = 0.5 * (1.0 + np.cos(np.pi * frac))
    taper[0, :] = 0.0
    taper[-1, :] = 0.0

    phi_split = taper * _split_gate_potential(xs, ys, 0.75 * w, 0.48 * w, 0.08 * w)
    phi_saddle = taper[:, 0] * _strip_gate_potential(xs[:, 0], 0.60 * w, 0.16 * w)
    base = 4.0 + float(split_voltage) * phi_split

    lat = kwant.lattice.square(norbs=1)

    def onsite(site, vg):
        x, y = site.tag
        return float(base[x, y]) + vg * float(phi_saddle[x])

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(L) for y in range(w))] = onsite
    syst[HoppingKind((1, 0), lat)] = -1.0
    syst[HoppingKind((0, 1), lat)] = -1.0

    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(w))] = 4.0
    lead[HoppingKind((1, 0), lat)] = -1.0
    lead[HoppingKind((0, 1), lat)] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())

    fsys = syst.finalized()
    vgs = np.linspace(float(vg_lo), float(vg_hi), pts)
    params = [{"vg": float(v)} for v in vgs]
    energies = np.full(pts, e, dtype=float)
    spec = _make_spec(
        fsys,
        name="qpc",
        dim=2,
        norb=1,
        energies=energies,
        params=params,
        observables=["T(1<-0)"],
        description="2D square-lattice smooth split-gate QPC with saddle gate vg",
        size=preset_name,
        extra={"vg": vgs, "energy": e, "width": w, "length": L},
    )
    return fsys, spec


# ---------------------------------------------------------------------------
# 2. Resonant tunneling diode (rtd)
# ---------------------------------------------------------------------------

_RTD_PRESETS = {
    "small": dict(length=21, width=1, barrier_width=2, well_width=5, vb=2.2, e_range=(0.15, 1.8), points=48),
    "medium": dict(length=40, width=8, barrier_width=2, well_width=6, vb=1.8, e_range=(0.15, 1.8), points=48),
    "large": dict(length=80, width=16, barrier_width=2, well_width=8, vb=1.8, e_range=(0.15, 1.8), points=96),
}


def build_rtd(
    size: str = "medium",
    *,
    length: int | None = None,
    width: int | None = None,
    barrier_width: int | None = None,
    well_width: int | None = None,
    vb: float | None = None,
    well_depth: float = 0.0,
    e_range: tuple[float, float] | None = None,
    points: int | None = None,
):
    """Build a 1D or quasi-1D double-barrier resonant tunneling diode."""
    preset_name, cfg = _resolve_preset("rtd", _RTD_PRESETS, size)
    L = int(cfg["length"] if length is None else length)
    w = int(cfg["width"] if width is None else width)
    bw = int(cfg["barrier_width"] if barrier_width is None else barrier_width)
    ww = int(cfg["well_width"] if well_width is None else well_width)
    vb_val = float(cfg["vb"] if vb is None else vb)
    e_lo, e_hi = cfg["e_range"] if e_range is None else e_range
    pts = int(cfg["points"] if points is None else points)

    total_struct = 2 * bw + ww
    if L < total_struct + 4:
        raise ValueError(f"length={L} too small for 2*{bw}+{ww} structure")
    x0 = (L - total_struct) // 2
    b1_lo, b1_hi = x0, x0 + bw
    w_lo, w_hi = b1_hi, b1_hi + ww
    b2_lo, b2_hi = w_hi, w_hi + bw

    base_onsite = 2.0 if w == 1 else 4.0
    lat = kwant.lattice.square(norbs=1)

    def barrier_onsite(site, vb):
        return base_onsite + vb

    def well_onsite(site):
        return base_onsite - float(well_depth)

    syst = kwant.Builder()
    for x in range(L):
        for y in range(w):
            if b1_lo <= x < b1_hi or b2_lo <= x < b2_hi:
                syst[lat(x, y)] = barrier_onsite
            elif w_lo <= x < w_hi:
                syst[lat(x, y)] = well_onsite
            else:
                syst[lat(x, y)] = base_onsite
    syst[HoppingKind((1, 0), lat)] = -1.0
    if w > 1:
        syst[HoppingKind((0, 1), lat)] = -1.0

    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(w))] = base_onsite
    lead[HoppingKind((1, 0), lat)] = -1.0
    if w > 1:
        lead[HoppingKind((0, 1), lat)] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())

    fsys = syst.finalized()
    energies = np.linspace(float(e_lo), float(e_hi), pts)
    params = [{"vb": vb_val} for _ in range(pts)]
    spec = _make_spec(
        fsys,
        name="rtd",
        dim=1 if w == 1 else 2,
        norb=1,
        energies=energies,
        params=params,
        observables=["T(1<-0)"],
        description="Double-barrier resonant tunneling diode with energy sweep",
        size=preset_name,
        extra={
            "vb": vb_val,
            "well_depth": float(well_depth),
            "barrier_width": bw,
            "well_width": ww,
            "width": w,
            "length": L,
        },
    )
    return fsys, spec


# ---------------------------------------------------------------------------
# 3. Aharonov-Bohm ring (ab_ring)
# ---------------------------------------------------------------------------

_AB_RING_PRESETS = {
    "small": dict(r_out=9.0, r_in=5.5, lead_width=3, energy=0.95, points=24),
    "medium": dict(r_out=15.0, r_in=10.0, lead_width=5, energy=0.80, points=32),
    "large": dict(r_out=24.0, r_in=16.5, lead_width=7, energy=0.65, points=64),
}


def build_ab_ring(
    size: str = "medium",
    *,
    r_out: float | None = None,
    r_in: float | None = None,
    lead_width: int | None = None,
    energy: float | None = None,
    points: int | None = None,
    n_periods: float = 2.0,
):
    """Build a 2D Aharonov-Bohm ring with Landau-gauge Peierls phase ``phi``."""
    preset_name, cfg = _resolve_preset("ab_ring", _AB_RING_PRESETS, size)
    ro = float(cfg["r_out"] if r_out is None else r_out)
    ri = float(cfg["r_in"] if r_in is None else r_in)
    lw = int(cfg["lead_width"] if lead_width is None else lead_width)
    e = float(cfg["energy"] if energy is None else energy)
    pts = int(cfg["points"] if points is None else points)
    if ri <= 0 or ro <= ri + 1.0:
        raise ValueError("Require 0 < r_in and r_out > r_in + 1")

    lat = kwant.lattice.square(norbs=1)
    y_max = int(lw // 2)
    x_stub = int(math.ceil(ro)) + 1

    def ring_shape(pos):
        x, y = pos
        r2 = x * x + y * y
        if ri * ri <= r2 <= ro * ro:
            return True
        if abs(y) <= y_max and ri <= abs(x) <= x_stub:
            return True
        return False

    def hop_x(a, b, phi):
        return -np.exp(-1j * phi * b.pos[1])

    syst = kwant.Builder()
    syst[lat.shape(ring_shape, (int(round(0.5 * (ri + ro))), 0))] = 4.0
    syst[HoppingKind((1, 0), lat)] = hop_x
    syst[HoppingKind((0, 1), lat)] = -1.0
    syst.eradicate_dangling()

    lead_shape = lambda pos: abs(pos[1]) <= y_max
    for sym in ((-1, 0), (1, 0)):
        lead = kwant.Builder(kwant.TranslationalSymmetry(sym))
        lead[lat.shape(lead_shape, (0, 0))] = 4.0
        lead[HoppingKind((1, 0), lat)] = -1.0
        lead[HoppingKind((0, 1), lat)] = -1.0
        syst.attach_lead(lead)

    fsys = syst.finalized()
    r_eff = 0.5 * (ri + ro)
    area = math.pi * r_eff * r_eff
    phi_period = 2.0 * math.pi / area
    phis = np.linspace(0.0, float(n_periods) * phi_period, pts)
    params = [{"phi": float(p)} for p in phis]
    energies = np.full(pts, e, dtype=float)
    spec = _make_spec(
        fsys,
        name="ab_ring",
        dim=2,
        norb=1,
        energies=energies,
        params=params,
        observables=["T(1<-0)"],
        description="2D Aharonov-Bohm ring with Landau-gauge Peierls magnetic flux phi",
        size=preset_name,
        extra={
            "phi": phis,
            "phi_period": phi_period,
            "area": area,
            "r_in": ri,
            "r_out": ro,
            "lead_width": lw,
            "energy": e,
        },
    )
    return fsys, spec


# ---------------------------------------------------------------------------
# 4. Graphene nanoribbon (graphene)
# ---------------------------------------------------------------------------

_GRAPHENE_PRESETS = {
    "small": dict(width=7.0, length=16.0, edge="armchair", disorder=0.05, vacancy_frac=0.01, points=12),
    "medium": dict(width=11.0, length=24.0, edge="armchair", disorder=0.05, vacancy_frac=0.01, points=32),
    "large": dict(width=18.0, length=36.0, edge="armchair", disorder=0.05, vacancy_frac=0.01, points=64),
}


def build_graphene(
    size: str = "medium",
    *,
    edge: str | None = None,
    width: float | None = None,
    length: float | None = None,
    disorder: float | None = None,
    vacancy_frac: float | None = None,
    disorder_seed: int = 42,
    energy: float | None = None,
    points: int | None = None,
    gate_range: tuple[float, float] = (0.05, 1.15),
):
    """Build a honeycomb graphene nanoribbon (armchair or zigzag) with gate & disorder."""
    preset_name, cfg = _resolve_preset("graphene", _GRAPHENE_PRESETS, size)
    edge_kind = str(cfg["edge"] if edge is None else edge).lower()
    if edge_kind not in ("armchair", "zigzag"):
        raise ValueError("edge must be 'armchair' or 'zigzag'")
    w = float(cfg["width"] if width is None else width)
    L = float(cfg["length"] if length is None else length)
    dis = float(cfg["disorder"] if disorder is None else disorder)
    vfrac = float(cfg["vacancy_frac"] if vacancy_frac is None else vacancy_frac)
    pts = int(cfg["points"] if points is None else points)
    if energy is None:
        e = 0.46 if edge_kind == "armchair" else 0.35
    else:
        e = float(energy)

    lat = kwant.lattice.honeycomb(a=1.0, norbs=1)
    rng = np.random.default_rng(int(disorder_seed))

    if edge_kind == "armchair":
        # Transport along y, ribbon width along x.
        def shape(pos):
            x, y = pos
            return 0.0 <= x < w and 0.0 <= y < L

        def lead_shape(pos):
            x, _ = pos
            return 0.0 <= x < w

        sym_vec = lat.vec((-1, 2))
        coord_idx = 1
        span = L
        lead_start = (w / 2.0, 0.0)
        dev_start = (w / 2.0, L / 2.0)
    else:
        # Zigzag edges run along x (transport along x, ribbon width along y).
        def shape(pos):
            x, y = pos
            return 0.0 <= x < L and 0.0 <= y < w

        def lead_shape(pos):
            _, y = pos
            return 0.0 <= y < w

        sym_vec = lat.vec((1, 0))
        coord_idx = 0
        span = L
        lead_start = (0.0, w / 2.0)
        dev_start = (L / 2.0, w / 2.0)

    g_start = 0.25 * span
    g_end = 0.75 * span
    g_smooth = max(0.08 * span, 0.5)

    def gate_profile(coord):
        return 0.5 * (
            math.tanh((coord - g_start) / g_smooth)
            - math.tanh((coord - g_end) / g_smooth)
        )

    system = kwant.Builder()
    system[lat.shape(shape, dev_start)] = 0.0
    system[lat.neighbors()] = -1.0
    system.eradicate_dangling()

    # Deterministic interior vacancies (keep lead contact bands clean).
    all_sites = sorted(system.sites(), key=lambda s: (s.pos[0], s.pos[1], s.family.name))
    if vfrac > 0.0:
        margin = max(2.0, 0.15 * span)
        interior = [s for s in all_sites if margin < s.pos[coord_idx] < span - margin]
        n_vac = min(len(interior) // 4, int(round(vfrac * len(interior))))
        if n_vac > 0:
            drop_idx = rng.choice(len(interior), size=n_vac, replace=False)
            for idx in drop_idx:
                del system[interior[int(idx)]]
            system.eradicate_dangling()

    # Fixed deterministic onsite Anderson disorder + smooth gate envelope.
    onsite_base = {}
    onsite_env = {}
    for s in sorted(system.sites(), key=lambda s: (s.pos[0], s.pos[1], s.family.name)):
        c = s.pos[coord_idx]
        env = gate_profile(c)
        dval = float(dis * rng.uniform(-0.5, 0.5)) if dis > 0.0 else 0.0
        onsite_base[s] = dval
        onsite_env[s] = env

    def onsite(site, gate):
        return onsite_base[site] + gate * onsite_env[site]

    for s in list(system.sites()):
        system[s] = onsite

    lead = kwant.Builder(kwant.TranslationalSymmetry(sym_vec))
    lead[lat.shape(lead_shape, lead_start)] = 0.0
    lead[lat.neighbors()] = -1.0
    lead.eradicate_dangling()
    system.attach_lead(lead)
    system.attach_lead(lead.reversed())

    fsys = system.finalized()
    gates = np.linspace(float(gate_range[0]), float(gate_range[1]), pts)
    params = [{"gate": float(g)} for g in gates]
    energies = np.full(pts, e, dtype=float)
    spec = _make_spec(
        fsys,
        name="graphene",
        dim=2,
        norb=1,
        energies=energies,
        params=params,
        observables=["T(1<-0)"],
        description=f"Honeycomb {edge_kind} graphene nanoribbon with gate, disorder, vacancies",
        size=preset_name,
        extra={
            "edge": edge_kind,
            "gate": gates,
            "disorder": dis,
            "vacancy_frac": vfrac,
            "disorder_seed": int(disorder_seed),
            "energy": e,
            "width": w,
            "length": L,
        },
    )
    return fsys, spec


# ---------------------------------------------------------------------------
# 5. Six-terminal quantum Hall bar (hall6)
# ---------------------------------------------------------------------------

_HALL6_PRESETS = {
    "small": dict(width=12, length=32, probe_width=4, energy=0.90, phi_range=(0.12, 0.45), points=10),
    "medium": dict(width=24, length=60, probe_width=6, energy=0.95, phi_range=(0.06, 0.30), points=24),
    "large": dict(width=48, length=120, probe_width=12, energy=0.95, phi_range=(0.035, 0.18), points=48),
}


def hall_resistances(T: np.ndarray) -> dict[str, np.ndarray | float]:
    """Solve the 6-terminal Landauer-Buttiker equation for ``R_xx`` and ``R_xy``.

    Lead ordering:
        0 = left current source (I = +1)
        1 = right current drain (I = -1, V_1 = 0 reference)
        2 = top-left voltage probe (I = 0)
        3 = top-right voltage probe (I = 0)
        4 = bottom-left voltage probe (I = 0)
        5 = bottom-right voltage probe (I = 0)

    Accepts a single ``(6, 6)`` matrix or batched ``(..., 6, 6)`` array in
    Scan's convention (off-diagonal ``T[i, j] = T(i <- j)``; diagonal ignored
    and recomputed from row sums to guarantee current conservation).
    Returns resistances in units of ``h / e^2``.
    """
    arr = np.asarray(T, dtype=float)
    if arr.ndim < 2 or arr.shape[-2:] != (6, 6):
        raise ValueError(f"Expected shape (..., 6, 6), got {arr.shape}")
    flat = arr.reshape(-1, 6, 6)
    out_rxx = np.empty(flat.shape[0], dtype=float)
    out_rxy = np.empty(flat.shape[0], dtype=float)
    out_rxx_top = np.empty(flat.shape[0], dtype=float)
    out_rxx_bot = np.empty(flat.shape[0], dtype=float)
    out_rxy_left = np.empty(flat.shape[0], dtype=float)
    out_rxy_right = np.empty(flat.shape[0], dtype=float)
    out_v = np.zeros((flat.shape[0], 6), dtype=float)

    keep = [0, 2, 3, 4, 5]
    rhs = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    for k, mat in enumerate(flat):
        g = -mat.copy()
        np.fill_diagonal(g, 0.0)
        np.fill_diagonal(g, -np.sum(g, axis=1))
        g_red = g[np.ix_(keep, keep)]
        v_red = np.linalg.solve(g_red, rhs)
        v = np.zeros(6, dtype=float)
        v[keep] = v_red
        rxx_top = v[2] - v[3]
        rxx_bot = v[4] - v[5]
        rxy_left = v[2] - v[4]
        rxy_right = v[3] - v[5]
        out_v[k] = v
        out_rxx_top[k] = rxx_top
        out_rxx_bot[k] = rxx_bot
        out_rxy_left[k] = rxy_left
        out_rxy_right[k] = rxy_right
        out_rxx[k] = 0.5 * (rxx_top + rxx_bot)
        out_rxy[k] = 0.5 * (rxy_left + rxy_right)

    if arr.ndim == 2:
        return {
            "R_xx": float(out_rxx[0]),
            "R_xy": float(out_rxy[0]),
            "R_xx_top": float(out_rxx_top[0]),
            "R_xx_bot": float(out_rxx_bot[0]),
            "R_xy_left": float(out_rxy_left[0]),
            "R_xy_right": float(out_rxy_right[0]),
            "voltages": out_v[0],
        }
    shape = arr.shape[:-2]
    return {
        "R_xx": out_rxx.reshape(shape),
        "R_xy": out_rxy.reshape(shape),
        "R_xx_top": out_rxx_top.reshape(shape),
        "R_xx_bot": out_rxx_bot.reshape(shape),
        "R_xy_left": out_rxy_left.reshape(shape),
        "R_xy_right": out_rxy_right.reshape(shape),
        "voltages": out_v.reshape(*shape, 6),
    }


def build_hall6(
    size: str = "medium",
    *,
    width: int | None = None,
    length: int | None = None,
    probe_width: int | None = None,
    energy: float | None = None,
    phi_range: tuple[float, float] | None = None,
    points: int | None = None,
):
    """Build a 6-terminal square-lattice Hall bar with gauge-matched probes."""
    preset_name, cfg = _resolve_preset("hall6", _HALL6_PRESETS, size)
    w = int(cfg["width"] if width is None else width)
    L = int(cfg["length"] if length is None else length)
    pw = int(cfg["probe_width"] if probe_width is None else probe_width)
    e = float(cfg["energy"] if energy is None else energy)
    p_lo, p_hi = cfg["phi_range"] if phi_range is None else phi_range
    pts = int(cfg["points"] if points is None else points)
    if L < 3 * pw + 4:
        raise ValueError(f"length={L} too small for probe_width={pw}")

    x1 = L // 4 - pw // 2
    x2 = (3 * L) // 4 - pw // 2

    lat = kwant.lattice.square(norbs=1)

    def hop_x(a, b, phi):
        return -np.exp(-1j * phi * b.pos[1])

    # Vertical probes carry the exact same flux per plaquette across their
    # interface plaquettes and inside their bulk:
    #   hop_x = -exp(-i phi y_edge), hop_y = -exp(+i phi x).
    def hop_x_top(a, b, phi):
        return -np.exp(-1j * phi * (w - 1))

    def hop_y_probe(a, b, phi):
        return -np.exp(1j * phi * b.pos[0])

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(L) for y in range(w))] = 4.0
    syst[HoppingKind((1, 0), lat)] = hop_x
    syst[HoppingKind((0, 1), lat)] = -1.0

    # Lead 0: left current source, Lead 1: right current drain.
    for sym in ((-1, 0), (1, 0)):
        lead = kwant.Builder(kwant.TranslationalSymmetry(sym))
        lead[(lat(0, y) for y in range(w))] = 4.0
        lead[HoppingKind((1, 0), lat)] = hop_x
        lead[HoppingKind((0, 1), lat)] = -1.0
        syst.attach_lead(lead)

    # Leads 2, 3: top voltage probes (left, right).
    for x0 in (x1, x2):
        probe = kwant.Builder(kwant.TranslationalSymmetry((0, 1)))
        probe[(lat(x, 0) for x in range(x0, x0 + pw))] = 4.0
        probe[HoppingKind((1, 0), lat)] = hop_x_top
        probe[HoppingKind((0, 1), lat)] = hop_y_probe
        syst.attach_lead(probe)

    # Leads 4, 5: bottom voltage probes (left, right).
    for x0 in (x1, x2):
        probe = kwant.Builder(kwant.TranslationalSymmetry((0, -1)))
        probe[(lat(x, 0) for x in range(x0, x0 + pw))] = 4.0
        probe[HoppingKind((1, 0), lat)] = -1.0
        probe[HoppingKind((0, 1), lat)] = hop_y_probe
        syst.attach_lead(probe)

    fsys = syst.finalized()
    phis = np.linspace(float(p_lo), float(p_hi), pts)
    params = [{"phi": float(p)} for p in phis]
    energies = np.full(pts, e, dtype=float)
    spec = _make_spec(
        fsys,
        name="hall6",
        dim=2,
        norb=1,
        energies=energies,
        params=params,
        observables=["R_xx", "R_xy", "T(i<-j)"],
        description="6-terminal square-lattice quantum Hall bar with gauge-matched probes",
        size=preset_name,
        extra={
            "phi": phis,
            "energy": e,
            "width": w,
            "length": L,
            "probe_width": pw,
        },
    )
    return fsys, spec


# ---------------------------------------------------------------------------
# 6. Rashba spin transistor (rashba_spin)
# ---------------------------------------------------------------------------

_RASHBA_SPIN_PRESETS = {
    "small": dict(width=6, length=18, energy=1.35, points=16, alpha_range=(0.0, 1.2)),
    "medium": dict(width=12, length=32, energy=1.35, points=32, alpha_range=(0.0, 1.2)),
    "large": dict(width=24, length=64, energy=1.35, points=64, alpha_range=(0.0, 1.2)),
}


def build_rashba_spin(
    size: str = "medium",
    *,
    width: int | None = None,
    length: int | None = None,
    energy: float | None = None,
    points: int | None = None,
    alpha_range: tuple[float, float] | None = None,
    vz_lead: float = 0.25,
    t: float = 1.0,
):
    """Build a spinful 2D Rashba spin transistor with spin-resolved leads."""
    preset_name, cfg = _resolve_preset("rashba_spin", _RASHBA_SPIN_PRESETS, size)
    w = int(cfg["width"] if width is None else width)
    L = int(cfg["length"] if length is None else length)
    e = float(cfg["energy"] if energy is None else energy)
    pts = int(cfg["points"] if points is None else points)
    a_lo, a_hi = cfg["alpha_range"] if alpha_range is None else alpha_range

    lat = kwant.lattice.square(norbs=2)
    base_onsite = 4.0 * float(t) * _S0
    lead_onsite = base_onsite + float(vz_lead) * _SZ

    def hop_x(a, b, alpha):
        return -float(t) * _S0 - 0.5j * alpha * _SY

    def hop_y(a, b, alpha):
        return -float(t) * _S0 + 0.5j * alpha * _SX

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(L) for y in range(w))] = base_onsite
    syst[HoppingKind((1, 0), lat)] = hop_x
    syst[HoppingKind((0, 1), lat)] = hop_y

    # Conservation law -sigma_z: eigenvalue -1 (up) is block 0, +1 (down) is block 1.
    for sym in ((-1, 0), (1, 0)):
        lead = kwant.Builder(kwant.TranslationalSymmetry(sym), conservation_law=-_SZ)
        lead[(lat(0, y) for y in range(w))] = lead_onsite
        lead[HoppingKind((1, 0), lat)] = -float(t) * _S0
        lead[HoppingKind((0, 1), lat)] = -float(t) * _S0
        syst.attach_lead(lead)

    fsys = syst.finalized()
    alphas = np.linspace(float(a_lo), float(a_hi), pts)
    params = [{"alpha": float(a)} for a in alphas]
    energies = np.full(pts, e, dtype=float)
    spec = _make_spec(
        fsys,
        name="rashba_spin",
        dim=2,
        norb=2,
        energies=energies,
        params=params,
        observables=["T_up<-up", "T_dn<-up", "T_up<-dn", "T_dn<-dn"],
        description="Spinful 2D Rashba transistor with Zeeman-split spin-conserving leads",
        size=preset_name,
        sector_labels=["L_up", "L_dn", "R_up", "R_dn"],
        extra={
            "alpha": alphas,
            "vz_lead": float(vz_lead),
            "energy": e,
            "width": w,
            "length": L,
        },
    )
    return fsys, spec


# ---------------------------------------------------------------------------
# 7. Disordered 1D Majorana nanowire (majorana_1d)
# ---------------------------------------------------------------------------

_MAJORANA_1D_PRESETS = {
    "small": dict(n=40, points=16, mu=0.3, field=0.8, bias_range=(-0.24, 0.24)),
    "medium": dict(n=120, points=48, mu=0.3, field=0.8, bias_range=(-0.24, 0.24)),
    "large": dict(n=300, points=101, mu=0.3, field=0.8, bias_range=(-0.24, 0.24)),
}


def _correlated_disorder(n: int, disorder: float, correlation_nm: float, seed: int) -> np.ndarray:
    if disorder == 0.0 or n == 0:
        return np.zeros(n, dtype=float)
    rng = np.random.default_rng(int(seed))
    if correlation_nm == 0.0:
        return float(disorder) * rng.standard_normal(n)
    half = max(1, int(math.ceil(5.0 * correlation_nm / _M_A_NM)))
    r = np.arange(-half, half + 1, dtype=float) * _M_A_NM
    kernel = np.exp(-((r / correlation_nm) ** 2))
    kernel /= np.linalg.norm(kernel)
    raw = rng.standard_normal(n + 2 * half)
    return float(disorder) * np.convolve(raw, kernel, mode="valid")


def majorana_conductances(T: np.ndarray) -> np.ndarray:
    """Return ``[G_LL, G_RL, G_RR, G_LR]`` in ``e^2/h`` from 4x4 BdG ``T``.

    Sector ordering under ``conservation_law = -tau_z``:
        0 = (L, e), 1 = (L, h), 2 = (R, e), 3 = (R, h).
    """
    arr = np.asarray(T, dtype=float)
    g_ll = arr[..., 0, 0] + arr[..., 1, 0]
    g_rl = arr[..., 2, 0] - arr[..., 3, 0]
    g_rr = arr[..., 2, 2] + arr[..., 3, 2]
    g_lr = arr[..., 0, 2] - arr[..., 1, 2]
    return np.stack([g_ll, g_rl, g_rr, g_lr], axis=-1)


def topological_visibility(smatrix) -> float:
    """Return ``TV = det(r_LL)`` (real part) for a Majorana nanowire SMatrix."""
    r_ll = smatrix.submatrix(0, 0)
    return float(np.real(np.linalg.det(r_ll)))


def build_majorana_1d(
    size: str = "medium",
    *,
    n: int | None = None,
    disorder: float = 1.0,
    correlation_nm: float = 30.0,
    disorder_seed: int = 42,
    eta: float = 1.0e-4,
    mu: float | None = None,
    field: float | None = None,
    bias_range: tuple[float, float] | None = None,
    points: int | None = None,
):
    """Build a disordered 1D BdG Majorana nanowire with retarded self-energy."""
    preset_name, cfg = _resolve_preset("majorana_1d", _MAJORANA_1D_PRESETS, size)
    n_sites = int(cfg["n"] if n is None else n)
    pts = int(cfg["points"] if points is None else points)
    mu_val = float(cfg["mu"] if mu is None else mu)
    field_val = float(cfg["field"] if field is None else field)
    b_lo, b_hi = cfg["bias_range"] if bias_range is None else bias_range

    pot = _correlated_disorder(n_sites, disorder, correlation_nm, disorder_seed)
    t = _M_T_MEV
    alpha = _M_ALPHA_R
    hopping = -t * TAU_Z - 1j * alpha * TAU_Z_SIGMA_Y
    lat = kwant.lattice.chain(_M_A_NM, norbs=4)

    def barrier_onsite(site, mu, field):
        vz = _M_ZEEMAN_PER_T * field
        return (2.0 * t - mu + 10.0) * TAU_Z + vz * SIGMA_X

    def interior_onsite(site, mu, field, bias):
        vz = _M_ZEEMAN_PER_T * field
        gap = 0.2 * np.sqrt(np.maximum(0.0, 1.0 - (vz / 2.0) ** 2))
        sign = np.where(bias >= 0.0, 1.0, -1.0)
        denom = np.sqrt(gap ** 2 - bias ** 2 - sign * 1.0e-9j)
        return (
            (2.0 * t - mu + float(pot[site.tag[0]])) * TAU_Z
            + vz * SIGMA_X
            - 1j * float(eta) * I4
            - (0.2 * bias / denom) * I4
            - (0.2 * gap / denom) * TAU_X
        )

    def lead_onsite(site, field):
        vz = _M_ZEEMAN_PER_T * field
        return (2.0 * t - 25.0) * TAU_Z + vz * SIGMA_X

    syst = kwant.Builder()
    for i in (0, 1, n_sites - 2, n_sites - 1):
        syst[lat(i)] = barrier_onsite
    for i in range(2, n_sites - 2):
        syst[lat(i)] = interior_onsite
    syst[lat.neighbors()] = hopping

    for step in (-_M_A_NM, _M_A_NM):
        lead = kwant.Builder(kwant.TranslationalSymmetry((step,)), conservation_law=-TAU_Z)
        lead[lat(0)] = lead_onsite
        lead[lat(0), lat(1)] = hopping
        syst.attach_lead(lead)

    fsys = syst.finalized()
    biases = np.linspace(float(b_lo), float(b_hi), pts)
    params = [{"mu": mu_val, "field": field_val, "bias": float(e)} for e in biases]
    spec = _make_spec(
        fsys,
        name="majorana_1d",
        dim=1,
        norb=4,
        energies=biases,
        params=params,
        check_hermiticity=False,
        observables=["G_LL", "G_RR", "G_LR", "G_RL", "TV"],
        description="Disordered 1D BdG Majorana nanowire with retarded self-energy",
        size=preset_name,
        sector_labels=["L_e", "L_h", "R_e", "R_h"],
        extra={
            "bias": biases,
            "mu": mu_val,
            "field": field_val,
            "disorder": float(disorder),
            "correlation_nm": float(correlation_nm),
            "disorder_seed": int(disorder_seed),
            "eta": float(eta),
            "n_sites": n_sites,
        },
    )
    return fsys, spec


# ---------------------------------------------------------------------------
# 8. Planar Josephson junction (planar_jj)
# ---------------------------------------------------------------------------

_PLANAR_JJ_PRESETS = {
    "small": dict(length=12, width=7, junction_width=3, energy=0.05, vz=0.2, points=12),
    "medium": dict(length=24, width=11, junction_width=3, energy=0.05, vz=0.2, points=24),
    "large": dict(length=40, width=17, junction_width=5, energy=0.05, vz=0.2, points=48),
}


def build_planar_jj(
    size: str = "medium",
    *,
    length: int | None = None,
    width: int | None = None,
    junction_width: int | None = None,
    delta: float = 0.25,
    t: float = 1.0,
    alpha: float = 0.35,
    mu: float = 0.8,
    vz: float | None = None,
    energy: float | None = None,
    phi_range: tuple[float, float] = (0.0, 2.0 * math.pi),
    points: int | None = None,
):
    """Build a 2D BdG planar Josephson junction sweeping phase difference ``phi``."""
    preset_name, cfg = _resolve_preset("planar_jj", _PLANAR_JJ_PRESETS, size)
    L = int(cfg["length"] if length is None else length)
    w = int(cfg["width"] if width is None else width)
    jw = int(cfg["junction_width"] if junction_width is None else junction_width)
    vz_val = float(cfg["vz"] if vz is None else vz)
    e = float(cfg["energy"] if energy is None else energy)
    pts = int(cfg["points"] if points is None else points)
    if jw >= w - 1:
        raise ValueError(f"junction_width={jw} must leave superconducting arms in width={w}")

    y_bot_hi = (w - jw) // 2
    y_top_lo = y_bot_hi + jw
    lat = kwant.lattice.square(norbs=4)

    def onsite_n(site, vz):
        return (4.0 * float(t) - float(mu)) * TAU_Z + vz * SIGMA_X

    def onsite_sc_top(site, vz, phi):
        return (
            (4.0 * float(t) - float(mu)) * TAU_Z
            + vz * SIGMA_X
            + float(delta) * (np.cos(0.5 * phi) * TAU_X - np.sin(0.5 * phi) * TAU_Y)
        )

    def onsite_sc_bot(site, vz, phi):
        return (
            (4.0 * float(t) - float(mu)) * TAU_Z
            + vz * SIGMA_X
            + float(delta) * (np.cos(0.5 * phi) * TAU_X + np.sin(0.5 * phi) * TAU_Y)
        )

    hop_x = -float(t) * TAU_Z - 1j * float(alpha) * TAU_Z_SIGMA_Y
    hop_y = -float(t) * TAU_Z + 1j * float(alpha) * TAU_Z_SIGMA_X

    syst = kwant.Builder()
    for x in range(L):
        for y in range(w):
            if y >= y_top_lo:
                syst[lat(x, y)] = onsite_sc_top
            elif y < y_bot_hi:
                syst[lat(x, y)] = onsite_sc_bot
            else:
                syst[lat(x, y)] = onsite_n
    syst[HoppingKind((1, 0), lat)] = hop_x
    syst[HoppingKind((0, 1), lat)] = hop_y

    for sym in ((-1, 0), (1, 0)):
        lead = kwant.Builder(kwant.TranslationalSymmetry(sym), conservation_law=-TAU_Z)
        lead[(lat(0, y) for y in range(w))] = onsite_n
        lead[HoppingKind((1, 0), lat)] = hop_x
        lead[HoppingKind((0, 1), lat)] = hop_y
        syst.attach_lead(lead)

    fsys = syst.finalized()
    phis = np.linspace(float(phi_range[0]), float(phi_range[1]), pts)
    params = [{"phi": float(p), "vz": vz_val} for p in phis]
    energies = np.full(pts, e, dtype=float)
    spec = _make_spec(
        fsys,
        name="planar_jj",
        dim=2,
        norb=4,
        energies=energies,
        params=params,
        observables=["G_LL", "G_RR", "G_LR", "G_RL", "T_ee", "T_he"],
        description="2D BdG planar Josephson junction sweeping superconducting phase phi",
        size=preset_name,
        sector_labels=["L_e", "L_h", "R_e", "R_h"],
        extra={
            "phi": phis,
            "vz": vz_val,
            "delta": float(delta),
            "mu": float(mu),
            "alpha": float(alpha),
            "energy": e,
            "width": w,
            "length": L,
            "junction_width": jw,
        },
    )
    return fsys, spec


# ---------------------------------------------------------------------------
# 9. 3D Majorana nanowire (majorana_3d)
# ---------------------------------------------------------------------------

_MAJORANA_3D_PRESETS = {
    "small": dict(length=8, width_y=2, width_z=2, energy=0.05, vz_range=(0.0, 0.8), points=6),
    "medium": dict(length=20, width_y=3, width_z=3, energy=0.05, vz_range=(0.0, 0.8), points=16),
    "large": dict(length=40, width_y=5, width_z=5, energy=0.05, vz_range=(0.0, 0.8), points=24),
}


def build_majorana_3d(
    size: str = "medium",
    *,
    length: int | None = None,
    width_y: int | None = None,
    width_z: int | None = None,
    t: float = 1.0,
    alpha: float = 0.25,
    mu: float = 1.2,
    delta: float = 0.25,
    phi_x: float = 0.05,
    phi_z: float = 0.02,
    energy: float | None = None,
    vz_range: tuple[float, float] | None = None,
    points: int | None = None,
):
    """Build a 3D cubic BdG Majorana nanowire with orbital Peierls phases."""
    preset_name, cfg = _resolve_preset("majorana_3d", _MAJORANA_3D_PRESETS, size)
    L = int(cfg["length"] if length is None else length)
    wy = int(cfg["width_y"] if width_y is None else width_y)
    wz = int(cfg["width_z"] if width_z is None else width_z)
    e = float(cfg["energy"] if energy is None else energy)
    v_lo, v_hi = cfg["vz_range"] if vz_range is None else vz_range
    pts = int(cfg["points"] if points is None else points)

    lat = kwant.lattice.cubic(a=1.0, norbs=4)
    yc = 0.5 * (wy - 1)
    bx_val = float(phi_x)
    bz_val = float(phi_z)

    base_x = -float(t) * TAU_Z - 1j * float(alpha) * TAU_Z_SIGMA_Y
    base_y = -float(t) * TAU_Z + 1j * float(alpha) * TAU_Z_SIGMA_X
    base_z = -float(t) * TAU_Z

    def peierls(theta: float) -> np.ndarray:
        return math.cos(theta) * I4 - 1j * math.sin(theta) * TAU_Z

    def onsite_sc(site, vz):
        return (6.0 * float(t) - float(mu)) * TAU_Z + vz * SIGMA_X + float(delta) * TAU_X

    def onsite_lead(site, vz):
        return (6.0 * float(t) - float(mu)) * TAU_Z + vz * SIGMA_X

    # Landau gauge: A = (-B_z (y - yc), 0, B_x (y - yc)).
    # Independent of x, so translational leads along x match identically.
    def hop_x(a, b):
        return peierls(bz_val * (b.pos[1] - yc)) @ base_x

    def hop_z(a, b):
        return peierls(-bx_val * (b.pos[1] - yc)) @ base_z

    syst = kwant.Builder()
    syst[(lat(x, y, z) for x in range(L) for y in range(wy) for z in range(wz))] = onsite_sc
    syst[HoppingKind((1, 0, 0), lat)] = hop_x
    syst[HoppingKind((0, 1, 0), lat)] = base_y
    syst[HoppingKind((0, 0, 1), lat)] = hop_z

    for sym in ((-1, 0, 0), (1, 0, 0)):
        lead = kwant.Builder(kwant.TranslationalSymmetry(sym), conservation_law=-TAU_Z)
        lead[(lat(0, y, z) for y in range(wy) for z in range(wz))] = onsite_lead
        lead[HoppingKind((1, 0, 0), lat)] = hop_x
        lead[HoppingKind((0, 1, 0), lat)] = base_y
        lead[HoppingKind((0, 0, 1), lat)] = hop_z
        syst.attach_lead(lead)

    fsys = syst.finalized()
    vzs = np.linspace(float(v_lo), float(v_hi), pts)
    params = [{"vz": float(v)} for v in vzs]
    energies = np.full(pts, e, dtype=float)
    spec = _make_spec(
        fsys,
        name="majorana_3d",
        dim=3,
        norb=4,
        energies=energies,
        params=params,
        observables=["G_LL", "G_RR", "G_LR", "G_RL", "T_ee", "T_he"],
        description="3D cubic BdG Majorana nanowire with orbital Peierls phases and subbands",
        size=preset_name,
        sector_labels=["L_e", "L_h", "R_e", "R_h"],
        extra={
            "vz": vzs,
            "phi_x": bx_val,
            "phi_z": bz_val,
            "delta": float(delta),
            "mu": float(mu),
            "alpha": float(alpha),
            "energy": e,
            "length": L,
            "width_y": wy,
            "width_z": wz,
        },
    )
    return fsys, spec


DEVICES = {
    "qpc": build_qpc,
    "rtd": build_rtd,
    "ab_ring": build_ab_ring,
    "graphene": build_graphene,
    "hall6": build_hall6,
    "rashba_spin": build_rashba_spin,
    "majorana_1d": build_majorana_1d,
    "planar_jj": build_planar_jj,
    "majorana_3d": build_majorana_3d,
}


def build_device(name: str, size: str = "medium", **kwargs):
    """Build one of the 9 benchmark devices by name."""
    if name not in DEVICES:
        raise KeyError(f"Unknown device {name!r}; expected one of {list(DEVICES)}")
    return DEVICES[name](size=size, **kwargs)
