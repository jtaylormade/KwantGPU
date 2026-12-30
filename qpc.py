"""Smooth gate-defined two-dimensional square-lattice quantum point contact (QPC).

This module constructs a deterministic, disorder-free QPC on a rectangular
square lattice with clean semi-infinite leads matching :class:`wire_grid.WireGrid`
and :func:`benchmark.wire`.

Units
-----
- Length: lattice spacing ``a = 1``.
- Energy: nearest-neighbor hopping ``t = 1`` (all uniform hoppings are ``-1``
  and clean lead onsite energies are ``4``).
- Bulk dispersion: ``E(k_x, k_y) = 4 - 2 cos(k_x) - 2 cos(k_y)``, with band
  bottom at ``E = 0`` and parabolic effective-mass limit ``E ~ k_x^2 + k_y^2``
  (``m* = 1/2`` for ``hbar = a = t = 1``). At the default Fermi energy
  ``E = 0.37``, the bulk Fermi wavevector is ``k_F = arccos(1 - E/2) ~ 0.618``
  and Fermi wavelength is ``lambda_F = 2 pi / k_F ~ 10.17`` lattice spacings.
- Conductance: two-terminal dimensionless Landauer transmission
  ``T(1 <- 0) = G / (e^2 / h)`` for spinless electrons (multiply by 2 for spin
  degeneracy).

Electrostatic model and parameters
----------------------------------
The device occupies ``0 <= x < length`` (default ``length = 2 * width``) and
``0 <= y < width``, centered at ``x_c = (length - 1) / 2`` and
``y_c = (width - 1) / 2`` so the constriction is exactly reflection-symmetric
in both ``x`` and ``y``.

Onsite energies follow the affine :class:`WireGrid` form
``H[x, y] = base[x, y] + gate * envelope[x, y]``:

1. **Fixed split-gate constriction** (``base = 4 + split_voltage * phi_split``):
   Two coplanar semi-infinite split-gate fingers at height
   ``d_s = split_depth * width`` above the 2DEG, covering
   ``|x - x_c| <= gate_length * width / 2`` and
   ``|y - y_c| >= throat_gap * width / 2``, evaluated with the analytical
   Davies-Larkin-Sukhorukov (1995) 2DEG surface-gate potential. This forms
   smooth lateral depletion walls and a narrow conducting throat.
2. **Tunable central saddle gate** (``envelope = phi_saddle``):
   A crossbar top/plunger strip gate at height ``d_p = saddle_depth * width``
   covering ``|x - x_c| <= saddle_length * width / 2`` across the full width,
   evaluated with the corresponding analytical strip-gate potential
   ``(arctan((x + L_p/2) / d_p) - arctan((x - L_p/2) / d_p)) / pi``. Increasing
   the real parameter ``gate`` smoothly raises the saddle through successive
   transverse subband thresholds from open quantized plateaus to deep pinch-off.
3. **Clean-lead boundary taper**:
   Both ``phi_split`` and ``phi_saddle`` are multiplied by a C1 raised-cosine
   window that equals ``1`` throughout ``|x - x_c| <= taper_start * (length - 1) / 2``
   and vanishes smoothly at ``x = 0`` and ``x = length - 1``. Thus the end
   columns match the clean leads (``onsite = 4``, ``envelope = 0``) for all
   ``gate`` values.

Central complex hopping
-----------------------
Both :func:`qpc_grid` and :func:`qpc_system` expose the same complex central
slice hopping as :func:`wire_grid.benchmark_grid` and
:func:`benchmark_pipeline.device`:
``H[(mid - 1, y), (mid, y)] = -1 + bond * (1 + 0.5j * (2 * y / width - 1))``,
where ``mid = length // 2``. The physical QPC sweep returned by
:func:`qpc_points` sets ``bond = 0.0``.

Default geometry parameters (all lengths in units of ``width``):
- ``width = 64``, ``length = 2 * width``, ``energy = 0.37``
- ``split_voltage = 0.85``, ``gate_length = 0.75``, ``throat_gap = 0.48``,
  ``split_depth = 0.08``
- ``saddle_length = 0.60``, ``saddle_depth = 0.16``, ``taper_start = 0.60``
"""
from math import isfinite
from numbers import Real

import numpy as np
from scipy.linalg import eigh_tridiagonal

from wire_grid import WireGrid

DEFAULT_WIDTH = 64
DEFAULT_ENERGY = 0.37
DEFAULT_SPLIT_VOLTAGE = 0.85
DEFAULT_GATE_LENGTH = 0.75
DEFAULT_THROAT_GAP = 0.48
DEFAULT_SPLIT_DEPTH = 0.08
DEFAULT_SADDLE_LENGTH = 0.60
DEFAULT_SADDLE_DEPTH = 0.16
DEFAULT_TAPER_START = 0.60
DEFAULT_POINTS = 17
DEFAULT_STEPS = 4


def _int_at_least(name, value, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _real_value(name, value, *, minimum=None, strictly_positive=False, upper=None):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, Real)
            or not isfinite(value)):
        raise ValueError(f"Expected a finite real value for {name!r}")
    value = float(value)
    if strictly_positive and value <= 0.0:
        raise ValueError(f"{name} must be positive")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if upper is not None and value >= upper:
        raise ValueError(f"{name} must be strictly less than {upper}")
    return value


def _dls_corner(u, v, depth):
    """Davies-Larkin-Sukhorukov corner function g(u, v; d)."""
    return np.arctan2(u * v, depth * np.sqrt(u * u + v * v + depth * depth)) / (2.0 * np.pi)


def _split_gate_potential(x, y, gate_length, throat_gap, depth):
    """Analytical 2DEG potential of two coplanar split-gate fingers at height ``depth``."""
    u1 = x + 0.5 * gate_length
    u2 = x - 0.5 * gate_length
    v_minus = y - 0.5 * throat_gap
    v_plus = y + 0.5 * throat_gap
    return (
        (np.arctan2(u1, depth) - np.arctan2(u2, depth)) / np.pi
        + _dls_corner(u1, v_minus, depth)
        - _dls_corner(u2, v_minus, depth)
        - _dls_corner(u1, v_plus, depth)
        + _dls_corner(u2, v_plus, depth)
    )


def _bar_gate_potential(x, saddle_length, depth):
    """Analytical 2DEG potential of a uniform strip top gate at height ``depth``."""
    return (
        np.arctan2(x + 0.5 * saddle_length, depth)
        - np.arctan2(x - 0.5 * saddle_length, depth)
    ) / np.pi


def _lead_taper(x, length, taper_start):
    """C1 raised-cosine longitudinal taper matching the clean leads at the ends."""
    half = 0.5 * (length - 1)
    u = np.abs(x) / half
    t = np.clip((u - taper_start) / (1.0 - taper_start), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * t))


def qpc_arrays(
    width=DEFAULT_WIDTH,
    *,
    length=None,
    split_voltage=DEFAULT_SPLIT_VOLTAGE,
    gate_length=DEFAULT_GATE_LENGTH,
    throat_gap=DEFAULT_THROAT_GAP,
    split_depth=DEFAULT_SPLIT_DEPTH,
    saddle_length=DEFAULT_SADDLE_LENGTH,
    saddle_depth=DEFAULT_SADDLE_DEPTH,
    taper_start=DEFAULT_TAPER_START,
):
    """Return ``(base, envelope, bond_profile)`` arrays defining the QPC."""
    width = _int_at_least("width", width, 2)
    length = 2 * width if length is None else _int_at_least("length", length, 3)
    split_voltage = _real_value("split_voltage", split_voltage, minimum=0.0)
    gate_length = _real_value("gate_length", gate_length, strictly_positive=True)
    throat_gap = _real_value("throat_gap", throat_gap, strictly_positive=True)
    split_depth = _real_value("split_depth", split_depth, strictly_positive=True)
    saddle_length = _real_value("saddle_length", saddle_length, strictly_positive=True)
    saddle_depth = _real_value("saddle_depth", saddle_depth, strictly_positive=True)
    taper_start = _real_value("taper_start", taper_start, minimum=0.0, upper=1.0)

    x = (np.arange(length, dtype=np.float64) - 0.5 * (length - 1))[:, None]
    y = (np.arange(width, dtype=np.float64) - 0.5 * (width - 1))[None, :]
    taper = _lead_taper(x, length, taper_start)

    phi_split = _split_gate_potential(
        x, y, gate_length * width, throat_gap * width, split_depth * width
    ) * taper
    phi_saddle = np.broadcast_to(
        _bar_gate_potential(x, saddle_length * width, saddle_depth * width) * taper,
        (length, width),
    )

    base = np.ascontiguousarray(4.0 + split_voltage * phi_split, dtype=np.float64)
    envelope = np.ascontiguousarray(phi_saddle, dtype=np.float64)
    bond_profile = np.ascontiguousarray(
        1.0 + 0.5j * (2.0 * np.arange(width, dtype=np.float64) / width - 1.0),
        dtype=np.complex128,
    )
    return base, envelope, bond_profile


def qpc_grid(
    width=DEFAULT_WIDTH,
    energy=DEFAULT_ENERGY,
    *,
    length=None,
    split_voltage=DEFAULT_SPLIT_VOLTAGE,
    gate_length=DEFAULT_GATE_LENGTH,
    throat_gap=DEFAULT_THROAT_GAP,
    split_depth=DEFAULT_SPLIT_DEPTH,
    saddle_length=DEFAULT_SADDLE_LENGTH,
    saddle_depth=DEFAULT_SADDLE_DEPTH,
    taper_start=DEFAULT_TAPER_START,
):
    """Construct the :class:`wire_grid.WireGrid` for the smooth QPC."""
    energy = _real_value("energy", energy)
    base, envelope, bond_profile = qpc_arrays(
        width,
        length=length,
        split_voltage=split_voltage,
        gate_length=gate_length,
        throat_gap=throat_gap,
        split_depth=split_depth,
        saddle_length=saddle_length,
        saddle_depth=saddle_depth,
        taper_start=taper_start,
    )
    return WireGrid(base, envelope, bond_profile, energy=energy)


def qpc_system(
    width=DEFAULT_WIDTH,
    *,
    length=None,
    split_voltage=DEFAULT_SPLIT_VOLTAGE,
    gate_length=DEFAULT_GATE_LENGTH,
    throat_gap=DEFAULT_THROAT_GAP,
    split_depth=DEFAULT_SPLIT_DEPTH,
    saddle_length=DEFAULT_SADDLE_LENGTH,
    saddle_depth=DEFAULT_SADDLE_DEPTH,
    taper_start=DEFAULT_TAPER_START,
):
    """Build the equivalent finalized Kwant system via :func:`benchmark.wire`.

    The returned system accepts real ``gate`` and ``bond`` parameters matching
    :func:`qpc_grid`.
    """
    from benchmark import wire

    base, envelope, bond_profile = qpc_arrays(
        width,
        length=length,
        split_voltage=split_voltage,
        gate_length=gate_length,
        throat_gap=throat_gap,
        split_depth=split_depth,
        saddle_length=saddle_length,
        saddle_depth=saddle_depth,
        taper_start=taper_start,
    )
    length_val, width_val = base.shape

    def onsite(site, gate):
        x, y = site.tag
        return base[x, y] + gate * envelope[x, y]

    def barrier(a, b, bond):
        return -1.0 + bond * bond_profile[a.tag[1]]

    return wire(width_val, length_val, disorder=0.0, onsite=onsite, barrier=barrier)


def _throat_thresholds(base, envelope, energy):
    """Exact 1D transverse subband pinch-off gate thresholds at the throat slice."""
    mid = base.shape[0] // 2
    width = base.shape[1]
    diag = base[mid] - 2.0
    off = np.full(width - 1, -1.0, dtype=np.float64)
    evals = eigh_tridiagonal(diag, off, eigvals_only=True)
    alpha = float(envelope[mid, width // 2])
    if alpha <= 0.0:
        raise ValueError("Saddle gate envelope must be strictly positive at the throat")
    return (energy - evals) / alpha


def qpc_points(
    width=DEFAULT_WIDTH,
    energy=DEFAULT_ENERGY,
    *,
    points=DEFAULT_POINTS,
    steps=DEFAULT_STEPS,
    length=None,
    split_voltage=DEFAULT_SPLIT_VOLTAGE,
    gate_length=DEFAULT_GATE_LENGTH,
    throat_gap=DEFAULT_THROAT_GAP,
    split_depth=DEFAULT_SPLIT_DEPTH,
    saddle_length=DEFAULT_SADDLE_LENGTH,
    saddle_depth=DEFAULT_SADDLE_DEPTH,
    taper_start=DEFAULT_TAPER_START,
):
    """Return an ordered list of ``(gate, 0.0)`` pairs from open plateaus to pinch-off.

    The gate range is determined from the 1D transverse subband thresholds at
    the throat slice so the sweep brackets up to ``steps`` quantized conductance
    plateaus down to deep pinch-off across generic device widths.
    """
    points = _int_at_least("points", points, 2)
    steps = _int_at_least("steps", steps, 1)
    energy = _real_value("energy", energy)
    base, envelope, _ = qpc_arrays(
        width,
        length=length,
        split_voltage=split_voltage,
        gate_length=gate_length,
        throat_gap=throat_gap,
        split_depth=split_depth,
        saddle_length=saddle_length,
        saddle_depth=saddle_depth,
        taper_start=taper_start,
    )
    thresholds = _throat_thresholds(base, envelope, energy)
    spacing = float(thresholds[0] - thresholds[1])
    open_count = int(np.count_nonzero(thresholds > 0.0))
    k = min(steps, open_count)

    if k == 0:
        g_min = float(thresholds[0]) - spacing
    elif k < len(thresholds):
        g_min = max(0.0, 0.5 * float(thresholds[k - 1] + thresholds[k]))
    else:
        g_min = max(0.0, float(thresholds[k - 1]) - 0.5 * spacing)
    g_max = float(thresholds[0]) + 1.4 * spacing

    return [(float(g), 0.0) for g in np.linspace(g_min, g_max, points)]
