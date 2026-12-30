"""Fast exact contact reduction for the ``benchmark_pipeline.device(width)`` wire.

Only the two clean leads and the two end columns of the device matter for the
contact algebra of Kwant's mode-matching equations.  They are built from a
three-column wire with the same leads, so the full lattice is never created.
Kwant's own ``_make_linear_sys`` and ``ContactReduction`` supply the algebra,
hence mode ordering and phases are those of ``mumps.smatrix`` on the full wire.

For the Schur complement ``S`` of ``H - E`` onto the first then last device
columns (ascending y), the full scattering data are
``offset - projection @ solve(S - correction, rhs)``.
"""
import copy

import numpy as np
from kwant.solvers.common import SMatrix
from scipy.linalg import block_diag

from .model import wire
from .contact_reduction import ContactReduction
from .reuse import ReusingSolver, _equations
from .wire_split import solve_contact


class WireContacts:
    """Contact data of the width-``width`` wire at ``energy``.

    Attributes: ``correction`` (2w, 2w), ``rhs`` (2w, nmodes), ``projection``
    (nmodes, 2w), ``offset`` (nmodes, nmodes), all complex128, plus ``indices``,
    the device rows (first column, then last, ascending y) of ``S``.
    """

    def __init__(self, width, energy=0.37, *, reuse=True):
        if int(width) != width or width < 1:
            raise ValueError("width must be a positive integer")
        self.width, self.energy = int(width), energy
        system = wire(self.width, 3)  # same leads as device(width)
        left, right = system.leads
        w = self.width
        identical = (reuse and np.array_equal(system.lead_interfaces[0], np.arange(w))
                     and np.array_equal(system.lead_interfaces[1], np.arange(2*w, 3*w))
                     and np.array_equal(left.cell_hamiltonian(), right.cell_hamiltonian())
                     and np.array_equal(left.inter_cell_hopping(), right.inter_cell_hopping()))
        # The two mode-matching systems are disjoint and identical in the
        # local contact basis. Eliminate one block, avoiding a 2w by 2w LU.
        if identical:
            system.leads = [left]
            system.lead_interfaces = system.lead_interfaces[:1]
        leads = [0] if identical else [0, 1]
        lhs, rhs, keep, n, info = _equations(ReusingSolver(), system, leads, energy, {})
        r = ContactReduction(lhs, rhs, keep, n)
        if identical:
            if not np.array_equal(r.indices, np.arange(w)):
                raise ValueError("Unexpected clean lead interface")
            r.indices = np.r_[r.indices, r.indices + 2*w]
            for field in ("correction", "rhs", "offset", "projection"):
                block = getattr(r, field)
                setattr(r, field, block_diag(block, block))
            info = [info[0], copy.deepcopy(info[0])]
        self._set_contacts(r, info, n)

    @classmethod
    def from_equations(cls, width, energy, lhs, rhs, keep, num_orb, info):
        """Preserve the actual Kwant lead modes of a finalized wire."""
        obj = cls.__new__(cls)
        obj.width, obj.energy = width, energy
        obj._set_contacts(ContactReduction(lhs, rhs, keep, num_orb), info, num_orb)
        return obj

    def _set_contacts(self, r, info, num_orb):
        self._info = info
        self._leads = [0, 1]
        w = self.width
        expected = np.r_[np.arange(w), np.arange(num_orb - w, num_orb)]
        if (not np.array_equal(r.indices, expected) or np.any(r.correction[:w, w:])
                or np.any(r.correction[w:, :w])):
            raise ValueError("Expected two independent contacts on the end columns")
        self.indices = r.indices
        self.correction, self.rhs = r.correction, r.rhs
        self.projection, self.offset = r.projection, r.offset

    def smatrix(self, data):
        """Full Kwant ``SMatrix`` with lead_info for dense device data."""
        data = np.asarray(data, dtype=np.complex128)
        if data.shape != self.offset.shape:
            raise ValueError("data must have shape (nmodes, nmodes)")
        return SMatrix(data, list(self._info), self._leads.copy(),
                       self._leads.copy(), True)

    def solve(self, schur):
        """Scattering data for the device Schur complement ``schur`` (2w, 2w)."""
        return self.offset - self.projection @ solve_contact(
            schur - self.correction, self.rhs)


def wire_contacts(width, energy=0.37, *, reuse=True):
    return WireContacts(width, energy, reuse=reuse)
