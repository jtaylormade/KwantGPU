"""CPU tests for the smooth gate-defined square-lattice QPC model."""
import ast
from pathlib import Path

import numpy as np
import pytest
from kwant.solvers import mumps
from scipy import sparse
from scipy.sparse.linalg import splu

import qpc
from reuse import ReusingSolver
from wire_contacts import wire_contacts
from wire_grid import WireGrid, benchmark_grid
from wire_split import SplitJoin


def _full_schur(grid, gate, bond):
    """Exact end-contact Schur complement on CPU using sparse LU."""
    mat = grid.matrix(gate, bond).tocsc()
    n = mat.shape[0]
    w = grid.width
    keep = np.r_[np.arange(w), np.arange(n - w, n)]
    inside = np.arange(w, n - w)
    lu = splu(mat[inside, :][:, inside])
    rhs = mat[inside, :][:, keep].toarray()
    sol = lu.solve(rhs)
    return mat[keep, :][:, keep].toarray() - mat[keep, :][:, inside].toarray() @ sol


def _split_schur(grid, gate):
    """Exact split-halves real Schur complement on CPU using sparse LU."""
    mat = grid.matrix(gate, 0.0).tocsc()
    w = grid.width
    mid = grid.length // 2
    n = mat.shape[0]
    left = mat[: mid * w, : mid * w].real
    right = mat[mid * w :, mid * w :].real
    out = np.zeros((4 * w, 4 * w), dtype=np.float64)
    for half, offset in ((left, 0), (right, 2 * w)):
        m = half.shape[0]
        keep = np.r_[np.arange(w), np.arange(m - w, m)]
        inside = np.arange(w, m - w)
        lu = splu(half[inside, :][:, inside])
        sol = lu.solve(half[inside, :][:, keep].toarray())
        block = half[keep, :][:, keep].toarray() - half[keep, :][:, inside].toarray() @ sol
        out[offset : offset + 2 * w, offset : offset + 2 * w] = block
    return out


def test_geometry_symmetry_determinism_and_leads():
    base1, env1, prof1 = qpc.qpc_arrays(64)
    base2, env2, prof2 = qpc.qpc_arrays(64)
    np.testing.assert_array_equal(base1, base2)
    np.testing.assert_array_equal(env1, env2)
    np.testing.assert_array_equal(prof1, prof2)

    assert base1.shape == env1.shape == (128, 64)
    assert prof1.shape == (64,)
    np.testing.assert_array_equal(prof1, benchmark_grid(64).profile)

    # Exact reflection symmetry in x and y (no randomness).
    np.testing.assert_allclose(base1, base1[::-1, :], atol=1e-15, rtol=0)
    np.testing.assert_allclose(base1, base1[:, ::-1], atol=1e-15, rtol=0)
    np.testing.assert_allclose(env1, env1[::-1, :], atol=1e-15, rtol=0)
    np.testing.assert_allclose(env1, env1[:, ::-1], atol=1e-15, rtol=0)

    # Clean lead boundary matching at both contacts.
    np.testing.assert_array_equal(base1[0, :], np.full(64, 4.0))
    np.testing.assert_array_equal(base1[-1, :], np.full(64, 4.0))
    np.testing.assert_array_equal(env1[0, :], np.zeros(64))
    np.testing.assert_array_equal(env1[-1, :], np.zeros(64))

    # Smooth repulsive walls forming a narrow throat with a tunable saddle.
    assert np.all(base1 >= 4.0)
    assert np.all(env1 >= 0.0)
    mid = base1.shape[0] // 2
    assert base1[mid, 0] - 4.0 > 0.6
    assert base1[mid, -1] - 4.0 > 0.6
    assert 0.0 < base1[mid, 32] - 4.0 < 0.2
    assert env1[mid, 32] > 0.5


@pytest.mark.parametrize("width", [8, 24, 64])
def test_hamiltonian_matches_kwant_at_gate_and_bond_values(width):
    energy = 0.37
    grid = qpc.qpc_grid(width, energy=energy)
    syst = qpc.qpc_system(width)
    assert isinstance(grid, WireGrid)
    assert grid.width == width
    assert grid.length == 2 * width
    assert grid.energy == energy

    n_sites = grid.length * grid.width
    eye = sparse.eye(n_sites, dtype=np.complex128, format="csr")
    expected_tags = [(x, y) for x in range(grid.length) for y in range(grid.width)]
    assert [tuple(s.tag) for s in syst.sites] == expected_tags

    for gate, bond in [
        (0.0, 0.0),
        (0.22, 0.0),
        (0.0, 0.08),
        (-0.04, -0.06),
        (0.45, 0.12),
    ]:
        mat = grid.matrix(gate, bond)
        assert mat.has_canonical_format
        h_kwant = syst.hamiltonian_submatrix(
            params={"gate": gate, "bond": bond}, sparse=True
        ).tocsr()
        diff = mat - (h_kwant - energy * eye)
        assert abs(diff.data).max(initial=0.0) < 1e-14
        herm = mat - mat.conj().T
        assert abs(herm.data).max(initial=0.0) < 1e-15


def test_device_block_matches_kwant_mode_matching_lhs():
    width, energy = 12, 0.37
    grid = qpc.qpc_grid(width, energy=energy)
    syst = qpc.qpc_system(width)
    solver = ReusingSolver()
    for gate, bond in [(0.0, 0.0), (0.18, -0.07), (0.4, 0.05)]:
        eq, _ = solver._make_linear_sys(
            syst, [0, 1], energy, params={"gate": gate, "bond": bond}
        )
        dev_lhs = eq.lhs.tocsr()[: eq.num_orb, : eq.num_orb]
        diff = grid.matrix(gate, bond) - dev_lhs
        assert abs(diff.data).max(initial=0.0) < 1e-14


def test_cpu_schur_and_split_join_match_mumps():
    width, energy = 16, 0.37
    grid = qpc.qpc_grid(width, energy=energy)
    syst = qpc.qpc_system(width).precalculate(energy, what="modes")
    contacts = wire_contacts(width, energy)

    for gate, bond in [(0.05, 0.0), (0.25, 0.0), (0.25, 0.09), (0.45, -0.06)]:
        ref = mumps.smatrix(syst, energy, params={"gate": gate, "bond": bond})

        s_full = contacts.solve(_full_schur(grid, gate, bond))
        np.testing.assert_allclose(s_full, ref.data, atol=1e-10, rtol=0)

        join = SplitJoin(contacts, _split_schur(grid, gate))
        s_split = join.solve(-1.0 + bond * grid.profile)
        np.testing.assert_allclose(s_split, ref.data, atol=1e-10, rtol=0)


def test_qpc_points_and_quantized_steps_mumps_width64():
    points = qpc.qpc_points(64)
    assert len(points) == 17
    gates = [g for g, _ in points]
    bonds = [b for _, b in points]
    assert all(b == 0.0 for b in bonds)
    assert all(a < b for a, b in zip(gates, gates[1:]))

    syst = qpc.qpc_system(64).precalculate(0.37, what="modes")
    # Independent Kwant mumps.smatrix check at representative plateau, transition,
    # and pinch-off points covering 4 -> 3 -> 2 -> 1 -> 0.
    sample_indices = (0, 4, 7, 10, 12, 16)
    transmissions = []
    for idx in sample_indices:
        gate, bond = points[idx]
        smat = mumps.smatrix(syst, 0.37, params={"gate": gate, "bond": bond})
        assert smat.num_propagating(0) == 12
        unity = abs(smat.data.conj().T @ smat.data - np.eye(len(smat.data))).max()
        assert unity < 1e-10
        transmissions.append(smat.transmission(1, 0))

    t4, t3, t2, t1, t_step, t_pinch = transmissions
    assert abs(t4 - 4.0) < 0.02
    assert abs(t3 - 3.0) < 0.02
    assert abs(t2 - 2.0) < 0.02
    assert abs(t1 - 1.0) < 0.03
    assert 0.1 < t_step < 0.9
    assert t_pinch < 1e-4
    assert all(a > b for a, b in zip(transmissions, transmissions[1:]))


def test_closed_conductance_pinch_off_and_closed_leads():
    # 1. Deep electrostatic pinch-off at E = 0.37 on width 32.
    syst32 = qpc.qpc_system(32).precalculate(0.37, what="modes")
    pts32 = qpc.qpc_points(32)
    t_open = mumps.smatrix(
        syst32, 0.37, params={"gate": pts32[0][0], "bond": 0.0}
    ).transmission(1, 0)
    t_pinch = mumps.smatrix(
        syst32, 0.37, params={"gate": pts32[-1][0], "bond": 0.0}
    ).transmission(1, 0)
    t_deep = mumps.smatrix(
        syst32, 0.37, params={"gate": 0.8, "bond": 0.0}
    ).transmission(1, 0)
    assert abs(t_open - 2.0) < 0.05
    assert t_pinch < 1e-4
    assert t_deep < 1e-7

    # 2. Closed leads below band bottom (E < 0): zero propagating modes.
    energy_closed = -0.5
    grid = qpc.qpc_grid(12, energy=energy_closed)
    syst = qpc.qpc_system(12)
    smat = mumps.smatrix(syst, energy_closed, params={"gate": 0.2, "bond": 0.0})
    assert smat.num_propagating(0) == 0
    assert smat.data.shape == (0, 0)
    assert smat.transmission(1, 0) == 0.0

    contacts = wire_contacts(12, energy_closed)
    s_full = contacts.solve(_full_schur(grid, 0.2, 0.0))
    assert s_full.shape == (0, 0)
    assert contacts.smatrix(s_full).transmission(1, 0) == 0.0


def test_generic_parameters_and_validation():
    grid = qpc.qpc_grid(20, energy=0.45, length=36, split_voltage=0.7, throat_gap=0.5)
    assert grid.width == 20
    assert grid.length == 36
    assert grid.energy == 0.45

    pts = qpc.qpc_points(20, energy=0.45, points=9, steps=2, length=36)
    assert len(pts) == 9
    assert all(b == 0.0 for _, b in pts)
    assert all(pts[i][0] < pts[i + 1][0] for i in range(len(pts) - 1))

    for bad_width in (0, 1, -4, 64.0, True):
        with pytest.raises(ValueError):
            qpc.qpc_grid(bad_width)
    with pytest.raises(ValueError):
        qpc.qpc_grid(16, length=2)
    with pytest.raises(ValueError):
        qpc.qpc_grid(16, energy=np.nan)
    with pytest.raises(ValueError):
        qpc.qpc_grid(16, split_voltage=-0.1)
    with pytest.raises(ValueError):
        qpc.qpc_grid(16, throat_gap=0.0)
    with pytest.raises(ValueError):
        qpc.qpc_grid(16, taper_start=1.0)
    with pytest.raises(ValueError):
        qpc.qpc_points(16, points=1)
    with pytest.raises(ValueError):
        qpc.qpc_points(16, steps=0)


def test_qpc_avoids_eager_kwant_or_benchmark_pipeline_imports():
    tree = ast.parse(Path("qpc.py").read_text())
    top_level = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level.add(node.module.split(".")[0])
    assert "kwant" not in top_level
    assert "benchmark" not in top_level
    assert "benchmark_pipeline" not in top_level
