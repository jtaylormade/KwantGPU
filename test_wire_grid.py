"""Tests for wire_grid.WireGrid and benchmark_grid against Kwant."""
import ast
from pathlib import Path

import kwant
import numpy as np
import pytest
from scipy import sparse

from benchmark_pipeline import device as benchmark_device
from reuse import ReusingSolver
from wire_grid import WireGrid, benchmark_grid


def _kwant_rectangular(base, envelope, bond_profile):
    length, width = base.shape
    lat = kwant.lattice.square(norbs=1)
    builder = kwant.Builder()

    def onsite(site, gate):
        x, y = site.tag
        return base[x, y] + gate * envelope[x, y]

    def barrier(a, b, bond):
        return -1 + bond * bond_profile[a.tag[1]]

    for x in range(length):
        for y in range(width):
            builder[lat(x, y)] = onsite
    builder[lat.neighbors()] = -1
    mid = length // 2
    for y in range(width):
        builder[lat(mid - 1, y), lat(mid, y)] = barrier
    return builder.finalized()


def _assert_canonical_csr(mat, n_sites, expected_nnz):
    assert sparse.isspmatrix_csr(mat)
    assert mat.dtype == np.complex128
    assert mat.shape == (n_sites, n_sites)
    assert mat.has_canonical_format
    assert mat.has_sorted_indices
    assert mat.nnz == expected_nnz
    assert len(mat.data) == expected_nnz
    for row in range(n_sites):
        cols = mat.indices[mat.indptr[row]:mat.indptr[row + 1]]
        assert np.all(cols[:-1] < cols[1:])


def _assert_slots_and_attrs(grid, base, envelope, bond_profile, energy):
    length, width = base.shape
    n_sites = length * width
    expected_nnz = 5 * n_sites - 2 * length - 2 * width
    assert grid.length == length
    assert grid.width == width
    assert isinstance(grid.length, int) and isinstance(grid.width, int)

    _assert_canonical_csr(grid.base, n_sites, expected_nnz)
    assert grid.envelope.dtype == np.float64
    assert grid.envelope.flags.c_contiguous
    assert grid.envelope.shape == (n_sites,)
    np.testing.assert_array_equal(grid.envelope, np.ascontiguousarray(envelope, dtype=np.float64).ravel())

    assert grid.profile.dtype == np.complex128
    assert grid.profile.flags.c_contiguous
    assert grid.profile.shape == (width,)
    np.testing.assert_array_equal(grid.profile, np.asarray(bond_profile, dtype=np.complex128))

    indptr = grid.base.indptr
    indices = grid.base.indices

    # Diagonal slots
    assert grid.diagonal.ndim == 1
    assert grid.diagonal.dtype.kind == "i"
    assert grid.diagonal.shape == (n_sites,)
    assert np.all(grid.diagonal >= indptr[:-1])
    assert np.all(grid.diagonal < indptr[1:])
    np.testing.assert_array_equal(indices[grid.diagonal], np.arange(n_sites))
    np.testing.assert_allclose(
        grid.base.data[grid.diagonal],
        np.ascontiguousarray(base, dtype=np.float64).ravel() - energy,
        atol=1e-15,
        rtol=0,
    )

    # Central bond forward/reverse slots in y = 0 .. width - 1 order
    mid = length // 2
    y = np.arange(width)
    left_rows = (mid - 1) * width + y
    right_rows = mid * width + y

    assert grid.forward.ndim == 1 and grid.forward.dtype.kind == "i"
    assert grid.reverse.ndim == 1 and grid.reverse.dtype.kind == "i"
    assert grid.forward.shape == (width,)
    assert grid.reverse.shape == (width,)

    assert np.all(grid.forward >= indptr[left_rows])
    assert np.all(grid.forward < indptr[left_rows + 1])
    np.testing.assert_array_equal(indices[grid.forward], right_rows)

    assert np.all(grid.reverse >= indptr[right_rows])
    assert np.all(grid.reverse < indptr[right_rows + 1])
    np.testing.assert_array_equal(indices[grid.reverse], left_rows)

    np.testing.assert_array_equal(grid.base.data[grid.forward], np.full(width, -1.0 + 0j))
    np.testing.assert_array_equal(grid.base.data[grid.reverse], np.full(width, -1.0 + 0j))


@pytest.mark.parametrize("width", [1, 2, 3, 4, 6, 8])
@pytest.mark.parametrize("energy", [0.37, 0.0, 4.0])
def test_benchmark_grid_matches_kwant(width, energy):
    grid = benchmark_grid(width, energy=energy)
    syst = benchmark_device(width)

    n_sites = 2 * width * width
    expected_nnz = 5 * n_sites - 2 * (2 * width) - 2 * width
    _assert_canonical_csr(grid.base, n_sites, expected_nnz)
    assert grid.length == 2 * width
    assert grid.width == width

    # Verify site order matches Kwant (x-major, y-fast)
    expected_tags = [(x, y) for x in range(2 * width) for y in range(width)]
    assert [tuple(s.tag) for s in syst.sites] == expected_tags

    for gate, bond in [(0.0, 0.0), (0.04, 0.0), (0.0, 0.08), (-0.035, -0.075), (0.25, 0.4)]:
        mat = grid.matrix(gate, bond)
        _assert_canonical_csr(mat, n_sites, expected_nnz)
        h_kwant = syst.hamiltonian_submatrix(params={"gate": gate, "bond": bond}, sparse=True).toarray()
        expected = h_kwant - energy * np.eye(n_sites)
        np.testing.assert_allclose(mat.toarray(), expected, atol=1e-14, rtol=0)
        # Hermitian check
        np.testing.assert_allclose(mat.toarray(), mat.toarray().conj().T, atol=1e-15, rtol=0)
        # Manual slot reconstruction must agree exactly with matrix()
        manual = grid.base.data.copy()
        manual[grid.diagonal] += gate * grid.envelope
        manual[grid.forward] += bond * grid.profile
        manual[grid.reverse] += bond * grid.profile.conj()
        np.testing.assert_allclose(mat.data, manual, atol=1e-15, rtol=0)

    # Also verify device block of Kwant mode-matching LHS agrees at zero and nonzero params
    solver = ReusingSolver()
    for gate, bond in [(0.0, 0.0), (-0.02, 0.06)]:
        eq, _ = solver._make_linear_sys(
            syst, [0, 1], energy, params={"gate": gate, "bond": bond}
        )
        dev_lhs = eq.lhs.tocsr()[:eq.num_orb, :eq.num_orb].toarray()
        np.testing.assert_allclose(grid.matrix(gate, bond).toarray(), dev_lhs, atol=1e-14, rtol=0)


@pytest.mark.parametrize(
    "length, width",
    [(2, 1), (5, 1), (2, 2), (2, 5), (3, 4), (4, 3), (5, 4), (6, 6)],
)
def test_rectangular_grid_matches_kwant(length, width):
    rng = np.random.default_rng(100 * length + width)
    base = rng.uniform(-2.0, 5.0, size=(length, width))
    envelope = rng.uniform(-1.5, 1.5, size=(length, width))
    bond_profile = rng.uniform(-1.0, 1.0, size=width) + 1j * rng.uniform(0.2, 1.2, size=width)
    energy = 0.73

    grid = WireGrid(base, envelope, bond_profile, energy=energy)
    _assert_slots_and_attrs(grid, base, envelope, bond_profile, energy)

    syst = _kwant_rectangular(base, envelope, bond_profile)
    n_sites = length * width
    expected_nnz = 5 * n_sites - 2 * length - 2 * width

    for gate, bond in [(0.0, 0.0), (0.3, -0.7), (-1.2, 0.45)]:
        mat = grid.matrix(gate, bond)
        _assert_canonical_csr(mat, n_sites, expected_nnz)
        h_kwant = syst.hamiltonian_submatrix(params={"gate": gate, "bond": bond}, sparse=True).toarray()
        expected = h_kwant - energy * np.eye(n_sites)
        np.testing.assert_allclose(mat.toarray(), expected, atol=1e-14, rtol=0)

        # Verify imaginary parts exist on central bond and are conjugates in reverse
        if bond != 0.0:
            fwd_vals = mat.data[grid.forward]
            rev_vals = mat.data[grid.reverse]
            assert np.all(np.abs(fwd_vals.imag) > 0)
            np.testing.assert_allclose(fwd_vals, -1.0 + bond * bond_profile, atol=1e-15, rtol=0)
            np.testing.assert_allclose(rev_vals, fwd_vals.conj(), atol=1e-15, rtol=0)


def test_explicit_zeros_on_diagonal_and_bonds():
    length, width = 4, 3
    energy = 2.5
    # All diagonals are exactly zero at gate=0
    base = np.full((length, width), energy, dtype=np.float64)
    envelope = np.ones((length, width), dtype=np.float64)
    # Mix of purely real (cancels -1 at bond=1), purely imaginary, and general complex
    bond_profile = np.array([1.0 + 0.0j, 0.0 + 0.75j, 1.0 - 0.5j], dtype=np.complex128)

    grid = WireGrid(base, envelope, bond_profile, energy=energy)
    n_sites = length * width
    expected_nnz = 5 * n_sites - 2 * length - 2 * width
    _assert_slots_and_attrs(grid, base, envelope, bond_profile, energy)

    # All diagonals explicitly stored as zero in base
    np.testing.assert_array_equal(grid.base.data[grid.diagonal], np.zeros(n_sites, dtype=np.complex128))
    assert grid.base.nnz == expected_nnz
    assert grid.base.count_nonzero() == expected_nnz - n_sites

    # At bond=1.0, y=0 central bond becomes exactly 0.0 + 0.0j and stays explicitly stored
    mat_zero_bond = grid.matrix(gate=0.0, bond=1.0)
    _assert_canonical_csr(mat_zero_bond, n_sites, expected_nnz)
    assert mat_zero_bond.data[grid.forward[0]] == 0.0 + 0.0j
    assert mat_zero_bond.data[grid.reverse[0]] == 0.0 + 0.0j
    assert mat_zero_bond.data[grid.forward[1]] == -1.0 + 0.75j
    assert mat_zero_bond.data[grid.reverse[1]] == -1.0 - 0.75j
    assert mat_zero_bond.data[grid.forward[2]] == 0.0 - 0.5j
    assert mat_zero_bond.data[grid.reverse[2]] == 0.0 + 0.5j

    # Compare against Kwant even when entries cancel to zero
    syst = _kwant_rectangular(base, envelope, bond_profile)
    for gate, bond in [(0.0, 0.0), (0.0, 1.0), (-1.0, 1.0)]:
        h_kwant = syst.hamiltonian_submatrix(params={"gate": gate, "bond": bond}, sparse=True).toarray()
        expected = h_kwant - energy * np.eye(n_sites)
        np.testing.assert_allclose(grid.matrix(gate, bond).toarray(), expected, atol=1e-14, rtol=0)

    # Diagonal cancels to zero only at nonzero gate
    base2 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float64)
    env2 = np.ones((3, 3), dtype=np.float64)
    grid2 = WireGrid(base2, env2, bond_profile, energy=0.0)
    mat_cancel = grid2.matrix(gate=-5.0, bond=0.5)
    _assert_canonical_csr(mat_cancel, 9, 5 * 9 - 6 - 6)
    assert mat_cancel.data[grid2.diagonal[4]] == 0.0 + 0.0j


def test_no_wraparound_and_noncontiguous_inputs():
    base_f = np.asfortranarray(np.arange(1, 13, dtype=np.int64).reshape(4, 3))
    env_f = np.asfortranarray(np.linspace(-1.0, 1.0, 12).reshape(4, 3))
    prof = np.array([0.5j, -0.25j, 1.0 + 0.3j])

    grid = WireGrid(base_f, env_f, prof, energy=0.5)
    base_orig = base_f.copy()
    env_orig = env_f.copy()
    prof_orig = prof.copy()

    # Mutating caller inputs must not alter WireGrid
    base_f[:] = 999
    env_f[:] = 999
    prof[:] = 999

    _assert_slots_and_attrs(grid, base_orig, env_orig, prof_orig, 0.5)
    dense = grid.base.toarray()
    # No periodic wrap in x or y
    assert dense[0, 3 * 3] == 0.0       # (0, 0) to (3, 0)
    assert dense[3 * 3, 0] == 0.0       # (3, 0) to (0, 0)
    assert dense[0, 2] == 0.0           # (0, 0) to (0, 2)
    assert dense[2, 0] == 0.0           # (0, 2) to (0, 0)
    assert dense[2, 3] == 0.0           # (0, 2) to (1, 0) — no row wrap!
    assert dense[3, 2] == 0.0           # (1, 0) to (0, 2)


def test_matrix_independence_and_immutability():
    grid = benchmark_grid(4)
    m0 = grid.matrix(0.0, 0.0)
    m1 = grid.matrix(0.1, 0.2)
    m2 = grid.matrix(-0.3, 0.4)

    assert not grid.base.data.flags.writeable
    assert not grid.base.indices.flags.writeable
    assert not grid.base.indptr.flags.writeable
    assert not grid.diagonal.flags.writeable
    assert not grid.forward.flags.writeable
    assert not grid.reverse.flags.writeable
    assert not grid.profile.flags.writeable
    assert not grid.envelope.flags.writeable

    assert m0.data.flags.writeable
    assert not np.shares_memory(m0.data, grid.base.data)
    assert not np.shares_memory(m1.data, m2.data)
    assert not np.shares_memory(m1.data, grid.base.data)

    m1_snapshot = m1.data.copy()
    m2_snapshot = m2.data.copy()
    base_snapshot = grid.base.data.copy()

    m0.data[:] = -123.0 + 45.0j
    np.testing.assert_array_equal(grid.base.data, base_snapshot)
    np.testing.assert_array_equal(m1.data, m1_snapshot)
    np.testing.assert_array_equal(m2.data, m2_snapshot)


def test_validation_errors():
    ok_base = np.ones((4, 3))
    ok_env = np.ones((4, 3))
    ok_prof = np.ones(3, dtype=np.complex128)

    with pytest.raises(ValueError):
        WireGrid(np.ones((1, 3)), np.ones((1, 3)), ok_prof)
    with pytest.raises(ValueError):
        WireGrid(np.ones((4, 0)), np.ones((4, 0)), np.ones(0))
    with pytest.raises(ValueError):
        WireGrid(ok_base, np.ones((3, 4)), ok_prof)
    with pytest.raises(ValueError):
        WireGrid(ok_base + 1j, ok_env, ok_prof)
    with pytest.raises(ValueError):
        WireGrid(ok_base, ok_env + 1j, ok_prof)
    with pytest.raises(ValueError):
        WireGrid(ok_base, ok_env, np.ones(4))
    with pytest.raises(ValueError):
        WireGrid(ok_base, ok_env, ok_prof, energy=1j)
    with pytest.raises(ValueError):
        WireGrid(ok_base, ok_env, ok_prof, energy=np.nan)
    with pytest.raises(ValueError):
        WireGrid(ok_base, ok_env, np.array([1.0, np.nan, 1.0]))

    grid = WireGrid(ok_base, ok_env, ok_prof)
    for bad in (1j, np.nan, np.inf, True):
        with pytest.raises(ValueError):
            grid.matrix(bad, 0.0)
        with pytest.raises(ValueError):
            grid.matrix(0.0, bad)

    for bad_w in (0, -2, 2.5, True):
        with pytest.raises(ValueError):
            benchmark_grid(bad_w)


def test_wire_grid_does_not_import_benchmark_pipeline():
    tree = ast.parse(Path("wire_grid.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "benchmark_pipeline" not in imported
