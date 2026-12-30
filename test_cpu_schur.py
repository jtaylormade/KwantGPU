"""CPU-only regression checks. Run after bash build_cpu_schur.sh."""
import numpy as np
import pytest
from scipy import sparse

from cpu_schur import CpuSchur


class Wire:
    width = 3

    def matrix(self, gate, bond):
        w, n = self.width, 7 * self.width
        across = np.full(n - 1, -0.8 + 0.2j)
        across[w - 1::w] = 0
        along = np.full(n - w, -1 + 1j * bond)
        upper = sparse.diags([across, along], [1, w], shape=(n, n))
        diagonal = sparse.diags(4.0 + gate + np.arange(n) / n)
        return (upper + upper.conj().T + diagonal).tocsr()


@pytest.fixture
def partner():
    try:
        solver = CpuSchur(Wire())
    except OSError as exc:
        if "libcpu_schur.so: cannot open shared object file" in str(exc):
            pytest.skip("build the CPU bridge with bash build_cpu_schur.sh")
        raise
    with solver:
        yield solver


def test_repeated_schur(partner):
    results = []
    for gate, bond in [(0., 0.3), (-0.4, -0.1), (0.2, 0.)]:
        a = partner.grid.matrix(gate, bond).toarray()
        w = partner.width
        ends = np.r_[:w, len(a)-w:len(a)]
        interior = slice(w, -w)
        expected = a[np.ix_(ends, ends)] - a[ends, interior] @ np.linalg.solve(
            a[interior, interior], a[interior, ends])
        results.append((partner.schur(gate, bond), expected))
    # Check after teardown to catch aliased workspace or reused output.
    partner.close()
    for result, expected in results:
        assert result.dtype == np.complex128
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    with pytest.raises(RuntimeError, match="closed"):
        partner.schur(0., 0.)


def test_pattern_change(partner):
    partner.schur(0., 0.)
    a = partner.grid.matrix(0., 0.)
    a.indices[:2] = a.indices[1::-1]
    partner.grid.matrix = lambda gate, bond: a
    with pytest.raises(ValueError, match="pattern"):
        partner.schur(0., 0.)


def test_singular_interior(partner):
    a = sparse.eye(9, dtype=complex, format="csr")
    a.data[4] = 0
    partner.grid.matrix = lambda gate, bond: a
    with pytest.raises(ArithmeticError, match="INFOG"):
        partner.schur(0., 0.)


def test_no_interior(partner):
    a = partner.grid.matrix(0., 0.1)[:6, :6]
    partner.grid.matrix = lambda gate, bond: a
    np.testing.assert_array_equal(partner.schur(0., 0.1), a.toarray())
