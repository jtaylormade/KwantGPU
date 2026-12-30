"""A synthetic matrix with enough fill-in to exercise cuBLASXt in MUMPS."""
import json

import numpy as np
import scipy.sparse as sp

from solvers import TransportSolver

n = 4608
a = sp.random(n, n, density=0.01, random_state=42, format="csr", dtype=np.complex128)
a += 100 * sp.eye(n, format="csr")
b = np.ones((n, 1), dtype=np.complex128)
solver = TransportSolver("mumps-gpu")
x = solver._solve_linear_sys(solver._factorized(a), sp.csc_matrix(b), slice(None))
residual = np.linalg.norm(a @ x - b) / np.linalg.norm(b)
print(json.dumps(dict(relative_residual=residual, **solver.stats)))
if residual > 1e-10 or solver.stats["offloaded_flops"] <= 0:
    raise RuntimeError("No accurate GPU-offloaded factorization detected")
