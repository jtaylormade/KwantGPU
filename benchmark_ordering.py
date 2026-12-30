"""Compare single-stream cuDSS orderings against the stock pipeline sweep."""
import argparse
import json
from time import perf_counter

import numpy as np

from affine import AffinePlan
from benchmark_pipeline import device
from cuda_lane import prepare_status


def compare(reference):
    with np.load(reference) as ref:
        np.testing.assert_array_equal(ref["width"], 256)
        gates, bonds = ref["gates"], ref["bonds"]
        matrices, transmissions = ref["matrices"], ref["transmissions"]
    n = len(gates)
    if n < 6 or transmissions.shape != (n,):
        raise ValueError("Expected at least six stock sweep points and their transmissions")
    np.testing.assert_array_equal(gates, np.linspace(-0.04, 0.04, n))
    np.testing.assert_allclose(bonds, 0.08 * np.cos(np.linspace(0., 2 * np.pi, n)),
                               atol=1e-15, rtol=0)
    # Warm up at the midpoint, then measure six points including both endpoints.
    indices = [n // 2, *np.linspace(0, n - 1, 6).round().astype(int).tolist()]
    sweep = [dict(gate=gates[i], bond=bonds[i]) for i in indices]
    system = device(256).precalculate(0.37, what="modes")
    plan = AffinePlan(system, 0.37, params={"gate": 0., "bond": 0.},
                      names=("gate", "bond"), kernel="numpy")
    lhs, rhs, keep, smatrix = plan.assemble(sweep[0])
    half = int(smatrix.num_propagating(0))
    modes = 2 * half
    if (not half or smatrix.num_propagating(1) != half or len(keep) != modes
            or rhs.shape != (lhs.shape[0], modes) or matrices.shape != (n, modes, modes)):
        raise ValueError("Expected two equal open leads and matching full S matrices")

    import cupy as cp
    from cupyx.scipy.sparse import csr_matrix
    from nvmath.bindings import cudss
    from nvmath.sparse.advanced import DirectSolver

    prepare_status()
    stream = cp.cuda.get_current_stream()
    a, rows = csr_matrix(lhs), cp.asarray(keep)
    b = cp.zeros(rhs.shape, dtype=cp.complex128, order="F")
    coo = rhs.tocoo()
    b[cp.asarray(coo.row), cp.asarray(coo.col)] = cp.asarray(coo.data)
    variants = [
        ("default", modes, {}),
        *((f"nd_{level}", modes, dict(nd_min_levels=level)) for level in (8, 9, 11)),
        ("no_superpanels", modes, dict(use_superpanels=False)),
        ("amd", modes, dict(reordering_algorithm=cudss.ReorderingAlg.AMD)),
        ("first_lead", half, {}),
    ]
    results = {}
    for name, nrhs, settings in variants:
        a.data.set(lhs.data)
        timings, amplitudes = [], []
        with DirectSolver(a, b[:, :nrhs], options={"blocking": True}) as solver:
            for key, value in settings.items():
                setattr(solver.plan_config, key, value)
            stream.synchronize()
            start = perf_counter()
            solver.plan()
            analysis = perf_counter() - start
            for params in sweep:
                start = perf_counter()
                matrix = plan.assemble(params)[0]
                assembled = perf_counter()
                a.data.set(matrix.data)
                stream.synchronize()
                uploaded = perf_counter()
                info = solver.factorize()
                status = info.info
                if status:
                    raise ArithmeticError(f"{name}: cuDSS factorization info = {status}")
                factored = perf_counter()
                x = solver.solve()
                solved = perf_counter()
                amplitudes.append(cp.asnumpy(x[rows, :]))
                del x
                end = perf_counter()
                timings.append(dict(assembly=assembled-start, upload=uploaded-assembled,
                                    factor=factored-uploaded, solve=solved-factored,
                                    return_rows=end-solved, wall=end-start))
            lu_nnz = int(info.lu_nnz)

        s = np.stack(amplitudes)
        t = np.sum(abs(s[:, half:, :half])**2, axis=(1, 2))
        expected = matrices[indices, :, :nrhs]
        valid = (np.allclose(s, expected, atol=1e-8, rtol=0)
                 and np.allclose(t, transmissions[indices], atol=1e-8, rtol=0))
        if not valid and name == "default":
            raise ArithmeticError("Default cuDSS result disagrees with stock Kwant")
        warmup = timings.pop(0)
        results[name] = dict(valid=bool(valid), nrhs=nrhs, analysis_s=analysis, lu_nnz=lu_nnz,
                             max_error_s=float(abs(s - expected).max()),
                             max_error_t=float(abs(t - transmissions[indices]).max()),
                             median_s={k: float(np.median([p[k] for p in timings]))
                                       for k in warmup},
                             warmup_s=warmup, timings_s=timings)
    return dict(width=256, energy=0.37, modes=modes, warmup_index=indices[0],
                indices=indices[1:], variants=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="pipeline-reference.npz")
    print(json.dumps(compare(parser.parse_args().reference), indent=2, allow_nan=False))
