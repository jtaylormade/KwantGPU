"""Selective second ordering for Hermitian FP64 tree reductions."""
from time import perf_counter

import kwant
import numpy as np

from . import cudss_batch, routing


def _alternate(plan):
    """Share the already traced Hamiltonian, changing both cuts and leaf size."""
    from .quadtree import QuadTreePlan, _build_tree

    xyz = plan.positions
    if len(plan.system.sites[0].pos) == 3:
        xyz = np.asarray([site.pos for site in plan.system.sites])

    def partition(ids):
        coords = xyz[ids]
        axis = np.ptp(coords, axis=0).argmax()
        order = np.argsort(coords[:, axis], kind="stable")
        lines = np.flatnonzero(np.diff(coords[order, axis])) + 1
        # Offset the median by a grid line. Keep the split balanced when
        # coordinates are irregular or only two distinct lines remain.
        k = len(ids) // 2
        if len(lines):
            near = np.argmin(abs(2 * lines - len(ids)))
            k = lines[near]
            if near and 3 * lines[near-1] >= len(ids):
                k = lines[near-1]
        return ids[order[:k]], ids[order[k:]]

    def build(*args):
        return _build_tree(*args, partition=partition)

    leaf = min(2 * plan.leaf_max, 96)
    if plan.max_depth == 0:
        leaf = max(1, plan.n_orbitals // 2)
    return QuadTreePlan(
        plan.basis_csr, plan.positions, plan.norb, plan.interfaces,
        leaf_max=leaf, contact_order=plan.contact_order, system=plan.system,
        reference=plan.reference, sectors=plan.sectors, lead_names=plan.lead_names,
        device_names=plan.device_names, program=plan.program, hermitian=True,
        check_hermiticity=plan.check, _tree_builder=build)


def _valid(values, cp):
    from .surface import _sector_unitarity_bad
    return cp.isfinite(values).all(axis=(-2, -1)) & ~_sector_unitarity_bad(values, cp, 1.e-9)


def _cached_alternate(plan, stats):
    if plan._retry_plan is None:
        start = perf_counter()
        plan._retry_plan = _alternate(plan)
        stats["retry_build_s"] += perf_counter() - start
    return plan._retry_plan


def surface_blocks(plan, es, coeff, sigma, sizes, stats):
    """Retry failed surface amplitudes without changing the channel basis."""
    import cupy as cp
    from .surface_scattering import scattering_blocks

    result = [None] * len(es)
    stats.update(tree_retries=0, retry_build_s=0.)
    pending = np.arange(len(es))
    for attempt in range(2):
        tree = plan
        if attempt:
            stats["tree_retries"] = len(pending)
            tree = _cached_alternate(plan, stats)
            if not np.array_equal(tree.contact_order, plan.contact_order):
                raise ArithmeticError("Alternate tree changes the surface contact order. "
                                      "Call Scan directly for Kwant modes.")
        ends, growth, pivots = tree.reduce_hamiltonians(
            es[pending], coeffs=coeff[pending], xp=cp, return_health=True)
        good = (cp.isfinite(growth) & cp.isfinite(pivots)
                & (growth <= routing.GROWTH_LIMIT) & (pivots >= routing.PIVOT_LIMIT)
                & cp.isfinite(ends).all(axis=(1, 2)))
        keep = np.flatnonzero(good.get())
        if len(keep):
            rows = pending[keep]
            blocks = ends if len(keep) == len(pending) else ends[cp.asarray(keep)]
            sig = sigma if len(rows) == len(es) else sigma[cp.asarray(rows)]
            values = scattering_blocks(blocks, sig, sizes, cp)
            for i, (data, counts) in zip(rows, values):
                # Every incoming channel must carry one unit of current.
                current = np.sum(np.abs(data)**2, axis=0)
                if np.all(np.abs(current - 1.) <= 1.e-9):
                    result[i] = data, counts
        pending = np.array([i for i in pending if result[i] is None], dtype=np.intp)
        if not len(pending):
            return result
    # Keep already verified matrices. The caller still has the original
    # physical parameters needed for a full solve in the same basis.
    return result


def repeat(plan, energies, points, sigma, sizes, chunk_bytes, stats, *,
           shifts=None, mode=None, sites=None, term=None, norb_site=None):
    """Solve only the rejected rows. A batch of shifts shares a single point."""
    import cupy as cp
    from .surface import transmissions

    count = len(energies) if shifts is None else len(shifts)
    stats["tree_retries"] = stats.get("tree_retries", 0) + count
    stats.setdefault("retry_build_s", 0.)
    stats.setdefault("cudss_retries", 0)
    stats.setdefault("stock_retries", 0)
    recoverable = (ArithmeticError, ValueError, NotImplementedError, ImportError,
                   np.linalg.LinAlgError, MemoryError, cp.cuda.memory.OutOfMemoryError)
    pending = np.arange(count)
    result = cp.empty((count, len(sizes), len(sizes)), cp.float64)
    try:
        alt = _cached_alternate(plan, stats)
        coeffs = alt._coeffs_for_points(points)
        mapping = None
        if shifts is not None:
            coeffs = np.broadcast_to(coeffs, (count, alt.n_basis))
            mapping = alt._delta_map(cp, np.complex128, mode, sites, term, norb_site)
        real = (alt.real_basis and not coeffs.imag.any() and
                (shifts is None or (shifts.dtype.kind != "c" and mapping[2] is None)))
        ends, growth, pivots = alt.reduce_hamiltonians(
            energies, coeffs=coeffs, deltas=shifts, delta_map=mapping, xp=cp,
            chunk_bytes=chunk_bytes, return_health=True, _real=real)
        good = (growth <= routing.GROWTH_LIMIT) & (pivots >= routing.PIVOT_LIMIT)
        # Do not let a failed LU poison the contact solve for the other rows.
        keep = cp.flatnonzero(good)
        if len(keep):
            sig = sigma if len(sigma) == 1 else sigma[keep]
            values = transmissions(ends[keep], sig, sizes, cp)
            result[keep] = values
            good[keep] = _valid(values, cp)
        pending = np.flatnonzero(~good.get())
    except recoverable:
        pass

    if len(pending) and cudss_batch.cudss_available():
        stats["cudss_retries"] += len(pending)
        try:
            ids = cp.asarray(pending)
            if shifts is None:
                es = np.asarray(energies)[pending]
                params = [points[i] for i in pending]
                delta = None
            else:
                es, params, delta = energies, points, shifts[ids]
            values, counters = cudss_batch.batch_devices_cudss(
                plan.system, es, params, onsite_deltas=delta, sites=sites,
                matrix_term=term, chunk_bytes=chunk_bytes,
                cache=plan._retry_solvers, point_cache=plan._retry_points)
            for key in ("stock_retries", "residual_retries", "unitarity_retries",
                        "stock_unitarity_failures", "flux_checks", "flux_passes"):
                stats[key] = stats.get(key, 0) + counters.get(key, 0)
            values = cp.asarray(values).reshape(len(pending), len(sizes), len(sizes))
            result[ids] = values
            pending = pending[~_valid(values, cp).get()]
        except recoverable:
            pass

    stats["stock_retries"] += len(pending)
    for i in pending:
        m = i if shifts is None else 0
        ref = plan._perturbed_stock_system(
            None if shifts is None else shifts[i].get(), mode, sites, term,
            norb_site, points[m])
        sm = kwant.smatrix(ref, float(energies[m]), params=points[m],
                           check_hermiticity=plan.check)
        result[i] = cp.asarray(cudss_batch.transmissions_from_smatrix(sm))
    return result
