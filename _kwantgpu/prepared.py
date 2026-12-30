"""Prepared FP64 transport at one energy and one set of parameters."""
import os

import numpy as np

from . import routing
from .wire_grid import _real


def _leaf_size(n_sites):
    value = os.environ.get("KWANTGPU_TREE_LEAF")
    if value is None:
        return 48 if n_sites >= 10000 else 24
    if value not in ("12", "16", "24", "32", "48", "64"):
        raise ValueError("KWANTGPU_TREE_LEAF must be 12, 16, 24, 32, 48 or 64")
    return int(value)


def _build(system, point, energy, method, orbital, budget, leaf_max):
    from .quadtree import QuadTreePlan
    from .replay_apf import _APF
    from .replay_fused import _FusedReplay, _PackedRealReplay
    from .replay_real import _RealReplay

    # No search over cuts or calibration solves on the first batch.
    build = None
    if len(system.sites[0].pos) == 3:
        from .graph_plan import _spatial
        from .quadtree import _build_tree
        xyz = np.asarray([s.pos for s in system.sites])

        def build(*args):
            return _build_tree(*args, partition=lambda ids: _spatial(ids, xyz))

    tree = QuadTreePlan.from_system(system, point, affine=False, _tree_builder=build,
                                   leaf_max=leaf_max)
    if not tree.hermitian or len(np.unique(tree.contact_order)) != tree.n_contacts:
        raise NotImplementedError("Need a Hermitian system with disjoint contacts")
    tree._orbital_shifts = orbital
    if method in ("real", "packed") and (orbital or np.any(tree.basis_csr[0].data.imag)):
        method = "fused"
    impl = dict(real=_RealReplay, packed=_PackedRealReplay, fused=_FusedReplay, apf=_APF)[method]
    engine = impl(tree, energy, 1, budget, capture=False)
    peak = tree._per_sample_bytes(float if method in ("real", "packed") else complex)
    if method == "apf":
        # The augmented fronts have a different scale from Hermitian Schur blocks.
        engine.growth_limit = 1.e5
        peak = 4 * max(level.base.nbytes for level in engine.levels)
    return method, engine, peak


def try_batch(scan, energy, point, delta, matrix, out, chunk_bytes):
    """Return None on unsupported input, leaving validation to the original route."""
    import cupy as cp
    from .surface import _sector_unitarity_bad

    entries = hasattr(scan.system, "_entry_map")
    if not entries and (not isinstance(delta, (np.ndarray, cp.ndarray)) or delta.ndim != 2
                        or delta.shape[1] != len(scan.system.sites) or delta.dtype.kind not in "iuf"):
        return None
    kind = routing.fixed_tree(scan.system, len(delta))
    if kind == "real" and delta.dtype.kind == "c":
        kind = "fused"
    if kind is None:
        return None
    if not np.isfinite(energy):
        return None
    if any(not hasattr(lead, "cell_size") for lead in scan.system.leads):
        return None
    try:
        if not scan._constants:
            point = {k: _real(k, v) for k, v in point.items()}
    except ValueError:
        return None
    names = set(scan.system.parameters).union(*(x.parameters for x in scan.system.leads))
    if point.keys() != names:
        return None
    diag = None
    if matrix is not None:
        matrix = np.asarray(matrix)
        if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
                or not np.isfinite(matrix).all() or matrix.imag.any()
                or not np.array_equal(matrix, np.diag(matrix.diagonal()))):
            return None
        diag = matrix.diagonal().real
    leaf_max = _leaf_size(len(scan.system.sites))
    tiles = not entries and os.environ.get("KWANTGPU_TREE_TILES") == "1"
    if kind == "real" and not entries and (tiles or os.environ.get("KWANTGPU_TREE_PACKED") == "1"):
        kind = "packed"
    key = (kind, energy, tuple(sorted(point.items())), diag is not None, leaf_max,
           cp.cuda.Device().id, cp.cuda.get_current_stream().ptr)
    budget = (max(1, int(chunk_bytes)) if chunk_bytes is not None else
              min(8 * 2**30, cp.cuda.runtime.memGetInfo()[0] // 4))
    cached = scan._prepared_tree
    if cached is None or cached[0] != key:
        try:
            data = _build(scan.system, point, energy, kind, diag is not None, budget, leaf_max)
        except (ImportError, ArithmeticError, ValueError, NotImplementedError,
                np.linalg.LinAlgError, MemoryError, cp.cuda.memory.OutOfMemoryError):
            return None
        scan._prepared_tree = key, data
    method, engine, peak = scan._prepared_tree[1]
    engine.use_tiles = False
    if tiles and method in ("fused", "packed"):
        from .tree_tile import eligible
        engine.use_tiles = any(eligible(s, b) for s, b, *_ in engine.levels)
    counts = engine.channel_counts
    engine.fuse_channels = (2 <= len(counts) <= 6 and min(counts) > 0
                            and sum(counts) <= 192 and os.environ.get("KWANTGPU_TREE_CHANNELS") == "1")
    if diag is not None and not np.all(engine.plan.norb == len(diag)):
        return None
    delta = cp.asarray(delta, dtype=None if entries else cp.float64, order="C")
    if not bool(cp.isfinite(delta).all()):
        raise ValueError("Nonfinite onsite_deltas")
    if diag is not None:
        diag = cp.asarray(diag, dtype=cp.float64)
    chunk = max(1, min(65535, budget // peak))
    n = engine.membership.shape[-1]
    result = cp.empty((len(delta), n, n), cp.float64)
    bad = cp.empty(len(delta), dtype=bool)
    use_graph = (not entries and len(delta) <= chunk
                 and os.environ.get("KWANTGPU_TREE_GRAPH") == "1")
    if not use_graph:
        engine._chunk_graph = None
    graph_bytes = 0
    for i in range(0, len(delta), chunk):
        sl = slice(i, i + chunk)
        shifts = delta[sl]
        if diag is not None:
            shifts = (shifts[:, :, None] * diag).reshape(len(shifts), -1)
        if use_graph:
            from .tree_graph import evaluate
            (values, invalid), graph_bytes = evaluate(engine, shifts, budget)
        else:
            values, invalid = engine.evaluate(shifts)
        result[sl] = values
        bad[sl] = invalid
    bad |= _sector_unitarity_bad(result, cp, 1.e-9)
    bad |= ~cp.isfinite(result).all(axis=(1, 2))
    retry_stats = {}
    if not routing.retry_enabled():
        routing.record_flags(bad[:, None])
        if not bool(cp.isfinite(result).all()):
            raise ArithmeticError("Nonfinite prepared tree transmissions")
    elif bool(bad.any()):
        from .tree_retry import repeat
        ids = cp.flatnonzero(bad)
        result[ids] = repeat(
            engine.plan, [energy], [point], engine.sigma, engine.plan._lead_engine.sizes,
            chunk_bytes, retry_stats, shifts=delta[ids],
            mode="entries" if entries else "scalar_site", term=matrix)
    retries = retry_stats.get("tree_retries", 0)
    scan.stats = dict(**scan._compilation_stats(), method="quadtree", reduction="quadtree",
                      backend="cuda", precision="float64",
                      tree_tiles=engine.use_tiles, fused_channels=engine.fuse_channels, tree_graph_bytes=graph_bytes,
                      algorithm=method, prepared=True, reused_preparation=cached is scan._prepared_tree,
                      devices=len(delta), points=len(delta), param_points=1, lead_groups=1,
                      lead_fallbacks=0, fallbacks=retries, chunk_samples=chunk, chunk_bytes=budget,
                      delta_mode="scalar_site", hermitian_shortcut=True, contacts=engine.plan.n_contacts,
                      leaf_max=engine.plan.leaf_max, depth=engine.plan.max_depth,
                      build_s=engine.plan.build_s, batched_solver="dense_batched",
                      **retry_stats)
    return result.get() if out == "numpy" else result
