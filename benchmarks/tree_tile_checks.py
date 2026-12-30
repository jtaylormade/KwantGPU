"""Cross-check a tiled elimination with a dense CPU Schur complement."""

from types import SimpleNamespace

import numpy as np


def check_tile():
    import cupy as cp

    from _kwantgpu.tree_tile import step

    rng = np.random.default_rng(60328)
    for real in (True, False):
        for s, b in [(4, 24), (8, 13), (16, 21), (32, 18)]:
            d = s + b
            n = 3
            count = 7
            a = 0.02 * rng.standard_normal((n, d, d))
            if not real:
                a = a + 0.02j * rng.standard_normal(a.shape)
            a += a.conj().transpose(0, 2, 1)
            a += np.eye(d)[None]
            # Force a first-column pivot and vary it across rows.
            a[:, 0, 0] = 0
            a[:, 0, s - 1] = a[:, s - 1, 0] = 1
            base = np.concatenate(
                [
                    x.reshape(n, -1)
                    for x in (
                        a[:, :s, :s].transpose(0, 2, 1),
                        a[:, :s, s:].transpose(0, 2, 1),
                        a[:, s:, :s],
                        a[:, s:, s:],
                    )
                ],
                axis=1,
            )
            code = np.full(base.shape, -1, np.int32)
            code[:, 0] = np.arange(n)
            delta = 0.1 * rng.standard_normal((count, n))
            eng = SimpleNamespace(
                zero=cp.zeros(1, base.dtype),
                real=real,
                delta=cp.asarray(delta),
                flag=cp.zeros(count, cp.int32),
                growth_limit=5.0e5,
                pivot_limit=5.0e-7,
            )

            got = step(eng, cp, eng.zero, s, b, n, n, cp.asarray(base), cp.asarray(code))
            got = got.get().reshape(count, n, b, b)
            full = np.broadcast_to(a, (count, n, d, d)).copy()
            full[:, :, 0, 0] += delta
            ref = full[:, :, s:, s:] - full[:, :, s:, :s] @ np.linalg.solve(
                full[:, :, :s, :s], full[:, :, :s, s:]
            )
            np.testing.assert_allclose(got, ref, rtol=0, atol=2.0e-12)
            assert not bool(eng.flag.any())
            base[0, : s * s] = np.eye(s).ravel()
            base[0, 0] = 0.0
            eng.delta[:, 0] = cp.asarray([1.0, 1.0e-11, 0.0, np.nan, 1.0, np.inf, 1.0])
            eng.flag[-1] = 1
            step(eng, cp, eng.zero, s, b, n, n, cp.asarray(base), cp.asarray(code))
            assert eng.flag.tolist() == [0, 1, 1, 1, 0, 1, 1]


def check_replay():
    """Check a single unstable device, graph reuse and replay invalidation."""
    import os
    from unittest.mock import patch

    import kwant

    from _kwantgpu import routing
    from _kwantgpu.scan import Scan

    from .batch_large import _build_perturbed_ref
    from .devices import smatrix_transmission_matrix
    from .integration import bulk

    system = bulk(6, 24, 2)
    shifts = np.random.default_rng(7).normal(0, 0.1, (32, len(system.sites)))
    options = {
        "KWANTGPU_TREE_GRAPH": "1",
        "KWANTGPU_TREE_TILES": "1",
        "KWANTGPU_TREE_CHANNELS": "1",
        "KWANTGPU_TREE_LEAF": "24",
    }
    for kind in ("real", "fused"):

        def route(*args, kind=kind):
            return None if routing._skip_tree.get() else kind

        with patch.dict(os.environ, options), patch.object(routing, "fixed_tree", route):
            scan = Scan(system, compile=True)

            def solve(delta, scan=scan, **kwargs):
                return scan.batch_devices(1.3, onsite_deltas=delta, **kwargs)

            first = solve(shifts)
            assert scan.stats["tree_graph_bytes"] > 0 and scan.stats["tree_tiles"]
            assert scan.stats["fused_channels"] and not scan.stats["fallbacks"]
            engine = scan._prepared_tree[1][1]
            graph = engine._chunk_graph[1]
            tree = engine.plan
            ids = tree.pre_globals[-1][0, : tree.s_levels[-1]]
            ids = ids[ids >= 0]
            h = system.hamiltonian_submatrix(to_sites=ids, from_sites=ids)
            singular = shifts.copy()
            singular[3, ids] = 1.3 - np.linalg.eigvalsh(h)[0]
            got = solve(singular)
            assert scan.stats["fallbacks"] == 1 and engine._chunk_graph[1] is graph
            ref = _build_perturbed_ref(system, {}, singular[3], None)
            stock = smatrix_transmission_matrix(kwant.smatrix(ref, 1.3))
            np.testing.assert_allclose(got[3], stock, rtol=0, atol=1.0e-8)
            np.testing.assert_allclose(solve(shifts[::-1]), first[::-1], rtol=0, atol=1.0e-10)
            assert not scan.stats["fallbacks"]
            larger = np.concatenate([shifts, shifts[:1]])
            np.testing.assert_allclose(
                solve(larger), np.concatenate([first, first[:1]]), rtol=0, atol=1.0e-10
            )
            assert engine._chunk_graph[1] is not graph
            np.testing.assert_allclose(solve(shifts, chunk_bytes=1), first, rtol=0, atol=1.0e-10)
            assert engine._chunk_graph is None and not scan.stats["tree_graph_bytes"]
            scan.clear()
