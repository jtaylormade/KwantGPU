"""FP64 tree diagnostics, before any selective repeat. See results/treecheck."""
from pathlib import Path
import argparse
import json

import kwant
import numpy as np

from .batch_large import DEVICE_CONFIG
from .devices import build_device, smatrix_transmission_matrix
from .integration import bulk
from _kwantgpu import quadtree as qt
from _kwantgpu.prepared import _build

STRIPS = {"s30": (122, 246), "s65": (180, 360), "s100": (224, 448)}
SEEDS = list(range(32, 56))


def device(name):
    if name in STRIPS:
        return bulk(*STRIPS[name], 2), 1.5, {}, 32, "real"
    f, spec = build_device(name, size="large")
    i = len(spec["params"]) // 2
    return (f, spec["energies"][i], spec["params"][i],
            DEVICE_CONFIG[name]["batch"], "fused" if name == "hall6" else "real")


def disorder(name, seed, n, b):
    rng = np.random.default_rng(seed)
    return (rng.uniform(-.15, .15, (b, n)) if name in STRIPS else
            rng.normal(0, .15, (b, n)))


def tune(plan, e, merged, seed):
    # The eigenvalues of the entire eliminated subtree are the poles of its
    # Schur correction. Include the eliminated sites of both children.
    d = plan.max_depth - int(merged)
    rng = np.random.default_rng(seed)
    for i in rng.permutation(plan.n_nodes[d]):
        ids = plan.pre_globals[d][i, :plan.s_levels[d]]
        if not (ids >= 0).any():
            continue
        if merged:
            child = plan.pre_globals[d+1][2*i:2*i+2, :plan.s_levels[d+1]]
            ids = np.r_[ids, child.ravel()]
        ids = ids[ids >= 0]
        if len(ids) >= 4:
            break
    delta = rng.uniform(-.15, .15, plan.n_sites)
    h = plan.basis_csr[0][ids][:, ids].toarray() + np.diag(delta[ids])
    levels = np.linalg.eigvalsh(h)
    level = levels[np.argmin(abs(levels-e))]
    # Tune the local potential instead of the leads, so the prepared route
    # sees exactly the same energy, propagating modes and contacts.
    offsets = 10.**np.arange(-4., -14.1, -.5)
    rows = np.tile(delta, (len(offsets), 1))
    rows[:, ids] += (e - level + offsets)[:, None]
    return rows


def observe(engine, shifts):
    """Read the same LU diagonals and Schur blocks as the production kernels."""
    import cupy as cp
    from unittest.mock import patch
    n = len(shifts)
    growth, pivot = cp.zeros(n), cp.ones(n)

    def collect(lu, out):
        growth[:] = cp.maximum(growth, cp.abs(out).reshape(n, -1).max(axis=1))
        if lu.size:
            diag = cp.abs(cp.diagonal(lu, axis1=1, axis2=2))
            ratio = diag.min(axis=1) / cp.maximum(diag.max(axis=1), np.finfo(float).tiny)
            pivot[:] = cp.minimum(pivot, ratio.reshape(n, -1).min(axis=1))

    if hasattr(engine, "finish_level"):
        finish = engine.finish_level

        def measure(grid, block, args):
            finish(grid, block, args)
            work, _, _, out, _, _, count, s, *_ = args
            collect(work[:, :s*s].reshape(count, s, s), out)
        hook = "finish_level"
    else:
        eliminate = engine._eliminate

        def measure(cp, work, s, b):
            status = eliminate(cp, work, s, b)
            out = work[:, s:, s:]
            collect(work[:, :s, :s], (out+out.transpose(0, 2, 1))*.5)
            return status
        hook = "_eliminate"

    with patch.object(engine, hook, measure):
        t, bad = engine.evaluate(shifts)
    return t.get(), growth.get(), pivot.get(), bad.get()


def explicit(plan, e, shifts):
    import cupy as cp
    from _kwantgpu.surface import transmissions
    eng = plan._transport(True, "float64")
    sigma, _ = eng.leads([plan.reference], np.array([e]))
    ids = plan.pre_globals[-1].ravel()
    mapping = (cp.asarray(plan.leaf_diag_idx), cp.asarray(ids[ids >= 0]), None)
    ends, growth, pivot = plan.reduce_hamiltonians(
        [e], deltas=shifts, delta_map=mapping, xp=cp, return_health=True)
    t = transmissions(ends, cp.broadcast_to(sigma, ends.shape), eng.sizes, cp)
    return t.get(), growth.get(), pivot.get(), np.zeros(len(t), bool)


def full_growth(name, path):
    """Revisit the explicit complex path with all Schur entries checked."""
    import cupy as cp
    from unittest.mock import patch
    f, e, p, b, kind = device(name)
    plan = qt.QuadTreePlan.from_system(f, p, affine=False,
                                      leaf_max=48 if len(f.sites) >= 10000 else 24)
    with path.with_suffix(".full").open("w") as out:
        for tag in ("leaf", "merge", "random"):
            for seed in (SEEDS if tag == "random" else [17, 73]):
                rows = (disorder(name, seed, plan.n_sites, b) if tag == "random"
                        else tune(plan, e, tag == "merge", seed))
                with patch.object(qt, "_sample_abs_max",
                                  lambda xp, a: xp.max(xp.abs(a), axis=(-1, -2))):
                    t, g, pv, _ = explicit(plan, e, cp.asarray(rows))
                print(json.dumps([tag, seed, g.tolist()]), file=out, flush=True)
                print(name, tag, seed)


def generate(name, path):
    import cupy as cp
    f, e, p, b, kind = device(name)
    _, engine, _ = _build(f, p, e, kind, False, 8*2**30)
    plan = engine.plan
    print(name, len(f.sites), e, p, b, plan.leaf_max)
    complete = {(r["kind"], r["seed"]) for r in map(json.loads, path.open())} if path.exists() else set()
    with path.open("a") as out:
        for tag in ("leaf", "merge", "random"):
            for seed in (SEEDS if tag == "random" else [17, 73]):
                if (tag, seed) in complete:
                    continue
                rows = (disorder(name, seed, plan.n_sites, b) if tag == "random"
                        else tune(plan, e, tag == "merge", seed))
                shifts = cp.asarray(rows)
                methods = {}
                select = {0} if tag == "random" else set(range(len(rows)))
                for key, (t, g, pv, bad) in ((kind, observe(engine, shifts)),
                                             ("explicit", explicit(plan, e, shifts))):
                    residual = qt._conservation_errors(t)
                    flagged = bad | ~(g <= 1.e5) | ~(pv >= 1.e-7) | ~(residual <= 1.e-9)
                    select.update(np.flatnonzero(flagged))
                    select.update([np.argmax(g), np.argmin(pv)])
                    methods[key] = t, g, pv, residual, flagged
                for i in range(len(rows)):
                    record = dict(seed=seed, kind=tag, i=i, check=i in select)
                    for key, (t, g, pv, residual, flagged) in methods.items():
                        record[key] = dict(g=float(g[i]), p=float(pv[i]), c=float(residual[i]),
                                           flag=bool(flagged[i]))
                        if i in select:
                            record[key]["value"] = t[i].tolist()
                    print(json.dumps(record), file=out)
                out.flush()
                print(tag, seed, len(select), max(x[1].max() for x in methods.values()))


def stock(name, path, shard=0, count=1):
    from .batch_large import _build_perturbed_ref
    f, e, p, b, _ = device(name)
    plan = qt.QuadTreePlan.from_system(f, p, affine=False,
                                      leaf_max=48 if len(f.sites) >= 10000 else 24)
    # Reuse exact lead modes and the constant sparse off-diagonal matrix
    # between stock Kwant solves. Cross-check with a fresh Builder as well.
    ref = f.precalculate(e, params=p)
    h, no, ni = f.hamiltonian_submatrix(params=p, sparse=True, return_norb=True)
    assert np.all(np.asarray(no) == 1)
    base = h.tocsr()
    diag = base.diagonal()
    def hamiltonian(*args, **kw):
        assert kw["sparse"] and kw["return_norb"]
        return base.tocoo(), no, ni
    ref.hamiltonian_submatrix = hamiltonian
    previous = None
    target = path.with_suffix(".stock" if count == 1 else f".stock-{shard}")
    done = {tuple(json.loads(row)[:3]) for row in target.open()} if target.exists() else set()
    with target.open("a") as out:
        number = 0
        for line in path.open():
            rec = json.loads(line)
            if not rec["check"]:
                continue
            seed, tag, i = rec["seed"], rec["kind"], rec["i"]
            number += 1
            if number % count != shard or (seed, tag, i) in done:
                continue
            if (seed, tag) != previous:
                rows = (disorder(name, seed, plan.n_sites, b) if tag == "random"
                        else tune(plan, e, tag == "merge", seed))
                previous = seed, tag
            base.setdiag(diag + rows[i])
            t = smatrix_transmission_matrix(kwant.smatrix(ref, e, params=p))
            if i == 0 and seed in (17, 42):
                regular = _build_perturbed_ref(f, p, rows[i], None)
                other = smatrix_transmission_matrix(kwant.smatrix(regular, e, params=p))
                np.testing.assert_allclose(t, other, atol=1.e-9, rtol=0)
                print("builder", tag, seed, np.max(abs(t-other)), flush=True)
            print(json.dumps([seed, tag, i, t.tolist()]), file=out, flush=True)


def verify(name, path):
    """Re-evaluate every stock probe with selective retry enabled."""
    import cupy as cp
    from _kwantgpu.scan import Scan
    f, e, p, b, kind = device(name)
    scan = Scan(f, compile=True)
    plan = qt.QuadTreePlan.from_system(f, p, affine=False,
                                      leaf_max=48 if len(f.sites) >= 10000 else 24)
    refs = sorted(json.loads(row) for file in path.parent.glob(name+".stock-*")
                  for row in file.open())
    if not refs:
        refs = sorted(map(json.loads, path.with_suffix(".stock").open()))
    shifts = []
    previous = None
    for seed, tag, i, _ in refs:
        if previous != (seed, tag):
            rows = (disorder(name, seed, plan.n_sites, b) if tag == "random"
                    else tune(plan, e, tag == "merge", seed))
            previous = (seed, tag)
        shifts.append(rows[i].copy())
    with path.with_suffix(".verified").open("w") as out:
        for ids in np.array_split(np.arange(len(refs)), len(refs)//32):
            delta = cp.asarray(np.stack([shifts[i] for i in ids]))
            record = dict(indices=ids.tolist())
            for route, solver in ((kind, scan), ("explicit", plan)):
                got = solver.batch_devices(e, params=p, onsite_deltas=delta, out="cupy")
                error = abs(got.get()-np.array([refs[i][-1] for i in ids])).max(axis=(1, 2))
                st = solver.stats
                row = dict(errors=error.tolist(), **{k: st.get(k, 0) for k in
                           ("tree_retries", "stock_retries", "cudss_retries")})
                assert route == "explicit" or st.get("algorithm") == route, st
                print(name, route, len(ids), error.max(), st.get("tree_retries"))
                record[route] = row
            print(json.dumps(record), file=out, flush=True)


def energy(name, path):
    """Hold out actual energy sweeps past poles of two isolated subtrees."""
    import cupy as cp
    from .batch_large import _build_perturbed_ref
    from _kwantgpu.surface import transmissions
    f, e, p, b, kind = device(name)
    f = _build_perturbed_ref(f, p, disorder(name, 601, len(f.sites), 1)[0], None)
    tree = qt.QuadTreePlan.from_system(f, p, affine=False, leaf_max=48)
    eng = tree._transport(True, "float64")
    with path.with_suffix(".energy").open("w") as out:
        for merged in [False, True]:
            level = tree.max_depth - int(merged)
            i = int(tree.n_nodes[level]//3)
            ids = tree.pre_globals[level][i, :tree.s_levels[level]]
            if merged:
                children = tree.pre_globals[level+1][2*i:2*i+2, :tree.s_levels[level+1]]
                ids = np.r_[ids, children.ravel()]
            ids = ids[ids >= 0]
            h = tree.basis_csr[0][ids][:, ids].toarray()
            levels = np.linalg.eigvalsh(h)
            pole = levels[np.argmin(abs(levels-e))]
            es = pole + 10.**np.arange(-5., -14.1, -.5)
            points = [p]*len(es)
            sigma, index = eng.leads(points, es)
            ends, g, pv = tree.reduce_hamiltonians(es, xp=cp, return_health=True, _real=True)
            raw = transmissions(ends, qt._sigma_for_samples(cp, sigma, index), eng.sizes, cp).get()
            result = tree.transmissions(es, params=points)
            residual = qt._conservation_errors(raw)
            print("energy", name, pole, merged, tree.stats)
            for j, x in enumerate(es):
                ref = smatrix_transmission_matrix(kwant.smatrix(f, x, params=p))
                print(json.dumps(dict(merged=merged, pole=pole, e=x, g=float(g[j]),
                                      p=float(pv[j]), c=float(residual[j]),
                                      before=float(np.max(abs(raw[j]-ref))),
                                      after=float(np.max(abs(result[j]-ref))))),
                      file=out, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("generate", "stock", "full", "verify", "energy"))
    cli.add_argument("directory", type=Path)
    cli.add_argument("names", nargs="+")
    cli.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    args = cli.parse_args()
    for name in args.names:
        path = args.directory/(name+".jsonl")
        if args.mode == "energy":
            energy(name, path)
        elif args.mode == "verify":
            verify(name, path)
        elif args.mode == "full":
            full_growth(name, path)
        elif args.mode == "generate":
            generate(name, path)
        else:
            stock(name, path, *args.shard)
