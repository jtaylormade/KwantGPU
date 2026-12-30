"""Normal-state transport on the same GPU with and without graph replay.

Run with PyMetis installed to compare both splitting strategies.
"""
import argparse
from copy import copy
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import kwant
import numpy as np

from .cuda_graph import _build
from .devices import build_device, smatrix_transmission_matrix
from _kwantgpu.cuda_graph import _Replay
from _kwantgpu.cudss_batch import batch_devices_cudss
from _kwantgpu.graph_plan import _metis_splitter, _spatial, plan_tree
from _kwantgpu.quadtree import QuadTreePlan, _build_tree
from _kwantgpu.scan import Scan

STANDARD = ('qpc', 'rtd', 'ab_ring', 'graphene', 'hall6', 'rashba_spin')
OTHER = ('dot', 'cavity', 'film_narrow', 'film_wide')
SEED = 30091


def device(name):
    if name in STANDARD:
        sys, spec = build_device(name, size='medium')
        index = len(spec['params']) // 2
        return sys, float(spec['energies'][index]), spec['params'][index]
    if name in ('dot', 'cavity'):
        # Three openings on adjacent edges. Compare weakly and strongly open dots.
        w = 4 if name == 'dot' else 16
        probes = [((0, 1), product(range(x, x+w), [31])) for x in (3, 29)]
        probes.append(((-1, 0), product([0], range(6, 6+w))))
        sys = _build(list(product(range(48), range(32))), probes)
        return sys, 0.95, {}
    # Four coplanar electrodes atop a thin film. Keep their centers fixed.
    w = 4 if name == 'film_narrow' else 8
    probes = [((0, 0, 1), product(range(x-w//2, x+w//2), range(6-w//2, 6+w//2), [2]))
              for x in (5, 15, 25, 35)]
    sys = _build(list(product(range(40), range(12), range(3))), probes)
    return sys, 1.77, {}


def experiment(sys, name, energy, params, rng, size):
    """Use actual gate changes when the swept parameter is a scalar potential."""
    gates = {'qpc': ('vg', .10, 1.8), 'rtd': ('vb', .6, 2.1),
             'graphene': ('gate', .05, 1.15)}
    if name in gates:
        key, lo, hi = gates[name]
        # All three models are linear in this gate and have parameter-free leads.
        slope = np.array([sys.hamiltonian(i, i, params={key: 1.}) -
                          sys.hamiltonian(i, i, params={key: 0.}) for i in range(len(sys.sites))])
        draws = rng.uniform(lo, hi, (6, size))
        inputs = (draws[:, :, None] - params[key]) * slope
        points = [{key: float(v)} for v in draws.ravel()]
        observable = dict(parameter=key, interval=[lo, hi])
    else:
        inputs = rng.normal(0., .05, (6, size, len(sys.sites)))
        points = None
        observable = dict(parameter='onsite disorder', sigma=.05)
    # Reference uses the original Kwant gates or independent onsite assignments.
    frozen = sys.precalculate(energy, params=params)
    if points is None:
        onsite = [sys.hamiltonian(i, i, params=params) for i in range(len(sys.sites))]
        identity = np.eye(len(onsite[0])) if np.ndim(onsite[0]) else 1.
    refs = []
    for i, changes in enumerate(inputs.reshape(-1, len(sys.sites))):
        if points is None:
            dev = copy(frozen)
            dev.onsites = [(v + d * identity, None) for v, d in zip(onsite, changes)]
            sm = kwant.smatrix(dev, energy, params=params)
        else:
            sm = kwant.smatrix(frozen, energy, params=points[i])
        refs.append(smatrix_transmission_matrix(sm))
    refs = np.stack(refs)
    if not np.isfinite(refs).all() or np.ptp(refs, axis=0).max() < 1.e-8:
        raise ValueError(f'{name} has no resolved response')
    observable['T10_range'] = [float(refs[:, 1, 0].min()), float(refs[:, 1, 0].max())]
    return np.ascontiguousarray(inputs, dtype=float), refs.reshape(6, size, *refs.shape[1:]), observable


def other_tree(sys, params, choice):
    """Change the cut while holding the chosen leaf limit and CUDA kernels fixed."""
    kind, limit = choice.split('-')
    xyz = np.asarray([s.pos for s in sys.sites])

    def build(pos, norb, offsets, pattern, contact, order, leaf_max):
        if kind == 'spatial':
            split = _metis_splitter(pattern, norb)
            if split is None:
                raise RuntimeError('Install pymetis>=2025.2 to compare graph cuts')
        else:
            split = None if xyz.shape[1] == 2 else lambda ids: _spatial(ids, xyz)
        return _build_tree(pos, norb, offsets, pattern, contact, order, leaf_max, partition=split)

    return QuadTreePlan.from_system(sys, params, affine=False, leaf_max=int(limit),
                                    _tree_builder=build)


def measure(sys, energy, params, inputs, targets, rng):
    import cupy as cp

    size = len(inputs[0])
    auto = Scan(sys, compile=True)
    sparse = Scan(sys, compile=True)
    sync = cp.cuda.runtime.deviceSynchronize
    budget = min(8*2**30, cp.cuda.runtime.memGetInfo()[0]//2)
    sync()
    start = perf_counter()
    plan, choice, _ = plan_tree(sys, params, size, budget)
    tree = _Replay(plan, energy, size, budget)
    sync()
    setup_ms = (perf_counter() - start)*1e3
    alt = _Replay(other_tree(sys, params, choice), energy, size, budget)

    def cudss(d):
        values, sparse.stats = batch_devices_cudss(
            sys, [energy], [params], onsite_deltas=d, cache=sparse._cudss_cache,
            point_cache=sparse._cudss_points)
        return values[:, 0]

    # Compare standalone tree replay and unrecorded execution, then switch only
    # the partition. Automatic routing and forced cuDSS are independent baselines.
    runs = dict(auto=lambda d: auto.batch_devices(energy, params=params, onsite_deltas=d),
                cudss=cudss, replay=tree.run, eager=lambda d: tree.run(d, replay=False),
                alternate=alt.run)
    times = {k: [] for k in runs}
    errors = {k: 0. for k in runs}
    try:
        for shifts, target in zip(inputs, targets):
            for method in rng.permutation(list(runs)).tolist():
                sync()
                t0 = perf_counter()
                y = runs[method](shifts)
                sync()
                times[method].append((perf_counter()-t0)*1000)
                np.testing.assert_allclose(y, target, atol=1.e-8, rtol=0, equal_nan=False)
                errors[method] = max(errors[method], float(np.max(abs(y-target))))
            for stats in (auto.stats, sparse.stats):
                assert stats['backend'] == 'cuda' and not stats.get('fallbacks',0)
        med = {k:float(np.median(v[1:])) for k,v in times.items()}
        geo, graph = (med['replay'], med['alternate']) if choice.startswith('spatial') else (
            med['alternate'], med['replay'])
        return dict(reduction=auto.stats['reduction'], choice=choice,
                    setup_replay_ms=setup_ms, samples_ms=times, warm_ms=med, errors=errors,
                    speedup_vs_existing=min(med['auto'],med['cudss'])/med['replay'],
                    speedup_from_capture=med['eager']/med['replay'],
                    speedup_from_graph_cut=geo/graph)
    finally:
        tree.close()
        alt.close()
        auto.clear()
        sparse.clear()


def main():
    import cupy as cp
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', nargs='+', choices=STANDARD+OTHER, default=STANDARD+OTHER)
    parser.add_argument('--batches', nargs='+', type=int, default=[16,64])
    parser.add_argument('--out', type=Path, default=Path('physical.json'))
    args = parser.parse_args()
    result = dict(gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                  seed=SEED, devices={})
    for name in args.cases:
        sys, energy, params = device(name)
        info = result['devices'][name] = dict(energy=energy,params=params,sites=len(sys.sites),
            contacts=sum(map(len,sys.lead_interfaces)),leads=len(sys.leads),batches={})
        channels = kwant.smatrix(sys, energy, params=params)
        info['open_channels'] = [int(channels.num_propagating(i)) for i in range(len(sys.leads))]
        assert min(info['open_channels']) > 0
        for size in args.batches:
            rng = np.random.default_rng([SEED, (STANDARD+OTHER).index(name),size])
            shifts, targets, observable = experiment(sys,name,energy,params,rng,size)
            rec = measure(sys,energy,params,shifts,targets,rng)
            rec.update(observable)
            info['batches'][size] = rec
            print(name,size,rec['reduction'],rec['choice'],
                  [round(v,3) for v in rec['warm_ms'].values()],max(rec['errors'].values()),flush=True)
            args.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
