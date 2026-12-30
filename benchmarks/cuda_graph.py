"""Out-of-sample check for the optional CUDA graph batch plan."""
import argparse
from copy import copy
from itertools import product
import json
from math import floor
from pathlib import Path
from time import perf_counter

import kwant
import numpy as np

from _kwantgpu.scan import Scan
from _kwantgpu.cudss_batch import batch_devices_cudss, transmissions_from_smatrix
from test_quadtree import _honeycomb_graphene_ribbon, _periodic_cylinder


def _build(points, probes, second_neighbor=False):
    dim = len(points[0])
    lat = (kwant.lattice.square if dim == 2 else kwant.lattice.cubic)(norbs=1)
    device = kwant.Builder()
    device[(lat(*p) for p in points)] = 2. * dim
    device[lat.neighbors()] = -1.
    for direction, coords in probes:
        patch = [lat(*p) for p in coords]
        lead = kwant.Builder(kwant.TranslationalSymmetry(direction))
        lead[patch] = 2. * dim
        lead[lat.neighbors()] = -1.
        added = device.attach_lead(lead)
        assert not added and set(device.leads[-1].interface) == set(patch)
    if second_neighbor:
        for x, y in points:
            if lat(x + 2, y) in device:
                device[lat(x, y), lat(x + 2, y)] = -0.12
    return device.finalized()


def carpet():
    # Four sides of the third Sierpinski carpet iteration.
    points = [(x, y) for x, y in product(range(27), repeat=2)
              if all(not (x // d % 3 == y // d % 3 == 1) for d in (1, 3, 9))]
    probes = []
    for sign, edge in ((-1, 0), (1, 26)):
        probes.extend([((sign, 0), product([edge], range(11, 16))),
                       ((0, sign), product(range(11, 16), [edge]))])
    return _build(points, probes)


def junction():
    # Six perpendicular 4 x 4 arms.
    points = [p for p in product(range(24), repeat=3) if sum(10 <= v < 14 for v in p) >= 2]
    probes = []
    for axis, sign in product(range(3), (-1, 1)):
        sym = [0]*3
        sym[axis] = sign
        face = [range(10, 14)]*3
        face[axis] = [0 if sign < 0 else 23]
        probes.append((sym, product(*face)))
    return _build(points, probes)


def elbow():
    points = [(x, y) for x, y in product(range(94), range(82)) if x >= 85 or y < 9]
    return _build(points, [((-1, 0), product([0], range(9))),
                           ((0, 1), product(range(85, 94), [81]))], True)


def wire():
    return _build(list(product(range(160), range(6))),
                  [((-1, 0), product([0], range(6))), ((1, 0), product([159], range(6)))])


CASES = dict(wire=wire, carpet=carpet, elbow=elbow, junction=junction,
             honeycomb=lambda: _honeycomb_graphene_ribbon(12, 52),
             cylinder=lambda: _periodic_cylinder(24, 72))


def reference(system, energy, batches):
    frozen = system.precalculate(energy)
    outputs = []
    for batch in batches:
        values = []
        for changes in batch:
            dev = copy(frozen)
            dev.onsites = [(value + shift, None) for (value, _), shift in zip(frozen.onsites, changes)]
            values.append(transmissions_from_smatrix(kwant.smatrix(dev, energy)))
        outputs.append(np.stack(values))
    return outputs


def trial(system, energy, inputs, targets, name):
    import cupy as cp
    sync = cp.cuda.runtime.deviceSynchronize
    sync()
    begin = perf_counter()
    scan = Scan(system, compile=True)
    graph = None
    if name == 'auto':
        run = lambda d: scan.batch_devices(energy, onsite_deltas=d)
    elif name == 'cudss':
        def run(d):
            t, scan.stats = batch_devices_cudss(system, [energy], [{}], onsite_deltas=d,
                    cache=scan._cudss_cache, point_cache=scan._cudss_points)
            return t[:, 0]
    else:
        graph = scan.cuda_graph(energy, batch_size=len(inputs[0]), tune=name == 'tuned',
                                algorithm='tree')
        run = graph
    try:
        samples, errors = [], []
        for batch, target in zip(inputs, targets):
            sync()
            t0 = begin if not samples else perf_counter()
            out = run(batch)
            sync()
            samples.append(1000 * (perf_counter() - t0))
            np.testing.assert_allclose(out, target, atol=1e-8, rtol=0, equal_nan=False)
            errors.append(float(np.max(abs(out-target))))
        st = graph.stats if graph else scan.stats
        assert st['backend'] == 'cuda' and not st.get('fallbacks') and not st.get('lead_fallbacks')
        return dict(first_ms=samples[0], warm_ms=samples[1:], median_ms=float(np.median(samples[1:])),
                    max_error=max(errors), stats={k:st[k] for k in
                    ('method','reduction','partition','replays','fallbacks','calibration_ms',
                     'workspace_bytes','candidates','backend') if k in st})
    finally:
        if graph is not None:
            graph.close()
        scan.clear()


def compare(rows):
    for route in ('replay', 'tuned'):
        r = rows[route]
        r['speedup'] = min(rows[k]['median_ms'] for k in ('auto','cudss')) / r['median_ms']
        # Minimum total calls for the plan to remain ahead of both baselines.
        counts = []
        for other in (rows['auto'], rows['cudss']):
            gain = other['median_ms'] - r['median_ms']
            if gain <= 0:
                break
            counts.append(max(1, floor((r['first_ms'] - other['first_ms']) / gain) + 2))
        r['break_even_batches'] = max(counts) if len(counts) == 2 else None


def paired(system, energy, inputs, targets):
    """Change only how the same plan launches its operations."""
    import cupy as cp
    samples = {'eager': [], 'replay': []}
    errors = []
    with Scan(system, compile=True).cuda_graph(energy, batch_size=len(inputs[0])) as graph:
        assert graph.stats['method'] == 'cuda_graph'
        for i, (delta, target) in enumerate(zip(inputs, targets)):
            # Alternate which implementation gets to run first on each batch.
            for name in (tuple(samples) if i % 2 else tuple(reversed(samples))):
                cp.cuda.runtime.deviceSynchronize()
                start = perf_counter()
                result = graph.replay.run(delta, replay=name == 'replay')
                cp.cuda.runtime.deviceSynchronize()
                samples[name].append(1000 * (perf_counter() - start))
                np.testing.assert_allclose(result, target, atol=1e-8, rtol=0, equal_nan=False)
                errors.append(float(np.max(abs(result-target))))
        medians = {k:float(np.median(v[1:])) for k, v in samples.items()}
        return dict(ms=samples, median_ms=medians, max_error=max(errors),
                    partition=graph.stats['partition'], speedup=medians['eager']/medians['replay'])


def main():
    import cupy as cp
    parser = argparse.ArgumentParser()
    parser.add_argument('--batches', nargs='+', type=int, default=[16, 64])
    parser.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    parser.add_argument('--paired', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out is None:
        args.out = Path('paired.json' if args.paired else 'cuda_graph.json')
    rng = np.random.default_rng(82891)
    energy = 1.77
    result = dict(gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), energy=energy,
                  seed=82891, devices={})
    modes = ['auto','cudss','replay','tuned']
    # Exclude common CUDA startup and kernel compilation from first-plan costs.
    sys = wire()
    shifts = rng.normal(0, 0.05, (2, 2, len(sys.sites)))
    ref = reference(sys, energy, shifts)
    for name in (['replay'] if args.paired else modes):
        trial(sys, energy, shifts, ref, name)
    for key in args.cases:
        sys = CASES[key]()
        info = dict(sites=len(sys.sites), leads=len(sys.leads), batches={})
        result['devices'][key] = info
        for size in args.batches:
            shifts = rng.normal(0, 0.05, (6, size, len(sys.sites)))
            ref = reference(sys, energy, shifts)
            assert np.max(abs(ref[0] - ref[-1])) > 1e-6
            if args.paired:
                rec = info['batches'][size] = paired(sys, energy, shifts, ref)
                print(key, size, rec['median_ms'], rec['speedup'], flush=True)
                rng.permutation(modes)  # Keep both runs on the same disorder draws.
                args.out.write_text(json.dumps(result, indent=2) + '\n')
                continue
            rows = info['batches'][size] = {}
            for name in rng.permutation(modes).tolist():
                r = rows[name] = trial(sys, energy, shifts, ref, name)
                print(key, size, name, round(r['first_ms'], 2), round(r['median_ms'], 2),
                      r['stats'].get('method'), r['max_error'], flush=True)
            compare(rows)
            args.out.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
