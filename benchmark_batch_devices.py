"""RTX A6000 throughput and accuracy benchmark for Scan.batch_devices."""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import cupy as cp
import kwant
import numpy as np
from kwant.builder import HoppingKind

import kwantgpu as kg
import majorana
import standard_models as sm


def _reference_transmissions(system, energy, params, *, check_hermiticity=True):
    s = kwant.smatrix(system, energy, params=params, check_hermiticity=check_hermiticity)
    sectors = [(i, j) for i, sizes in enumerate(s.leads_block_sizes) for j in range(len(sizes))]
    t = np.array([[s.transmission(a, b) for b in sectors] for a in sectors], dtype=float)
    diag = np.diag_indices(len(sectors))
    t[diag] = np.concatenate(s.leads_block_sizes) - t[diag]
    return t


def _make_strip(width, length, delta_by_pos=None):
    lat = kwant.lattice.square(norbs=1)
    syst = kwant.Builder()
    for x in range(length):
        for y in range(width):
            syst[lat(x, y)] = 4.0 + (0.0 if delta_by_pos is None else delta_by_pos.get((x, y), 0.0))
    syst[lat.neighbors()] = -1.0
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = 4.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _make_majorana_ref(n, pot_delta):
    lat = kwant.lattice.chain(majorana.A_NM, norbs=4)
    t, alpha, eta = majorana.T_MEV, majorana.ALPHA_R, 1e-4
    hopping = -t * majorana.TAU_Z - 1j * alpha * majorana.TAU_Z_SIGMA_Y

    def barrier_onsite(site, mu, vz):
        return (2.0 * t - mu + 10.0) * majorana.TAU_Z + vz * majorana.SIGMA_X

    def interior_onsite(site, mu, vz, s0r, s0i, sxr, sxi):
        k = site.tag[0] - 2
        return (
            (2.0 * t - mu + pot_delta[k]) * majorana.TAU_Z
            + vz * majorana.SIGMA_X
            + (s0r + 1j * (s0i - eta)) * majorana.I4
            + (sxr + 1j * sxi) * majorana.TAU_X
        )

    def lead_onsite(site, vz):
        return (2.0 * t - 25.0) * majorana.TAU_Z + vz * majorana.SIGMA_X

    syst = kwant.Builder()
    for i in (0, 1, n - 2, n - 1):
        syst[lat(i)] = barrier_onsite
    for i in range(2, n - 2):
        syst[lat(i)] = interior_onsite
    syst[lat.neighbors()] = hopping
    for step in (-majorana.A_NM, majorana.A_NM):
        lead = kwant.Builder(kwant.TranslationalSymmetry((step,)), conservation_law=-majorana.TAU_Z)
        lead[lat(0)] = lead_onsite
        lead[lat(0), lat(1)] = hopping
        syst.attach_lead(lead)
    return syst.finalized()


def _make_rashba_ref(width, vg, delta_by_pos):
    lat = kwant.lattice.square(norbs=4)
    base = np.kron(sm._EPS, sm._S0) + sm._ZEEMAN * np.kron(np.eye(2), sm._SZ)
    eye = np.eye(4, dtype=complex)
    cx, cy = (width - 1) / 2, (width - 1) / 2
    sigma = width / 6

    def onsite(site, vg):
        x, y = site.pos
        key = (int(round(x)), int(round(y)))
        return base + vg * sm._bump(x, y, cx, cy - width / 6, sigma, sigma) * eye + delta_by_pos.get(key, 0.0) * eye

    def hop_x(a, b, alpha):
        return sm._rashba_hops(alpha)[0]

    def hop_y(a, b, alpha):
        return sm._rashba_hops(alpha)[1]

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(width) for y in range(width))] = onsite
    syst[HoppingKind((1, 0), lat)] = hop_x
    syst[HoppingKind((0, 1), lat)] = hop_y
    lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(width))] = base
    lead[HoppingKind((1, 0), lat)] = hop_x
    lead[HoppingKind((0, 1), lat)] = hop_y
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _make_hall_ref(width, delta_by_pos):
    w = int(width)
    length = 2 * w
    lat = kwant.lattice.square(norbs=1)
    cx, cy = (length - 1) / 2, (w - 1) / 2

    def onsite(site):
        x, y = site.pos
        key = (int(round(x)), int(round(y)))
        return 4.0 + sm.HALL_BUMP * sm._bump(x, y, cx + w / 6, cy - w / 8, w / 6, w / 6) + delta_by_pos.get(key, 0.0)

    def hop_x(a, b, phi):
        return -np.exp(-1j * phi * b.pos[1])

    def hop_x_probe(a, b, phi):
        return -np.exp(-1j * phi * (w - 1))

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(length) for y in range(w))] = onsite
    syst[HoppingKind((1, 0), lat)] = hop_x
    syst[HoppingKind((0, 1), lat)] = -1.0
    for sym in ((-1, 0), (1, 0)):
        lead = kwant.Builder(kwant.TranslationalSymmetry(sym))
        lead[(lat(0, y) for y in range(w))] = 4.0
        lead[HoppingKind((1, 0), lat)] = hop_x
        lead[HoppingKind((0, 1), lat)] = -1.0
        syst.attach_lead(lead)
    wt = w // 2
    x0 = (length - wt) // 2
    probe = kwant.Builder(kwant.TranslationalSymmetry((0, 1)))
    probe[(lat(x, 0) for x in range(x0, x0 + wt))] = 4.0
    probe[HoppingKind((1, 0), lat)] = hop_x_probe
    probe[HoppingKind((0, 1), lat)] = -1.0
    syst.attach_lead(probe)
    return syst.finalized()


def _bench_case(name, scan, energy, params, V_np, *, sites=None, matrix_term=None,
                ref_fn=None, n_check=4, repeats=5, check_hermiticity=True):
    b = V_np.shape[0]
    V_cp = cp.asarray(V_np)
    # Warm-up (compiles kernels + caches lead surface self-energies).
    t_cold0 = time.perf_counter()
    res_cp_warm = scan.batch_devices(
        energy, params=params, onsite_deltas=V_cp, sites=sites,
        matrix_term=matrix_term, out="cupy", check_hermiticity=check_hermiticity)
    cp.cuda.Stream.null.synchronize()
    cold_s = time.perf_counter() - t_cold0

    # Warm throughput: out="cupy" (zero-copy GPU input & output).
    cupy_times = []
    for _ in range(repeats):
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        res_cp = scan.batch_devices(
            energy, params=params, onsite_deltas=V_cp, sites=sites,
            matrix_term=matrix_term, out="cupy", check_hermiticity=check_hermiticity)
        cp.cuda.Stream.null.synchronize()
        cupy_times.append(time.perf_counter() - t0)

    # Warm throughput: out="cupy" with check_finite=False (no host sync scalar).
    cupy_nosync_times = []
    for _ in range(repeats):
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        _ = scan.batch_devices(
            energy, params=params, onsite_deltas=V_cp, sites=sites,
            matrix_term=matrix_term, out="cupy", check_hermiticity=check_hermiticity,
            check_finite=False)
        cp.cuda.Stream.null.synchronize()
        cupy_nosync_times.append(time.perf_counter() - t0)

    # Warm throughput: out="numpy" (NumPy input & host output).
    numpy_times = []
    for _ in range(repeats):
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        res_np = scan.batch_devices(
            energy, params=params, onsite_deltas=V_np, sites=sites,
            matrix_term=matrix_term, out="numpy", check_hermiticity=check_hermiticity)
        cp.cuda.Stream.null.synchronize()
        numpy_times.append(time.perf_counter() - t0)

    # Stock Kwant accuracy check & single-device reference time.
    rng = np.random.default_rng(0)
    check_ids = sorted(rng.choice(b, size=min(n_check, b), replace=False).tolist())
    max_err = 0.0
    kwant_times = []
    for bi in check_ids:
        ref_sys = ref_fn(bi)
        t0 = time.perf_counter()
        expected = _reference_transmissions(
            ref_sys, energy, params, check_hermiticity=check_hermiticity)
        kwant_times.append(time.perf_counter() - t0)
        err = float(np.max(np.abs(res_np[bi] - expected)))
        max_err = max(max_err, err)

    cupy_med = float(np.median(cupy_times))
    cupy_ns_med = float(np.median(cupy_nosync_times))
    numpy_med = float(np.median(numpy_times))
    kwant_med = float(np.median(kwant_times))
    stats = dict(scan.stats)
    row = dict(
        case=name,
        batch=b,
        sites=int(len(scan.system.sites)),
        width=int(scan.site_map(params=params)["width"]),
        edges=int(scan.site_map(params=params)["edges"]),
        output_shape=list(res_np.shape),
        cold_s=cold_s,
        cupy_s=cupy_med,
        cupy_dev_per_s=b / cupy_med,
        cupy_nosync_s=cupy_ns_med,
        cupy_nosync_dev_per_s=b / cupy_ns_med,
        numpy_s=numpy_med,
        numpy_dev_per_s=b / numpy_med,
        stock_kwant_s_per_dev=kwant_med,
        speedup_cupy_vs_kwant=(b / cupy_med) * kwant_med,
        speedup_numpy_vs_kwant=(b / numpy_med) * kwant_med,
        max_abs_err=max_err,
        check_indices=check_ids,
        cupy_vs_numpy_max_diff=float(np.max(np.abs(cp.asnumpy(res_cp) - res_np))),
        chunk_samples=stats.get("chunk_samples"),
        hermitian_shortcut=stats.get("hermitian_shortcut"),
        lead_groups=stats.get("lead_groups"),
        delta_mode=stats.get("delta_mode"),
    )
    print(
        f"{name:22s} B={b:4d}  "
        f"cupy={cupy_med*1e3:7.2f} ms ({row['cupy_dev_per_s']:10.1f} dev/s)  "
        f"numpy={numpy_med*1e3:7.2f} ms ({row['numpy_dev_per_s']:10.1f} dev/s)  "
        f"speedup={row['speedup_cupy_vs_kwant']:7.1f}x  "
        f"max_err={max_err:.2e}  chunk={row['chunk_samples']}"
    )
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/ml-batch-v1/benchmarks.json")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    os.environ["KWANTGPU_BACKEND"] = "cuda"
    rng = np.random.default_rng(20261219)
    rows = []

    # 1. Majorana / 4-orbital wire L=100, B=4096
    n_maj = 100
    wire = majorana.make_wire(n=n_maj, disorder=0.0, eta=1e-4)
    scan_maj = kg.Scan(wire, affine=True, check_hermiticity=False)
    interior = np.array([i for i, s in enumerate(wire.sites) if 2 <= s.tag[0] < n_maj - 2], dtype=np.intp)
    p_maj = majorana.point(mu=0.5, vz=0.8, energy=0.0)
    V_maj = 0.6 * rng.standard_normal((4096, len(interior)))

    def ref_maj(bi):
        pot = np.zeros(n_maj - 4)
        for col, sidx in enumerate(interior):
            pot[wire.sites[sidx].tag[0] - 2] = V_maj[bi, col]
        return _make_majorana_ref(n_maj, pot)

    rows.append(_bench_case(
        "majorana_L100", scan_maj, 0.0, p_maj, V_maj,
        sites=interior, matrix_term=majorana.TAU_Z, ref_fn=ref_maj,
        n_check=4, repeats=args.repeats, check_hermiticity=False))

    # 2. 2D disordered strip W=16, L=64, B=1024
    strip = _make_strip(16, 64)
    scan_strip = kg.Scan(strip, affine=True)
    V_strip = 0.4 * rng.standard_normal((1024, len(strip.sites)))

    def ref_strip(bi):
        by_pos = {(int(round(strip.sites[i].pos[0])), int(round(strip.sites[i].pos[1]))): V_strip[bi, i]
                  for i in range(len(strip.sites))}
        return _make_strip(16, 64, delta_by_pos=by_pos)

    rows.append(_bench_case(
        "strip_16x64", scan_strip, 1.5, {}, V_strip,
        ref_fn=ref_strip, n_check=4, repeats=args.repeats))

    # 3. rashba12 (W=12, 48 orbitals/slice, B=512)
    r12 = sm.rashba_system(12)
    scan_r12 = kg.Scan(r12, compile=True)
    p_r12 = dict(alpha=0.5, vg=1.5)
    e_r12 = -2.4
    V_r12 = 0.4 * rng.standard_normal((512, len(r12.sites)))

    def ref_r12(bi):
        by_pos = {(int(round(r12.sites[i].pos[0])), int(round(r12.sites[i].pos[1]))): V_r12[bi, i]
                  for i in range(len(r12.sites))}
        return _make_rashba_ref(12, p_r12["vg"], by_pos)

    rows.append(_bench_case(
        "rashba12", scan_r12, e_r12, p_r12, V_r12,
        ref_fn=ref_r12, n_check=4, repeats=args.repeats))

    # 4. rashba24 (W=24, 96 orbitals/slice, B=128)
    r24 = sm.rashba_system(24)
    scan_r24 = kg.Scan(r24, compile=True)
    p_r24 = dict(alpha=0.5, vg=2.0)
    e_r24 = sm.energy("rashba", 24)
    V_r24 = 0.4 * rng.standard_normal((128, len(r24.sites)))

    def ref_r24(bi):
        by_pos = {(int(round(r24.sites[i].pos[0])), int(round(r24.sites[i].pos[1]))): V_r24[bi, i]
                  for i in range(len(r24.sites))}
        return _make_rashba_ref(24, p_r24["vg"], by_pos)

    rows.append(_bench_case(
        "rashba24", scan_r24, e_r24, p_r24, V_r24,
        ref_fn=ref_r24, n_check=4, repeats=args.repeats))

    # 5. hall(24) (W=24, 3-terminal, B=256)
    h24 = sm.hall_system(24)
    scan_h24 = kg.Scan(h24, compile=True)
    p_h24 = dict(phi=0.055)
    e_h24 = sm.energy("hall", 24)
    V_h24 = 0.35 * rng.standard_normal((256, len(h24.sites)))

    def ref_h24(bi):
        by_pos = {(int(round(h24.sites[i].pos[0])), int(round(h24.sites[i].pos[1]))): V_h24[bi, i]
                  for i in range(len(h24.sites))}
        return _make_hall_ref(24, by_pos)

    rows.append(_bench_case(
        "hall24", scan_h24, e_h24, p_h24, V_h24,
        ref_fn=ref_h24, n_check=4, repeats=args.repeats))

    props = cp.cuda.runtime.getDeviceProperties(0)
    gpu_name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    payload = dict(
        gpu=gpu_name,
        vram_bytes=int(props["totalGlobalMem"]),
        python=platform.python_version(),
        numpy=np.__version__,
        cupy=cp.__version__,
        kwant=kwant.__version__,
        repeats=args.repeats,
        precision="complex128",
        rows=rows,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
