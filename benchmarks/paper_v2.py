"""Run the archived transport workloads on a verified source revision.

Invoke with paper_v2_h100.sh or paper_v2_a100.sh. The individual JSON files
retain the v1 schemas. Saturation probes are separate from the paper rows.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from time import perf_counter, time

import kwant
import numpy as np

import _kwantgpu
from . import batch_large, batch_medium, paper_majorana, paper_scaling, paper_validation, runner
from .devices import TAU_Z, build_device, smatrix_transmission_matrix
from .integration import bulk, free
from .integration_check import audit

ARCHIVE = Path("results/paper-h100-final")
QT = Path("results/quadtree-h100")


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=lambda x: x.tolist()))
    tmp.replace(path)


def verify_manifest(commit):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    paths = sorted([Path("kwantgpu.py"), *Path("_kwantgpu").rglob("*.py")])
    actual = {str(p): digest(p) for p in paths}
    manifest = Path(".solver-sha256.json")
    if manifest.exists():
        expected = json.loads(manifest.read_text())
        if expected["commit"] != commit or expected["files"] != actual:
            raise RuntimeError("Solver files differ from the reviewed commit")
    else:
        # An archive must include the manifest. In a checkout verify bytes
        # against the Git objects, including any new untracked modules.
        import subprocess
        for path in paths:
            blob = subprocess.check_output(["git", "show", f"{commit}:{path}"])
            if digest(path) != hashlib.sha256(blob).hexdigest():
                raise RuntimeError(f"Solver mismatch in {path}")
    drivers = sorted([Path("benchmark_quadtree.py"), Path("standard_models.py"),
               *Path("benchmarks").glob("*.py"),
                      *Path("benchmarks").glob("paper_v2*.sh")])
    return dict(solver_sha256=actual, driver_sha256={str(p): digest(p) for p in drivers})


def check_error(label, maximum, nonfinite=0):
    if nonfinite or not np.isfinite(maximum) or maximum > 1.e-8:
        raise ArithmeticError(f"{label} selected error {maximum}, nonfinite {nonfinite}")


def chunk_budget(method, limit):
    """Keep the adaptive policy when a solver has no fixed byte limit."""
    if isinstance(method, list):
        limits = limit if isinstance(limit, list) else [limit] * len(method)
        return [chunk_budget(m, b) for m, b in zip(method, limits)]
    if limit is not None:
        return int(limit)
    if method in ("quadtree", "real_quadtree"):
        return "min(20 GiB, free/2)"
    if method in ("cudss_batch", "cudss", "general"):
        return "45% of free above 512 MiB, at most 4096 systems"
    if method in ("chain", "hermitian_chain"):
        return "min(2 GiB, free/6) for >8 contact orbitals, otherwise 96 MiB"
    return "solver default"


def stamp(metadata, peak, row, prec=None, stats=None):
    stats = stats or row.get("stats") or row.get("scan_stats") or row
    method = (stats.get("algorithm") or stats.get("solver") or
              stats.get("reduction") or stats.get("method"))
    row.update(commit=metadata["commit"], package_path=metadata["package_path"],
               selected_method=method, precision=prec or row.get("precision"),
               chunk_bytes=stats.get("chunk_bytes"),
               chunk_budget=chunk_budget(method, stats.get("chunk_bytes")),
               peak_memory_mb=peak["peak_used_mb"])


def measured(fn, *args, **kwargs):
    """Sample the allocation on the assigned CUDA device during each record."""
    import cupy as cp
    from threading import Thread, Event
    device = cp.cuda.Device()
    free()
    stop = Event()
    def used():
        avail, total = cp.cuda.runtime.memGetInfo()
        return (total-avail)/2**20
    base = used()
    peak = [base]
    def watch():
        with cp.cuda.Device(device.id):
            while not stop.wait(.02):
                peak[0] = max(peak[0], used())
    t = Thread(target=watch, daemon=True)
    t.start()
    start = perf_counter()
    try:
        result = fn(*args, **kwargs)
        cp.cuda.get_current_stream().synchronize()
        peak[0] = max(peak[0], used())
    finally:
        stop.set()
        t.join()
    return dict(call_ms=1.e3*(perf_counter()-start), baseline_used_mb=base,
                peak_used_mb=peak[0], peak_incremental_mb=peak[0]-base), result


def sweeps(meta, root, size):
    key = "runner" if size == "medium" else "runner_large"
    source = json.loads((ARCHIVE/key/"results.json").read_text())
    rows = []
    for old in source["results"]:
        f, spec = build_device(old["name"], size=size)
        ref, seconds = runner.run_stock_single(f, spec)
        print(size, old["name"], "stock", seconds, "archived", old["stock_single_s"], flush=True)
        runs = []
        for prec in ("fp64",):
            peak, run = measured(runner.run_scan_benchmark, f, spec, precision=prec,
                                 backend="cuda", repeats=5 if size == "medium" else 3,
                                 warmup=1, ref_t=ref)
            stamp(meta, peak, run)
            runs.append(run)
        row = dict(old, runs=runs, node_stock_single_s=seconds)
        stamp(meta, {"peak_used_mb": max(r["peak_memory_mb"] for r in runs)}, row,
              "fp64", runs[0])
        rows.append(row)
        dump(root/key/"results.json", dict(metadata=meta, config=dict(source["config"], precisions=["fp64"]), results=rows))
        check_error(old["name"], run["accuracy"]["max_abs"], run["accuracy"]["n_nonfinite"])


def saturation(start, max_batch=65536):
    """Mandatory paper size and 512, then stop on two consecutive flat steps."""
    b = start
    prev, flat = None, 0
    while b <= max_batch:
        speed = yield b
        flat = flat + 1 if prev is not None and speed < 1.05*prev else 0
        if b >= 512 and flat >= 2:
            break
        prev, b = speed, b*2


def disorder(meta, root, size):
    import cupy as cp
    mod = batch_medium if size == "medium" else batch_large
    folder = "batch_" + size
    source = json.loads((ARCHIVE/folder/"results.json").read_text())
    paper, probes = [], []
    # Keep finished devices if the allocation ends during batch doubling.
    # A partial device restarts at its first batch with the same RNG seed.
    checkpoint = root/folder/"saturation.json"
    complete = []
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved["metadata"]["commit"] != meta["commit"]:
            raise RuntimeError("Saturation checkpoint belongs to another commit")
        complete = saved.get("completed_devices", [])
        probes = [r for r in saved["records"] if r["device"] in complete]
        paper = [r for r in probes if r["batch_size"] == mod.DEVICE_CONFIG[r["device"]]["batch"]]
        meta.setdefault("stock_spot_checks_ms", {}).update(
            saved["metadata"].get("stock_spot_checks_ms", {}))
    for old in source["records"]:
        name, n = old["device"], old["n_check"]
        if name in complete:
            continue
        cfg = mod.DEVICE_CONFIG[name]
        sys, spec = build_device(name, size=size)
        i = len(spec["params"]) // 2
        check = spec["check_hermiticity"]
        kw = dict(energy=float(spec["energies"][i]), params=spec["params"][i],
                  matrix_term=TAU_Z if cfg["bdg"] else None)
        def shifts(b):
            rng = np.random.default_rng(20261219 + sum(map(ord, name))*131)
            return cfg["disorder"] * rng.standard_normal((b, len(sys.sites)))
        values, times = [], []
        for d in shifts(n):
            ref = batch_large._build_perturbed_ref(sys, kw["params"], d, kw["matrix_term"])
            start = perf_counter()
            sm = kwant.smatrix(ref, kw["energy"], params=kw["params"], check_hermiticity=check)
            values.append(smatrix_transmission_matrix(sm))
            times.append(1000*(perf_counter()-start))
        control = dict(values=np.stack(values), times=old["stock_kwant"])
        meta.setdefault("stock_spot_checks_ms", {})[size+"_"+name] = dict(
            node_median=float(np.median(times)), reference=control["times"]["median_ms_per_dev"])
        batches = saturation(min(old["batch_size"], 512))
        b = next(batches)
        while True:
            print(size, name, b, flush=True)
            try:
                peak, row = measured(mod._bench_device, name, batch_override=b, n_check=n,
                                     repeats=old["repeats"], seed=20261219, reference=control, fp64_only=True)
                stamp(meta, peak, row["float64"], "float64")
                stamp(meta, peak, row, "float64", row["float64"]["stats"])
                speed = row["float64"]["cupy"]["devices_per_s"]
                next_b = batches.send(speed)
            except StopIteration:
                next_b = None
            except (MemoryError, cp.cuda.memory.OutOfMemoryError) as exc:
                failed = dict(device=name, batch_size=b, failed=repr(exc))
                stamp(meta, {"peak_used_mb": None}, failed, "float64")
                probes.append(failed)
                dump(checkpoint, dict(metadata=meta, records=probes, completed_devices=complete))
                if b <= max(old["batch_size"], 512):
                    raise
                complete.append(name)
                dump(checkpoint, dict(metadata=meta, records=probes, completed_devices=complete))
                break
            if b in (old["batch_size"], 512) or next_b is None:
                try:
                    row["audit"] = audit(sys, check, kw, cp.asarray(shifts(b)),
                        cp.asarray(control.pop("selected")), row["selected_method"],
                        row["chunk_bytes"] or 8*2**30, random=16, worst=8)
                except Exception as exc:
                    row["audit"] = dict(failed=repr(exc))
                    print("Audit failed", size, name, b, repr(exc), flush=True)
            record = row["float64"]
            probes.append(row)
            dump(checkpoint, dict(metadata=meta, records=probes, completed_devices=complete))
            check_error(name, record["accuracy_check"]["max_abs"], record["full_batch_nonfinite"])
            if "audit" in row:
                audit_result = row["audit"]
                if "failed" in audit_result:
                    raise RuntimeError(audit_result["failed"])
                st = audit_result["selected_errors"]
                check_error(name, st["quantiles"]["max"], st["nonfinite"])
            if b == old["batch_size"]:
                paper.append(row)
            dump(root/folder/"results.json", dict(metadata=meta, records=paper))
            if next_b is None:
                complete.append(name)
            dump(checkpoint, dict(metadata=meta, records=probes, completed_devices=complete))
            if next_b is None:
                break
            b = next_b


def validation(meta, root):
    peak, val = measured(paper_validation.run_validation, total_points=10000, size="small",
                         backend="cuda", cpu_workers=8, smatrix_subset=90,
                         out_dir=root/"validation")
    for row in val["devices"]:
        stamp(meta, peak, row, "float64/float32", {"method": [row["fp64_reduction"], row["fp32_reduction"]]})
    val["metadata"].update(meta)
    dump(root/"validation/validation.json", val)
    check_error("validation", val["overall_fp64"]["max"], val["overall_fp64"]["n_nonfinite"])
    for device in val["devices"]:
        sm = device.get("smatrix_subset") or {}
        if "sector_t_max_abs" in sm:
            check_error(device["name"], sm["sector_t_max_abs"])


def batch_probes(cfg, shifts, values):
    """Compare the first three rows with newly perturbed stock systems."""
    system = cfg["system"]
    refs = []
    for d in shifts[:3]:
        if cfg["sites"] is not None:
            full = np.zeros(len(system.sites))
            full[cfg["sites"]] = d
            d = full
        ref = batch_large._build_perturbed_ref(system, cfg["params"], d, cfg["matrix_term"])
        refs.append(smatrix_transmission_matrix(kwant.smatrix(
            ref, cfg["energy"], params=cfg["params"], check_hermiticity=cfg["check_hermiticity"])))
    return dict(count=len(refs), max_abs=float(abs(values[:len(refs)] - refs).max()))


def scaling(meta, root):
    src = json.loads((ARCHIVE/"scaling/scaling.json").read_text())
    stock = {r["target"]: r["stock_1core_s_per_dev"] for r in src["batch_scaling"] if r.get("stock_1core_s_per_dev")}
    sizes = {(r["dim"], r["target_sites"]): r for r in src["size_scaling"]}
    peak, data = measured(paper_scaling.run_scaling, sizes=[100,300,1000,3000,10000,30000,100000],
                          batches=[1,8,32,128,512,2048,8192], backend="cuda", cpu_workers=8,
                          points=8, repeats=3, max_cpu_sites=0, stock_per_target=stock, fp64_only=True, probe_batch=batch_probes,
                          skip_sizes={k: r for k, r in sizes.items() if r["status"] == "skipped_cost_guard"},
                          out_dir=root/"scaling")
    data["metadata"].update(meta)
    for row in data["size_scaling"]:
        old = sizes[row["dim"], row["target_sites"]]
        row.pop("cpu_note", None)
        for key in ("cpu_single_s", "cpu_multicore_s", "cpu_note"):
            if key in old:
                row[key] = old[key]
        if row.get("fp64"):
            stamp(meta, peak, row["fp64"], "fp64")
        stamp(meta, peak, row, "fp64", (row.get("fp64") or {}).get("stats"))
    for row in data["batch_scaling"]:
        stamp(meta, peak, row)
    dump(root/"scaling/scaling.json", data)
    for row in data["batch_scaling"]:
        if "stock_probe" in row:
            check_error(row["target"], row["stock_probe"]["max_abs"])
    paper_scaling._write_size_csv(data["size_scaling"], root/"scaling/scaling_size.csv")
    (root/"scaling/scaling_summary.md").write_text(paper_scaling._format_markdown(data))


def majorana(meta, root):
    peak, demo = measured(paper_majorana.run_majorana_demo, backend="cuda", cpu_workers=8, fp64_only=True,
                          out_dir=root/"majorana")
    demo["metadata"].update(meta)
    demo["cpu_extrapolation"] = json.loads((ARCHIVE/"majorana/majorana_demo.json").read_text())["cpu_extrapolation"]
    stamp(meta, peak, demo["fp64"], "fp64")
    dump(root/"majorana/majorana_demo.json", demo)
    check_error("Majorana", demo["validation"]["fp64"]["max"], demo["fp64"]["n_nonfinite"])


def paired_cudss(fn, *args, batch, count):
    """Measure Fig. 6 with and without the residual guard on the same points.

    Both runs start with a new cuDSS solver cache and retain the pre-existing
    adaptive unitarity check. Share only the host cache of lead equations.
    """
    from collections import OrderedDict
    from unittest.mock import patch
    from _kwantgpu import cudss_batch as cb

    name = "batch_devices_cudss" if batch else "scatter_batch_systems"
    solve = getattr(cb, name)
    points, counts = OrderedDict(), []

    def record(*a, **kw):
        kw["point_cache"] = points
        if batch:
            result = solve(*a, **kw)
            stats = result[1]
        else:
            stats = kw.setdefault("stats", {})
            result = solve(*a, **kw)
        # If unitarity promoted the entire group, count it only once.
        # These geometries each have a single shared CSR pattern.
        corrected = count if stats["ir_steps"] else stats["residual_retries"]
        counts.append(dict(corrected=corrected, ir_steps=stats["ir_steps"],
                           residual_retries=stats["residual_retries"],
                           stock_retries=stats["stock_retries"]))
        return result

    with patch.object(cb, name, record):
        peak, checked = measured(fn, *args)
        if not counts:
            return peak, checked  # Automatic route did not use cuDSS.
        control = checked["residual_control"] = dict(
            unit="devices" if batch else "energies", count=count,
            checked_ms=checked["median_ms"], warmup=counts[0], samples=counts[1:])
        counts.clear()
        try:
            with patch.object(cb.BatchedCUDSS, "_check_fp64", lambda *a: None):
                _, old = measured(fn, *args)
            control.update(unchecked_ms=old["median_ms"],
                           unchecked_samples_ms=old["samples_ms"],
                           unchecked_warmup=counts[0], unchecked_samples=counts[1:],
                           max_abs_change=float(abs(checked["out"]-old["out"]).max()))
        except Exception as exc:
            control["unchecked_failed"] = repr(exc)
    return peak, checked


def geometry(meta, root, archive, filename):
    """Reuse geometry and CPU fields only, replacing every GPU observation."""
    from contextlib import ExitStack
    from unittest.mock import patch

    import cupy as cp
    import benchmark_quadtree as qt
    from _kwantgpu import compiled, routing
    from _kwantgpu.scan import Scan

    template = json.loads((QT/archive).read_text())
    rows, vram = [], []
    saved64 = {}
    mode = "strips" if archive == "results.json" else (
        "fp32" if archive.startswith("fp32") else
        "cubes" if "large" not in archive else "large")
    for old in template["records"]:
        label, prec = old["label"], old["precision"]
        dim = int(label[0])
        if mode == "fp32":
            if dim != 3 or old["width"] < 24:
                continue
        elif prec != "float64":
            continue
        n, b, reps = old["n_points"], old["batch_size"], old["repeats"]
        print(label, prec, n, b, flush=True)
        system = bulk(old["width"], old["length"], dim)
        energies = np.linspace(.5, 2.5, n)
        if dim == 3 and not b:
            probe = old.get("cpu_probe", 1 if old["width"] == 32 else 2)
            energies[:probe] = np.linspace(.5, 2.5, 64)[:probe]
        inputs = (energies,) if not b else (
            old["energy"], cp.asarray(np.random.default_rng(42).uniform(-.15, .15, (b, old["sites"])),
                                      dtype=np.float64 if prec == "float64" else np.float32))
        row = {k: v for k, v in old.items() if k.startswith("cpu_") or k in
               ("label", "key", "edge", "width", "length", "sites", "workload", "precision",
                "n_points", "n_points_initial", "batch_size", "batch_size_initial", "repeats",
                "energy", "base_kwant_cpu")}
        cpu = (row["base_kwant_cpu"]["total_ms"] if mode == "strips" else
               row.get("cpu_ms") or row["cpu_per_pt_ms"] * (b or n))
        out, speed, accuracy = {}, {}, {}
        if dim == 3:
            accuracy["max_abs_fp32_vs_fp64"] = None
        def run(order, precision):
            fn = getattr(qt, "run_" + ("chain" if order == "auto_scan" else order) +
                         ("_batch" if b else "_sweep"))
            with ExitStack() as stack:
                if order == "chain":
                    # Temporarily reproduce the archived diagnostic width cap.
                    stack.enter_context(patch.object(compiled, "_chain_blocks", compiled._chain_blocks))
                    qt._lift_chain_cap_for_benchmark()
                    for name in ("_try_quadtree_transmissions", "_try_quadtree_batch_devices"):
                        stack.enter_context(patch.object(Scan, name, lambda *a, **k: None))
                    stack.enter_context(routing.skip_tree())
                if precision == "float64" and (order == "cudss" or mode == "large"):
                    peak, data = paired_cudss(fn, system, *inputs, precision, reps,
                                              batch=bool(b), count=b or n)
                else:
                    peak, data = measured(fn, system, *inputs, precision, reps)
            result = data.pop("out")
            stamp(meta, peak, data, precision)
            vram.append(dict(**peak, label=label, sites=old["sites"], workload=old["workload"],
                             method=order, precision=precision, selected_method=data["selected_method"],
                             chunk_bytes=data["chunk_bytes"], chunk_budget=data["chunk_budget"],
                             peak_memory_mb=data["peak_memory_mb"],
                             commit=meta["commit"], package_path=meta["package_path"]))
            return data, result.get() if hasattr(result, "get") else np.asarray(result)
        methods = ["auto_scan"]
        if mode == "strips":
            methods += ["quadtree", "chain", "cudss"]
        elif mode == "cubes":
            methods.append("cudss")
        for order in methods:
            try:
                row[order], out[order] = run(order, prec)
            except Exception as exc:
                row[order] = dict(failed=repr(exc))
                stamp(meta, {"peak_used_mb": None}, row[order], prec)
                continue
            key = "auto" if order == "auto_scan" else order
            speed[key+"_vs_cpu"] = cpu/row[order]["median_ms"]
            for prev in list(out)[:-1]:
                tag = ("auto" if prev == "auto_scan" else prev) + "_vs_" + key
                accuracy["max_abs_"+tag] = float(abs(out[prev]-out[order]).max())
                speed[tag] = row[order]["median_ms"]/row[prev]["median_ms"]
        auto = row["auto_scan"]
        row.update({k: auto[k] for k in ("commit", "package_path", "selected_method",
                                         "peak_memory_mb", "chunk_bytes", "chunk_budget")})
        if "auto_scan" in out:
            if mode == "large":
                row.update(gpu_source="auto_scan", gpu=auto, gpu_total_ms=auto["median_ms"],
                           gpu_speedup_vs_cpu=speed["auto_vs_cpu"], peak_vram_mb=auto["peak_memory_mb"],
                           cudss_direct=None, auto_route_eligible=True)
                row["gpu_per_device_ms" if b else "gpu_per_point_ms"] = auto["median_ms"]/(b or n)
                speed["gpu_vs_cpu"] = speed["auto_vs_cpu"]
                speed["gpu_batch_vs_cpu" if b else "gpu_sweep_vs_cpu"] = speed["auto_vs_cpu"]
                if b:
                    speed["gpu_per_device_vs_cpu"] = speed["auto_vs_cpu"]
            if mode == "fp32":
                ref_inputs = inputs
                if b:
                    inputs = (old["energy"], cp.asarray(np.random.default_rng(42).uniform(
                        -.15, .15, (b, old["sites"]))))
                reference, values = run("auto_scan", "float64")
                inputs = ref_inputs
                row.update(fp32=auto, fp64_reference_single_call_ms=reference["samples_ms"][0])
                if dim == 3:
                    row.update(gpu_source="auto_scan",
                               fp64_reference=dict(reference, single_call_ms=reference["samples_ms"][0]))
                    if b:
                        row["auto_route_eligible"] = True
                    else:
                        speed["fp32_per_point_vs_cpu"] = speed["auto_vs_cpu"]
                speed["fp32_vs_cpu"] = speed["auto_vs_cpu"]
                accuracy["max_abs_fp32_vs_fp64"] = float(abs(out["auto_scan"]-values).max())
            elif prec == "float64":
                saved64[label, b] = out["auto_scan"]
            elif (label, b) in saved64:
                accuracy["max_abs_fp32_vs_fp64"] = float(abs(out["auto_scan"]-saved64[label,b]).max())
            if dim == 2 and prec == "float64":
                if b:
                    cfg = dict(system=system, energy=inputs[0], params={}, matrix_term=None,
                               sites=None, check_hermiticity=True)
                    probe = batch_probes(cfg, cp.asnumpy(inputs[1][:3]), out["auto_scan"])
                    accuracy["max_abs_auto_vs_cpu_device"] = probe["max_abs"]
                else:
                    ids = [0, len(energies)//2, len(energies)-1]
                    ref = [smatrix_transmission_matrix(kwant.smatrix(system, energies[i])) for i in ids]
                    accuracy["max_abs_auto_vs_cpu_probe"] = float(abs(out["auto_scan"][ids] - ref).max())
            if dim == 3 and mode != "fp32":
                # Accuracy probes are untimed. Use the same perturbed device
                # for both precisions and the same reference CPU times on both GPUs.
                sample = "device0" if b else "probe"
                if prec == "float64":
                    if b:
                        ref = batch_large._build_perturbed_ref(system, {}, cp.asnumpy(inputs[1][0]), None)
                        probe = [smatrix_transmission_matrix(kwant.smatrix(ref, inputs[0]))]
                    else:
                        probe = [smatrix_transmission_matrix(kwant.smatrix(system, e))
                                 for e in inputs[0][:old["cpu_probe"]]]
                    saved64[label, sample] = np.asarray(probe)
                probe = saved64.get((label, sample))
                if probe is not None:
                    for order, vals in out.items():
                        tag = "auto" if order == "auto_scan" else order
                        err = float(abs(vals[:len(probe)] - probe).max())
                        accuracy[f"max_abs_{tag}_vs_cpu_{sample}"] = err
                        if tag == "auto" and mode == "large":
                            accuracy[f"max_abs_gpu_vs_cpu_{sample}"] = err
                if accuracy.get("max_abs_fp32_vs_fp64") is not None:
                    for prev in rows:
                        if (prev["label"], prev["batch_size"]) == (label, b):
                            prev["accuracy"]["max_abs_fp32_vs_fp64"] = accuracy["max_abs_fp32_vs_fp64"]
        row.update(speedups=speed, accuracy=accuracy)
        rows.append(row)
        dump(root/filename, dict(metadata=meta, records=rows, vram_records=vram))
        if "auto_scan" not in out:
            raise RuntimeError(auto["failed"])
        if prec == "float64":
            for key, error in accuracy.items():
                if key.startswith("max_abs_auto_vs_cpu"):
                    check_error(label, error)


def mixed_control(meta, root, stop):
    """Optional mixed-precision checks after all required observations."""
    import cupy as cp
    from _kwantgpu.scan import Scan
    rows = []
    for size, mod in (("large", batch_large), ("medium", batch_medium)):
        for name, cfg in mod.DEVICE_CONFIG.items():
            if time() + 150 >= stop:
                return
            print("mixed control", size, name, flush=True)
            sys, spec = build_device(name, size=size)
            ref, _ = runner.run_stock_single(sys, spec)
            peak, sweep = measured(runner.run_scan_benchmark, sys, spec, precision="mixed",
                                   backend="cuda", repeats=3, warmup=1, ref_t=ref)
            stamp(meta, peak, sweep)
            check_error(name, sweep["accuracy"]["max_abs"], sweep["accuracy"]["n_nonfinite"])
            b, i = cfg["batch"], len(spec["params"])//2
            samples = np.random.default_rng(20261219 + sum(map(ord, name))*131)
            d = cfg["disorder"] * samples.standard_normal((b, len(sys.sites)))
            delta = cp.asarray(d)
            term = TAU_Z if cfg["bdg"] else None
            e, params = spec["energies"][i], spec["params"][i]
            scan = Scan(sys, compile=True, precision="mixed", check_hermiticity=spec["check_hermiticity"])
            peak, (y, row) = measured(mod._time_gpu_call,
                lambda: scan.batch_devices(e, params=params, onsite_deltas=delta, matrix_term=term, out="cupy"),
                repeats=3)
            row.update(device=name, size=size, batch_size=b, sweep=sweep, stats=dict(scan.stats))
            stamp(meta, peak, row, "mixed")
            ref = []
            for shift in d[:3]:
                f = mod._build_perturbed_ref(sys, params, shift, term)
                ref.append(smatrix_transmission_matrix(kwant.smatrix(
                    f, e, params=params, check_hermiticity=spec["check_hermiticity"])))
            row["max_abs"] = float(abs(y[:3].get()-ref).max())
            rows.append(row)
            dump(root/"mixed_control.json", dict(metadata=meta, records=rows))
            check_error(name, row["max_abs"], int((~cp.isfinite(y)).sum()))
            scan.clear()


def main():
    # Stock validation starts CPU workers while the CUDA memory sampler runs.
    # Avoid forking a process that has already initialized the CUDA runtime.
    import multiprocessing
    multiprocessing.set_start_method("spawn")
    stop = float(os.getenv("SLURM_JOB_END_TIME", time() + 3500))
    import cupy as cp
    parser = argparse.ArgumentParser()
    parser.add_argument("gpu", choices=["h100", "a100"])
    parser.add_argument("commit")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.commit):
        parser.error("Pass the full reviewed Git hash")
    if Path(_kwantgpu.__file__).resolve().parent.parent != Path.cwd().resolve():
        raise RuntimeError("Imported a different package checkout")
    verified = verify_manifest(args.commit)
    props = cp.cuda.runtime.getDeviceProperties(0)
    if args.gpu.upper() not in props["name"].decode() or props["totalGlobalMem"] < (
            75 if args.gpu == "h100" else 37)*2**30:
        raise RuntimeError("Expected a full GPU of the requested type")
    root = Path(f"results/paper-{args.gpu}-v2")
    root.mkdir(parents=True, exist_ok=True)
    metadata = root/"metadata.json"
    if any(root.iterdir()) and (not metadata.exists() or
                               json.loads(metadata.read_text())["commit"] != args.commit):
        raise RuntimeError("Output directory contains another revision")
    meta = dict(runner._collect_metadata(), commit=args.commit, package_path=_kwantgpu.__file__,
                reference=str(ARCHIVE), job=os.environ.get("SLURM_JOB_ID"),
                memory="device-wide peak sampled every 20 ms, per benchmark invocation")
    meta.update(verified, git_commit=args.commit, cpu_model=runner._read_cpu_model(),
                cuda_runtime=cp.cuda.runtime.runtimeGetVersion(), cuda_driver=cp.cuda.runtime.driverGetVersion())
    if args.commit == "9e4297fe695b6595deff797984fd15641cd5499a":
        meta["published_commit"] = "5c437351e3091fd6b2c5bee919ccc91aa9d6c7d4"
    if metadata.exists():
        previous = json.loads(metadata.read_text())
        for k in ("jobs", "stock_spot_checks_ms", "completed", "invocations"):
            if k in previous:
                meta[k] = previous[k]
    meta.setdefault("jobs", []).append(meta["job"])
    meta.setdefault("invocations", []).append({k: meta[k] for k in
        ("job", "hostname", "gpu_name", "cpu_model", "driver_sha256")})
    done = meta.setdefault("completed", {})
    print(meta, flush=True)
    dump(metadata, meta)

    def stage(label, fn, *args):
        if label in done:
            return
        t = perf_counter()
        fn(meta, root, *args)
        done[label] = dict(job=meta["job"], wall_s=perf_counter()-t)
        dump(metadata, meta)
    for size in ("medium", "large"):
        stage("sweeps_"+size, sweeps, size)
        stage("batch_"+size, disorder, size)
    stage("scaling", scaling)
    stage("majorana", majorana)
    for source in ("results.json", "cudss_3d_h100.json", "cudss_3d_large_h100.json"):
        filename = ("quadtree_"+args.gpu+".json" if source == "results.json"
                    else source.replace("h100", args.gpu))
        stage(filename, geometry, source, filename)
    stage("validation", validation)
    if args.gpu == "h100":
        stage("fp32_scaling_h100.json", geometry, "fp32_scaling_h100.json", "fp32_scaling_h100.json")
    if time() + 300 < stop:
        stage("mixed_control", mixed_control, stop)


if __name__ == "__main__":
    main()
