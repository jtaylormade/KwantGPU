"""Measure steady cuDSS throughput and sampled GPU activity on a dedicated GPU."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
from time import time

import numpy as np

from benchmark_pipeline import sweep_points
from wire_grid import benchmark_grid
from wire_sweep import wire_sweep


def profile(reference, streams, repeats):
    # Repeat the exact stock path with re-use disabled to obtain a long
    # sampling interval. No reference results participate in the calculation.
    gates, bonds = sweep_points(48)
    points = list(zip(gates, bonds)) * repeats
    grid = benchmark_grid(256)
    cmd = ["nvidia-smi", "-i", "0", "-lms", "100", "--format=csv,noheader,nounits",
           "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        try:
            start = time()
            results, stats = wire_sweep(grid, points, streams=streams, fork_setup=True,
                                        reuse_gates=False)
        finally:
            proc.terminate()
            rows, _ = proc.communicate()
    with np.load(reference) as ref:
        for key, value in (("width", 256), ("gates", gates), ("bonds", bonds)):
            np.testing.assert_array_equal(ref[key], value)
        true_s, true_t = ref["matrices"], ref["transmissions"]
    error_s = error_t = 0.
    for i, smat in enumerate(results):
        error_s = max(error_s, float(np.max(abs(smat.data - true_s[i % 48]))))
        error_t = max(error_t, abs(smat.transmission(1, 0) - true_t[i % 48]))
    if max(error_s, error_t) >= 1e-8:
        raise ArithmeticError("Mismatch with MUMPS")
    samples = []
    for row in rows.splitlines():
        stamp, gpu, memory, used, power = row.split(", ")
        at = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp() - start
        samples.append([at, int(gpu), int(memory), int(used), float(power)])
    reads = stats["gpu_read_s"]
    # Allow one second of sustained work for the driver's rolling counters.
    steady = [s for s in samples if reads[0] + 1 <= s[0] <= reads[-1]]
    if not steady:
        raise RuntimeError("Too few steady samples")
    return dict(streams=streams, points=len(points), factors=stats["gpu_factors"],
                first_read_s=reads[0], last_read_s=reads[-1],
                mean_interval_ms=1000 * (reads[-1] - reads[0]) / (len(reads) - 1),
                dense_median_s=stats["dense_median_s"], steady_count=len(steady),
                mean_gpu_busy_pct=float(np.mean([s[1] for s in steady])),
                mean_memory_busy_pct=float(np.mean([s[2] for s in steady])),
                peak_sampled_mib=max(s[3] for s in samples), max_error_s=error_s,
                max_error_t=error_t, max_unitarity_error=stats["max_unitarity_error"],
                columns=["time_s", "gpu_pct", "memory_pct", "used_mib", "power_w"],
                samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streams", type=int, default=2)
    parser.add_argument("--repeats", type=int, choices=range(4, 11), default=6)
    parser.add_argument("--reference", type=Path, required=True)
    print(json.dumps(profile(**vars(parser.parse_args())), allow_nan=False, indent=2))
