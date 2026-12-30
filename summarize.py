"""Summarize benchmark.py or sweep.py JSON lines output."""
import json
import statistics
import sys
from collections import defaultdict


def summarize(path):
    with open(path) as stream:
        raw = list(map(json.loads, stream))
    print(path)
    if "seconds" in raw[0]:
        print("backend      total (s)   first (s)   median later (ms)   max |ΔS|")
        for name in raw[0]["seconds"]:
            times = [r["seconds"][name] for r in raw]
            err = max(r["max_error"][name] for r in raw)
            median = statistics.median(times[1:]) * 1000 if len(times) > 1 else float("nan")
            print(f"{name:10}  {sum(times):9.3f}  {times[0]:10.3f}  {median:18.2f}  {err:9.2e}")
        return

    groups = defaultdict(list)
    for row in raw:
        if row["repeat"] >= 0:
            groups[row["n"], row["backend"]].append(row)
    print("     n  backend    runs  total ms   solver  analysis  factor    solve   GPU flops   max |ΔS|")
    for (n, backend), rows in groups.items():
        times = [statistics.median(r[k] for r in rows) * 1000 for k in
                 ("total_s", "backend_s", "analysis_s", "factor_s", "solve_s")]
        offload = sum(r["offloaded_flops"] for r in rows) if "offloaded_flops" in rows[0] else "-"
        error = max(r["max_error"] for r in rows)
        print(f"{n:6d}  {backend:10} {len(rows):4d}",
              *(f"{t:8.2f}" for t in times), f"{offload:>10}  {error:.2e}")


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        summarize(filename)
