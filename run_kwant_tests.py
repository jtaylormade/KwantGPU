#!/usr/bin/env python
"""Run Kwant's installed test suite against kwantgpu and count cuDSS solves.

Modes
  stock        pytest --pyargs kwant, nothing patched (baseline).
  activated    the same suite inside kwantgpu.activated(), so every
               kwant.smatrix / kwant.solvers.default.smatrix lookup goes
               through kwantgpu.smatrix.
  cuda-fixture kwant.solvers.tests.test_solvers with its ``smatrix`` fixture
               returning kwantgpu.smatrix instead of a per-solver bound
               method (those instances are not reached by activated()).
               Only tests requesting ``smatrix`` run, and only one solver
               parametrization (mumps() if available, else sparse()).
               Test bodies and assertions are untouched.

Extra arguments are passed to pytest (use ``--`` to separate if needed).
Set KWANTGPU_BACKEND (auto|cpu|cuda) in the environment to select the path.

GPU solve counting wraps the _kwantgpu entry points that execute a cuDSS
solve (or the Schur factorization that replaces it):
  reuse.ReusingSolver._cuda, cuda_lane.SparseLane.solve,
  schur.SchurLane.solve, wire_cuda.WireLane.submit.
Each call is attributed to the running test's node id.
"""
import argparse
import functools
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict

import pytest

SOLVER_TESTS = "kwant.solvers.tests.test_solvers"


class GpuCounter:
    """Wrap _kwantgpu cuDSS entry points and attribute calls to tests."""

    SITES = [
        ("_kwantgpu.reuse", "ReusingSolver", "_cuda"),
        ("_kwantgpu.cuda_lane", "SparseLane", "solve"),
        ("_kwantgpu.schur", "SchurLane", "solve"),
        ("_kwantgpu.wire_cuda", "WireLane", "submit"),
    ]

    def __init__(self):
        self.current = "<outside-test>"
        self.by_site = Counter()
        self.failures = Counter()
        self.by_test = defaultdict(Counter)
        self.installed = []

    def install(self):
        import importlib

        for module_name, cls_name, attr in self.SITES:
            try:
                module = importlib.import_module(module_name)
            except ImportError as exc:  # optional module missing
                self.installed.append(f"{module_name}: not importable ({exc})")
                continue
            cls = getattr(module, cls_name)
            original = cls.__dict__[attr]
            site = f"{module_name.split('.', 1)[1]}.{cls_name}.{attr}"
            setattr(cls, attr, self._wrap(original, site))
            self.installed.append(site)

    def _wrap(self, func, site):
        counter = self

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            counter.by_site[site] += 1
            counter.by_test[counter.current][site] += 1
            try:
                return func(*args, **kwargs)
            except BaseException:
                counter.failures[site] += 1
                raise
        return wrapper

    @property
    def total(self):
        return sum(self.by_site.values())


class RunnerPlugin:
    def __init__(self, counter, mode):
        self.counter = counter
        self.mode = mode
        self.outcomes = {}
        self.durations = {}
        self.deselected = 0
        self.fixture_overrides = 0
        self.kept_solver = None

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        self.counter.current = item.nodeid
        try:
            return (yield)
        finally:
            self.counter.current = "<outside-test>"

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.outcome != "passed":
            outcome = report.outcome
            if hasattr(report, "wasxfail"):
                outcome = "xpassed" if report.passed else "xfailed"
            if report.when != "call":
                outcome = {"failed": "error"}.get(outcome, outcome)
            # Keep the first non-pass (setup error) or the call result.
            if self.outcomes.get(report.nodeid) in (None, "passed"):
                self.outcomes[report.nodeid] = outcome
        if report.when == "call":
            self.durations[report.nodeid] = round(report.duration, 4)

    # --- cuda-fixture mode only -------------------------------------------

    def pytest_collection_modifyitems(self, config, items):
        if self.mode != "cuda-fixture":
            return
        try:
            import kwant.solvers.mumps  # noqa: F401
            self.kept_solver = ("mumps", {})
        except ImportError:
            self.kept_solver = ("sparse", {})
        keep, drop = [], []
        for item in items:
            params = getattr(getattr(item, "callspec", None), "params", {})
            uses = "smatrix" in getattr(item, "fixturenames", ())
            same = params.get("solver", self.kept_solver) == self.kept_solver
            (keep if uses and same else drop).append(item)
        if drop:
            config.hook.pytest_deselected(items=drop)
        self.deselected = len(drop)
        items[:] = keep

    @pytest.hookimpl(wrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        result = yield
        if (self.mode == "cuda-fixture" and fixturedef.argname == "smatrix"
                and request.node.module.__name__ == SOLVER_TESTS):
            import kwantgpu

            result = kwantgpu.smatrix
            fixturedef.cached_result = (result, fixturedef.cache_key(request), None)
            self.fixture_overrides += 1
        return result


def versions():
    out = {"python": sys.version.split()[0], "platform": platform.platform(),
           "pytest": pytest.__version__}
    for name in ("kwant", "numpy", "scipy", "cupy", "nvmath"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=__doc__.split("\n", 2)[2])
    parser.add_argument("--mode", required=True, choices=("stock", "activated", "cuda-fixture"))
    parser.add_argument("--output", required=True, help="path of the JSON report")
    args, extra = parser.parse_known_args(argv)
    if extra[:1] == ["--"]:
        extra = extra[1:]

    import kwant
    stock_smatrix = kwant.smatrix
    import kwantgpu  # importing does not modify kwant

    counter = GpuCounter()
    counter.install()
    plugin = RunnerPlugin(counter, args.mode)

    target = SOLVER_TESTS if args.mode == "cuda-fixture" else "kwant"
    pytest_args = ["-p", "no:cacheprovider", "--pyargs", target, *extra]

    start = time.time()
    if args.mode == "activated":
        with kwantgpu.activated():
            assert kwant.smatrix is kwantgpu.smatrix
            code = pytest.main(pytest_args, plugins=[plugin])
    else:
        assert kwant.smatrix is stock_smatrix
        code = pytest.main(pytest_args, plugins=[plugin])
    elapsed = time.time() - start
    assert kwant.smatrix is stock_smatrix, "kwant.smatrix was not restored"

    tests = {node: dict(sites) for node, sites in counter.by_test.items()
             if node != "<outside-test>"}
    report = {
        "mode": args.mode,
        "pytest_args": pytest_args,
        "exit_code": int(code),
        "elapsed_s": round(elapsed, 2),
        "env": {k: os.environ.get(k) for k in
                ("KWANTGPU_BACKEND", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS",
                 "PYTHONHASHSEED", "LD_PRELOAD")},
        "cuda_available": kwantgpu.cuda_available(),
        "versions": versions(),
        "summary": dict(Counter(plugin.outcomes.values())),
        "tests_run": len(plugin.outcomes),
        "gpu_solve_calls": counter.total,
        "gpu_solve_calls_by_site": dict(counter.by_site),
        "gpu_solve_failures_by_site": dict(counter.failures),
        "gpu_solve_calls_outside_tests": dict(counter.by_test.get("<outside-test>", {})),
        "tests_invoking_gpu_solve": len(tests),
        "gpu_solve_calls_by_test": dict(sorted(tests.items())),
        "instrumented_sites": counter.installed,
        "cuda_fixture": ({"kept_solver_param": list(plugin.kept_solver or ()),
                          "deselected": plugin.deselected,
                          "smatrix_fixture_overrides": plugin.fixture_overrides}
                         if args.mode == "cuda-fixture" else None),
        "non_passing": {n: o for n, o in sorted(plugin.outcomes.items()) if o != "passed"},
        "outcomes": dict(sorted(plugin.outcomes.items())),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"[run_kwant_tests] mode={args.mode} exit={int(code)} tests={len(plugin.outcomes)} "
          f"{report['summary']} gpu_solve_calls={counter.total} "
          f"tests_invoking_gpu={len(tests)} -> {args.output}")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
