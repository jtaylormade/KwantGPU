"""CPU correctness tests for TransportPipeline against kwant.solvers.mumps.smatrix.

Run with KWANT_GPU_TESTS=1 to include the cuDSS backend.
"""
import os
import threading

import kwant
import numpy as np
import pytest
from kwant.solvers import mumps
from kwant.solvers.common import SMatrix

from pipeline import TransportPipeline


gpu = pytest.mark.skipif(os.getenv("KWANT_GPU_TESTS") != "1", reason="requires CUDA")
backends = ["mumps", pytest.param("cudss", marks=gpu)]

SQ = kwant.lattice.square(norbs=1)


@pytest.fixture(params=backends)
def backend(request):
    return request.param


# ---------------------------------------------------------------- model

def _build(width=4, length=4):
    """Three-terminal square-lattice system with parameter-dependent leads.

    Scattering region: onsite ``4 - u + v*y*(1 + x)`` and complex hopping
    ``-exp(i*phi*y_mid)`` (a Peierls phase, so the Hamiltonian is genuinely complex).
    All three leads share the hopping and have onsite ``4 - mu``, so their channel
    counts are controlled by ``mu`` and the energy. Lead 2 is narrower than leads 0, 1.
    """
    def onsite(site, u, v):
        x, y = site.pos
        return 4 - u + v * y * (1 + x)

    def hop(a, b, phi):
        return -np.exp(1j * phi * (a.pos[1] + b.pos[1]) / 2)

    def lead_onsite(site, mu):
        return 4 - mu

    syst = kwant.Builder()
    syst[(SQ(x, y) for x in range(length) for y in range(width))] = onsite
    syst[SQ.neighbors()] = hop

    left = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    left[(SQ(0, y) for y in range(width))] = lead_onsite
    left[SQ.neighbors()] = hop
    syst.attach_lead(left)
    syst.attach_lead(left.reversed())

    top = kwant.Builder(kwant.TranslationalSymmetry((0, 1)))
    top[(SQ(x, 0) for x in range(1, 3))] = lead_onsite
    top[SQ.neighbors()] = hop
    syst.attach_lead(top)
    return syst.finalized()


def _build_parameterless(width=3, length=3):
    """Same topology, but no parameters at all and a constant complex hopping."""
    phase = np.exp(0.3j)
    syst = kwant.Builder()
    syst[(SQ(x, y) for x in range(length) for y in range(width))] = lambda s: 2 + 0.1 * s.pos[1]
    syst[SQ.neighbors()] = lambda a, b: -phase if a.pos[1] == b.pos[1] else -1.0
    left = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
    left[(SQ(0, y) for y in range(width))] = 2.0
    left[SQ.neighbors()] = lambda a, b: -phase if a.pos[1] == b.pos[1] else -1.0
    syst.attach_lead(left)
    syst.attach_lead(left.reversed())
    return syst.finalized()


@pytest.fixture(scope="module")
def fsyst():
    return _build()


def P(u, mu, v=0.1, phi=0.2):
    return dict(u=u, v=v, phi=phi, mu=mu)


# (energy, params); lead channel counts in the comment, from a local Kwant 1.5 run.
SCENARIOS = [
    (-0.5, P(2.0, 2.0)),            # 2, 2, 1
    (-0.45, P(2.0, 2.0)),           # energy step, same structure
    (0.5, P(3.0, 3.0, phi=0.4)),    # 3, 3, 2
    (-1.5, P(2.5, 2.0, v=0.2)),     # 1, 1, 0: top lead has no modes
    (-2.5, P(2.0, 2.0)),            # no modes at all
    (-0.5, P(1.5, 5.0, phi=-0.3)),  # lead parameter alone changes the mode count
    (-0.5, P(2.0, 0.5)),            # no modes (lead parameter)
    (-0.5, P(2.0, 2.0, phi=0.0)),   # real hopping back again
    (-0.5, P(2.0, 2.0)),            # exact repeat of the first point
]


# ---------------------------------------------------------------- helpers

def assert_same_smatrix(actual, expected):
    assert isinstance(actual, SMatrix)
    assert list(actual.in_leads) == list(expected.in_leads)
    assert list(actual.out_leads) == list(expected.out_leads)
    assert actual.data.shape == expected.data.shape
    np.testing.assert_allclose(actual.data, expected.data, rtol=1e-8, atol=1e-10)
    np.testing.assert_array_equal(actual.sizes, expected.sizes)
    assert actual.current_conserving == expected.current_conserving
    assert len(actual.lead_info) == len(expected.lead_info)
    for got, want in zip(actual.lead_info, expected.lead_info):
        assert (got is None) == (want is None)
        for name in ("momenta", "velocities"):
            if hasattr(want, name):
                np.testing.assert_allclose(getattr(got, name), getattr(want, name), atol=1e-10)
    for lead in expected.in_leads:
        assert actual.num_propagating(lead) == expected.num_propagating(lead)
    for out in expected.out_leads:
        for inn in expected.in_leads:
            assert actual.transmission(out, inn) == pytest.approx(
                expected.transmission(out, inn), abs=1e-9)


def reference(syst, energy, **kwargs):
    """Kwant's own result. Call it *before* opening a pipeline, never while one may be
    solving: the sequential MUMPS library is not thread-safe across instances."""
    return mumps.smatrix(syst, energy, **kwargs)


def run(pipe, energy, **kwargs):
    return pipe.submit(energy, **kwargs).result(timeout=10)


# ---------------------------------------------------------------- tests

def test_scenarios_exercise_the_intended_physics(fsyst):
    """Guards the model itself: zero modes, several channel counts, complex S."""
    shapes = {reference(fsyst, e, params=p).data.shape[0] for e, p in SCENARIOS}
    assert 0 in shapes and len(shapes - {0}) >= 3
    full = reference(fsyst, -0.5, params=P(2.0, 2.0))
    assert [full.num_propagating(i) for i in range(3)] == [2, 2, 1]
    assert np.abs(full.data.imag).max() > 1e-3
    none = reference(fsyst, -1.5, params=P(2.5, 2.0, v=0.2))
    assert [none.num_propagating(i) for i in range(3)] == [1, 1, 0]


def test_changing_energies_and_parameters(fsyst, backend):
    """Sequential submits on one pipeline, awaited one by one."""
    expected = [reference(fsyst, e, params=p) for e, p in SCENARIOS]
    with TransportPipeline(fsyst, backend=backend) as pipe:
        actual = [run(pipe, e, params=p, check_hermiticity=True) for e, p in SCENARIOS]
    for got, want in zip(actual, expected):
        assert_same_smatrix(got, want)


def test_many_in_flight_futures_each_get_their_own_result(fsyst, backend):
    expected = [reference(fsyst, e, params=p) for e, p in SCENARIOS]
    with TransportPipeline(fsyst, backend=backend) as pipe:
        futures = [pipe.submit(e, params=p, check_hermiticity=True) for e, p in SCENARIOS]
        results = [future.result(timeout=10) for future in futures]
    for got, want in zip(results, expected):
        assert_same_smatrix(got, want)


@pytest.mark.parametrize("energy", [-0.5, 0.5])
def test_energy_sweep_at_fixed_params(fsyst, backend, energy):
    params = P(2.5, 3.0)
    energies = [float(e) for e in energy + np.linspace(0, 0.3, 4)]
    expected = [reference(fsyst, e, params=params) for e in energies]
    with TransportPipeline(fsyst, backend=backend) as pipe:
        actual = [run(pipe, e, params=params) for e in energies]
    for got, want in zip(actual, expected):
        assert_same_smatrix(got, want)


@pytest.mark.parametrize("in_leads,out_leads", [
    (None, None),
    ([0], None),
    (None, [1, 2]),
    ([0], [1]),
    ([2], [0, 1]),
    ([0, 2], [1]),
    ([1], [1]),
    ([0, 1, 2], [0, 1, 2]),
    ([0, 1], [2]),
])
@pytest.mark.parametrize("energy,params", [
    (-0.5, P(2.0, 2.0)),            # every lead selection with modes
    (-1.5, P(2.5, 2.0, v=0.2)),     # lead 2 has none
])
def test_lead_selections(fsyst, backend, in_leads, out_leads, energy, params):
    kwargs = dict(params=params, in_leads=in_leads, out_leads=out_leads)
    expected = reference(fsyst, energy, **kwargs)
    with TransportPipeline(fsyst, backend=backend) as pipe:
        actual = run(pipe, energy, **kwargs, check_hermiticity=True)
    assert_same_smatrix(actual, expected)


def test_lead_selection_without_modes(fsyst, backend):
    kwargs = dict(params=P(2.0, 0.5), in_leads=[0, 2], out_leads=[1])
    expected = reference(fsyst, -0.5, **kwargs)
    with TransportPipeline(fsyst, backend=backend) as pipe:
        actual = run(pipe, -0.5, **kwargs)
    assert expected.data.shape == (0, 0)
    assert_same_smatrix(actual, expected)


def test_changing_lead_selection_between_submits(fsyst, backend):
    """Different selections change matrix shape; later requests must not see earlier ones."""
    selections = [(None, None), ([0], [1]), ([2], [0, 1]), (None, None), ([1], None)]
    energy, params = -0.5, P(2.0, 2.0)
    expected = [reference(fsyst, energy, params=params, in_leads=i, out_leads=o)
                for i, o in selections]
    with TransportPipeline(fsyst, backend=backend) as pipe:
        futures = [pipe.submit(energy, params=params, in_leads=i, out_leads=o)
                   for i, o in selections]
        results = [future.result(timeout=10) for future in futures]
    for got, want in zip(results, expected):
        assert_same_smatrix(got, want)


@pytest.mark.parametrize("check", [True, False])
def test_check_hermiticity_flag_is_accepted(fsyst, backend, check):
    energy, params = -0.5, P(2.0, 2.0)
    expected = reference(fsyst, energy, params=params, check_hermiticity=check)
    with TransportPipeline(fsyst, backend=backend) as pipe:
        actual = run(pipe, energy, params=params, check_hermiticity=check)
    assert_same_smatrix(actual, expected)


def test_optional_arguments_default_to_none(backend):
    """No params, no lead lists, no check_hermiticity; complex constant hopping."""
    syst = _build_parameterless()
    energies = (-1.0, -0.5, 0.0, 0.6)
    expected = [reference(syst, e) for e in energies]
    with TransportPipeline(syst, backend=backend) as pipe:
        actual = [run(pipe, e) for e in energies]
    for got, want in zip(actual, expected):
        assert_same_smatrix(got, want)
    assert np.abs(expected[-1].data.imag).max() > 1e-6


def test_complex_hopping_matters(fsyst, backend):
    """The Peierls phase must reach the solver: different phi, different S."""
    energy = -0.5
    want_a = reference(fsyst, energy, params=P(2.0, 2.0, phi=0.0))
    want_b = reference(fsyst, energy, params=P(2.0, 2.0, phi=0.15))
    with TransportPipeline(fsyst, backend=backend) as pipe:
        a = run(pipe, energy, params=P(2.0, 2.0, phi=0.0))
        b = run(pipe, energy, params=P(2.0, 2.0, phi=0.15))
    assert_same_smatrix(a, want_a)
    assert_same_smatrix(b, want_b)
    assert np.abs(a.data - b.data).max() > 1e-3


def test_lead_parameters_are_not_stale(fsyst, backend):
    """Only a lead-only parameter (mu) changes; scattering-region u/v/phi stay put."""
    energy = -0.5
    all_params = [P(2.0, mu) for mu in (2.0, 3.0, 5.0, 0.5, 2.0)]
    expected = [reference(fsyst, energy, params=p) for p in all_params]
    with TransportPipeline(fsyst, backend=backend) as pipe:
        actual = [run(pipe, energy, params=p) for p in all_params]
    for got, want in zip(actual, expected):
        assert_same_smatrix(got, want)


def test_submit_snapshots_params_dict_and_lead_lists(fsyst, backend):
    """Mutating the caller's dict and lists after submit must not change queued work.

    The first job blocks inside Kwant (a float subclass whose arithmetic waits on an
    event), so the second job is still unprocessed when its inputs are mutated.
    """
    release = threading.Event()

    class Blocker(float):
        def __rsub__(self, other):  # called by `4 - u` in the onsite function
            release.wait(timeout=5)
            return float.__rsub__(self, other)

    energy = -0.5
    blocked_params = P(2.0, 2.0)
    blocked_params["u"] = Blocker(2.0)

    params = P(2.0, 2.0)
    original = dict(params)
    in_leads, out_leads = [0], [1, 2]
    want_first = reference(fsyst, energy, params=P(2.0, 2.0))
    want_second = reference(fsyst, energy, params=original, in_leads=[0], out_leads=[1, 2])
    with TransportPipeline(fsyst, backend=backend) as pipe:
        first = pipe.submit(energy, params=blocked_params)
        second = pipe.submit(energy, params=params, in_leads=in_leads, out_leads=out_leads,
                             check_hermiticity=True)
        params.update(u=3.5, mu=4.0, phi=-1.0)
        params["extra"] = 1.0
        in_leads[:] = [2]
        out_leads.clear()
        out_leads.append(0)
        release.set()
        got_first = first.result(timeout=10)
        got_second = second.result(timeout=10)
    assert_same_smatrix(got_first, want_first)
    assert_same_smatrix(got_second, want_second)
    # The caller's own objects are left as the caller modified them.
    assert in_leads == [2] and out_leads == [0] and params["u"] == 3.5


def test_params_dict_mutated_between_submits(fsyst, backend):
    """The common sweep idiom: one dict, mutated in place between submits."""
    sweep = list(zip((-0.5, -0.4, -0.3, 0.0), (2.0, 2.5, 3.0, 3.5)))
    expected = [reference(fsyst, e, params=P(step, step)) for e, step in sweep]
    params = P(2.0, 2.0)
    with TransportPipeline(fsyst, backend=backend) as pipe:
        futures = []
        for energy, step in sweep:
            params["u"] = step
            params["mu"] = step
            futures.append(pipe.submit(energy, params=params))
    for want, future in zip(expected, futures):
        assert_same_smatrix(future.result(timeout=10), want)


def test_queue_drains_on_exit(fsyst, backend):
    expected = [reference(fsyst, e, params=p) for e, p in SCENARIOS]
    with TransportPipeline(fsyst, backend=backend) as pipe:
        futures = [pipe.submit(e, params=p) for e, p in SCENARIOS]
    # No waiting on the futures before leaving the with-block.
    assert all(future.done() for future in futures)
    for want, future in zip(expected, futures):
        assert_same_smatrix(future.result(timeout=10), want)


def test_empty_pipeline_exits_cleanly(fsyst, backend):
    with TransportPipeline(fsyst, backend=backend):
        pass


def test_pipeline_is_reusable_across_instances(fsyst, backend):
    energy, params = 0.5, P(3.0, 3.0)
    expected = reference(fsyst, energy, params=params)
    for _ in range(2):
        with TransportPipeline(fsyst, backend=backend) as pipe:
            assert_same_smatrix(run(pipe, energy, params=params), expected)
