"""Tests for kwantgpu drop-in modes: CLI launcher, activated() context, and module alias."""
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import kwant
import kwant.builder
import kwant.lattice
import kwant.physics
import kwant.solvers.common
import kwant.solvers.default
import kwant.solvers.mumps
import numpy as np
import pytest

import kwantgpu

REPO_ROOT = Path(__file__).resolve().parent
ENERGY = 1.5
GATE = 0.15


@pytest.fixture(autouse=True)
def _guard_kwant_bindings():
    """Keep test isolation if an activated() assertion fails mid-test."""
    orig_top = kwant.smatrix
    orig_default = kwant.solvers.default.smatrix
    try:
        yield
    finally:
        kwant.smatrix = orig_top
        kwant.solvers.default.smatrix = orig_default


def _tiny_wire(kwant_mod=kwant):
    """Build a tiny 3x4 two-lead square-lattice wire for fast CPU tests."""
    lat = kwant_mod.lattice.square(norbs=1)
    syst = kwant_mod.Builder()
    for x in range(4):
        for y in range(3):
            syst[lat(x, y)] = (
                lambda site, gate: 4.0 + gate + 0.1 * site.pos[0] + 0.05 * site.pos[1]
            )
    syst[lat.neighbors()] = -1.0
    lead = kwant_mod.Builder(kwant_mod.TranslationalSymmetry((-1, 0)))
    lead[(lat(0, y) for y in range(3))] = 4.0
    lead[lat.neighbors()] = -1.0
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def _same_smatrix(out, ref):
    assert isinstance(out, kwant.solvers.common.SMatrix)
    assert out.in_leads == ref.in_leads
    assert out.out_leads == ref.out_leads
    assert out.current_conserving == ref.current_conserving
    np.testing.assert_allclose(out.data, ref.data, atol=1e-9, rtol=0)
    for i in out.in_leads:
        for j in out.out_leads:
            np.testing.assert_allclose(
                out.transmission(j, i), ref.transmission(j, i), atol=1e-9, rtol=0
            )


def _subproc_env(extra_pythonpath=()):
    env = os.environ.copy()
    env.setdefault("BLIS_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    paths = [str(p) for p in extra_pythonpath] + [str(REPO_ROOT)]
    existing = env.get("PYTHONPATH")
    if existing:
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _run_python(args, *, cwd, extra_pythonpath=()):
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd),
        env=_subproc_env(extra_pythonpath=extra_pythonpath),
        capture_output=True,
        text=True,
        check=False,
    )


def _assert_upstream_apis(kwant_mod):
    assert kwant_mod.Builder is kwant.builder.Builder
    assert kwant_mod.TranslationalSymmetry is kwant.TranslationalSymmetry
    for name in ("greens_function", "ldos", "wave_function"):
        owner = kwantgpu if kwant_mod is kwantgpu else kwant.solvers.default
        assert getattr(kwant_mod, name) is getattr(owner, name)
        assert getattr(kwantgpu, name) is not getattr(kwant.solvers.default, name)
    assert kwant_mod.lattice is kwant.lattice
    assert kwant_mod.physics is kwant.physics
    assert kwant_mod.solvers.common is kwant.solvers.common
    assert kwant_mod.solvers.mumps.smatrix is not kwantgpu.smatrix


# ---------------------------------------------------------------------------
# Standalone drop-in: import kwantgpu as kwant
# ---------------------------------------------------------------------------


def test_standalone_import_as_kwant(monkeypatch):
    import kwantgpu as kwant_alias

    # Standalone alias must not mutate upstream kwant bindings.
    assert kwant.smatrix is not kwantgpu.smatrix
    assert kwant.solvers.default.smatrix is not kwantgpu.smatrix

    assert kwant_alias.smatrix is kwantgpu.smatrix
    _assert_upstream_apis(kwant_alias)

    monkeypatch.setattr(kwantgpu, "cuda_available", lambda: False)

    fsyst_dropin = _tiny_wire(kwant_alias)
    fsyst_ref = _tiny_wire(kwant)
    params = dict(gate=GATE)

    for options in ({}, dict(in_leads=[0], out_leads=[1]), dict(check_hermiticity=False)):
        out = kwant_alias.smatrix(fsyst_dropin, ENERGY, params=params, **options)
        ref = kwant.smatrix(fsyst_ref, ENERGY, params=params, **options)
        _same_smatrix(out, ref)

    gf_out = kwant_alias.greens_function(fsyst_dropin, ENERGY, params=params)
    gf_ref = kwant.greens_function(fsyst_ref, ENERGY, params=params)
    np.testing.assert_allclose(gf_out.data, gf_ref.data, atol=1e-9, rtol=0)

    ldos_out = kwant_alias.ldos(fsyst_dropin, ENERGY, params=params)
    ldos_ref = kwant.ldos(fsyst_ref, ENERGY, params=params)
    np.testing.assert_allclose(ldos_out, ldos_ref, atol=1e-9, rtol=0)


# ---------------------------------------------------------------------------
# Context manager: kwantgpu.activated()
# ---------------------------------------------------------------------------


def test_activated_applies_and_restores(monkeypatch):
    orig_top = kwant.smatrix
    orig_default = kwant.solvers.default.smatrix
    assert orig_top is not kwantgpu.smatrix
    assert orig_default is not kwantgpu.smatrix

    monkeypatch.setattr(kwantgpu, "cuda_available", lambda: False)
    fsyst = _tiny_wire()
    params = dict(gate=GATE)
    ref = orig_top(fsyst, ENERGY, params=params)
    ref_gf = kwant.greens_function(fsyst, ENERGY, params=params)
    ref_ldos = kwant.ldos(fsyst, ENERGY, params=params)

    with kwantgpu.activated():
        from kwant import smatrix as top_smatrix
        from kwant.solvers.default import smatrix as default_smatrix

        assert kwant.smatrix is kwantgpu.smatrix
        assert kwant.solvers.default.smatrix is kwantgpu.smatrix
        assert top_smatrix is kwantgpu.smatrix
        assert default_smatrix is kwantgpu.smatrix
        _assert_upstream_apis(kwant)

        # Calling patched bindings on CPU must succeed without recursion and match stock Kwant.
        _same_smatrix(kwant.smatrix(fsyst, ENERGY, params=params), ref)
        _same_smatrix(top_smatrix(fsyst, ENERGY, params=params), ref)
        _same_smatrix(default_smatrix(fsyst, ENERGY, params=params), ref)
        np.testing.assert_allclose(
            kwant.greens_function(fsyst, ENERGY, params=params).data,
            ref_gf.data,
            atol=1e-9,
            rtol=0,
        )
        np.testing.assert_allclose(
            kwant.ldos(fsyst, ENERGY, params=params), ref_ldos, atol=1e-9, rtol=0
        )

    from kwant import smatrix as top_after
    from kwant.solvers.default import smatrix as default_after

    assert kwant.smatrix is orig_top
    assert kwant.solvers.default.smatrix is orig_default
    assert top_after is orig_top
    assert default_after is orig_default
    _same_smatrix(kwant.smatrix(fsyst, ENERGY, params=params), ref)

    # Context manager must be reusable sequentially.
    with kwantgpu.activated():
        assert kwant.smatrix is kwantgpu.smatrix
        assert kwant.solvers.default.smatrix is kwantgpu.smatrix
    assert kwant.smatrix is orig_top
    assert kwant.solvers.default.smatrix is orig_default


def test_activated_nested_contexts(monkeypatch):
    orig_top = kwant.smatrix
    orig_default = kwant.solvers.default.smatrix
    monkeypatch.setattr(kwantgpu, "cuda_available", lambda: False)
    fsyst = _tiny_wire()
    params = dict(gate=GATE)
    ref = orig_top(fsyst, ENERGY, params=params)

    with kwantgpu.activated():
        assert kwant.smatrix is kwantgpu.smatrix
        assert kwant.solvers.default.smatrix is kwantgpu.smatrix

        with kwantgpu.activated():
            assert kwant.smatrix is kwantgpu.smatrix
            assert kwant.solvers.default.smatrix is kwantgpu.smatrix

            with kwantgpu.activated():
                assert kwant.smatrix is kwantgpu.smatrix
                assert kwant.solvers.default.smatrix is kwantgpu.smatrix
                _same_smatrix(kwant.smatrix(fsyst, ENERGY, params=params), ref)

            # Exiting 3rd level keeps 2nd level active.
            assert kwant.smatrix is kwantgpu.smatrix
            assert kwant.solvers.default.smatrix is kwantgpu.smatrix

        # Exiting 2nd level keeps outer level active.
        assert kwant.smatrix is kwantgpu.smatrix
        assert kwant.solvers.default.smatrix is kwantgpu.smatrix
        _same_smatrix(kwant.solvers.default.smatrix(fsyst, ENERGY, params=params), ref)

    # Exiting outermost level restores original bindings.
    assert kwant.smatrix is orig_top
    assert kwant.solvers.default.smatrix is orig_default


def test_activated_restores_on_exceptions():
    orig_top = kwant.smatrix
    orig_default = kwant.solvers.default.smatrix

    with pytest.raises(RuntimeError, match="single boom"):
        with kwantgpu.activated():
            assert kwant.smatrix is kwantgpu.smatrix
            assert kwant.solvers.default.smatrix is kwantgpu.smatrix
            raise RuntimeError("single boom")

    assert kwant.smatrix is orig_top
    assert kwant.solvers.default.smatrix is orig_default

    # Exception caught inside an outer activated() block must leave the outer block active.
    with kwantgpu.activated():
        with pytest.raises(ValueError, match="inner boom"):
            with kwantgpu.activated():
                assert kwant.smatrix is kwantgpu.smatrix
                assert kwant.solvers.default.smatrix is kwantgpu.smatrix
                raise ValueError("inner boom")
        assert kwant.smatrix is kwantgpu.smatrix
        assert kwant.solvers.default.smatrix is kwantgpu.smatrix

    assert kwant.smatrix is orig_top
    assert kwant.solvers.default.smatrix is orig_default

    # Exception propagating out of nested activated() blocks must restore originals.
    with pytest.raises(KeyError, match="nested boom"):
        with kwantgpu.activated():
            with kwantgpu.activated():
                raise KeyError("nested boom")

    assert kwant.smatrix is orig_top
    assert kwant.solvers.default.smatrix is orig_default


# ---------------------------------------------------------------------------
# CLI script mode: python -m kwantgpu path/to/ordinary_script.py [args...]
# ---------------------------------------------------------------------------


def test_cli_script_bindings_upstream_apis_sibling_imports_and_argv(tmp_path):
    script_dir = tmp_path / "app"
    work_dir = tmp_path / "other_cwd"
    script_dir.mkdir()
    work_dir.mkdir()

    helper = script_dir / "sibling_helper.py"
    helper.write_text(
        textwrap.dedent(
            """
            import kwant
            from kwant import smatrix as helper_top_smatrix
            from kwant.solvers.default import smatrix as helper_default_smatrix

            TAG = "from-sibling"


            def make_wire():
                lat = kwant.lattice.square(norbs=1)
                syst = kwant.Builder()
                for x in range(4):
                    for y in range(3):
                        syst[lat(x, y)] = (
                            lambda site, gate: 4.0 + gate + 0.1 * site.pos[0] + 0.05 * site.pos[1]
                        )
                syst[lat.neighbors()] = -1.0
                lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
                lead[(lat(0, y) for y in range(3))] = 4.0
                lead[lat.neighbors()] = -1.0
                syst.attach_lead(lead)
                syst.attach_lead(lead.reversed())
                return syst.finalized()
            """
        ),
        encoding="utf-8",
    )

    script = script_dir / "ordinary_script.py"
    script.write_text(
        textwrap.dedent(
            """
            from kwant.solvers.default import smatrix as default_smatrix
            from kwant import smatrix as top_smatrix
            import json
            from pathlib import Path
            import sys

            import kwant
            import kwant.builder
            import kwant.lattice
            import kwant.physics
            import kwant.solvers.common
            import kwant.solvers.default
            import kwant.solvers.mumps
            import kwantgpu
            import sibling_helper

            assert __name__ == "__main__"
            assert sibling_helper.TAG == "from-sibling"

            # All three smatrix entrypoints (and sibling imports) must hit kwantgpu.smatrix.
            assert kwant.smatrix is kwantgpu.smatrix
            assert top_smatrix is kwantgpu.smatrix
            assert default_smatrix is kwantgpu.smatrix
            assert kwant.solvers.default.smatrix is kwantgpu.smatrix
            assert sibling_helper.helper_top_smatrix is kwantgpu.smatrix
            assert sibling_helper.helper_default_smatrix is kwantgpu.smatrix

            # Other APIs and submodules must remain upstream Kwant.
            assert kwant.Builder is kwant.builder.Builder
            assert kwant.greens_function is kwant.solvers.default.greens_function
            assert kwant.greens_function.__module__.startswith("kwant.")
            assert kwant.ldos is kwant.solvers.default.ldos
            assert kwant.ldos.__module__.startswith("kwant.")
            assert kwant.lattice.__name__ == "kwant.lattice"
            assert kwant.physics.__name__ == "kwant.physics"
            assert kwant.solvers.common.__name__ == "kwant.solvers.common"
            assert kwant.solvers.mumps.smatrix is not kwantgpu.smatrix

            fsyst = sibling_helper.make_wire()
            params = dict(gate=0.15)
            sm_top = top_smatrix(fsyst, 1.5, params=params)
            sm_def = default_smatrix(fsyst, 1.5, params=params)
            gf = kwant.greens_function(fsyst, 1.5, params=params)
            rho = kwant.ldos(fsyst, 1.5, params=params)

            print(
                json.dumps(
                    {
                        "argv": sys.argv,
                        "file": str(Path(__file__).resolve()),
                        "helper_file": str(Path(sibling_helper.__file__).resolve()),
                        "sm_top_real": sm_top.data.real.tolist(),
                        "sm_top_imag": sm_top.data.imag.tolist(),
                        "sm_def_real": sm_def.data.real.tolist(),
                        "sm_def_imag": sm_def.data.imag.tolist(),
                        "t10": float(sm_top.transmission(1, 0)),
                        "gf_real": gf.data.real.tolist(),
                        "gf_imag": gf.data.imag.tolist(),
                        "ldos": rho.tolist(),
                    }
                )
            )
            """
        ),
        encoding="utf-8",
    )

    extra_args = ["--energy", "1.5", "-m", "forwarded_not_launcher", "--flag=yes"]

    # Run from an unrelated cwd with an absolute script path so sibling import requires script dir on sys.path.
    proc = _run_python(["-m", "kwantgpu", str(script), *extra_args], cwd=work_dir)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    payload = json.loads(proc.stdout)
    assert Path(payload["argv"][0]).resolve() == script.resolve()
    assert payload["argv"][1:] == extra_args
    assert Path(payload["file"]) == script.resolve()
    assert Path(payload["helper_file"]) == helper.resolve()

    ref_syst = _tiny_wire()
    ref_sm = kwant.smatrix(ref_syst, ENERGY, params=dict(gate=GATE))
    ref_gf = kwant.greens_function(ref_syst, ENERGY, params=dict(gate=GATE))
    ref_ldos = kwant.ldos(ref_syst, ENERGY, params=dict(gate=GATE))

    sm_top = np.array(payload["sm_top_real"]) + 1j * np.array(payload["sm_top_imag"])
    sm_def = np.array(payload["sm_def_real"]) + 1j * np.array(payload["sm_def_imag"])
    gf_out = np.array(payload["gf_real"]) + 1j * np.array(payload["gf_imag"])

    np.testing.assert_allclose(sm_top, ref_sm.data, atol=1e-9, rtol=0)
    np.testing.assert_allclose(sm_def, ref_sm.data, atol=1e-9, rtol=0)
    np.testing.assert_allclose(payload["t10"], ref_sm.transmission(1, 0), atol=1e-9, rtol=0)
    np.testing.assert_allclose(gf_out, ref_gf.data, atol=1e-9, rtol=0)
    np.testing.assert_allclose(payload["ldos"], ref_ldos, atol=1e-9, rtol=0)

    # Also verify relative script path from parent directory still resolves local sibling imports.
    rel_proc = _run_python(["-m", "kwantgpu", "app/ordinary_script.py", "pos1"], cwd=tmp_path)
    assert rel_proc.returncode == 0, f"stdout:\n{rel_proc.stdout}\nstderr:\n{rel_proc.stderr}"
    rel_payload = json.loads(rel_proc.stdout)
    assert (tmp_path / rel_payload["argv"][0]).resolve() == script.resolve()
    assert rel_payload["argv"][1:] == ["pos1"]
    assert Path(rel_payload["helper_file"]) == helper.resolve()


def test_cli_standard_kwant_script_matches_original_and_no_permanent_patch(tmp_path):
    """A pure Kwant script (no kwantgpu imports) matches stock Kwant and leaves no persistent patch."""
    script = tmp_path / "pure_kwant.py"
    script.write_text(
        textwrap.dedent(
            """
            from kwant import smatrix
            from kwant.solvers.default import smatrix as default_smatrix
            import json
            import sys

            import kwant

            lat = kwant.lattice.square(norbs=1)
            syst = kwant.Builder()
            for x in range(4):
                for y in range(3):
                    syst[lat(x, y)] = (
                        lambda site, gate: 4.0 + gate + 0.1 * site.pos[0] + 0.05 * site.pos[1]
                    )
            syst[lat.neighbors()] = -1.0
            lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
            lead[(lat(0, y) for y in range(3))] = 4.0
            lead[lat.neighbors()] = -1.0
            syst.attach_lead(lead)
            syst.attach_lead(lead.reversed())
            fsyst = syst.finalized()

            energy = float(sys.argv[1])
            params = dict(gate=0.15)
            sm1 = smatrix(fsyst, energy, params=params)
            sm2 = default_smatrix(fsyst, energy, params=params)
            gf = kwant.greens_function(fsyst, energy, params=params)
            rho = kwant.ldos(fsyst, energy, params=params)

            print(
                json.dumps(
                    {
                        "kwantgpu_loaded": "kwantgpu" in sys.modules,
                        "top_module": smatrix.__module__,
                        "default_module": default_smatrix.__module__,
                        "all_same": (
                            smatrix is default_smatrix
                            and smatrix is kwant.smatrix
                            and smatrix is kwant.solvers.default.smatrix
                        ),
                        "sm1_real": sm1.data.real.tolist(),
                        "sm1_imag": sm1.data.imag.tolist(),
                        "sm2_real": sm2.data.real.tolist(),
                        "sm2_imag": sm2.data.imag.tolist(),
                        "t10": float(sm1.transmission(1, 0)),
                        "t01": float(sm1.transmission(0, 1)),
                        "gf_real": gf.data.real.tolist(),
                        "gf_imag": gf.data.imag.tolist(),
                        "ldos": rho.tolist(),
                    }
                )
            )
            """
        ),
        encoding="utf-8",
    )

    plain_before = _run_python([str(script), str(ENERGY)], cwd=tmp_path)
    assert plain_before.returncode == 0, plain_before.stderr
    ref = json.loads(plain_before.stdout)
    assert ref["kwantgpu_loaded"] is False
    assert ref["top_module"].startswith("kwant.")
    assert ref["default_module"].startswith("kwant.")
    assert ref["all_same"] is True

    wrapped = _run_python(["-m", "kwantgpu", str(script), str(ENERGY)], cwd=tmp_path)
    assert wrapped.returncode == 0, f"stdout:\n{wrapped.stdout}\nstderr:\n{wrapped.stderr}"
    got = json.loads(wrapped.stdout)
    assert got["kwantgpu_loaded"] is True
    assert got["top_module"].split(".")[0] == "kwantgpu"
    assert got["default_module"].split(".")[0] == "kwantgpu"
    assert got["all_same"] is True

    for key in ("sm1_real", "sm1_imag", "sm2_real", "sm2_imag", "gf_real", "gf_imag", "ldos"):
        np.testing.assert_allclose(got[key], ref[key], atol=1e-9, rtol=0)
    np.testing.assert_allclose(got["t10"], ref["t10"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(got["t01"], ref["t01"], atol=1e-9, rtol=0)

    # Running plain Python again after -m kwantgpu must still see unmodified upstream Kwant.
    plain_after = _run_python([str(script), str(ENERGY)], cwd=tmp_path)
    assert plain_after.returncode == 0, plain_after.stderr
    after = json.loads(plain_after.stdout)
    assert after["kwantgpu_loaded"] is False
    assert after["top_module"].startswith("kwant.")
    assert after["default_module"].startswith("kwant.")
    np.testing.assert_allclose(after["t10"], ref["t10"], atol=1e-9, rtol=0)

    # Parent process must also remain untouched.
    assert kwant.smatrix is not kwantgpu.smatrix
    assert kwant.solvers.default.smatrix is not kwantgpu.smatrix


# ---------------------------------------------------------------------------
# CLI module mode: python -m kwantgpu -m ordinary_package.module [args...]
# ---------------------------------------------------------------------------


def test_cli_module_mode(tmp_path):
    pkg_root = tmp_path / "pkg_root"
    pkg = pkg_root / "ordinary_package"
    pkg.mkdir(parents=True)

    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "helper.py").write_text(
        textwrap.dedent(
            """
            import kwant
            from kwant.solvers.default import smatrix as helper_default_smatrix

            VALUE = 42


            def make_wire():
                lat = kwant.lattice.square(norbs=1)
                syst = kwant.Builder()
                for x in range(4):
                    for y in range(3):
                        syst[lat(x, y)] = (
                            lambda site, gate: 4.0 + gate + 0.1 * site.pos[0] + 0.05 * site.pos[1]
                        )
                syst[lat.neighbors()] = -1.0
                lead = kwant.Builder(kwant.TranslationalSymmetry((-1, 0)))
                lead[(lat(0, y) for y in range(3))] = 4.0
                lead[lat.neighbors()] = -1.0
                syst.attach_lead(lead)
                syst.attach_lead(lead.reversed())
                return syst.finalized()
            """
        ),
        encoding="utf-8",
    )

    mod_file = pkg / "module.py"
    mod_file.write_text(
        textwrap.dedent(
            """
            import json
            import sys

            import kwant
            from kwant import smatrix
            from kwant.solvers.default import smatrix as default_smatrix
            import kwant.builder
            import kwant.lattice
            import kwant.physics
            import kwant.solvers.common
            import kwant.solvers.mumps
            import kwantgpu

            from . import helper

            assert __name__ == "__main__"
            assert __package__ == "ordinary_package"
            assert helper.VALUE == 42

            assert kwant.smatrix is kwantgpu.smatrix
            assert smatrix is kwantgpu.smatrix
            assert default_smatrix is kwantgpu.smatrix
            assert kwant.solvers.default.smatrix is kwantgpu.smatrix
            assert helper.helper_default_smatrix is kwantgpu.smatrix

            assert kwant.Builder is kwant.builder.Builder
            assert kwant.greens_function is kwant.solvers.default.greens_function
            assert kwant.greens_function.__module__.startswith("kwant.")
            assert kwant.ldos is kwant.solvers.default.ldos
            assert kwant.ldos.__module__.startswith("kwant.")
            assert kwant.lattice.__name__ == "kwant.lattice"
            assert kwant.physics.__name__ == "kwant.physics"
            assert kwant.solvers.common.__name__ == "kwant.solvers.common"
            assert kwant.solvers.mumps.smatrix is not kwantgpu.smatrix

            fsyst = helper.make_wire()
            params = dict(gate=0.15)
            sm = smatrix(fsyst, 1.5, params=params)
            gf = kwant.greens_function(fsyst, 1.5, params=params)
            rho = kwant.ldos(fsyst, 1.5, params=params)

            print(
                json.dumps(
                    {
                        "argv": sys.argv,
                        "name": __name__,
                        "package": __package__,
                        "sm_real": sm.data.real.tolist(),
                        "sm_imag": sm.data.imag.tolist(),
                        "t10": float(sm.transmission(1, 0)),
                        "gf_real": gf.data.real.tolist(),
                        "gf_imag": gf.data.imag.tolist(),
                        "ldos": rho.tolist(),
                    }
                )
            )
            """
        ),
        encoding="utf-8",
    )

    mod_args = ["--energy", "1.5", "-m", "forwarded_flag", "--gate=0.15"]

    # Run from pkg_root without adding pkg_root to PYTHONPATH, matching `python -m pkg.mod`.
    proc = _run_python(
        ["-m", "kwantgpu", "-m", "ordinary_package.module", *mod_args], cwd=pkg_root
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    payload = json.loads(proc.stdout)
    assert payload["name"] == "__main__"
    assert payload["package"] == "ordinary_package"
    assert Path(payload["argv"][0]).resolve() == mod_file.resolve()
    assert payload["argv"][1:] == mod_args

    ref_syst = _tiny_wire()
    ref_sm = kwant.smatrix(ref_syst, ENERGY, params=dict(gate=GATE))
    ref_gf = kwant.greens_function(ref_syst, ENERGY, params=dict(gate=GATE))
    ref_ldos = kwant.ldos(ref_syst, ENERGY, params=dict(gate=GATE))

    sm_out = np.array(payload["sm_real"]) + 1j * np.array(payload["sm_imag"])
    gf_out = np.array(payload["gf_real"]) + 1j * np.array(payload["gf_imag"])

    np.testing.assert_allclose(sm_out, ref_sm.data, atol=1e-9, rtol=0)
    np.testing.assert_allclose(payload["t10"], ref_sm.transmission(1, 0), atol=1e-9, rtol=0)
    np.testing.assert_allclose(gf_out, ref_gf.data, atol=1e-9, rtol=0)
    np.testing.assert_allclose(payload["ldos"], ref_ldos, atol=1e-9, rtol=0)


# ---------------------------------------------------------------------------
# Exit codes and invalid CLI invocations
# ---------------------------------------------------------------------------


def test_cli_exit_codes(tmp_path):
    exit_zero = tmp_path / "exit_zero.py"
    exit_zero.write_text("import sys\nsys.exit(0)\n", encoding="utf-8")
    assert _run_python(["-m", "kwantgpu", str(exit_zero)], cwd=tmp_path).returncode == 0

    exit_code = tmp_path / "exit_code.py"
    exit_code.write_text("import sys\nsys.exit(7)\n", encoding="utf-8")
    assert _run_python(["-m", "kwantgpu", str(exit_code)], cwd=tmp_path).returncode == 7

    exit_msg = tmp_path / "exit_msg.py"
    exit_msg.write_text("import sys\nsys.exit('custom exit failure')\n", encoding="utf-8")
    msg_proc = _run_python(["-m", "kwantgpu", str(exit_msg)], cwd=tmp_path)
    assert msg_proc.returncode == 1
    assert "custom exit failure" in msg_proc.stderr

    crash = tmp_path / "crash.py"
    crash.write_text("raise RuntimeError('uncaught script error')\n", encoding="utf-8")
    crash_proc = _run_python(["-m", "kwantgpu", str(crash)], cwd=tmp_path)
    assert crash_proc.returncode != 0
    assert "RuntimeError" in crash_proc.stderr
    assert "uncaught script error" in crash_proc.stderr

    pkg = tmp_path / "exit_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "fail_mod.py").write_text("import sys\nsys.exit(9)\n", encoding="utf-8")
    mod_proc = _run_python(["-m", "kwantgpu", "-m", "exit_pkg.fail_mod"], cwd=tmp_path)
    assert mod_proc.returncode == 9

    assert _run_python(["-m", "kwantgpu"], cwd=tmp_path).returncode != 0
    assert _run_python(["-m", "kwantgpu", "-m"], cwd=tmp_path).returncode != 0
    assert (
        _run_python(["-m", "kwantgpu", str(tmp_path / "missing_script.py")], cwd=tmp_path)
        .returncode
        != 0
    )
