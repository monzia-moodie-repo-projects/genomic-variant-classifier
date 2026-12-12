"""Tests for deps/wmi_containment.py: the WMI containment of the legacy Windows runtime activates only inside its approved scope,
only in a fresh process state, and replaces exactly one function for the rest of the process (WIN-WMI-QUERY-CRASH-1; owner
ruling 2026-12-10, Part III sections 6 to 9 and CR-29). Linux cannot run the real Windows fallback: these tests drive the
mechanism on a stand-in platform module carrying CPython 3.12.10's own Windows fallback logic for the machine, and the V1 block
of set ct measures the real one (observe native / contained, compare-markers). Author: Monzia Moodie
"""
from __future__ import annotations

import ast
import json
import logging
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from genomic_variant_classifier.deps import wmi_containment as wc
from genomic_variant_classifier.deps.profiles import TARGETS

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
PINS = {"platform.py": "a" * 64, "_wmi": "b" * 64}
APPROVED = {(3, 12, 10): PINS}
IN_SCOPE = {"implementation": "cpython", "os_name": "nt", "version_info": [3, 12, 10, "final", 0],
            "platform_py_sha256": "a" * 64, "wmi_sha256": "b" * 64}


def stand_in_platform(native_calls: list) -> types.ModuleType:
    """A platform module with 3.12.10's interface: _wmi_query, the two caches, and _get_machine_win32's own fallback."""
    m = types.ModuleType("stand_in_platform")
    m._uname_cache = None
    m._platform_cache = {}

    def _wmi_query(table, *keys):
        native_calls.append((table, keys))
        return iter(["9"])                                   # CPython: Win32_Processor.Architecture 9 is AMD64

    def machine():
        try:                                                 # platform.py 3.12.10 lines 775-793, read in full
            [arch, *_] = m._wmi_query("CPU", "Architecture")
        except OSError:
            return os.environ.get("PROCESSOR_ARCHITEW6432", "") or os.environ.get("PROCESSOR_ARCHITECTURE", "")
        return ["x86", "MIPS", "Alpha", "PowerPC", None, "ARM", "ia64", None, None, "AMD64"][int(arch)]

    m._wmi_query = _wmi_query
    m.machine = machine
    return m


def test_the_pins_are_full_sha256_digests_for_exactly_one_runtime():
    assert list(wc.APPROVED_RUNTIMES) == [(3, 12, 10)]
    for digest in wc.APPROVED_RUNTIMES[(3, 12, 10)].values():
        assert len(digest) == 64 and set(digest) <= set("0123456789abcdef")


def test_inside_the_scope_the_query_is_replaced_counted_and_marked():
    native: list = []
    m = stand_in_platform(native)
    record = wc.activate("windows-3.12", platform_module=m, facts=dict(IN_SCOPE), approved=APPROVED)
    assert wc.is_active(m) and wc.state(m) is record and record["target"] == "windows-3.12"
    with pytest.raises(OSError, match="WMI unavailable"):
        m._wmi_query("OS", "Version")
    assert record["fallback_calls"] == 1 and record["queries"] == [["OS", "Version"]] and native == []


def test_the_fallback_is_cpythons_own_and_reads_the_environment(monkeypatch):
    native: list = []
    m = stand_in_platform(native)
    assert m.machine() == "AMD64" and len(native) == 1              # native: through the query
    m = stand_in_platform(native)
    wc.activate("windows-3.12", platform_module=m, facts=dict(IN_SCOPE), approved=APPROVED)
    monkeypatch.setenv("PROCESSOR_ARCHITECTURE", "AMD64")
    monkeypatch.delenv("PROCESSOR_ARCHITEW6432", raising=False)
    assert m.machine() == "AMD64" and len(native) == 1              # contained: no native call, the environment's value
    monkeypatch.delenv("PROCESSOR_ARCHITECTURE")
    assert m.machine() == ""                                        # without the variable the fact is EMPTY, never invented


@pytest.mark.parametrize("change, reason", [
    ({"implementation": "pypy"}, "implementation"),
    ({"os_name": "posix"}, "os.name"),
    ({"version_info": [3, 12, 9, "final", 0]}, "not an approved runtime"),
    ({"version_info": [3, 12, 11, "final", 0]}, "not an approved runtime"),
    ({"version_info": [3, 13, 5, "final", 0]}, "not an approved runtime"),
    ({"version_info": [3, 12, 10, "candidate", 1]}, "not an approved runtime"),
    ({"platform_py_sha256": "c" * 64}, "platform.py has SHA-256"),
    ({"wmi_sha256": None}, "_wmi has SHA-256"),
])
def test_outside_the_scope_or_with_another_file_it_is_refused_and_nothing_changes(change, reason):
    native: list = []
    m = stand_in_platform(native)
    original = m._wmi_query
    with pytest.raises(wc.ContainmentRefused, match=reason):
        wc.activate("windows-3.12", platform_module=m, facts=dict(IN_SCOPE, **change), approved=APPROVED)
    assert m._wmi_query is original and not wc.is_active(m)


IN_APPROVED_RUNTIME = os.name == "nt" and sys.implementation.name == "cpython" and tuple(sys.version_info[:5]) == (3, 12, 10, "final", 0)


def test_this_runtimes_verdict_with_the_real_pins():
    """On the owner's CPython 3.12.10 for Windows the real files must MATCH the approved pins (no refusal at all: the pins were
    measured independently of this interpreter, and this is the comparison with them); everywhere else the runtime is outside
    the scope and named so."""
    facts = wc.runtime_facts()
    refusals = wc.scope_refusals(facts)
    if IN_APPROVED_RUNTIME:
        assert refusals == [], (facts, refusals)
        return
    assert refusals and (os.name == "nt" or any("os.name" in r for r in refusals)), refusals
    with pytest.raises(wc.ContainmentRefused):
        wc.activate("windows-3.12", platform_module=stand_in_platform([]), facts=facts)


@pytest.mark.parametrize("cache", ["uname", "platform"])
def test_a_platform_state_computed_before_activation_is_refused(cache):
    m = stand_in_platform([])
    if cache == "uname":
        m._uname_cache = ("Windows", "node", "11", "10.0.29716", "AMD64")
    else:
        m._platform_cache[(False, False)] = "Windows-11-10.0.29716-SP0"
    with pytest.raises(wc.ContainmentRefused, match="already computed"):
        wc.activate("windows-3.12", platform_module=m, facts=dict(IN_SCOPE), approved=APPROVED)


def test_a_second_activation_and_an_unrecognised_interface_are_refused():
    m = stand_in_platform([])
    wc.activate("windows-3.12", platform_module=m, facts=dict(IN_SCOPE), approved=APPROVED)
    with pytest.raises(wc.ContainmentRefused, match="already active"):
        wc.activate("windows-3.12", platform_module=m, facts=dict(IN_SCOPE), approved=APPROVED)
    bare = types.ModuleType("bare")
    with pytest.raises(wc.ContainmentRefused, match="no callable _wmi_query"):
        wc.activate("windows-3.12", platform_module=bare, facts=dict(IN_SCOPE), approved=APPROVED)
    bare._wmi_query = lambda *a: iter(())
    with pytest.raises(wc.ContainmentRefused, match="_uname_cache"):
        wc.activate("windows-3.12", platform_module=bare, facts=dict(IN_SCOPE), approved=APPROVED)


def test_the_effective_target_check_names_each_field_that_differs():
    win = TARGETS["windows-3.12"]
    assert wc.effective_target_refusals(win, dict(win)) == []
    found = wc.effective_target_refusals(win, dict(win, platform_machine="", platform_system="Windows"))
    assert found == ["platform_machine: declared 'AMD64', reported ''"]
    assert set(wc.CHECKED_TARGET_FIELDS) <= set(win)


def test_the_marker_comparison_finds_exactly_the_changed_decisions():
    native = dict(TARGETS["windows-3.12"])
    contained = dict(native, platform_release="10")
    observation = {"distributions": [
        {"requires_dist": ["a; platform_release == '11'", "b; sys_platform == 'win32'", "c[x]; extra == 'fast'", "d"],
         "provides_extra": ["fast"]}]}
    result = wc.marker_decision_changes([observation], native, contained)
    assert (result["requirements"], result["extras"], result["evaluations"]) == (4, 2, 6)
    assert result["changes"] == [{"requirement": "a; platform_release == '11'", "extra": "", "native": True, "contained": False},
                                 {"requirement": "a; platform_release == '11'", "extra": "fast", "native": True, "contained": False}]
    assert wc.marker_decision_changes([observation], native, dict(native))["unchanged"] is True


def test_the_runner_refuses_outside_the_scope_before_running_anything_and_activates_inside_it(tmp_path):
    probe = tmp_path / "ran.txt"
    done = subprocess.run([sys.executable, "-B", str(Path(wc.__file__)), "run", "--target", "windows-3.12", "--invalid-entry",
                           "open({!r}, 'w').close()".format(str(probe))], capture_output=True, text=True)
    assert done.returncode == 2 and "REFUSED" in done.stderr and not probe.exists()          # unsupported entry: refused
    done = subprocess.run([sys.executable, "-B", str(Path(wc.__file__)), "run", "--target", "windows-3.12", "--announce", "-m",
                           "json.tool", "--help"], capture_output=True, text=True)
    if IN_APPROVED_RUNTIME:                    # the owner's runtime: activated, the target's facts checked, the module run
        assert done.returncode == 0 and "WMI containment active: legacy-windows-cpython-3.12.10" in done.stderr, done.stderr
    else:
        assert done.returncode == 2 and "REFUSED: WMI containment refused outside its approved runtime" in done.stderr, done.stderr


def test_observe_and_compare_refuse_without_isolation_or_with_an_existing_output(tmp_path):
    exe = [sys.executable, "-B", str(Path(wc.__file__))]
    done = subprocess.run(exe + ["observe", "native", str(tmp_path / "n.json")], capture_output=True, text=True)
    assert done.returncode == 2 and "-I -B" in done.stderr
    existing = tmp_path / "exists.json"
    existing.write_text("{}", encoding="utf-8")
    done = subprocess.run([sys.executable, "-I", "-B", str(Path(wc.__file__)), "observe", "native", str(existing)],
                          capture_output=True, text=True)
    assert done.returncode == 2 and existing.read_text(encoding="utf-8") == "{}"


def test_observe_records_every_fact_the_containment_can_change(tmp_path):
    """Natively where the runtime is outside the scope; CONTAINED on the owner's runtime, so that the suite itself never makes the
    native WMI query (V1 makes it once, as its qualification's diagnostic)."""
    mode = "contained" if IN_APPROVED_RUNTIME else "native"
    out = tmp_path / (mode + ".json")
    done = subprocess.run([sys.executable, "-I", "-B", str(Path(wc.__file__)), "observe", mode, str(out)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["mode"] == mode and (doc["containment"] is None) == (mode == "native")
    assert set(doc["facts"]["marker_environment"]) == set(TARGETS["linux-3.12"])
    assert set(doc["facts"]["uname"]) == {"system", "node_present", "release", "version", "machine", "processor"}
    assert doc["runtime"]["os_name"] == os.name and (doc["runtime"]["wmi"] is None) == (os.name != "nt")


DRIVER = """
import sys
sys.path.insert(0, {src!r})
from genomic_variant_classifier.deps import wmi_containment as wc
wc._activate_for_cli = lambda target: {{"facts": {{"platform_py_sha256": "p", "wmi_sha256": "w"}}, "target": target}}
raise SystemExit(wc.main(sys.argv[1:]))
"""


def test_the_runner_runs_the_module_as_python_minus_m_would(tmp_path):
    # The scope is bypassed IN THIS DRIVER ONLY (its activation replaced in a child process), to exercise what `run` does after
    # activating: sys.path as `python -m` sets it, argv, and the module's own exit status. Production code has no such bypass.
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER.format(src=str(REPO / "src")), encoding="utf-8")
    work = tmp_path / "work"
    (work / "probe_pkg").mkdir(parents=True)
    (work / "probe_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (work / "probe_pkg" / "__main__.py").write_text(
        "import json, os, sys\nprint(json.dumps({'argv': sys.argv[1:], 'path0': sys.path[0], 'cwd': os.getcwd()}))\n"
        "raise SystemExit(int(sys.argv[-1]))\n", encoding="utf-8")
    done = subprocess.run([sys.executable, "-B", str(driver), "run", "--target", "windows-3.12", "--announce", "-m", "probe_pkg",
                           "a", "7"], cwd=work, capture_output=True, text=True)
    assert done.returncode == 7, done.stderr
    seen = json.loads(done.stdout)
    assert seen["argv"] == ["a", "7"] and Path(seen["path0"]) == work
    assert done.stderr.splitlines() == ["WMI containment active: legacy-windows-cpython-3.12.10 target windows-3.12 platform.py p "
                                        "_wmi w"], done.stderr
    # Without --announce the runner adds nothing to the module's output (a child whose output is judged is started so).
    quiet = subprocess.run([sys.executable, "-B", str(driver), "run", "--target", "windows-3.12", "-m", "probe_pkg", "a", "0"],
                           cwd=work, capture_output=True, text=True)
    assert quiet.returncode == 0 and quiet.stderr == "" and json.loads(quiet.stdout)["argv"] == ["a", "0"], quiet.stderr
    # With a safe path (-P, -I or PYTHONSAFEPATH) `python -m` does not put the working directory first, so the module is not found
    # there -- by the runner exactly as by Python itself.
    safe = dict(os.environ, PYTHONSAFEPATH="1")
    runner = subprocess.run([sys.executable, "-B", str(driver), "run", "--target", "windows-3.12", "-m", "probe_pkg", "0"],
                            cwd=work, capture_output=True, text=True, env=safe)
    python = subprocess.run([sys.executable, "-B", "-m", "probe_pkg", "0"], cwd=work, capture_output=True, text=True, env=safe)
    assert runner.returncode == python.returncode == 1
    assert "No module named probe_pkg" in runner.stderr and "No module named probe_pkg" in python.stderr


def test_the_runner_runs_a_script_as_python_script_would(tmp_path):
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER.format(src=str(REPO / "src")), encoding="utf-8")
    script = tmp_path / "scripts" / "probe.py"
    script.parent.mkdir()
    script.write_text("import json, sys\nprint(json.dumps({'argv': sys.argv, 'path0': sys.path[0]}))\nraise SystemExit(5)\n",
                      encoding="utf-8")
    done = subprocess.run([sys.executable, "-B", str(driver), "run", "--target", "windows-3.12", "--script", str(script), "x"],
                          cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 5, done.stderr
    seen = json.loads(done.stdout)
    assert seen["argv"] == [str(script), "x"] and Path(seen["path0"]) == script.parent
    missing = subprocess.run([sys.executable, "-B", str(driver), "run", "--target", "windows-3.12", "--script", str(tmp_path / "no.py")],
                             capture_output=True, text=True)
    assert missing.returncode == 2 and "no script" in missing.stderr


def _wheel_of_this_environments_pip(folder: Path) -> Path:
    """This environment's pip package, stored (not compressed) in a file named as the toolchain's wheel: what the installer's
    bootstrap runs pip from."""
    import zipfile

    import pip

    package = Path(pip.__file__).resolve().parent
    wheel = folder / "pip-{}-py3-none-any.whl".format(pip.__version__)
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_STORED) as archive:
        for path in sorted(package.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, Path("pip") / path.relative_to(package))
    return wheel


def test_the_runner_runs_pip_from_a_wheel_given_by_path_as_the_bootstrap_does(tmp_path):
    """`run --target T --path WHEEL -m pip` imports pip from the wheel, as `python WHEEL/pip` does (the installer's bootstrap on
    the legacy runtime); isolated (-I), so neither the working directory nor this file's folder is on the path."""
    import pip

    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER.format(src=str(REPO / "src")), encoding="utf-8")
    wheel = _wheel_of_this_environments_pip(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    done = subprocess.run([sys.executable, "-I", str(driver), "run", "--target", "windows-3.12", "--path", str(wheel), "-m", "pip",
                           "--isolated", "--disable-pip-version-check", "--no-input", "--version"], cwd=work, capture_output=True,
                          text=True, env=dict(os.environ, PIP_CONFIG_FILE=os.devnull), timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("pip {} from {}".format(pip.__version__, str(wheel) + os.sep + "pip")), done.stdout


@pytest.mark.parametrize("arguments, words", [
    (["--path", "relative.whl", "-m", "pip"], "absolute path"),
    (["--path", "{tmp}/missing.whl", "-m", "pip"], "existing wheel file"),
    (["--path", "{tmp}/not_a_wheel.zip", "-m", "pip"], "existing wheel file"),
    (["--path", "{tmp}/not_a_wheel.zip", "--script", "{tmp}/s.py"], "run --target TARGET [--announce] [--path WHEEL.whl] -m MODULE"),
    (["--path", "{tmp}/w.whl"], "run --target TARGET [--announce] [--path WHEEL.whl] -m MODULE"),
    (["--path", "{tmp}/w.whl", "--announce", "-m", "pip"], "run --target TARGET [--announce] [--path WHEEL.whl] -m MODULE"),
    (["--announce", "--announce", "-m", "pip"], "run --target TARGET [--announce] [--path WHEEL.whl] -m MODULE"),
])
def test_the_runner_refuses_a_path_or_option_out_of_place_before_activating(tmp_path, arguments, words):
    (tmp_path / "not_a_wheel.zip").write_bytes(b"PK")
    (tmp_path / "w.whl").write_bytes(b"PK")
    (tmp_path / "s.py").write_text("", encoding="utf-8")
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER.format(src=str(REPO / "src")), encoding="utf-8")
    argv = [a.format(tmp=str(tmp_path)) for a in arguments]
    done = subprocess.run([sys.executable, "-B", str(driver), "run", "--target", "windows-3.12", *argv], capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 2 and words in done.stderr and "containment active" not in done.stderr, done.stderr


# --- PLATFORM-WMI-QUERY-VERSION-1 (2026-12-11): platform._wmi_query exists from CPython 3.12 only --------------------------------
def test_no_code_reads_or_plants_platform_wmi_query_as_if_every_python_had_it():
    """Pull request #102's pytest (3.11) job failed four tests that read `platform._wmi_query` directly or planted it with
    monkeypatch.setattr's default raising=True: CPython 3.11 has no such attribute (it came with 3.12), and the continuous
    integration matrix runs 3.11 and 3.12. Every reader must go through getattr(platform, "_wmi_query", None), as conftest.py and
    deps/wmi_containment.py do, and every planting must pass raising=False. AST, not text, over every Python file the suite or
    the package can run."""
    found = []
    roots = [REPO / "conftest.py"] + [p for folder in ("tests", "tests_drift", "src", "scripts")
                                      for p in sorted((REPO / folder).rglob("*.py"))]
    for path in roots:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and node.attr == "_wmi_query" and isinstance(node.value, ast.Name)
                    and node.value.id == "platform" and isinstance(node.ctx, ast.Load)):
                found.append("{}:{} reads platform._wmi_query".format(path.relative_to(REPO), node.lineno))
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "setattr"
                    and len(node.args) >= 2 and isinstance(node.args[0], ast.Name) and node.args[0].id == "platform"
                    and isinstance(node.args[1], ast.Constant) and node.args[1].value == "_wmi_query"):
                raising = [k for k in node.keywords if k.arg == "raising"]
                if not (len(raising) == 1 and isinstance(raising[0].value, ast.Constant) and raising[0].value.value is False):
                    found.append("{}:{} plants platform._wmi_query without raising=False".format(path.relative_to(REPO), node.lineno))
    assert found == [], found
