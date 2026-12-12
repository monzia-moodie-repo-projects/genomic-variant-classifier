"""How every child pytest of this repository's tests is started, which plugins it loads and where its whole output goes: the root
conftest.py's child_pytest, child_pytest_command and child_output_report fixtures, and its refusal of an uncontained child of a
WMI-contained session (added 2026-12-10, set ct; owner rulings of 2026-12-10, Part III section 7, CR-29, CR-30; findings
WIN-WMI-QUERY-CRASH-1 and CHILD-OUTPUT-TAIL-1). Author: Monzia Moodie
"""
from __future__ import annotations

import ast
import hashlib
import logging
import os
import platform
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

logger = logging.getLogger(__name__)

PLUGIN_PROBE = '''
def test_lists_the_plugins(request):
    names = sorted(name for name, _ in request.config.pluginmanager.list_name_plugin() if name)
    print("PLUGINS " + " ".join(names))
'''


def _project(tmp_path: Path, tests: str, conftest: bytes | None = None) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (project / "test_child.py").write_text(tests, encoding="utf-8")
    if conftest is not None:
        (project / "conftest.py").write_bytes(conftest)
    return project


def _plugins(run) -> set:
    lines = [line for line in run.stdout.splitlines() if line.startswith("PLUGINS ")]
    assert len(lines) == 1, run.report()
    return set(lines[0].split()[1:])


# --- no other way to start a child pytest --------------------------------------------------------------------------------------
def test_no_test_starts_a_child_pytest_except_through_the_root_conftests_fixtures():
    """Every literal argv holding '-m', 'pytest' and every pytest.main( call under tests/ and tests_drift/ (AST, not text). Before
    set ct: 11 such argvs in 10 files, each starting an UNCONTAINED child on the legacy Windows runtime."""
    found = []
    for folder in ("tests", "tests_drift"):
        for path in sorted((REPO / folder).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, (ast.List, ast.Tuple)):
                    values = [e.value if isinstance(e, ast.Constant) else None for e in node.elts]
                    if any(values[i] == "-m" and values[i + 1] == "pytest" for i in range(len(values) - 1)):
                        found.append("{}:{}".format(path.relative_to(REPO), node.lineno))
                if isinstance(node, ast.Call) and ast.unparse(node.func) == "pytest.main":
                    found.append("{}:{} pytest.main".format(path.relative_to(REPO), node.lineno))
    assert found == [], found


# --- the plugin policy ---------------------------------------------------------------------------------------------------------
def test_a_child_loads_only_the_plugins_it_names_whatever_the_invoker_set(tmp_path, child_pytest, monkeypatch):
    project = _project(tmp_path, PLUGIN_PROBE)
    args = ["-q", "-s", "-p", "no:cacheprovider", "test_child.py"]
    for invoker in ("1", None):                     # the invoker's own PYTEST_DISABLE_PLUGIN_AUTOLOAD no longer reaches the child
        if invoker is None:
            monkeypatch.delenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", raising=False)
        else:
            monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", invoker)
        bare = child_pytest(args, cwd=project, label="no plugins named")
        assert bare.returncode == 0, bare.report()
        assert "pytest_cov" not in _plugins(bare), bare.report()
        named = child_pytest(args, cwd=project, plugins=("pytest_cov",), label="pytest-cov named")
        assert named.returncode == 0 and "pytest_cov" in _plugins(named), named.report()
    everything = child_pytest(args, cwd=project, autoload=True, label="autoload")
    assert everything.returncode == 0 and "pytest_cov" in _plugins(everything), everything.report()


def test_a_named_plugin_that_is_missing_stops_the_child_loudly(tmp_path, child_pytest):
    project = _project(tmp_path, PLUGIN_PROBE)
    run = child_pytest(["-q", "-p", "no:cacheprovider", "test_child.py"], cwd=project, plugins=("gvc_no_such_plugin_8c1f",),
                       label="missing plugin")
    assert run.returncode != 0 and "gvc_no_such_plugin_8c1f" in run.stdout + run.stderr, run.report()


# --- complete output and admission by identity -----------------------------------------------------------------------------------
LONG_FAILURE = '''
import sys


def test_writes_a_long_failure():
    sys.stderr.write("FIRST-FRAME-8c1f\\n" + "x" * 9000 + "\\nLAST-LINE-8c1f\\n")
    raise AssertionError("planted")
'''


def test_the_whole_output_is_kept_and_the_report_shows_its_head_where_a_tail_slice_lost_it(tmp_path, child_pytest):
    project = _project(tmp_path, LONG_FAILURE)
    run = child_pytest(["-q", "-p", "no:cacheprovider", "test_child.py"], cwd=project, label="long failure")
    assert run.returncode == 1
    out = run.stdout + run.stderr
    assert "FIRST-FRAME-8c1f" in out and "FIRST-FRAME-8c1f" not in out[-2000:]      # CHILD-OUTPUT-TAIL-1: a tail slice loses it
    report = run.report()
    assert "FIRST-FRAME-8c1f" in report and "LAST-LINE-8c1f" in report and str(run.stdout_path) in report
    assert run.stdout_path.read_text(encoding="utf-8") == run.stdout and run.stderr_path.read_text(encoding="utf-8") == run.stderr
    assert hashlib.sha256(run.stdout.encode("utf-8")).hexdigest() in report


def test_child_output_report_keeps_any_child_process_whole(tmp_path, child_output_report):
    done = subprocess.run([sys.executable, "-c", "import sys; sys.stderr.write('HEAD-8c1f' + 'y' * 5000 + 'TAIL-8c1f'); sys.exit(3)"],
                          capture_output=True, text=True, timeout=120)
    report = child_output_report(done, "planted child")
    assert "planted child: exit 3" in report and "HEAD-8c1f" in report and "TAIL-8c1f" in report
    saved = sorted((tmp_path / "child-output").glob("*.stderr.txt"))
    assert len(saved) == 1 and saved[0].read_text(encoding="utf-8") == done.stderr


OUTCOMES = '''
import pytest


@pytest.fixture
def breaks_at_teardown():
    yield
    raise RuntimeError("teardown")


def test_passes():
    pass


def test_fails():
    assert False


@pytest.mark.skip(reason="planted")
def test_skipped():
    pass


@pytest.mark.xfail(reason="planted", strict=True)
def test_xfails():
    assert False


def test_passes_then_errors_at_teardown(breaks_at_teardown):
    pass
'''


def test_outcomes_admit_the_exact_identities_the_child_ran(tmp_path, child_pytest):
    project = _project(tmp_path, OUTCOMES)
    run = child_pytest(["-q", "-p", "no:cacheprovider", "test_child.py"], cwd=project, junit=True, label="outcomes")
    assert run.returncode == 1, run.report()
    assert run.outcomes() == {"test_child::test_passes": "passed", "test_child::test_fails": "failed",
                              "test_child::test_skipped": "skipped", "test_child::test_xfails": "xfailed",
                              "test_child::test_passes_then_errors_at_teardown": "error at teardown"}, run.report()


# --- the WMI containment reaches the child ---------------------------------------------------------------------------------------
def test_the_child_command_follows_this_sessions_containment(child_pytest_command):
    """Uncontained (Linux, the gate): `python -m pytest`. Contained (the legacy Windows runtime, as V1 runs the suite): the runner,
    with this session's target."""
    module = "-m pytest".split()                 # not a literal argv: the census above would rightly count one
    # platform._wmi_query exists from CPython 3.12 only (PLATFORM-WMI-QUERY-VERSION-1): read it as conftest.py does.
    state = getattr(getattr(platform, "_wmi_query", None), "_gvc_wmi_containment", None)
    if state is None:
        assert child_pytest_command() == [sys.executable] + module
        assert child_pytest_command("-B") == [sys.executable, "-B"] + module
    else:
        runner = str(REPO / "src" / "genomic_variant_classifier" / "deps" / "wmi_containment.py")
        assert child_pytest_command("-B") == [sys.executable, "-B", runner, "run", "--target", state["target"]] + module


def test_a_contained_session_starts_its_child_through_the_containment(child_pytest_command, monkeypatch):
    # The state is the one deps/wmi_containment.py keeps on platform._wmi_query; planted here, since Linux is outside its scope.
    def planted(*_args):
        raise OSError("planted")

    planted._gvc_wmi_containment = {"target": "windows-3.12"}
    monkeypatch.setattr(platform, "_wmi_query", planted, raising=False)     # absent before 3.12: planted, then removed
    runner = str(REPO / "src" / "genomic_variant_classifier" / "deps" / "wmi_containment.py")
    assert child_pytest_command("-B") == [sys.executable, "-B", runner, "run", "--target", "windows-3.12"] + "-m pytest".split()


def test_a_child_that_inherits_the_containment_without_it_refuses_to_start(tmp_path, child_pytest_environment, child_conftest,
                                                                          child_output_report):
    """What a child started as `python -m pytest` by a contained session would do: its conftest.py (the real one, through
    child_conftest) finds GVC_WMI_CONTAINMENT inherited and itself uncontained, and stops before any test is collected. The
    child is started plainly ON PURPOSE, whatever this session is -- the one launch the census above must not see as a literal."""
    project = _project(tmp_path, "def test_never_runs():\n    raise AssertionError('collected')\n", conftest=child_conftest())
    env = child_pytest_environment(GVC_WMI_CONTAINMENT="legacy-windows-cpython-3.12.10;target=windows-3.12",
                                   PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                                   PYTHONPATH=os.pathsep.join([str(REPO / "src")] + ([os.environ["PYTHONPATH"]]
                                                                                     if os.environ.get("PYTHONPATH") else [])))
    plain = [sys.executable] + "-m pytest".split()
    done = subprocess.run(plain + ["-q", "-p", "no:cacheprovider", "test_child.py"], cwd=str(project), env=env,
                          capture_output=True, text=True, timeout=600)
    out = done.stdout + done.stderr
    assert done.returncode == 4 and "NOT contained" in out and "collected" not in out.replace("collected 0", ""), \
        child_output_report(done, "uncontained child")
