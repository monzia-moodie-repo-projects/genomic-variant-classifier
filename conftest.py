"""Session guards for every test suite in this repository (conftest.py at the repository root).

pytest loads a conftest.py at the root directory for every run inside the repository -- `pytest tests/` (Continuous Integration's
test job and the owner's gate) and `pytest tests_drift/` (the drift-monitor suite, which runs in its own environment) alike.
MEASURED 2026-11-04 (pytest 9.0.3): with this file at the root, both invocations load it, and tests/conftest.py is loaded for
tests/ only; a child pytest that a test starts on files OUTSIDE the repository does not load it, even with this repository's
configuration (-c) or this directory as its working directory.

WHY HERE (DRIFT-SUITE-UNGUARDED-1, 2026-11-04). Until then these guards lived in tests/conftest.py, which tests_drift/ never
loads: the drift suite ran with no warning-filter guard, no working-tree guard, its temporary files in the system temporary
folder, and only ci.yml's `env -u` between its tests and the workflow's publication files. What applies to every suite is
here; what belongs to tests/ alone -- scripts/ on sys.path, the suite-size ratchet, the connector-cache isolation -- stays in
tests/conftest.py.

The guards, in this file's order: sys.path leaks and writes into data/raw/cache (per test); the workflow's publication files
(per session and per test); the environment, the conftest.py, the launch and the output of a child pytest, and the refusal of an
uncontained child of a WMI-contained session (since 2026-12-10); temporary-file containment; no thread-parallel
joblib work and the warning-filter guard; the libraries that register warning filters when first imported, imported at session
start, and the check around collection (since 2026-11-05); no test reaches the network (since 2026-11-05, armed when this file is
imported); the working-tree guard (per session).

Author: Monzia Moodie
"""
from __future__ import annotations

import errno
import ipaddress
import os
import socket
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest

_here = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# sys.path leak guard (added 2026-07-11 -- cluster E)
# ---------------------------------------------------------------------------
# A test must not permanently mutate sys.path. Global-state pollution of this kind
# is invisible in isolation and only detonates later, in an unrelated test.
#
# It has already cost us once. tests/test_rekey_seq_windows_v2.py wrote a COUNTERFEIT
# `genomic_variant_classifier` package (real __init__.py; only a `data` subpackage)
# into a tmp dir and published it with a bare
#
#     sys.path.insert(0, str(tmp_path / "gvc_join"))     # never removed
#
# Nothing broke in-process -- the real package was already in sys.modules and was
# never re-resolved. But five later tests launch a CHILD interpreter with
# PYTHONPATH built from sys.path. The child starts with an empty sys.modules, so it
# resolved the counterfeit first: the top-level import SUCCEEDED and every subpackage
# import failed --
#
#     ModuleNotFoundError: No module named 'genomic_variant_classifier.evaluation'
#     ModuleNotFoundError: No module named 'genomic_variant_classifier.agent_layer'
#
# Green in isolation (38 passed), red in the full suite. Five tests, unexplained for
# three days. See docs/status/REMEDIATION_2026-07-11_test-suite-red.md, cluster E.
#
# This fixture makes that failure mode IMPOSSIBLE TO INTRODUCE SILENTLY: any test that
# leaves sys.path modified now fails loudly, in the test that did it, naming the
# entries it added or removed. Tests that legitimately need a path change must use
# `monkeypatch.syspath_prepend`, which pytest reverts at teardown.
# Design notes, so this guard is neither too loose nor too brittle:
#
#  * It compares SETS, not lists. Several existing tests legitimately call
#    sys.path.insert() inside the test body with a path that tests/conftest.py has
#    ALREADY added (e.g. the scripts dir). That merely creates a duplicate entry --
#    harmless, and a strict list comparison would fail those tests for no reason.
#    Only a genuinely NEW entry, or a VANISHED one, can change what an import resolves
#    to. Those are the two conditions worth failing on.
#
#  * It RESTORES sys.path unconditionally, before raising. A leaking test must not be
#    able to cascade into the rest of the suite -- the offender fails, and only the
#    offender. Without this, the guard would report the leak and then let it corrupt
#    everything downstream anyway, which is the exact behaviour we are eliminating.
# ===========================================================================
# THE INVARIANT FOR THIS FILE (2026-07-12), and how it was learned the hard way.
# ===========================================================================
#   *** NO AUTOUSE FIXTURE HERE MAY REQUEST `monkeypatch`. ***
#
# WHY. Two fixtures below are GUARDS: they snapshot global state (sys.path; the data/raw/
# cache tree) at setup and inspect it at teardown. For a guard to be correct, it must run
# its check AFTER every other finaliser -- in particular after `monkeypatch` has undone what
# a test did with `monkeypatch.syspath_prepend` / `monkeypatch.setattr`.
#
# Fixtures tear down in REVERSE order of setup. If an AUTOUSE fixture requests `monkeypatch`,
# pytest hoists monkeypatch into the autouse group and sets it up BEFORE the guards -- so
# monkeypatch's finaliser runs AFTER theirs. The sys.path guard then inspects a sys.path that
# monkeypatch has not yet reverted, and errors a test that did nothing wrong. That is exactly
# what happened to the two tests in tests/test_rekey_seq_windows_v2.py, which legitimately
# publish a counterfeit package via `monkeypatch.syspath_prepend`.
#
# WHAT DID NOT WORK. Re-declaring the fixtures in a different order. pytest hoists an autouse
# fixture's DEPENDENCIES regardless of where that fixture is declared, so monkeypatch was
# still set up first and the guard still fired. Declaration order was never the lever, and a
# comment here previously claimed it was -- it was wrong, and this replaces it.
#
# WHAT WORKS. `_isolate_connector_caches` (tests/conftest.py since 2026-11-04) saves and restores the module attributes BY HAND
# and requests only `tmp_path`. With no autouse fixture depending on it, `monkeypatch` is
# instantiated only when a TEST asks for it -- i.e. after every autouse fixture -- so its
# finaliser runs FIRST, and the guards see fully-reverted global state.
#
# WHERE IT BINDS SINCE 2026-11-04 (MEASURED, independent review). pytest sets up the autouse fixtures of an OUTER conftest before
# those of an inner one, and within one conftest in order of name. The guards are in this outermost conftest, so an autouse
# fixture in tests/conftest.py or deeper is set up after them, and a `monkeypatch` it requests is torn down before them: with
# _isolate_connector_caches changed to request `monkeypatch`, tests/test_rekey_seq_windows_v2.py gave 7 passed and 2 errors in the
# old layout and 7 passed, 0 errors in this one (tests/unit/conftest.py::_isolate_spliceai requests it, harmlessly, in both).
# Inside THIS file the rule still binds: _isolate_github_workflow_commands sorts ahead of the two guards. tests/conftest.py keeps
# the rule by choice. The autouse order is now: _isolate_github_workflow_commands, _no_data_dir_writes, _no_sys_path_leaks (this
# file), then tmp_path and _isolate_connector_caches (tests/conftest.py) -- so the guards also see the connector-cache fixture's
# first import of the embedding and protein modules (measured: it leaves sys.path unchanged and writes nothing there).
#
# If you add an autouse fixture here and reach for `monkeypatch`, don't. Save and restore
# explicitly, or you will silently break the guards and blame the wrong test.
# ---------------------------------------------------------------------------
# data/ pollution guard (added 2026-07-11) -- DETECTION.
# ---------------------------------------------------------------------------
# A test must not write into the repository's data/ tree. Measured, on a fresh clone:
#
#   run 1: 1805 passed, 17 skipped
#   run 2: 1812 passed, 10 skipped     <- SAME checkout, SAME code
#
# Seven tests in test_alphafold.py skipped on run 1 ("real cached CIF not present") and
# PASSED on run 2, because run 1 DOWNLOADED AF-E7ENB7-F1-model_v4.cif from
# https://alphafold.ebi.ac.uk and wrote it into the checkout (ProteinStructurePipeline
# defaults cache_dir to a CWD-relative "data/raw/cache/alphafold"). Two ESM-2 tests were
# likewise writing esm2_cache.sqlite + esm2_scores.parquet into data/raw/cache.
#
# A suite whose result depends on whether it has been run before is not a suite. And none
# of it showed up in `git status`, because data/raw/ is gitignored -- the tool that would
# have caught it was blindfolded. cf. INCIDENT_2026-06-14_data-junction-dangling, which
# already recorded that tests "write to the REAL data/" and was never acted on.
#
# This guard makes the pollution LOUD and attributes it to the test that did it. Tests
# needing a cache must pass tmp_path; tests needing a real artifact must use a committed
# fixture under tests/fixtures/ (see tests/unit/test_alphafold.py).
#
# Scope: data/raw/cache only -- the directory the suite was actually polluting. Widen it
# if new offenders appear; do NOT widen it blindly, since some tracked data/ files are
# legitimately read (data/external, data/processed, data/reference are all committed).
_DATA_CACHE = _here.parent / "data" / "raw" / "cache"

# COST, and how the first version of this guard got it catastrophically wrong.
#
# v1 called _DATA_CACHE.rglob("*") and stat()ed every entry, TWICE PER TEST. That
# directory holds 36,202 files (36,074 of them AlphaFold structures -- the 8.77 GB cache
# recorded in docs/STORAGE_ACTION_LEDGER_2026-07-03.md). The arithmetic:
#
#     1,822 tests x 2 snapshots x 36,202 files = ~132,000,000 stat() calls
#
# The suite went from 7 minutes to 6 hours 45 minutes. A guard that costs 58x the runtime
# it protects will simply be deleted by the next person, and then the defect returns.
#
# v2 is O(1) per test. It scans ONLY the immediate entries of data/raw/cache (~a handful),
# never recursing, and relies on a filesystem invariant:
#
#     * a DIRECTORY's mtime changes when an entry is CREATED or REMOVED inside it,
#     * a FILE's mtime and size change when it is REWRITTEN.
#
# So a new CIF inside data/raw/cache/alphafold/ is caught by that directory's mtime,
# without ever listing its 36,074 entries. A rewrite of esm2_scores.parquet is caught by
# that file's mtime+size.
#
# Known limit, stated rather than hidden: modifying an EXISTING file nested inside a
# subdirectory (rather than creating one) may not move the parent directory's mtime and
# can escape this guard. Creation -- the behaviour that actually broke idempotency -- is
# always caught. Widen it only with the cost arithmetic above in front of you.
def _fingerprint() -> frozenset:
    if not _DATA_CACHE.is_dir():
        return frozenset()
    out = []
    try:
        with os.scandir(_DATA_CACHE) as it:
            for e in it:
                try:
                    st = e.stat()
                except OSError:
                    continue
                is_dir = e.is_dir()
                out.append((e.name, is_dir, st.st_mtime_ns, 0 if is_dir else st.st_size))
    except OSError:
        return frozenset()
    return frozenset(out)


@pytest.fixture(autouse=True)
def _no_data_dir_writes():
    before = _fingerprint()
    yield
    after = _fingerprint()
    if after == before:
        return

    # Only NOW -- on an actual violation -- do the expensive work of naming the culprit.
    changed = sorted(
        {n for n, *_ in (after - before)} | {n for n, *_ in (before - after)}
    )
    raise AssertionError(
        "This test WROTE into the repository's data/raw/cache tree. That makes the suite "
        "non-hermetic and NON-IDEMPOTENT: a later run sees the artifact and behaves "
        "differently. Measured on a clean clone before this guard existed --\n"
        "    run 1: 1805 passed, 17 skipped\n"
        "    run 2: 1812 passed, 10 skipped   (SAME checkout, SAME code)\n"
        "because run 1 downloaded an AlphaFold structure into the checkout and run 2's "
        "collection-time skipif then found it.\n"
        "None of this appears in `git status` -- data/raw/ is gitignored, so the tool that "
        "would flag it is blindfolded.\n"
        f"  ENTRIES CHANGED under data/raw/cache: {changed}\n"
        "Pass an explicit cache path under tmp_path, or use a committed fixture under "
        "tests/fixtures/ (see tests/unit/test_alphafold.py). "
        "docs/status/REMEDIATION_2026-07-11_test-suite-red.md has the full write-up."
    )


@pytest.fixture(autouse=True)
def _no_sys_path_leaks():
    before = list(sys.path)
    try:
        yield
    finally:
        after = list(sys.path)
        added = [p for p in dict.fromkeys(after) if p not in set(before)]
        removed = [p for p in dict.fromkeys(before) if p not in set(after)]
        # Restore FIRST -- containment before reporting.
        sys.path[:] = before
        if added or removed:
            raise AssertionError(
                "This test leaked a permanent change to sys.path. That corrupts every "
                "later test, and every subprocess they launch with a PYTHONPATH built "
                "from sys.path (the child starts with an empty sys.modules and will "
                "resolve the leaked path FIRST).\n"
                f"  ADDED  : {added}\n"
                f"  REMOVED: {removed}\n"
                "Use `monkeypatch.syspath_prepend(...)` rather than `sys.path.insert(...)`"
                " -- pytest reverts it at teardown. Precedent: "
                "tests/test_rekey_seq_windows_v2.py. Full write-up: "
                "docs/status/REMEDIATION_2026-07-11_test-suite-red.md (cluster E)."
            )

# ---------------------------------------------------------------------------
# GitHub workflow-command isolation (added 2026-09-27) -- PREVENTION.
# ---------------------------------------------------------------------------
# MEASURED on CI run #896 (the merge of #28): the pytest (3.11) and (3.12) job summaries carried
# "Source-monitor run verification (PREVIEW)" reports -- one saying run 36300779115 was VERIFIED and
# one saying the SAME run was NOT VERIFIED ("archive digest ... differs from GitHub's"). Neither
# verification happened: tests/unit/test_report_verifier.py called scripts/verify_monitor_run.py's
# main(), which appended to $GITHUB_STEP_SUMMARY -- and inside CI that variable is SET. A tampered-
# archive TEST published a fabricated verdict about a real run onto CI's own summary page.
#
# These six variables name the files through which a process PUBLISHES to its workflow run (job
# summary, step outputs, environment and PATH for later steps, action state, artifact declarations). No test may publish.
# They are removed before every test and restored after it; a subprocess a test launches inherits
# os.environ, so it cannot publish either. Same discipline as tests/conftest.py's _isolate_connector_caches:
# save and restore BY HAND, never `monkeypatch` (see THE INVARIANT FOR THIS FILE).
#
# THE ONE SOURCE of this set (2026-09-29): the isolation tests parse it from this file and require ci.yml's `env -u`
# flags to equal it. GITHUB_ARTIFACTS added 2026-09-29: the runner-variable census in CI run #899 (names only) showed it,
# GitHub's variables reference documents it as the file that DECLARES workflow artifacts for the current step (one
# declaration per line), and actions/runner v2.336.0 added it. GITHUB_ARTIFACTS_LIST is a READ-ONLY metadata file --
# not a publication channel -- and is deliberately NOT removed.
_GITHUB_WORKFLOW_COMMAND_FILES = ("GITHUB_STEP_SUMMARY", "GITHUB_OUTPUT", "GITHUB_ENV", "GITHUB_PATH", "GITHUB_STATE",
                                  "GITHUB_ARTIFACTS")

# LAYER B (added 2026-09-29, owner ruling 2026-09-28). MEASURED: with only the per-test fixture below, a test MODULE that
# publishes at IMPORT time (during collection) still wrote -- and pytest exited 0. This conftest is imported before any
# test module is collected, so the variables are removed HERE for the whole session. LAYER C (ci.yml: `env -u ...`)
# removes them before the interpreter even starts, covering plugins that load before this file; LAYER A (the fixture
# below) still restores around every test.
for _name in _GITHUB_WORKFLOW_COMMAND_FILES:
    os.environ.pop(_name, None)


@pytest.fixture(autouse=True)
def _isolate_github_workflow_commands():
    """No test may write to the running workflow's summary, outputs, environment, PATH or state."""
    saved = {name: os.environ.pop(name, None) for name in _GITHUB_WORKFLOW_COMMAND_FILES}
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


# ---------------------------------------------------------------------------
# The environment of a CHILD pytest that a test starts (added 2026-11-03) -- the one source.
# ---------------------------------------------------------------------------
# Seven calls in six test files run a child pytest and read its console (measured 2026-11-03 by parsing tests/:
# test_working_tree_guard.py, test_warning_filters_are_scoped.py, test_sklearn_parallel_warning_contract.py (two),
# test_replicate_engine.py, test_review_status_tier.py, test_github_workflow_command_isolation.py); every one builds its
# environment here. What a pytest prints depends on variables it
# inherits, so a child built from os.environ as it stands passes or fails with the host. MEASURED 2026-11-03 (the second, an
# independent review): with CI=true -- which GitHub Actions sets -- pytest stops truncating its short summary (_pytest/compat.py
# running_on_ci reads CI and BUILD_NUMBER), and a count of messages doubled; with PY_COLORS=1 three child tests failed on
# colour codes. Dropped as well: the width (COLUMNS, LINES), the other colour switches (FORCE_COLOR, NO_COLOR), and
# what adds options, plugins or filters (PYTEST_ADDOPTS, PYTEST_PLUGINS, PYTHONWARNINGS). Everything else is inherited.
CHILD_PYTEST_ENVIRONMENT_DROPPED = ("CI", "BUILD_NUMBER", "COLUMNS", "LINES", "PY_COLORS", "FORCE_COLOR", "NO_COLOR",
                                    "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTHONWARNINGS")


@pytest.fixture
def child_pytest_environment():
    """A function returning the environment for a child pytest: os.environ without the variables above, plus the given ones."""
    def build(**extra: str) -> dict:
        env = {k: v for k, v in os.environ.items() if k not in CHILD_PYTEST_ENVIRONMENT_DROPPED}
        env.update(extra)
        return env
    return build


# ---------------------------------------------------------------------------
# HOW a child pytest is started, which plugins it loads, and where its whole output goes (added 2026-12-10, set ct) -- the one
# launcher of every child pytest in this repository's tests.
# ---------------------------------------------------------------------------
# THREE DEFECTS, one place (owner rulings of 2026-12-10: Part III section 7, CR-29 and CR-30; finding CHILD-OUTPUT-TAIL-1).
#   * WMI CONTAINMENT (WIN-WMI-QUERY-CRASH-1). On the legacy Windows runtime (CPython 3.12.10) the suite runs under
#     src/genomic_variant_classifier/deps/wmi_containment.py, which replaces platform._wmi_query in ITS process only. A child that
#     a test starts with `python -m pytest` is a fresh interpreter, uncontained: the crash of 2026-12-09 was such a child
#     (tests/unit/test_github_workflow_command_isolation.py). child_pytest_command starts a child the way this session was
#     started -- through the containment when this process is contained -- and the check just below refuses, at import of this
#     file, a child that inherits GVC_WMI_CONTAINMENT without being contained itself.
#   * PLUGINS. A child used to inherit PYTEST_DISABLE_PLUGIN_AUTOLOAD from whoever started the suite, so the plugins it loaded
#     depended on the invoker (CHILD_PYTEST_ENVIRONMENT_DROPPED above did not list it). Now a child loads NO plugin that it does
#     not name: child_pytest sets PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 and passes `-p NAME` for each plugin the test declares (an
#     entry-point name, accepted by -p with autoloading disabled, pytest 9.0.3). A named plugin that is not installed stops the
#     child with pytest's own error instead of silently reducing what it tests.
#   * COMPLETE OUTPUT. 28 assertions in 13 test files reported only the last 300 to 3,000 characters of a child's output; Python's
#     fault handler prints the crashing frame FIRST, so the crash of 2026-12-09 was reported without its frame. child_pytest (and
#     child_output_report for any other child process) writes both streams IN FULL to files under the test's tmp_path and
#     reports their paths, sizes, digests, head and tail (src/genomic_variant_classifier/repository_hygiene/child_output.py, the
#     one implementation, also used directly by test helpers that have no fixture).
# tests/unit/test_child_process_launch.py proves each part, and that no test starts a child pytest any other way.
_WMI_CONTAINMENT_VARIABLE = "GVC_WMI_CONTAINMENT"


def _wmi_containment_state():
    """The state deps/wmi_containment.py keeps on platform._wmi_query, or None (read here without importing that module)."""
    import platform

    return getattr(getattr(platform, "_wmi_query", None), "_gvc_wmi_containment", None)


if os.environ.get(_WMI_CONTAINMENT_VARIABLE) and _wmi_containment_state() is None:
    raise pytest.UsageError(
        "conftest.py (the repository root's): this pytest inherited {}={!r} -- its parent runs under the WMI containment of the "
        "legacy Windows runtime (WIN-WMI-QUERY-CRASH-1) -- but this process is NOT contained: it was started as `python -m pytest`, "
        "not through src/genomic_variant_classifier/deps/wmi_containment.py. Start child pytests with the child_pytest or "
        "child_pytest_command fixture.".format(_WMI_CONTAINMENT_VARIABLE, os.environ[_WMI_CONTAINMENT_VARIABLE]))


def _child_pytest_argv(interpreter_flags=()) -> list:
    state = _wmi_containment_state()
    if state is None:
        return [sys.executable, *interpreter_flags, "-m", "pytest"]
    from genomic_variant_classifier.deps import wmi_containment

    return [sys.executable, *interpreter_flags, str(Path(wmi_containment.__file__).resolve()), "run", "--target", state["target"],
            "-m", "pytest"]


@pytest.fixture
def child_pytest_command():
    """A function returning the argv prefix that starts a child pytest as this session was started (see above)."""
    def build(*interpreter_flags: str) -> list:
        return _child_pytest_argv(interpreter_flags)
    return build


@pytest.fixture
def child_output_report(tmp_path):
    """A function turning a finished child process (subprocess.CompletedProcess with text streams) into its report, after writing
    both streams in full under tmp_path (CHILD-OUTPUT-TAIL-1). Use it in assertion messages instead of a slice of the output."""
    from genomic_variant_classifier.repository_hygiene import child_output

    def report(completed, label: str = "child") -> str:
        return child_output.report(completed, label, folder=tmp_path)
    return report


@pytest.fixture
def child_pytest(tmp_path, child_pytest_environment):
    """A function running ONE child pytest deliberately and returning a ChildRun (see the section above).

        child_pytest(args, cwd=..., plugins=(), autoload=False, interpreter_flags=(), env=None, timeout=600, junit=False)

    `args` follow `python -m pytest`. `env` defaults to child_pytest_environment(); a test that builds its own passes it, and the
    plugin policy is applied on top: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 and `-p NAME` for each of `plugins`, unless autoload=True
    (which removes the variable: every installed plugin loads, as in the parent's default). junit=True adds --junitxml under
    tmp_path, so ChildRun.outcomes() can admit the exact test identities the child ran."""
    import subprocess

    from genomic_variant_classifier.repository_hygiene import child_output

    def run(args, *, cwd, plugins=(), autoload=False, interpreter_flags=(), env=None, timeout=600, junit=False, label="child pytest"):
        environment = dict(env) if env is not None else child_pytest_environment()
        if autoload:
            if plugins:
                raise AssertionError("child_pytest: name plugins OR allow autoloading, not both")
            environment.pop("PYTEST_DISABLE_PLUGIN_AUTOLOAD", None)
        else:
            environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        argv = _child_pytest_argv(interpreter_flags) + [x for name in plugins for x in ("-p", name)] + [str(a) for a in args]
        junit_path = None
        if junit:
            (tmp_path / "child-output").mkdir(exist_ok=True)
            junit_path = tmp_path / "child-output" / "{}.junit.xml".format(len(list((tmp_path / "child-output").glob("*.junit.xml"))) + 1)
            argv += ["--junitxml", str(junit_path)]
        done = subprocess.run(argv, cwd=str(cwd), env=environment, capture_output=True, text=True, timeout=timeout)
        return child_output.save(tmp_path, label, argv, done.returncode, done.stdout, done.stderr, junit_path)
    return run


# The conftest.py of a CHILD project (added 2026-11-05) -- the one source. Four test files run child sessions whose root conftest.py
# is this file; until 2026-11-05 each wrote a byte copy. A byte copy now imports this file's list of filter-registering modules
# (torch, spaCy and the rest, about 4 s) at session start, and with no pyproject.toml of the repository's to hide them, reports the
# three warnings torch_geometric emits about its own code: neither has anything to do with the guard such a session tests. So a
# child gets this file with exactly one statement changed -- _FILTER_REGISTERING_MODULES, replaced by the names given (none by
# default) -- found by parsing; tests/unit/test_filter_registering_imports.py proves nothing else differs.
@pytest.fixture
def child_conftest():
    """A function returning this file's bytes with _FILTER_REGISTERING_MODULES replaced by the given module names."""
    def build(*names: str) -> bytes:
        import ast

        text = _here.read_text(encoding="utf-8")
        found = [node for node in ast.parse(text, filename=str(_here)).body if isinstance(node, ast.Assign)
                 and [getattr(target, "id", "") for target in node.targets] == ["_FILTER_REGISTERING_MODULES"]]
        if len(found) != 1:
            raise AssertionError("conftest.py (the repository root's) must assign _FILTER_REGISTERING_MODULES exactly once; "
                                 "found {}".format(len(found)))
        lines = text.splitlines(keepends=True)
        listing = "_FILTER_REGISTERING_MODULES = {!r}\n".format(tuple(names))
        return "".join(lines[:found[0].lineno - 1] + [listing] + lines[found[0].end_lineno:]).encode("utf-8")
    return build


# ---------------------------------------------------------------------------
# Temporary-file containment (added 2026-10-12) -- PREVENTION.
# ---------------------------------------------------------------------------
# MEASURED 2026-10-11 on the owner's machine (census of %TEMP%): 973 folders named tmp*, created by the test runs of 2026-10-09
# and 2026-10-10 and never removed -- 72 `tempfile.mkdtemp()` calls in nine test files, plus library code that calls
# mkdtemp/mkstemp itself. Each run left more; pytest's own retention never saw them, because they were not under its root.
#
# This points `tempfile` -- and TMPDIR/TEMP/TMP, which every child process inherits (git, a child pytest, a child interpreter)
# -- at a folder INSIDE pytest's base temporary directory, from configuration to the end of the run. Every mkdtemp, mkstemp,
# NamedTemporaryFile and TemporaryDirectory then lands where pytest manages the lifetime (an explicit --basetemp is emptied by
# the next run; the default root keeps the last three runs). The call sites are contained by construction, including ones not
# yet written. tests/unit/test_working_tree_guard.py proves it inside a test, from a child interpreter, and at import time.
#
# WHY A HOOK AND NOT A FIXTURE. The first version was a session fixture. MEASURED: a full run still left torchinductor_root in
# the outer temporary folder -- created while modules were imported during COLLECTION, before any fixture exists (a
# --collect-only run creates it too). pytest_configure runs before collection; trylast puts it after pytest's own tmpdir plugin
# has made the factory that the tmp_path_factory fixture itself returns (config._tmp_path_factory). If that factory is ever
# absent, the run stops here with that said, rather than running uncontained.
#
# Saved and restored BY HAND, never `monkeypatch` (THE INVARIANT FOR THIS FILE), and restored FIRST at unconfigure. A test that
# changes any of these with monkeypatch gets this value back afterwards.
_TEMPORARY_FILE_VARIABLES = ("TMPDIR", "TEMP", "TMP")
_CONTAINMENT_SAVED = pytest.StashKey()


@pytest.hookimpl(trylast=True)
def pytest_configure(config) -> None:
    import tempfile

    factory = getattr(config, "_tmp_path_factory", None)
    if factory is None:
        raise pytest.UsageError(
            "conftest.py (the repository root's) cannot contain temporary files: pytest's temporary-path factory "
            "(config._tmp_path_factory, the object the tmp_path_factory fixture returns) does not exist in this pytest. Without it "
            "every mkdtemp() in the suite would land in the system temporary folder and stay there.")
    root = factory.getbasetemp() / "tempfile"
    root.mkdir()
    config.stash[_CONTAINMENT_SAVED] = ({name: os.environ.get(name) for name in _TEMPORARY_FILE_VARIABLES}, tempfile.tempdir)
    for name in _TEMPORARY_FILE_VARIABLES:
        os.environ[name] = str(root)
    tempfile.tempdir = str(root)
    _run_joblib_sequentially(config)


# ---------------------------------------------------------------------------
# No thread-parallel scikit-learn in the session, and a guard on the warning filters (added 2026-11-03,
# SKLEARN-WARNING-FILTER-RACE-1) -- PREVENTION and DETECTION.
# ---------------------------------------------------------------------------
# THE DEFECT. On Python 3.12 the warning filters are ONE process-wide list, and `warnings.catch_warnings` saves it on entry and
# rebinds the saved list on exit. scikit-learn 1.8.0 runs every task of a thread-parallel estimator (RandomForestClassifier with
# n_jobs != 1) inside `catch_warnings(); resetwarnings()` and refills the list one entry at a time (sklearn/utils/parallel.py,
# read in full). Concurrent tasks enter and exit out of order, so the process is left bound to some worker's REBUILT copy, and an
# unlucky interleaving empties a list outright. Upstream issue scikit-learn #35089 (opened 2026-10-06) is open; its reporter
# finds every build with the global interpreter lock affected, 3.14 included, and Python's concurrency-safe warnings
# (context_aware_warnings) stay off by default on those builds through 3.15.
#
# MEASURED, 2026-11-03:
#   * inside pytest, in the sandbox (2 processors): 20 of 20 RandomForest fits (500 trees, n_jobs=-1) left the process bound to
#     a different list, and each changed an entry's meaning -- Python's default::DeprecationWarning:__main__ names its module as
#     a plain string (matched by equality) and comes back as a regular expression (matched by prefix);
#   * on the owner's machine (8 processors): 448 copies of scikit-learn's "`sklearn.utils.parallel.delayed` should be used with
#     ..." warning reached pytest from tests/unit/test_isolation_prerequisite.py (2026-11-03 06:18 UTC), and 1,000 from
#     tests/unit/test_containment_serving.py on pull request #58's validation (2026-11-01) -- through pyproject.toml's ignore
#     entry for that message. While a list is empty EVERY entry is gone, the `error::` entries included: a test that must fail
#     on an unclosed file or an undefined ranking metric would pass instead.
# A probe outside pytest (2026-11-03) counted 0 changes in 700 fits on that machine; it compared contents only, after
# resetwarnings() had removed the one entry that comes back changed, so it could not see what the sandbox measured inside pytest.
#
# PREVENTION. joblib's THREAD backend is its sequential backend for the whole session: `joblib.register_parallel_backend`
# (public) maps the name "threading" to joblib's SequentialBackend here at configuration -- before collection, as the
# temporary-file containment above is -- and the original is registered again at unconfigure. Every joblib thread request that
# NAMES its backend goes through that one name (joblib 1.5.3, joblib/parallel.py, read): an explicit backend="threading"
# (scikit-learn 1.8.0: ensemble/_hist_gradient_boosting/binning.py:240 and metrics/pairwise.py:1979), the hints prefer="threads"
# and require="sharedmem" (thirteen sites -- eleven literal, two passed through a variable: ensemble/_iforest.py:296 and
# linear_model/_logistic.py:1948 -- resolved through DEFAULT_THREAD_BACKEND = "threading"), and parallel_config(backend=
# "threading"). Not covered, by construction: a backend INSTANCE (Parallel(backend=ThreadingBackend()), or one handed to
# parallel_config), which bypasses the registry -- measured 2026-11-03: none in the package, the tests, the scripts or
# scikit-learn 1.8.0 outside its own tests -- and a thread pool that is not joblib's. The guard below catches both by their
# effect. joblib's PROCESS backends are untouched: a worker process has its own filters, and scalable_svm's bags keep running as
# they do in production.
# MEASURED 2026-11-03, a 16-tree forest at n_jobs=-1, a histogram gradient-boosting fit and pairwise_distances(n_jobs=2): with
# joblib's registry as shipped, all 40 of scikit-learn's tasks ran in worker threads and the filters were rebound and changed;
# with "threading" mapped to the sequential backend, all 40 ran in the main thread -- also under parallel_config(backend=
# "threading") -- and the filters were bound and unchanged. The FIRST version of this change set parallel_config(backend=
# "sequential") instead; the guard below then failed a test in tests/unit/test_containment_propagation.py, because an explicit
# backend="threading" overrides that setting (the histogram binning's), and the setting also made the process backends
# sequential, which nothing called for. Results: a forest's trees are seeded before they are dispatched -- measured with 500 trees
# on 3,000 rows (2 processors), identical trees and probabilities bitwise equal to the threaded run's. (Threads add the trees'
# probabilities in the order they finish, so on more processors a threaded run's last bits may vary; the sequential order is
# fixed.) Production runs keep their threads; this governs the suite.
#
# DETECTION. The warning state is taken before a test's setup -- before every fixture, module- and session-scoped ones included --
# and compared after its teardown. The test in which a change is found FAILS at teardown, naming it, when the list object pytest
# bound for it was replaced, when any entry it started with is gone (an entry changed in meaning is one gone and one new), when
# those entries are no longer in their original order (order is precedence: the first matching entry decides), when
# warnings.showwarning or the hook pytest records through (warnings._showwarnmsg_impl) was replaced, or when joblib's
# "threading" name no longer maps to the sequential backend. The state is restored first, so later tests start whole. Each of
# these is how the race shows itself; none is how a correct test behaves: a filter set inside `with warnings.catch_warnings():`
# in a test or a function-scoped fixture, pytest.warns and the recwarn fixture all restore before teardown ends. A
# catch_warnings opened in a MODULE- or SESSION-scoped fixture is found too, in the test it was opened in and in the test whose
# teardown closes it: pytest binds a fresh list for every test, so such a fixture's filters never governed the tests between.
# THE SESSION FAILS as well whenever any test was found changing the state (exit 1, its node named in this guard's section of the
# terminal summary): MEASURED (independent review, 2026-11-03), pytest reports any exception in the teardown of an xfail-marked
# test as "xfailed", which would otherwise hide the finding. An interrupt during teardown (KeyboardInterrupt, SystemExit,
# pytest.exit) is never replaced: the state is restored and recorded, and the interrupt propagates.
# AN ENTRY ADDED during a test fails it too, since 2026-11-05 (WARNING-FILTER-REORDER-AT-FIRST-IMPORT-1; from 2026-11-03 added
# entries were listed in the summary, not failed). simplefilter() and filterwarnings() put an entry at the FRONT of the list,
# ahead of pyproject.toml's entries, for the rest of the test -- an identical entry already in the list is MOVED there, the one
# shape that failed before -- so an added entry and a moved one have the same effect, and differed only by whether that entry
# happened to exist already. Libraries that register filters when first imported are imported at session start (the next
# section), so no test's first import can register anything; what is left to fail is a test that sets a filter outside
# `with warnings.catch_warnings():`, or a library missing from that section's list.
# Hook wrappers, not fixtures: no fixture runs before a module-scoped fixture is set up (THE INVARIANT FOR THIS FILE holds --
# nothing here requests monkeypatch). tests/unit/test_sklearn_parallel_warning_contract.py proves both, in this session and in
# child sessions that run this file (child_conftest, above).
_JOBLIB_THREAD_BACKEND = pytest.StashKey()
_WARNING_STATE_BEFORE_SETUP = pytest.StashKey()
_WARNING_GUARD_TALLY = pytest.StashKey()


def _joblib_thread_name_is_sequential() -> bool:
    from joblib.parallel import BACKENDS

    return BACKENDS["threading"] is BACKENDS["sequential"]


def _run_joblib_sequentially(config) -> None:
    import joblib
    from joblib.parallel import BACKENDS, get_active_backend

    config.stash[_JOBLIB_THREAD_BACKEND] = BACKENDS["threading"]
    config.stash[_WARNING_GUARD_TALLY] = {"checked": 0, "failed": [], "printed": False}
    joblib.register_parallel_backend("threading", BACKENDS["sequential"])
    resolved = [type(get_active_backend(prefer="threads", require="sharedmem")[0]), type(get_active_backend(prefer="threads")[0]),
                type(get_active_backend(require="sharedmem")[0])]
    if not _joblib_thread_name_is_sequential() or any(b is not BACKENDS["sequential"] for b in resolved):
        raise pytest.UsageError(
            "conftest.py (the repository root's) mapped joblib's 'threading' backend to its sequential one, and joblib does not "
            "resolve thread requests to it (resolved: {}). Thread-parallel scikit-learn would rebind the warning filters "
            "(SKLEARN-WARNING-FILTER-RACE-1); the suite does not run without this.".format([b.__name__ for b in resolved]))


def _warning_state() -> tuple:
    import warnings

    return warnings.filters, tuple(warnings.filters), warnings.showwarning, warnings._showwarnmsg_impl


def _describe_filter(entry) -> str:
    action, message, category, module, lineno = entry
    return "{}  message={!r}  category={}  module={!r}  line={}".format(
        action, getattr(message, "pattern", message), getattr(category, "__name__", category), module, lineno)


def _filter_differences(binding, entries: tuple, after_binding, after: tuple, bound: str, subject: str) -> list:
    """Every difference between two warning-filter states, one line each; empty only when they are the same list object holding the
    same entries in the same order. Shared by the per-test guard and the collection check; `bound` and `subject` name the 'before'.
    Each finding says where the entry stands now: precedence is position (the first matching entry decides)."""
    found = []
    if after_binding is not binding:
        found.append("warnings.filters is a DIFFERENT list from the one bound {} ({} entries, now {})".format(
            bound, len(entries), len(after)))
    gone = [e for e in entries if e not in after]
    new = [e for e in after if e not in entries]
    if gone:
        found.append("the filter entries changed: {} gone, {} new".format(len(gone), len(new)))
        found.extend("    gone: " + _describe_filter(e) for e in gone)
        found.extend("    new:  " + _describe_filter(e) for e in new)
        return found
    now = {e: after.index(e) for e in entries}               # where each entry it started with stands now (its first occurrence)
    if new:
        found.append("{} filter entr{} registered -- by simplefilter() or filterwarnings() outside "
                     "`with warnings.catch_warnings():`, or by a library's first import:".format(
                         len(new), "y was" if len(new) == 1 else "ies were"))
        for e in new:
            i = after.index(e)
            found.append("    new:  {}  (position {} of {}; ahead of {} of the {} entries {} started with)".format(
                _describe_filter(e), i + 1, len(after), sum(1 for s in entries if now[s] > i), len(entries), subject))
    moved = []
    for j, e in enumerate(entries):
        overtaken = sum(1 for o in entries[:j] if now[o] > now[e])     # entries it used to follow and now precedes
        if overtaken:
            moved.append("    moved: {}  (now ahead of {} entr{} it used to follow)".format(
                _describe_filter(e), overtaken, "y" if overtaken == 1 else "ies"))
    if moved:
        found.append("the entries {} started with are no longer in their original order (order is precedence):".format(subject))
        found.extend(moved)
    if not found and tuple(after) != tuple(entries):
        # Nothing new, nothing gone, nothing out of order -- and still not the same: an entry appears more often (only a direct
        # list operation can do that; simplefilter() and filterwarnings() remove an identical entry first). Fail closed.
        extra = [e for e in dict.fromkeys(after) if after.count(e) > entries.count(e)]
        found.append("the entries {} started with are all there, in order, and the list still differs: duplicated".format(subject))
        found.extend("    duplicated: {}  (now {} times, {} before)".format(_describe_filter(e), after.count(e), entries.count(e))
                     for e in extra)
    return found


def _state_differences(before: tuple, after: tuple, bound: str, subject: str) -> list:
    """_filter_differences, plus the two functions warnings are shown through. `before` and `after` are _warning_state()s."""
    found = _filter_differences(before[0], before[1], after[0], after[1], bound, subject)
    if after[2] is not before[2]:
        found.append("warnings.showwarning was replaced: {!r}".format(after[2]))
    if after[3] is not before[3]:
        found.append("warnings._showwarnmsg_impl (the hook pytest records warnings through) was replaced: {!r}".format(after[3]))
    return found


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_setup(item):
    item.stash[_WARNING_STATE_BEFORE_SETUP] = _warning_state()
    item.stash[_NETWORK_START] = len(_NETWORK["attempts"])
    _NETWORK["where"] = ("setup", item.nodeid)
    return (yield)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_call(item):
    _NETWORK["where"] = ("call", item.nodeid)
    return (yield)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    _NETWORK["where"] = ("teardown", item.nodeid)
    try:
        result = yield
    except (KeyboardInterrupt, SystemExit, pytest.exit.Exception):
        _check_the_network_attempts(item)                   # recorded; the interrupt is never replaced
        _check_the_warning_state(item, report=False)        # restored and recorded
        raise
    except BaseException:
        _check_both_guards(item)                            # a finding raised here carries the teardown's own error as context
        raise
    finally:
        _NETWORK["where"] = ("between tests", item.nodeid)
    _check_both_guards(item)
    return result


def _check_both_guards(item) -> None:
    """The network guard's finding and the warning-filter guard's, each recorded first; ONE AssertionError carries both."""
    network = _check_the_network_attempts(item)
    try:
        _check_the_warning_state(item)
    except AssertionError as warning_finding:
        if network is None:
            raise
        raise AssertionError("{}\n\n{}".format(warning_finding, network))
    if network is not None:
        raise AssertionError(network)


def _check_the_warning_state(item, report: bool = True) -> None:
    import warnings

    before = item.stash.get(_WARNING_STATE_BEFORE_SETUP, None)
    if before is None:
        raise AssertionError("the warning-filter guard was not armed for {}: its setup hook did not run".format(item.nodeid))
    binding, entries, showwarning, showwarnmsg_impl = before
    after = _warning_state()
    tally = item.config.stash[_WARNING_GUARD_TALLY]
    tally["checked"] += 1
    found = _state_differences(before, after, "before setup", "this test")
    sequential = _joblib_thread_name_is_sequential()
    if not sequential:
        found.append("joblib's 'threading' backend no longer maps to its sequential one (a register_parallel_backend call)")
    if not found:
        return
    tally["failed"].append(item.nodeid)
    # Restore FIRST -- containment before reporting.
    warnings.filters = binding
    binding[:] = entries
    warnings.showwarning = showwarning
    warnings._showwarnmsg_impl = showwarnmsg_impl
    if not sequential:
        import joblib
        from joblib.parallel import BACKENDS

        joblib.register_parallel_backend("threading", BACKENDS["sequential"])
    if not report:
        return
    raise AssertionError(
        "THE WARNING FILTERS AFTER THIS TEST'S TEARDOWN ARE NOT THE ONES BOUND BEFORE ITS SETUP "
        "(SKLEARN-WARNING-FILTER-RACE-1). While they differ, pyproject.toml's entries -- the `error::` ones included -- may not "
        "apply, so a warning that must fail a test may not.\n  " + "\n  ".join(found) + "\n"
        "The usual cause is thread-parallel work that enters warnings.catch_warnings() in worker threads (scikit-learn "
        "estimators with n_jobs != 1 under a threading backend, or a thread pool that is not joblib's); a catch_warnings opened "
        "in a module- or session-scoped fixture is another, and a filter registered during the test -- by the test outside "
        "`with warnings.catch_warnings():`, or by a library imported for the first time inside it (declare that library in "
        "_FILTER_REGISTERING_MODULES, the repository root's conftest.py) -- a third. Set filters inside "
        "`with warnings.catch_warnings():` within the test or a function-scoped fixture, and leave joblib's 'threading' backend "
        "as the repository root's conftest.py registers it. The state has been restored.")


# ---------------------------------------------------------------------------
# Libraries that register warning filters when first imported (added 2026-11-05, WARNING-FILTER-REORDER-AT-FIRST-IMPORT-1) --
# PREVENTION, and a check of its completeness on every run.
# ---------------------------------------------------------------------------
# THE DEFECT. Thirteen libraries in the training-and-test environment register warning filters when first imported, outside a
# catch_warnings of their own (read, 2026-11-04): requests, urllib3, numpy, pandas, scipy, torch, sympy, torch_geometric,
# accelerate, mlxtend, srsly, spaCy and pyspark. mlxtend's frequent_patterns/fpcommon.py:8 calls simplefilter("always",
# DeprecationWarning) at module level; spaCy's errors.py registers numpy's two "size changed" ignore entries again. pytest collects
# inside warnings.catch_warnings() and DISCARDS what collection registered (pytest 9.0.3, _pytest/warnings.py, read): in a full
# run, where collection imports them all, no test runs under those entries. In a run of fewer files, a library those files do
# not import at module level is imported for the first time INSIDE A TEST -- by its body or a fixture -- and what it registers
# goes to the front of that test's filters, ahead of pyproject.toml's entries, for the rest of the test; an identical entry is
# moved there. So a test's filters depended on which tests ran with it.
# MEASURED 2026-11-04 (sandbox, Linux, Python 3.12.3, the training-and-test lock's environment, pytest 9.0.3):
#   * tests/unit/test_1kgp.py run alone: 46 passed, 1 error -- this guard failed the teardown of
#     test_population_cols_in_tabular_features, whose body imports models.variant_ensemble (and through it mlxtend and spaCy) for
#     the first time; the full suite passes it (0 changed).
#   * every one of the 425 files of tests/ run alone, one at a time, with Continuous Integration's options apart from coverage:
#     17 failed this guard (docs/sessions/SESSION_2026-11-05_warning-state-determinism.md has the list).
#   * a census of every filter registration from pytest's plugin loading to the end of the full collection (8,647 tests): 124
#     calls -- 61 by pytest itself (its configured entries per phase, and 29 pytest.importorskip calls), 63 by libraries and
#     Python's os module; the ones that persist come from the thirteen libraries above, imported through the names below.
#
# PREVENTION. At session start -- after the working-tree guard's first snapshot, before collection -- every module named below
# that this environment has is imported inside warnings.catch_warnings(): what it registers is discarded, as collection discards
# it, and the module stays imported, so no later import, in collection or in a test, registers anything again. Every selection
# of tests then runs each test under the filters the full run gives it. A module this environment does not have (the drift
# environment has no torch) cannot be imported by any test either: it is named as absent in this guard's summary. A module that
# is installed and fails to import stops the session with a usage error naming it, what it warned and what it changed in the
# working tree (pytest runs neither the terminal summary nor sessionfinish after session start raises). A TRADE-OFF, chosen: a test
# guarded by pytest.importorskip used to skip when its library was installed but broken; now the session stops, because a broken
# installation is not an absent dependency (the locks install every one of these).
#
# COMPLETENESS, on every run. The warning state (the filters and the two functions warnings are shown through) is compared before
# and after collection, inside the catch_warnings pytest's warnings plugin opens for it (measured: this wrapper runs innermost). If
# it differs, something collection imported changed it -- a library missing from the list below, or a test module that registers
# a filter at module level (which collection discards, and which a run without that module would not have) -- and the session
# stops with a usage error naming the entries, before any test runs; with `-p no:warnings` nothing is discarded, and the check
# stops the session all the same. A library first imported inside a test, never at collection, is caught by the per-test guard
# above. Not a difference, by design: a library that changes the state at CALL time and restores it within the same test.
_FILTER_REGISTERING_MODULES = ("requests", "numpy", "pandas", "scipy.sparse", "scipy.special", "torch", "torch_geometric",
                               "accelerate", "mlxtend.frequent_patterns", "spacy", "pyspark")


def _import_the_filter_registering_modules(config) -> None:
    import importlib
    import importlib.util
    import time
    import warnings

    start = time.perf_counter()
    imported, absent = [], []
    for name in _FILTER_REGISTERING_MODULES:
        top = name.partition(".")[0]
        if top not in sys.modules and importlib.util.find_spec(top) is None:
            absent.append(name)
            continue
        # record=True: the filters in force are the configuration's (pytest applies them for the whole configured session), so an
        # `error::` entry still raises; whatever else the import warns goes to pytest's own report, as a warning collection
        # emitted would -- never to the console unseen, never dropped.
        failure = None
        with warnings.catch_warnings(record=True) as emitted:
            try:
                importlib.import_module(name)
            except Exception as error:
                failure = error
        for message in emitted:
            config.hook.pytest_warning_recorded.call_historic(
                kwargs=dict(warning_message=message, when="config", nodeid="", location=None))
        if failure is not None:
            raise pytest.UsageError(_import_failure(config, name, failure, emitted)) from failure
        imported.append(name)
    config.stash[_WARNING_GUARD_TALLY]["imported"] = (tuple(imported), tuple(absent), time.perf_counter() - start)


def _import_failure(config, name: str, failure: Exception, emitted: list) -> str:
    """The usage error for a listed module that is installed and fails to import. pytest skips the terminal summary and
    sessionfinish when session start raises, so everything that would have been reported later is in this message: the warnings
    the import emitted, and what it changed in the working tree (compared here, against the snapshot taken just before)."""
    from genomic_variant_classifier.repository_hygiene.workspace_snapshot import compare, describe, take_snapshot

    lines = ["conftest.py (the repository root's) imports {!r} at session start, so that the warning filters it registers when "
             "first imported are discarded (WARNING-FILTER-REORDER-AT-FIRST-IMPORT-1). It is installed and failed to import: "
             "{}: {}".format(name, type(failure).__name__, failure)]
    if isinstance(failure, Warning):
        lines.append("  That exception is a warning: a configured `error::` filter turned it into one (this repository's are in "
                     "pyproject.toml).")
    lines.extend("  warned while importing: {}: {} ({}:{})".format(w.category.__name__, w.message, w.filename, w.lineno)
                 for w in emitted)
    before = config.stash.get(_WORKSPACE_BEFORE, None)
    change = compare(before, take_snapshot(_WORKSPACE_ROOT)) if before is not None else None
    if change:
        lines.append("  THE IMPORT CHANGED THE WORKING TREE:")
        lines.extend("  " + line for line in describe(change))
    elif before is not None:
        lines.append("  The working tree is unchanged.")
    lines.append("  Tests that would have skipped such a library through pytest.importorskip now stop the session instead: an "
                 "installed library that cannot be imported is a broken environment, not an absent dependency.")
    return "\n".join(lines)


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_collection(session):
    """The completeness check. trylast: inside pytest's own wrapper, so the comparison is made within the catch_warnings pytest
    opens for collection, around everything collection imports."""
    before = _warning_state()
    _NETWORK["where"] = ("collection", "")
    try:
        result = yield
    finally:
        _NETWORK["where"] = ("between tests", "")
    found = _state_differences(before, _warning_state(), "when collection started", "collection")
    messages = []
    if found:
        messages.append(
            "THE WARNING STATE CHANGED WHILE TESTS WERE COLLECTED (WARNING-FILTER-REORDER-AT-FIRST-IMPORT-1). A module imported by "
            "collection changed it; pytest's warnings plugin discards that when collection ends, but a run that does not collect "
            "that module would make the change inside the first test that imports it, ahead of pyproject.toml's entries.\n  " +
            "\n  ".join(found) + "\n"
            "If a library registered them, add the module that registers them (or one that imports it) to "
            "_FILTER_REGISTERING_MODULES in conftest.py (the repository root's). If a test module did, set the filter with "
            "pytestmark = pytest.mark.filterwarnings(...) instead.")
    network = _network_attempts_outside_tests()
    if network:
        messages.append(
            "CODE RUN WHILE THE SESSION STARTED OR TESTS WERE COLLECTED TRIED TO REACH THE NETWORK (TESTS-REACH-THE-NETWORK-1). "
            "Every attempt was refused (NetworkRefused); a module that reaches the network when it is imported, or a skip condition "
            "that does when it is evaluated at collection, must not:\n  " + "\n  ".join(_describe_attempt(a) for a in network))
    if messages:
        raise pytest.UsageError("\n\n".join(messages))
    return result


# ---------------------------------------------------------------------------
# No test reaches the network (added 2026-11-05, TESTS-REACH-THE-NETWORK-1) -- PREVENTION and DETECTION.
# ---------------------------------------------------------------------------
# THE DEFECT. A test whose code reaches the network passes or fails with the network: with the service up, down, rate-limited,
# answering something new, or refused by a proxy. MEASURED 2026-11-05 (development sandbox, Linux, Python 3.12.3, the
# training-and-test lock's environment, Git 2.47.1, the gate's options and its HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1): the
# whole suite (8,667 tests; 8,635 passed, 26 skipped, 6 xfailed -- the same outcome as without the measurement) run under an audit
# hook (PEP 578) installed in EVERY Python process by a sitecustomize.py, recording each name lookup, connection and program start
# with the test running and the project's frames, joined to the HTTPS proxy's own refusal log:
#   * 15 tests reached the network from the pytest process or its child interpreters, 28 connections and 4 name lookups, every one
#     refused by the sandbox's proxy, every refusal swallowed by the code that made it:
#       - 10 tests of tests/unit/test_core.py::TestAnnotationPipeline and tests/unit/test_esm2_activation.py's
#         test_esm2_emits_delta_norm_column: rest.uniprot.org, from data/esm2.py:193 (_fetch_uniprot_sequence -- ESM2Connector
#         allows a live UniProt lookup by default when no local index is configured, and logs a failure at DEBUG level);
#       - 3 tests running the "data_freshness" pipeline (test_orchestrator_agent_isolation, test_orchestrator_run_telemetry's dry
#         run, test_science_claw_orchestrator_gate): ftp.ncbi.nlm.nih.gov, storage.googleapis.com (twice) and databases.lovd.nl,
#         from agent_layer/agents/data_freshness_agent.py's four polls -- in a DRY RUN;
#       - tests/unit/test_orchestrator_lazy_registry.py's test_ci_data_freshness_pipeline_runs_without_sklearn, in a child
#         interpreter: ftp.ncbi.nlm.nih.gov, storage.googleapis.com, alphafold.ebi.ac.uk, api.github.com and databases.lovd.nl,
#         from agent_layer/agents/database_freshness_detector.py's _default_probe;
#   * collection started Rscript five times (tests/unit/test_inference_backend_trace.py evaluated a DANDELION probe in five skip
#     conditions) in the checkout, whose .Rprofile activates renv: measured alone, one such start took 7.7 s and was refused 24
#     connections to bioconductor.org and packagemanager.posit.co (renv tried to bootstrap itself; the same start with --vanilla
#     took 0.18 s and reached nothing). That is fixed in the test module; R is not Python, and this guard cannot see it.
# On the owner's machine and on Continuous Integration's runners the network is open: those calls are MADE, and what they return
# reaches the test.
#
# PREVENTION. (1) For the whole session this file sets HF_HUB_OFFLINE, TRANSFORMERS_OFFLINE and HF_DATASETS_OFFLINE to 1 -- the
# values Continuous Integration's test step and the installers' validations set, so a local run is the gate's run: no model
# download is attempted, and a test needing weights that are not already cached skips with its reason (INCIDENT_2026-06-12). It
# is done when this file is imported, before the session-start imports, because huggingface_hub reads them at its own import.
# Every child process inherits them. A value the invoker set differently is named in this guard's summary. (2) An audit hook
# (sys.addaudithook, PEP 578) is installed when this file is imported -- before the session-start imports and collection -- and
# REFUSES, by raising NetworkRefused (a ConnectionRefusedError) inside the call, every name lookup of a host that is not the
# loopback and every connection or datagram to an Internet address that is not the loopback, or to a configured proxy on the
# loopback (a proxy there forwards to the network; one elsewhere is refused as any other address is). Nothing leaves the process,
# so every test runs as it would on a machine with no network, whatever machine runs it. Loopback servers and Unix sockets are
# untouched. Audit hooks cannot be removed: it is disarmed at unconfigure.
# THE PROXIES READ (2026-11-05, GUARD-SYSTEM-PROXIES-1): every proxy that urllib.request.getproxies() -- and so requests, httpx
# and aiohttp -- can use: each <scheme>_proxy variable in any letter case (no_proxy excepted), AND the operating system's own
# settings, which getproxies() falls back to when no variable is set: the Windows Internet settings in the registry
# (getproxies_registry) or macOS's System Configuration. Both are read, so a variable cannot hide a system proxy. A setting
# without a port gets its scheme's (http 80, https 443, socks 1080). The first version read six variables only: found when the
# guard was re-examined for Windows after PROGRAM-START-RECORD-PLATFORM-FORM-1, by reading CPython's urllib.request and
# requests.utils, not by a failure. The proxies refused are named, with where each was read, in this guard's summary.
# DETECTION. Each refused attempt is recorded with the test, the phase, the target, the innermost frames of this repository's code
# and, for a proxied request, the destination read from the calling frames (http.client's _tunnel_host). A TEST in which an
# attempt was made FAILS at teardown, naming each one -- also when the code under test swallowed the refusal, as every measured
# site did. An attempt while the session starts or tests are collected stops the session (the collection check above). The
# session fails whenever any test was found (exit 1): pytest reports a teardown failure of an xfail-marked test as "xfailed".
# NOT COVERED, stated: a child process (it inherits the offline variables, not this hook), and any program that is not Python.
# The measurement covered both by recording every program a test starts and the proxy's refusals; after this change it found none.
class NetworkRefused(ConnectionRefusedError):
    """Raised inside a network call by the repository root conftest.py's network guard (TESTS-REACH-THE-NETWORK-1)."""


_OFFLINE_VARIABLES = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
_NETWORK_LOOKUPS = ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyname_ex", "socket.gethostbyaddr",
                    "socket.getnameinfo")
_NETWORK_SENDS = ("socket.connect", "socket.sendto", "socket.sendmsg")
_LOOPBACK_NAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"})
_NETWORK_START = pytest.StashKey()


def _is_loopback(host) -> bool:
    if host is None:
        return True                                   # getaddrinfo(None, port): a local address to bind
    text = host.decode("ascii", "replace") if isinstance(host, (bytes, bytearray)) else str(host)
    text = text.strip("[]").split("%", 1)[0]
    if text == "" or text.lower() in _LOOPBACK_NAMES:
        return True
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


_DEFAULT_PROXY_PORTS = {"http": 80, "https": 443, "socks": 1080, "socks4": 1080, "socks4a": 1080, "socks5": 1080, "socks5h": 1080}


def _loopback_proxies(settings: dict) -> frozenset:
    """{scheme: proxy URL} (urllib.request's form) -> the (host, port) of each proxy on the loopback. Credentials are not kept."""
    found = set()
    for scheme, value in settings.items():
        if scheme == "no" or not isinstance(value, str) or not value:
            continue
        try:
            parts = urlsplit(value if "://" in value else "http://" + value)
            host, port = parts.hostname, parts.port or _DEFAULT_PROXY_PORTS.get(parts.scheme.lower())
        except ValueError:
            continue
        if host and port and _is_loopback(host):
            found.add((host, port))
    return frozenset(found)


def _system_proxy_settings() -> tuple:
    """(where, {scheme: proxy URL}) of the operating system's own proxy settings, or (None, {}) where urllib reads none."""
    import urllib.request

    for where, reader in (("the Windows Internet settings", "getproxies_registry"),
                          ("the macOS System Configuration", "getproxies_macosx_sysconf")):
        if hasattr(urllib.request, reader):
            return where, dict(getattr(urllib.request, reader)())
    return None, {}


def _configured_proxies() -> dict:
    """{(host, port): where it was read} for every proxy on the loopback that urllib.request.getproxies() can use."""
    import urllib.request

    found = {address: "the environment" for address in _loopback_proxies(urllib.request.getproxies_environment())}
    where, settings = _system_proxy_settings()
    for address in _loopback_proxies(settings):
        found[address] = where if address not in found else found[address] + " and " + where
    return found


_NETWORK = {"armed": True, "where": ("configure", ""), "attempts": [], "proxies": _configured_proxies(),
            "offline": {name: os.environ.get(name) for name in _OFFLINE_VARIABLES}, "checked": 0, "failed": [], "printed": False}
for _name in _OFFLINE_VARIABLES:
    os.environ[_name] = "1"


def _project_frames(frame) -> tuple:
    root = str(_here.parent) + os.sep
    own, innermost, tunnel = [], None, None
    while frame is not None:
        name = frame.f_code.co_filename
        mine = name in (__file__, str(_here))
        if innermost is None and not mine:
            innermost = "{}:{}".format(name, frame.f_lineno)
        if name.startswith(root) and not mine and len(own) < 4:
            own.append("{}:{} {}".format(os.path.relpath(name, root[:-1]), frame.f_lineno, frame.f_code.co_name))
        if tunnel is None:
            state = getattr(frame.f_locals.get("self"), "__dict__", None)
            host = state.get("_tunnel_host") if isinstance(state, dict) else None
            if isinstance(host, str) and host:
                tunnel = host
        frame = frame.f_back
    return own, innermost, tunnel


def _refuse_network(event: str, args: tuple) -> None:
    if not event.startswith("socket.") or not _NETWORK["armed"]:
        return
    if event in _NETWORK_LOOKUPS:
        host = args[0][0] if event == "socket.getnameinfo" and isinstance(args[0], tuple) else args[0]
        if _is_loopback(host):
            return
        target = str(host if not isinstance(host, (bytes, bytearray)) else host.decode("ascii", "replace"))
        if event == "socket.getaddrinfo":
            target = "{}:{}".format(target, args[1])
    elif event in _NETWORK_SENDS:
        sock, address = args[0], args[1]
        if getattr(sock, "family", None) not in (socket.AF_INET, socket.AF_INET6) or not isinstance(address, tuple):
            return
        host, port = str(address[0]), address[1]
        proxied = _is_loopback(host) and any(port == p for _, p in _NETWORK["proxies"])
        if _is_loopback(host) and not proxied:
            return
        target = "{}:{}{}".format(host, port, " (a configured proxy)" if proxied else "")
    else:
        return
    own, innermost, tunnel = _project_frames(sys._getframe(1))
    phase, nodeid = _NETWORK["where"]
    _NETWORK["attempts"].append({"event": event, "target": target, "phase": phase, "nodeid": nodeid, "own": own,
                                 "innermost": innermost, "destination": tunnel})
    raise NetworkRefused(errno.ECONNREFUSED, "network access refused under test (TESTS-REACH-THE-NETWORK-1): {} {}".format(
        event, target))


sys.addaudithook(_refuse_network)


def _describe_attempt(attempt: dict) -> str:
    where = attempt["nodeid"] or "(no test)"
    via = "; destination {}".format(attempt["destination"]) if attempt["destination"] else ""
    frames = "; ".join(attempt["own"]) if attempt["own"] else "no frame of this repository; innermost " + str(attempt["innermost"])
    return "{} {}{} -- during {} of {} -- at {}".format(attempt["event"], attempt["target"], via, attempt["phase"], where, frames)


def _network_attempts_outside_tests() -> list:
    return [a for a in _NETWORK["attempts"] if a["phase"] in ("configure", "session start", "collection")]


def _check_the_network_attempts(item) -> "str | None":
    """Records this test's refused attempts in the tally; returns the finding's message, or None when it made none."""
    start = item.stash.get(_NETWORK_START, None)
    if start is None:
        return "the network guard was not armed for {}: its setup hook did not run".format(item.nodeid)
    _NETWORK["checked"] += 1
    attempts = _NETWORK["attempts"][start:]
    if not attempts:
        return None
    _NETWORK["failed"].append(item.nodeid)
    return ("THIS TEST TRIED TO REACH THE NETWORK (TESTS-REACH-THE-NETWORK-1): {} attempt{}, each refused inside this process "
            "(NetworkRefused, a ConnectionRefusedError), so it ran as on a machine with no network -- but on a machine with one the "
            "call would be made and its answer would decide the test.\n  {}\n"
            "Give the code a local source (a fixture under tests/fixtures/, a tmp_path file, an injected probe or fetcher, or the "
            "component's offline setting) so that it never attempts the network.".format(
                len(attempts), "" if len(attempts) == 1 else "s", "\n  ".join(_describe_attempt(a) for a in attempts)))


def _network_guard_lines() -> list:
    offline = ", ".join("{}=1".format(name) for name in _OFFLINE_VARIABLES)
    changed = ["{} (the invoker's {!r})".format(name, value) for name, value in _NETWORK["offline"].items()
               if value is not None and value != "1"]
    lines = ["{} tests checked, {} tried to reach the network; {} attempt{} refused in all; set for the session: {}{}".format(
        _NETWORK["checked"], len(_NETWORK["failed"]), len(_NETWORK["attempts"]), "" if len(_NETWORK["attempts"]) == 1 else "s",
        offline, "; replaced: " + ", ".join(changed) if changed else "")]
    proxies = ["{}:{} ({})".format(host, port, where) for (host, port), where in sorted(_NETWORK["proxies"].items())]
    lines.append("proxies on the loopback, refused as the network: " + (", ".join(proxies) if proxies else "none configured"))
    if _NETWORK["failed"]:
        lines.append("THESE TESTS TRIED TO REACH THE NETWORK (every attempt refused; the session fails):")
        lines.extend("    " + nodeid for nodeid in _NETWORK["failed"])
    lines.extend("    outside any test: " + _describe_attempt(a) for a in _NETWORK["attempts"] if a["phase"] == "between tests")
    return lines


# ---------------------------------------------------------------------------
# Working-tree guard (added 2026-10-12) -- DETECTION, for the whole session.
# ---------------------------------------------------------------------------
# MEASURED 2026-10-11: the two validation clones that had run the full suite held models/best_gat.pt -- GNNTrainer's default
# checkpoint path is relative to the current directory -- and git status showed nothing, because /models/ and *.pt are ignored.
# The ROADMAP entry of 2026-09-23 said the suite no longer wrote into the repository; nothing had measured it.
#
# A snapshot of the whole working tree is taken when the session starts and again when the TEST LOOP ends
# (repository_hygiene/workspace_snapshot.py says what is observed and what is not entered). Anything ADDED, REMOVED or CHANGED
# is named in its own section of the terminal summary and FAILS the session (exit 1), even when every test passed. A per-test
# check would name the culprit, but walks the tree twice per test; once per session costs two walks, and the names it prints
# lead to the culprit (git grep). Its cost is printed on every run, so it can never grow unseen.
#
# WHY AT THE END OF THE TEST LOOP, NOT AT SESSION FINISH. MEASURED 2026-10-31: the first Continuous Integration run of this guard
# (pull request #56) failed on both Python versions, every test passing, with ADDED .coverage and coverage.xml. pytest-cov's own
# pytest_runtestloop wrapper writes the coverage data file and every --cov-report file AFTER the loop and BEFORE sessionfinish:
# they are outputs the INVOCATION asked for, not something a test left. The last test's teardown -- every session-scoped fixture
# included -- runs inside the loop, so the end of the loop is the end of what the tests did. No file name is excused: a test that
# writes .coverage or coverage.xml itself is still found (tests/unit/test_working_tree_guard.py proves both).
#
# A file you edit yourself while the suite runs is also a difference: the summary names it, and re-running settles it.
_WORKSPACE_ROOT = _here.parent
_WORKSPACE_BEFORE = pytest.StashKey()
_WORKSPACE_AFTER = pytest.StashKey()
_WORKSPACE_REPORT = pytest.StashKey()


def pytest_sessionstart(session) -> None:
    from genomic_variant_classifier.repository_hygiene.workspace_snapshot import take_snapshot

    session.config.stash[_WORKSPACE_BEFORE] = take_snapshot(_WORKSPACE_ROOT)
    _NETWORK["where"] = ("session start", "")
    _import_the_filter_registering_modules(session.config)       # after the snapshot: the working-tree guard sees what they do


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_runtestloop(session):
    """The 'after' snapshot, taken the moment the test loop returns or raises. trylast makes this the INNERMOST wrapper, so it runs
    before any other plugin's wrapper resumes (pytest-cov's writes its files there)."""
    try:
        return (yield)
    finally:
        from genomic_variant_classifier.repository_hygiene.workspace_snapshot import take_snapshot

        session.config.stash[_WORKSPACE_AFTER] = (take_snapshot(_WORKSPACE_ROOT), bool(session.shouldstop or session.shouldfail))


def _warning_guard_lines(tally: dict) -> list:
    lines = ["joblib: 'threading' runs sequentially for the session (no worker threads); {} tests checked, {} changed the "
             "warning state".format(tally["checked"], len(tally["failed"]))]
    if "imported" in tally:
        imported, absent, seconds = tally["imported"]
        lines.append("imported at session start, what they register discarded: {} in {:.2f} s; absent in this environment: {}".format(
            ", ".join(imported) or "none", seconds, ", ".join(absent) or "none"))
    else:
        lines.append("NOT ARMED: conftest.py (the repository root's) was loaded after the session started, so the modules that "
                     "register warning filters were not imported at session start; a first import inside a test fails that test")
    if tally["failed"]:
        lines.append("THE WARNING STATE CHANGED IN THESE TESTS (each restored; the session fails):")
        lines.extend("    " + nodeid for nodeid in tally["failed"])
    return lines


def pytest_sessionfinish(session, exitstatus) -> None:
    from genomic_variant_classifier.repository_hygiene.workspace_snapshot import compare, describe, take_snapshot

    tally = session.config.stash.get(_WARNING_GUARD_TALLY, None)
    stray = [a for a in _NETWORK["attempts"] if a["phase"] == "between tests"]
    if stray and "(outside any test)" not in _NETWORK["failed"]:
        _NETWORK["failed"].append("(outside any test)")       # between one test's teardown and the next one's setup
    found = (tally is not None and tally["failed"]) or _NETWORK["failed"]
    if found and session.exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED      # also when pytest reported a finding as an xfail
    before = session.config.stash.get(_WORKSPACE_BEFORE, None)
    if before is None:
        session.config.stash[_WORKSPACE_REPORT] = (["NOT ARMED: conftest.py (the repository root's) was loaded after the session "
                                                    "started, so no snapshot exists. Nothing was compared."], False)
        return
    at_loop_end = session.config.stash.get(_WORKSPACE_AFTER, None)
    if at_loop_end is None:                     # the test loop never started (collection itself raised)
        after, stopped_early, when = take_snapshot(_WORKSPACE_ROOT), False, "at session finish: the test loop never ran"
    else:
        (after, stopped_early), when = at_loop_end, "at the end of the test loop"
    change = compare(before, after)
    lines = ["{}: {} entries before, {} after ({}); {:.2f} s + {:.2f} s".format(
        _WORKSPACE_ROOT, len(before.entries), len(after.entries), when, before.seconds, after.seconds)]
    if stopped_early:
        lines.append("the test loop stopped early (-x, --maxfail or an interruption): session-scoped fixtures had not been torn down "
                     "when the tree was compared")
    for label, unobserved in (("unobserved at the start", before.unobserved), ("unobserved at the end", after.unobserved)):
        if unobserved:
            lines.append("{} ({}): {}".format(label, len(unobserved), ", ".join(unobserved[:20])))
    if change:
        lines.append("THE TEST SESSION CHANGED THE WORKING TREE. A test must write under tmp_path (or a fixture's folder), never "
                     "into the checkout:")
        lines.extend(describe(change))
        if session.exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
    else:
        lines.append("unchanged")
    session.config.stash[_WORKSPACE_REPORT] = (lines, bool(change))


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    tally = config.stash.get(_WARNING_GUARD_TALLY, None)
    if tally is not None:
        failed = bool(tally["failed"])
        terminalreporter.section("warning-filter guard", sep="=", red=failed, green=not failed, bold=True)
        for line in _warning_guard_lines(tally):
            terminalreporter.line(line, red=failed)
        tally["printed"] = True
    failed = bool(_NETWORK["failed"])
    terminalreporter.section("network guard", sep="=", red=failed, green=not failed, bold=True)
    for line in _network_guard_lines():
        terminalreporter.line(line, red=failed)
    _NETWORK["printed"] = True
    report = config.stash.get(_WORKSPACE_REPORT, None)
    if report is None:
        return
    lines, failed = report
    terminalreporter.section("working-tree guard", sep="=", red=failed, green=not failed, bold=True)
    for line in lines:
        terminalreporter.line(line, red=failed)
    config.stash[_WORKSPACE_REPORT] = (lines, failed, "printed")


@pytest.hookimpl(tryfirst=True)
def pytest_unconfigure(config) -> None:
    """Disarms the network guard and restores the offline variables; registers joblib's own thread backend again and restores what
    temporary-file containment changed; then, if the terminal summary was skipped (--no-summary, -p no:terminal, some exit codes),
    writes the three guards' findings here."""
    _NETWORK["armed"] = False
    for name, value in _NETWORK["offline"].items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    if _NETWORK["failed"] and not _NETWORK["printed"]:
        sys.stderr.write("\n".join(["network guard:"] + _network_guard_lines()) + "\n")
    original = config.stash.get(_JOBLIB_THREAD_BACKEND, None)
    if original is not None:
        import joblib

        joblib.register_parallel_backend("threading", original)
    tally = config.stash.get(_WARNING_GUARD_TALLY, None)
    if tally is not None and tally["failed"] and not tally["printed"]:
        sys.stderr.write("\n".join(["warning-filter guard:"] + _warning_guard_lines(tally)) + "\n")
    saved = config.stash.get(_CONTAINMENT_SAVED, None)
    if saved is not None:
        import tempfile

        env, tempdir = saved
        tempfile.tempdir = tempdir
        for name, value in env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    report = config.stash.get(_WORKSPACE_REPORT, None)
    if report is None or len(report) == 3 or not report[1]:
        return
    sys.stderr.write("\n".join(["working-tree guard:"] + report[0]) + "\n")
