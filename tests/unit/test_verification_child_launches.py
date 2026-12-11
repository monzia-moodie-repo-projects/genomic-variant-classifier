"""Every use of this interpreter's own path to start a child is reviewed, with a disposition (set ct revision 4, owner ruling CR-50,
2026-12-11; WIN-WMI-QUERY-CRASH-1).

THE INCIDENT. On 2026-12-11 the third attempt of set ct's validation stopped because a child Python started by a drift test as
`sys.executable -c ...` -- uncontained, by a contained parent -- died with 0xC000070A on the legacy Windows runtime. The census of
revision 4 measured every child the whole suite starts (an audit-hook census over the 10,282 tests on Linux: 227 children of this
interpreter from 78 call sites) and the source: 145 references to sys.executable, through any alias (`import sys as _sys`,
`from sys import executable`). Revision 4 routes every child that imports this project or a third-party library through
deps/wmi_containment.verification_child_argv (contained when THIS process is contained, native otherwise); what remains is listed
below, each with the reason it stays as it is.

THE GUARD. The AST scan below finds every reference to sys.executable under conftest.py, tests/, tests_drift/, src/ and scripts/,
keyed by file and enclosing function, and requires the census to equal REVIEWED exactly: a new reference fails until it is
reviewed here, and a reference that disappears fails until its entry is removed. It is a syntactic lower bound, not a proof of
process coverage: a path obtained otherwise (sys._base_executable, shutil.which, a constructed string) or a child started by a
dependency is outside it -- the dynamic census in the revision-4 evaluation is the complement.
Author: Monzia Moodie
"""
from __future__ import annotations

import ast
import logging
from collections import Counter
from pathlib import Path

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
ROOTS = ("conftest.py", "tests", "tests_drift", "src", "scripts")

ROUTE = "the reviewed route itself"
NOT_A_LAUNCH = "not a launch: the path is recorded, printed or compared"
OWN_TESTS = "deliberate: the containment's own tests start the runner, or the native interpreter to compare with it"
NATIVE_DIAGNOSTIC = "deliberate native platform diagnostic (observe native), narrowly declared"
REFUSAL = "deliberate: starts an uncontained child to prove the child refuses (conftest.py's guard)"
TRIVIAL = "trivial standard-library control: never reads a platform fact (no project or third-party import)"
PIP_ROUTE = "the existing pip route: contained by deps/pip_isolation.pip_command when this process is contained"
INSTALLER = "the profile installer's own route: it runs its children contained on a legacy target (CR-29)"
OUTSIDE = "outside validation: not started by the test suite or by the validation installer"

#: (file, enclosing function) -> (references, disposition)
REVIEWED: dict[tuple[str, str], tuple[int, str]] = {
    ("conftest.py", "_child_pytest_argv"): (2, ROUTE),
    ("src/genomic_variant_classifier/deps/wmi_containment.py", "verification_child_argv"): (2, ROUTE),
    ("src/genomic_variant_classifier/deps/wmi_containment.py", "runtime_facts"): (1, NOT_A_LAUNCH),
    ("src/genomic_variant_classifier/deps/environment_observation.py", "observe"): (1, NOT_A_LAUNCH),
    ("src/genomic_variant_classifier/deps/environment_observation.py", "run_pip"): (1, PIP_ROUTE),
    ("src/genomic_variant_classifier/repository_hygiene/child_output.py", "_executable"): (1, NOT_A_LAUNCH),
    ("src/genomic_variant_classifier/agent_layer/agents/adaptation_agent.py", "AdaptationAgent._evaluate_candidate"): (1, OUTSIDE),
    ("src/genomic_variant_classifier/agent_layer/agents/version_monitor_agent.py", "_check_dependencies"): (1, OUTSIDE),
    ("src/genomic_variant_classifier/agent_layer/agents/version_monitor_agent.py", "_check_pykan"): (1, OUTSIDE),
    ("src/genomic_variant_classifier/agent_layer/agents/version_monitor_agent.py", "_check_torch_geometric"): (1, OUTSIDE),
    ("src/genomic_variant_classifier/training/continual_trainer.py", "ContinualLearner._retrain"): (2, OUTSIDE),
    ("tests/unit/test_admission_verifier.py", "_retain"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_child_process_launch.py", "test_a_child_that_inherits_the_containment_without_it_refuses_to_start"): (1, REFUSAL),
    ("tests/unit/test_child_process_launch.py", "test_a_contained_session_starts_its_child_through_the_containment"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_child_process_launch.py", "test_child_output_report_keeps_any_child_process_whole"): (1, TRIVIAL),
    ("tests/unit/test_child_process_launch.py", "test_the_child_command_follows_this_sessions_containment"): (3, NOT_A_LAUNCH),
    ("tests/unit/test_collection_capture.py", "capture_twice"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_collection_capture.py", "test_a_failing_collection_still_retains_its_evidence"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_collection_capture.py", "test_a_phase_that_is_not_the_enum_is_refused"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_collection_capture.py", "test_a_retained_artifact_is_checked_for_size_as_well_as_digest"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_collection_capture.py", "test_a_sink_that_cannot_retain_raises_rather_than_returning"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_collection_capture.py", "test_a_subject_that_is_not_the_type_is_refused"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_collection_capture.py", "test_an_artifact_may_not_be_overwritten"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_collection_capture.py", "test_an_ordinary_collection_is_captured_end_to_end"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_collection_capture.py", "test_capture_does_not_judge_the_exit_status"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_collection_capture.py", "test_stderr_is_retained_separately_from_stdout"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_collection_capture.py", "test_the_declared_decoding_procedure_is_recorded"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_collection_capture.py", "test_the_exact_stdout_bytes_reach_disk"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_collection_capture.py", "test_the_manifest_is_published_after_the_streams"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_collection_capture.py", "test_the_reader_reads_what_the_sink_wrote"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_environment_observation.py", "test_a_contained_observation_starts_each_pip_through_the_runner"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_program_start_recorder.py", "test_a_blocked_start_is_recorded_and_never_runs"): (1, TRIVIAL),
    ("tests/unit/test_program_start_recorder.py", "test_a_start_let_through_runs_and_is_recorded_in_this_platforms_own_form"): (1, TRIVIAL),
    ("tests/unit/test_wmi_command_string.py", "test_child_route_checks_live_state_not_inherited_marker"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_wmi_command_string.py", "test_child_route_preserves_flags_and_derives_expected_announcement"): (1, NOT_A_LAUNCH),
    ("tests/unit/test_wmi_command_string.py", "test_command_payload_is_not_run_on_scope_refusal_or_is_really_contained"): (1, OWN_TESTS),
    ("tests/unit/test_wmi_command_string.py", "test_command_string_observations_match_native"): (2, OWN_TESTS),
    ("tests/unit/test_wmi_command_string.py", "test_command_string_preserves_explicit_repeated_launcher_directory"): (2, OWN_TESTS),
    ("tests/unit/test_wmi_containment.py", "test_observe_and_compare_refuse_without_isolation_or_with_an_existing_output"): (2, OWN_TESTS),
    ("tests/unit/test_wmi_containment.py", "test_observe_records_every_fact_the_containment_can_change"): (1, NATIVE_DIAGNOSTIC),
    ("tests/unit/test_wmi_containment.py", "test_the_runner_refuses_a_path_or_option_out_of_place_before_activating"): (1, OWN_TESTS),
    ("tests/unit/test_wmi_containment.py",
     "test_the_runner_refuses_outside_the_scope_before_running_anything_and_activates_inside_it"): (2, OWN_TESTS),
    ("tests/unit/test_wmi_containment.py", "test_the_runner_runs_a_script_as_python_script_would"): (2, OWN_TESTS),
    ("tests/unit/test_wmi_containment.py", "test_the_runner_runs_pip_from_a_wheel_given_by_path_as_the_bootstrap_does"): (1, OWN_TESTS),
    ("tests/unit/test_wmi_containment.py", "test_the_runner_runs_the_module_as_python_minus_m_would"): (4, OWN_TESTS),
    ("scripts/install_locked_profile.py", "main"): (2, INSTALLER),
    ("scripts/install_locked_profile.py", "runtime_preflight"): (1, INSTALLER),
    ("scripts/verify_drift_libs.py", "main"): (1, NOT_A_LAUNCH),
    ("scripts/benchmark_1d1b3_string_reader.py", "main"): (1, OUTSIDE),
    ("scripts/dev/build_provenance_migration_fixtures.py", "main"): (1, OUTSIDE),
    ("scripts/diagnostics/probe_teardown_abort.py", "_build_command"): (2, OUTSIDE),
    ("scripts/forensics/audit_cohort_pipeline_state.py", "main"): (2, OUTSIDE),
    ("scripts/forensics/audit_postcommit.py", "main"): (1, OUTSIDE),
    ("scripts/forensics/audit_split_protocol_v2.py", "main"): (1, OUTSIDE),
    ("scripts/forensics/confirm_diff_sources.py", "<module>"): (1, OUTSIDE),
    ("scripts/forensics/smoke_w1.py", "main"): (1, OUTSIDE),
    ("scripts/forensics/smoke_w2A.py", "main"): (1, OUTSIDE),
    ("scripts/forensics/verify_conformal_and_fullsuite.py", "run_pytest"): (1, OUTSIDE),
    ("scripts/install_no_detritus.py", "_collect"): (1, OUTSIDE),
    ("scripts/install_no_detritus.py", "_run_suite"): (1, OUTSIDE),
    ("scripts/launch_run16.py", "phase_up"): (2, OUTSIDE),
    ("scripts/migrate_pickles.py", "_subprocess_verify"): (1, OUTSIDE),
    ("scripts/preflight_check.py", "pytest_green"): (1, OUTSIDE),
    ("scripts/smoke_all_models.py", "_build_eval_cmd"): (1, OUTSIDE),
    ("scripts/smoke_all_models.py", "main"): (2, OUTSIDE),
    ("scripts/stage_run16.py", "gate_preflight"): (1, OUTSIDE),
    ("scripts/validate_gtex_median_tpm_features.py", "validate_reproducible"): (1, OUTSIDE),
}


def executable_references(source: str) -> list:
    """(enclosing qualified function, line) of every reference to sys.executable, through any alias of sys or of the name."""
    tree = ast.parse(source)
    sys_names, exe_names = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            sys_names.update(a.asname or "sys" for a in node.names if a.name == "sys")
        elif isinstance(node, ast.ImportFrom) and node.module == "sys":
            exe_names.update(a.asname or "executable" for a in node.names if a.name == "executable")
    found = []

    def walk(node, stack):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                walk(child, stack + [child.name])
                continue
            if (isinstance(child, ast.Attribute) and child.attr == "executable" and isinstance(child.value, ast.Name)
                    and child.value.id in sys_names) or (isinstance(child, ast.Name) and child.id in exe_names
                                                         and isinstance(child.ctx, ast.Load)):
                found.append((".".join(stack) or "<module>", child.lineno))
            walk(child, stack)

    walk(tree, [])
    return found


def census(root: Path) -> Counter:
    counted: Counter = Counter()
    for name in ROOTS:
        path = root / name
        for file in (sorted(path.rglob("*.py")) if path.is_dir() else [path]):
            rel = file.relative_to(root).as_posix()
            for function, _ in executable_references(file.read_text(encoding="utf-8")):
                counted[(rel, function)] += 1
    return counted


def test_every_reference_to_this_interpreters_path_is_reviewed():
    found = census(REPO)
    expected = Counter({key: count for key, (count, _) in REVIEWED.items()})
    unreviewed = {k: v for k, v in found.items() if expected.get(k) != v}
    stale = {k: v for k, v in expected.items() if k not in found}
    assert not unreviewed and not stale, (
        "a child of this interpreter is started (or its path read) outside the reviewed list -- route it through "
        "deps/wmi_containment.verification_child_argv, or review it into REVIEWED with its reason\n"
        "unreviewed or changed: {}\nno longer present: {}".format(sorted(unreviewed.items()), sorted(stale.items())))


def test_the_census_sees_every_spelling_of_the_path():
    """Negative controls: the aliases the census of 2026-12-11 found in this repository (`import sys as _sys`), and the others."""
    source = ("import sys\nimport sys as _sys\nfrom sys import executable\nfrom sys import executable as exe\n"
              "def f():\n    return [sys.executable, _sys.executable, executable, exe]\n"
              "class C:\n    def g(self):\n        command = [_sys.executable]\n        return command\n"
              "TOP = sys.executable\n")
    assert executable_references(source) == [("f", 6), ("f", 6), ("f", 6), ("f", 6), ("C.g", 9), ("<module>", 11)]
    assert executable_references("import os\nos.executable = 1\nsys = object()\n") == []


def test_every_disposition_is_one_of_the_reviewed_classes():
    classes = {ROUTE, NOT_A_LAUNCH, OWN_TESTS, NATIVE_DIAGNOSTIC, REFUSAL, TRIVIAL, PIP_ROUTE, INSTALLER, OUTSIDE}
    assert {d for _, d in REVIEWED.values()} <= classes
    assert all(path.startswith("scripts/") or disposition != OUTSIDE or path.startswith("src/")
               for (path, _), (_, disposition) in REVIEWED.items())
