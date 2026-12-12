"""scripts/verify_drift_libs.py judges an environment against a DECLARED profile and target (DRIFT-EXPECTED-PROFILE-1, set ct
revision 4, owner ruling CR-57, 2026-12-11).

Until revision 4 the script inferred the environment it was checking from whether nannyml imported, so the expectation was derived
from the observation it judged. The owner's audit executed the old decision logic on controlled observations; the first four tests
below reproduce each counterexample against the OLD logic (kept here, verbatim in its decision, as `_old_main`) and show the new
`verify` refusing it. The expectations come from the committed locks through the one lock parser (check_dependency_profiles.py
active_lock_pins); the positive control judges THIS environment, in this process, against its own profile and target.
Author: Monzia Moodie
"""
from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

import pytest

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DRIFT_PINS = {"nannyml": "0.13.1", "evidently": "0.7.6", "scipy": "1.17.1"}
TRAIN_PINS = {"river": "0.23.0", "pandera": "0.24.0", "scipy": "1.17.1"}


def _script(name: str):
    spec = importlib.util.spec_from_file_location("_gvc_" + name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module             # dataclasses resolves string annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def vdl():
    return _script("verify_drift_libs")


def _old_main(observed: dict) -> tuple[int, list]:
    """The decision of verify_drift_libs.main() before revision 4 (blob 513dbc71), on `observed` {module: version}: the environment
    is DRIFT if nannyml imports, and a missing library fails only if it 'belongs here'. Returns (exit code, the modules probed)."""
    probed = []

    def probe(mod):
        probed.append(mod)
        return ("OK", observed[mod]) if mod in observed else ("NOT INSTALLED", "")

    expected = {"river": "training", "pandera": "training", "scipy": "training", "nannyml": "drift", "evidently": "drift"}
    removed = ("alibi_detect", "great_expectations", "fairlearn")
    which = "DRIFT" if probe("nannyml")[0] == "OK" else "TRAINING"
    problems = 0
    for mod, env in sorted(expected.items()):
        status, _ = probe(mod)
        belongs_here = (env == "drift") == (which == "DRIFT")
        if status == "NOT INSTALLED" and belongs_here or status not in ("OK", "NOT INSTALLED"):
            problems += 1
    for mod in removed:
        if probe(mod)[0] != "NOT INSTALLED":
            problems += 1
    return (1 if problems else 0), probed


def _new(vdl, installed: dict, *, profile="drift", pins=DRIFT_PINS, broken=()):
    probed = []

    def probe(mod):
        probed.append(mod)
        return ("BROKEN", "fixture") if mod in broken else ("OK", installed[mod.replace("_", "-")])

    rows = vdl.verify(profile, pins, metadata_version=installed.get, import_probe=probe)
    return all(r.disposition in vdl.PASSING for r in rows), {r.name: r.disposition for r in rows}, probed


def test_a_training_environment_presented_as_drift_passed_before_and_is_refused_now(vdl):
    assert _old_main(TRAIN_PINS)[0] == 0                                  # the old logic: "this looks like the TRAINING environment"
    passed, found, probed = _new(vdl, TRAIN_PINS)
    assert not passed
    assert found["nannyml"] == found["evidently"] == "missing_required_distribution"
    assert found["river"] == found["pandera"] == "unexpected_distribution"
    assert probed == ["scipy"]                                            # wrong-profile libraries are never imported


def test_a_drift_environment_without_scipy_passed_before_and_is_refused_now(vdl):
    installed = {k: v for k, v in DRIFT_PINS.items() if k != "scipy"}
    assert _old_main(installed)[0] == 0
    passed, found, _ = _new(vdl, installed)
    assert not passed and found["scipy"] == "missing_required_distribution"


def test_nannyml_at_an_unapproved_version_passed_before_and_is_refused_now_without_being_imported(vdl):
    installed = dict(DRIFT_PINS, nannyml="99.0")
    assert _old_main(installed)[0] == 0
    passed, found, probed = _new(vdl, installed)
    assert not passed and found["nannyml"] == "version_mismatch" and "nannyml" not in probed


def test_the_exact_pins_installed_and_importable_pass_for_each_profile(vdl):
    assert _new(vdl, DRIFT_PINS)[0]
    assert _new(vdl, TRAIN_PINS, profile="train-test", pins=TRAIN_PINS)[0]


def test_a_removed_distribution_installed_fails_and_is_never_imported(vdl):
    passed, found, probed = _new(vdl, dict(DRIFT_PINS, **{"alibi-detect": "0.13.0"}))
    assert not passed and found["alibi-detect"] == "unexpected_distribution" and "alibi_detect" not in probed


def test_a_broken_import_and_a_changed_version_at_import_fail(vdl):
    assert _new(vdl, DRIFT_PINS, broken=("nannyml",))[1]["nannyml"] == "import_failed_or_identity_changed"

    def probe(mod):
        return "OK", "0.0.1"                                              # imports, but reports another version than the metadata

    rows = vdl.verify("drift", DRIFT_PINS, metadata_version=DRIFT_PINS.get, import_probe=probe)
    assert {r.name: r.disposition for r in rows}["scipy"] == "import_failed_or_identity_changed"


def test_unreadable_metadata_is_a_finding_not_an_absence(vdl):
    def metadata(name):
        raise OSError("unreadable METADATA")

    rows = vdl.verify("drift", DRIFT_PINS, metadata_version=metadata, import_probe=lambda m: ("OK", ""))
    assert {r.disposition for r in rows} == {"metadata_error"}


@pytest.mark.parametrize("pins, message", [
    ({"scipy": "1.17.1"}, "lacks the distributions"),
    (dict(DRIFT_PINS, NannyML="0.13.1"), "two active pins"),
    (dict(DRIFT_PINS, fairlearn="0.10.0"), "recorded as REMOVED"),
    (dict(DRIFT_PINS, scipy=""), "malformed"),
])
def test_a_plan_that_cannot_be_judged_is_refused(vdl, pins, message):
    with pytest.raises(ValueError, match=message):
        vdl.verify("drift", pins)


def test_an_undeclared_profile_is_refused(vdl):
    with pytest.raises(ValueError, match="unknown profile"):
        vdl.verify("training", TRAIN_PINS)


def test_the_expectations_are_the_committed_locks_active_pins(vdl):
    """No second list of versions: what verify receives is check_dependency_profiles.active_lock_pins of the declared lock."""
    from genomic_variant_classifier.deps.profiles import PROFILES

    check = _script("check_dependency_profiles")
    for name, p in PROFILES.items():
        for target in p.targets:
            lock, pins = vdl._lock_pins(ROOT, name, target)
            assert lock == p.lock_for(target) and pins == check.active_lock_pins(ROOT / lock, target)
            canonical = {k.lower().replace("_", "-") for k in pins}
            assert vdl.REQUIRED_CAPABILITIES[name] <= canonical, (name, target)
            assert not set(vdl.REMOVED) & canonical, (name, target)
    assert check._pins is check.active_lock_pins


def test_a_target_the_profile_has_no_lock_for_is_refused(vdl, capsys):
    assert vdl.main(["--profile", "drift", "--target", "macos-3.12"]) == 2
    assert "REFUSED: profile drift has no lock for target macos-3.12" in capsys.readouterr().out


def test_the_profile_and_target_are_required(vdl):
    with pytest.raises(SystemExit) as stop:
        vdl.main([])
    assert stop.value.code == 2


def test_this_environment_satisfies_its_own_declared_profile(vdl, capsys):
    """Positive control: the suite runs in the train-test environment; judged in THIS process against the train-test lock of this
    interpreter's target (drift libraries absent, judged from metadata alone, never imported)."""
    target = {("posix", 3, 11): "linux-3.11", ("posix", 3, 12): "linux-3.12", ("nt", 3, 12): "windows-3.12"}.get(
        (sys.platform == "win32" and "nt" or "posix", *sys.version_info[:2]))
    if target is None:
        pytest.skip("no declared target for this interpreter")
    code = vdl.main(["--profile", "train-test", "--target", target])
    out = capsys.readouterr().out
    assert code == 0, out
    assert out.rstrip().endswith("All expected drift libraries present and importable in this environment.")
