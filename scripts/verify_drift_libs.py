#!/usr/bin/env python3
"""Verify the drift-monitoring stack -- WHICH LIBRARY IS WHERE, AND WHAT ACTUALLY WORKS.

Rewritten 2026-07-13 (roadmap 6.19).

WHAT THIS SCRIPT USED TO BE
---------------------------
Fourteen lines. Six bare module-level imports, then six `print(lib.__version__)` calls:

    import evidently
    import nannyml
    import alibi_detect          # <-- DROPPED from the project. Not installed. LINE 3.
    import river
    import great_expectations
    import fairlearn

It could not run. `alibi_detect` is explicitly recorded as DROPPED in requirements.in
("alibi-detect dropped -- 0.13.0 (latest, Dec 2025) still pins numpy<2.0 and is effectively
unmaintained for numpy 2.x"). The import is at module level, so the script died on line 3,
every time, and printed nothing.

**The script whose entire job was to verify the drift libraries was itself broken by a
library the project had removed.** Nobody noticed, because nobody ran it -- and nothing ran
it for them.

WHAT IT DOES NOW
----------------
Reports the TRUE state of the drift stack, across BOTH environments, and distinguishes the
three things the old script conflated:

    NOT INSTALLED  -- the package is absent from this environment (which may be CORRECT:
                      nannyml and evidently belong ONLY in the drift environment)
    BROKEN         -- installed, but cannot be imported (say WHY, in full)
    OK             -- installed and importable

It EXITS NON-ZERO if anything expected in THIS environment is missing or broken, so it can be
used as a gate rather than as a thing someone might read.

nannyml IS IMPORTED THROUGH THE PROJECT'S GUARD (2026-11-02, DRIFT-PROFILE-LOCK). A bare
`import nannyml` loads the first `.env` found by searching upward from nannyml's installed
directory -- for a .venv-drift inside the checkout, the checkout's own `.env` -- and leaves
nannyml's usage telemetry on (monitoring/performance_estimator.py, revision b of
WARNINGS-AND-RESOURCES-1). This script now imports it with
performance_estimator.import_nannyml(), the one sanctioned route
(tests/unit/test_nannyml_import_boundary.py).

THE TWO ENVIRONMENTS
--------------------
    TRAINING  (requirements.txt, .venv312)      lightgbm 4.6.0, plotly 6.6.0, torch, pyspark
    DRIFT     (requirements-drift.txt, .venv-drift)  lightgbm 4.5.0, plotly 5.24.1, NO pyspark

They are separate because nannyml requires lightgbm<4.6 while the ensemble TRAINS on 4.6.0 --
a base model. Downgrading the model to suit the monitoring tool is refused. See roadmap 6.19.

THE EXPECTATION IS DECLARED, NOT INFERRED (2026-12-11, set ct revision 4, DRIFT-EXPECTED-PROFILE-1, owner ruling CR-57)
------------------------------------------------------------------------------------------------------------------------
Until today the script decided WHICH environment it was checking from whether nannyml imported -- the expectation was derived
from the very observation it judged. Measured counterexamples (the owner's audit, reproduced): a training environment presented
to the drift check PASSED as "training"; a drift environment without SciPy PASSED (SciPy was listed as training-only, though both
drift locks hold it); nannyml at an unapproved version PASSED. Now the caller names the profile and the target:

    python scripts/verify_drift_libs.py --profile drift --target windows-3.12

and the expected distributions and versions are the pins of THAT profile's lock ACTIVE on THAT target, read by the one lock
parser (scripts/check_dependency_profiles.py, active_lock_pins). A watched distribution in the lock must be installed at exactly
its pinned version and import (nannyml through import_nannyml()); one not in the lock must be ABSENT, and is judged from its
installed metadata alone -- it is never imported; a distribution recorded as REMOVED must be absent from the lock and the
environment. This check supplements the complete environment contract (check_dependency_profiles.py --environment), which still
admits the whole installed environment; it does not replace it.

Author: Monzia Moodie
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parents[1]

# distribution -> what dies without it. Which profile holds it is the LOCK's to say, never this table's.
WATCHED: dict[str, str] = {
    "river": "online drift detection (agent_layer/agents/annotation_policy_agent.py)",
    "pandera": "schema-drift detection (agent_layer/agents/schema_drift_agent.py)",
    "scipy": "the ACTUAL feature-drift engine: PSI / Kolmogorov-Smirnov / Maximum Mean Discrepancy (monitoring/drift_detector.py)",
    "nannyml": "Confidence-Based Performance Estimation -- estimating ROC AUC on the UNLABELLED new ClinVar release "
               "(monitoring/performance_estimator.py)",
    "evidently": "the tabular distribution-drift HTML report (scripts/run_drift_monitor.py --evidently)",
}

# The capabilities each profile exists to provide: its lock must hold these (versions still come from the lock alone).
REQUIRED_CAPABILITIES: dict[str, frozenset] = {
    "train-test": frozenset({"river", "pandera", "scipy"}),
    "drift": frozenset({"nannyml", "evidently", "scipy"}),
}

# Explicitly recorded as REMOVED. If one of these turns up installed, say so -- a resurrected dependency is drift too.
REMOVED: dict[str, str] = {
    "alibi-detect": (
        "DROPPED (requirements.in): 0.13.0 still pins numpy<2.0 and is effectively "
        "unmaintained for numpy 2.x. Replaced by scipy.stats + river. The OLD version of this "
        "script imported it at module level and therefore could not run AT ALL."
    ),
    "great-expectations": (
        "declared in requirements.in but imported by NOTHING except the old version of this "
        "script. Never installed outside the developer's laptop."
    ),
    "fairlearn": (
        "declared in requirements.in but imported by NOTHING except the old version of this "
        "script. The fairness agent (agent_layer/agents/fairness_subgroup_agent.py) does not "
        "use it."
    ),
}

#: The dispositions that satisfy the gate; every other disposition fails it.
PASSING = frozenset({"imported_exact_pin", "absent_as_expected"})


@dataclass(frozen=True)
class Observation:
    name: str
    expected_version: str | None
    actual_version: str | None
    disposition: str
    detail: str = ""


def _probe(mod: str) -> tuple[str, str]:
    """Return (status, detail). Never raises. Distinguishes ABSENT from BROKEN."""
    try:
        version = md.version(mod.replace("_", "-"))
    except md.PackageNotFoundError:
        return "NOT INSTALLED", ""
    try:
        if mod == "nannyml":
            from genomic_variant_classifier.monitoring.performance_estimator import import_nannyml
            import_nannyml()
        else:
            importlib.import_module(mod)
    except Exception as exc:  # noqa: BLE001 -- we WANT to report every failure mode
        return "BROKEN", f"{type(exc).__name__}: {exc}"
    return "OK", version


def installed_version(name: str) -> str | None:
    """The installed distribution's version from its metadata; None ONLY when it is not installed (anything else propagates)."""
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def verify(profile: str, active_pins: dict, *, metadata_version=installed_version, import_probe=_probe) -> tuple[Observation, ...]:
    """Judge this environment against `active_pins` -- the lock of the DECLARED profile, active on the declared target. Refuses
    (ValueError) a plan it cannot judge: an unknown profile, a malformed or duplicate pin, a lock without the profile's capabilities,
    or a lock holding a removed distribution."""
    if profile not in REQUIRED_CAPABILITIES:
        raise ValueError("unknown profile {!r}; the profiles judged here are {}".format(profile, sorted(REQUIRED_CAPABILITIES)))
    pins: dict = {}
    for name, version in active_pins.items():
        if not isinstance(name, str) or not name or not isinstance(version, str) or not version:
            raise ValueError("malformed active pin {!r}: {!r}".format(name, version))
        key = canonicalize_name(name)
        if key in pins:
            raise ValueError("two active pins for {}".format(key))
        pins[key] = version
    missing = sorted(REQUIRED_CAPABILITIES[profile] - set(pins))
    if missing:
        raise ValueError("the {} lock lacks the distributions its capabilities need: {}".format(profile, missing))
    resurrected = sorted(set(REMOVED) & set(pins))
    if resurrected:
        raise ValueError("the {} lock holds distributions recorded as REMOVED: {}".format(profile, resurrected))
    rows = []
    for name in (*WATCHED, *REMOVED):
        expected = pins.get(name)
        try:
            actual = metadata_version(name)
        except Exception as exc:  # noqa: BLE001 -- unreadable metadata is its own finding, never "absent"
            rows.append(Observation(name, expected, None, "metadata_error", "{}: {}".format(type(exc).__name__, exc)))
            continue
        if actual is not None and (not isinstance(actual, str) or not actual):
            rows.append(Observation(name, expected, None, "metadata_error", "invalid version {!r}".format(actual)))
            continue
        if expected is None:            # not this profile's: judged from metadata alone, never imported
            rows.append(Observation(name, None, actual, "absent_as_expected" if actual is None else "unexpected_distribution"))
            continue
        if actual is None:
            rows.append(Observation(name, expected, None, "missing_required_distribution"))
            continue
        try:
            same = Version(actual) == Version(expected)
        except InvalidVersion as exc:
            rows.append(Observation(name, expected, actual, "metadata_error", str(exc)))
            continue
        if not same:
            rows.append(Observation(name, expected, actual, "version_mismatch"))
            continue
        try:
            status, detail = import_probe(name.replace("-", "_"))
        except Exception as exc:  # noqa: BLE001
            status, detail = "BROKEN", "{}: {}".format(type(exc).__name__, exc)
        ok = status == "OK" and detail == actual          # the version seen at import equals the one read before it
        rows.append(Observation(name, expected, actual, "imported_exact_pin" if ok else "import_failed_or_identity_changed",
                                str(detail)))
    return tuple(rows)


def _lock_pins(root: Path, profile_name: str, target: str) -> tuple[str, dict]:
    """The declared profile's lock for the target and its active pins, through the repository's one lock parser."""
    spec = importlib.util.spec_from_file_location("_gvc_check_dependency_profiles", root / "scripts" / "check_dependency_profiles.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    p = module.profile(profile_name)
    if target not in p.targets:
        raise ValueError("profile {} has no lock for target {} (its targets: {})".format(p.name, target, ", ".join(p.targets)))
    lock = p.lock_for(target)
    return lock, module.active_lock_pins(root / lock, target)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verify the drift-monitoring stack against a DECLARED profile and target.")
    parser.add_argument("--profile", required=True, choices=sorted(REQUIRED_CAPABILITIES))
    parser.add_argument("--target", required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        lock, pins = _lock_pins(args.root, args.profile, args.target)
        rows = verify(args.profile, pins)
    except (ValueError, KeyError) as exc:
        print(f"REFUSED: {exc}")
        return 2
    print(f"Drift-stack verification -- the {args.profile} profile, target {args.target} (lock {lock}).")
    print(f"  python: {sys.version.split()[0]}   {sys.executable}")
    print()
    problems = 0
    for row in rows:
        if row.disposition == "imported_exact_pin":
            print(f"  OK             {row.name:<20} {row.actual_version}")
        elif row.disposition == "absent_as_expected":
            why = REMOVED.get(row.name)
            print(f"  absent (OK)    {row.name:<20} " + (f"recorded as REMOVED: {why[:60]}..." if why else
                                                       f"not in the {args.profile} lock for {args.target}"))
        else:
            problems += 1
            purpose = WATCHED.get(row.name) or REMOVED.get(row.name, "")
            print(f"  *** {row.disposition.upper():<22} {row.name:<20} expected {row.expected_version}, installed "
                  f"{row.actual_version}{' -- ' + row.detail if row.detail else ''}")
            print(f"                 {' ' * 20} {'SILENTLY DISABLES' if row.name in WATCHED else 'RECORDED AS REMOVED'}: {purpose}")
    print()
    if problems:
        print(f"{problems} problem(s). Exiting 1.")
        print()
        from genomic_variant_classifier.deps.profiles import install_command
        print("  " + install_command(args.profile))
        return 1
    print("All expected drift libraries present and importable in this environment.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
