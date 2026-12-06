"""The data-freshness monitor's result, accounted for by the ONE monitor supervisor this project already has.

Author: Monzia Moodie

WHY THIS EXISTS (AMS-M2, 2026-12-05)
====================================
MEASURED at 674a58bc, three defects made the scheduled "Data Freshness Monitor" green whatever it observed:

    scripts/run_data_freshness.py   `return 0` unconditionally -- a change, an unreachable source and an agent
                                    that raised all exited 0
    database_freshness_detector     a first observation was classified "changed"
    .github/workflows/data_freshness.yml
                                    runs on a hosted runner that starts with no state (the state file is
                                    ignored by git), so every probeable source was a first observation, every
                                    week: `changes=` counted the sources that answered, not the sources that
                                    changed

NO NEW VOCABULARY. The source monitor already separates an observation's health from its findings and projects
the structured report onto three exit codes (source_monitor.monitor_supervisor):

    0  every required target qualified; no actionable finding
    1  every required target qualified; review required
    2  required evidence, policy or execution could not be qualified

This module maps each probeable source's classification onto that supervisor's TargetResult and nothing else.
A second health vocabulary for the same question is the defect this project keeps removing.

REQUIRED TARGETS COME FROM THE POLICY. The policy is the source registry: monitoring.registry.probeable(), the
sources with a confirmed automated probe. They are never derived from the agent's result -- a source the result
omits is ABSENT, which exits 2.

WHAT THE MAPPING IS

    unchanged          COMPLETE                                   the fingerprint equals the baseline
    changed            COMPLETE, one finding                      review required (exit 1)
    first_observation  INCOMPLETE, CONFIG_BASELINE_ABSENT         nothing to compare with (exit 2)
    unreachable        FAILED, TRANSPORT_TIMEOUT                  the probe raised TimeoutError
                       FAILED, RESPONSE_HTTP_STATUS               the probe raised HTTPError: the server ANSWERED with a
                                                                  status (2026-12-05; the status is in the entry)
                       FAILED, RESPONSE_JSON_SYNTAX               the probe raised JSONDecodeError
                       FAILED, TRANSPORT_UNREACHABLE              the probe raised anything else (the
                                                                  source monitor's own transport rule)
                       FAILED, RESPONSE_UNEXPECTED_SHAPE          the probe returned no fingerprint
    anything else      passed to the supervisor as malformed      RESULT_MALFORMED and ABSENT (exit 2)

WHAT THIS DOES NOT ESTABLISH
============================
    * that an unchanged fingerprint means unchanged content -- an ETag, a Last-Modified date, a newest file
      name, a release tag or a body hash is the declared observable, nothing more;
    * that the baseline describes the data this project uses -- monitoring a source is not approving it
      (monitoring approval, scientific source approval and production adoption are three decisions);
    * anything about the sources the registry declares MANUAL -- they are not required targets, and the report
      names them as not monitored, so their absence from the verdict is visible rather than silent;
    * that the scheduled job ran -- a run that never starts produces no exit code; liveness belongs to an
      independent supervisor, not to the run itself;
    * that a finding was delivered to anyone -- delivery is a separate status.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from genomic_variant_classifier.agent_layer.agents import database_freshness_detector as D
from genomic_variant_classifier.monitoring import registry as R
from genomic_variant_classifier.source_monitor.monitor_supervisor import (
    Health, RunReport, TargetResult, supervise)
from genomic_variant_classifier.source_monitor.reason_catalog import (
    Reason, ReasonProfile, make_failure_record)

AGENT_NAME = "DatabaseFreshnessMonitorAgent"

#: Which shared reasons this producer may emit. Recognition uses the WHOLE catalog (a known-but-disallowed code
#: and an unknown code are different findings), exactly as the source monitor's RELEASE_PROFILE does.
FRESHNESS_PROFILE = ReasonProfile(
    profile_id="data-freshness",
    revision="r2",          # r2 (2026-12-05): RESPONSE_HTTP_STATUS -- an answered HTTP error is not an unreachable server
    known_codes=frozenset(r.value for r in Reason),
    allowed_codes=frozenset({
        Reason.TRANSPORT_UNREACHABLE.value,
        Reason.TRANSPORT_TIMEOUT.value,
        Reason.RESPONSE_HTTP_STATUS.value,
        Reason.RESPONSE_JSON_SYNTAX.value,
        Reason.RESPONSE_UNEXPECTED_SHAPE.value,
        Reason.CONFIG_BASELINE_ABSENT.value,
        Reason.CONFIG_INVALID_BASELINE.value,
    }),
)

BASELINE_SCHEMA = "gvc.data-freshness-baseline"
BASELINE_SCHEMA_VERSION = 1


class BaselineError(ValueError):
    """A supplied baseline file could not be accepted. Never a silent default."""


def required_targets() -> tuple[str, ...]:
    """The policy: every source with a confirmed automated probe, in registry order."""
    return tuple(s.key for s in R.probeable())


def not_monitored() -> tuple[str, ...]:
    """The sources the registry declares without an automated probe. Named in every report, never required."""
    required = set(required_targets())
    return tuple(s.key for s in R.all_sources() if s.key not in required)


def _gate(reason: Reason) -> Reason:
    # The producer-side gate: refuses a reason this profile does not permit (raises ProfileError).
    make_failure_record(FRESHNESS_PROFILE, reason, "")
    return reason


def _unreachable_reason(entry: Mapping[str, Any]) -> Reason:
    error_type = entry.get("error_type")
    if error_type is None:
        return Reason.RESPONSE_UNEXPECTED_SHAPE      # the probe answered and carried no fingerprint
    if error_type == "TimeoutError":
        return Reason.TRANSPORT_TIMEOUT
    if error_type == "HTTPError":
        return Reason.RESPONSE_HTTP_STATUS          # the server answered; the status is entry["http_status"]
    if error_type == "JSONDecodeError":
        return Reason.RESPONSE_JSON_SYNTAX
    return Reason.TRANSPORT_UNREACHABLE


def target_result(entry: Mapping[str, Any]):
    """One upstream entry (database_freshness_detector.UpstreamResult.as_dict()) -> TargetResult.

    Returns the entry itself, unchanged, when it is not a well-formed classification: the supervisor records a
    non-TargetResult as RESULT_MALFORMED and, the target then being absent, TARGET_ABSENT. Nothing is guessed."""
    if not isinstance(entry, Mapping) or type(entry.get("key")) is not str or not entry.get("key"):
        return entry
    key, status = entry["key"], entry.get("status")
    if status == D.UNCHANGED:
        return TargetResult(key, Health.COMPLETE)
    if status == D.CHANGED:
        return TargetResult(key, Health.COMPLETE, findings=(
            "upstream fingerprint changed: {!r} -> {!r}".format(entry.get("previous"), entry.get("current")),))
    if status == D.FIRST_OBSERVATION:
        return TargetResult(key, Health.INCOMPLETE, reason=_gate(Reason.CONFIG_BASELINE_ABSENT))
    if status == D.UNREACHABLE:
        return TargetResult(key, Health.FAILED, reason=_gate(_unreachable_reason(entry)))
    return entry


def supervise_agent_result(agent_result: Any) -> RunReport:
    """Account for every required target from the agent's result. A missing, errored or count-only result leaves
    every required target ABSENT (exit 2); the result itself is passed on as malformed so the report says why."""
    upstream = agent_result.get("upstream") if isinstance(agent_result, Mapping) else None
    if not isinstance(upstream, list):
        return supervise(required_targets(), [agent_result])
    required = set(required_targets())
    results = []
    for entry in upstream:
        if isinstance(entry, Mapping) and entry.get("key") not in required:
            if entry.get("status") == D.MANUAL_SKIP:
                continue                 # governed out by the registry; named in not_monitored()
        results.append(target_result(entry))
    return supervise(required_targets(), results)


def refused_baseline_report() -> RunReport:
    """Every required target FAILED with CONFIG_INVALID_BASELINE: the comparison reference was refused, so no
    probe is made and nothing is compared (the source monitor's configuration-refusal rule)."""
    reason = _gate(Reason.CONFIG_INVALID_BASELINE)
    return supervise(required_targets(), [TargetResult(t, Health.FAILED, reason=reason) for t in required_targets()])


def _no_duplicate_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise BaselineError("duplicate JSON key {!r}".format(k))
        out[k] = v
    return out


def load_baseline(path: str | Path) -> dict[str, str]:
    """A reviewed baseline: {"schema": BASELINE_SCHEMA, "schema_version": 1, "fingerprints": {key: str}}.

    Refused (BaselineError) when: unreadable; not UTF-8 JSON; a duplicated key at any depth; any other top-level
    key; a wrong schema or version (an int, not a bool); a fingerprint that is not a non-empty string; a key that
    is not a probeable source. A probeable source the file omits is NOT refused: it has no baseline, and its
    observation is reported CONFIG_BASELINE_ABSENT."""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise BaselineError("cannot read {}: {}".format(path, exc)) from exc
    try:
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BaselineError("not UTF-8 JSON: {}".format(exc)) from exc
    if not isinstance(doc, dict) or set(doc) != {"schema", "schema_version", "fingerprints"}:
        raise BaselineError("top-level keys must be exactly schema, schema_version, fingerprints")
    if doc["schema"] != BASELINE_SCHEMA:
        raise BaselineError("schema {!r} is not {!r}".format(doc["schema"], BASELINE_SCHEMA))
    if type(doc["schema_version"]) is not int or doc["schema_version"] != BASELINE_SCHEMA_VERSION:
        raise BaselineError("schema_version must be the integer {}".format(BASELINE_SCHEMA_VERSION))
    fps = doc["fingerprints"]
    if not isinstance(fps, dict):
        raise BaselineError("fingerprints must be an object")
    required = set(required_targets())
    unknown = sorted(set(fps) - required)
    if unknown:
        raise BaselineError("not probeable sources: {}".format(unknown))
    bad = sorted(k for k, v in fps.items() if type(v) is not str or not v)
    if bad:
        raise BaselineError("fingerprints must be non-empty strings: {}".format(bad))
    return dict(fps)


def report_document(report: RunReport, *, agent_result: Any = None, baseline: str | None = None,
                    baseline_refusal: str | None = None) -> dict:
    """The persisted report: the supervisor's document plus what this producer observed and did not monitor."""
    doc = report.as_document()
    doc["producer"] = {"profile_id": FRESHNESS_PROFILE.profile_id, "profile_revision": FRESHNESS_PROFILE.revision,
                       "agent": AGENT_NAME, "baseline": baseline, "baseline_refusal": baseline_refusal}
    doc["not_monitored"] = list(not_monitored())
    if isinstance(agent_result, Mapping):
        doc["observed"] = agent_result.get("upstream")
        doc["agent_report"] = agent_result.get("report")
    return doc
