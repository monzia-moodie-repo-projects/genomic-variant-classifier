#!/usr/bin/env python3
"""run_data_freshness.py -- Monzia Moodie
Run the registry-driven DatabaseFreshnessMonitorAgent, account for every required source with the project's one
monitor supervisor, write the structured report, and EXIT WITH ITS PROJECTION. Used by
.github/workflows/data_freshness.yml (scheduled) and runnable locally. Dry-run by default (no HITL prompts).

EXIT STATUS (AMS-M2, 2026-12-05; the source monitor's three-way projection, source_monitor.monitor_supervisor):
    0  every probeable source observed and compared with a baseline; no change
    1  every probeable source observed and compared; at least one changed -- review required
    2  at least one probeable source could not be qualified: unreachable, no baseline to compare with, a refused
       baseline file, an agent that raised or returned no per-source result, or a malformed result
This script used to `return 0` unconditionally (MEASURED at 674a58bc), so the scheduled job was green whatever
it observed.

--baseline FILE compares each observation with a reviewed baseline file (monitoring.freshness_supervision.
load_baseline) instead of the local agent state. The hosted runner starts with no state, so without a baseline
every source is a first observation there, and the run exits 2: nothing was compared. A baseline is read-only
input and is refused together with --no-dry-run (a real run would record fingerprints into a discarded state).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from genomic_variant_classifier.agent_layer import config
from genomic_variant_classifier.agent_layer.orchestrator import Orchestrator
from genomic_variant_classifier.agent_layer.shared_state import SharedState
from genomic_variant_classifier.monitoring import freshness_supervision as FS

_SECTION = "database_freshness"


def _write_report(doc: dict, path: Path | None, agent_report: object) -> Path:
    if path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        # beside the agent's markdown report; without one (the agent raised, or the baseline was refused), the agent's
        # configured report directory -- never a path relative to the working directory
        if isinstance(agent_report, str) and agent_report:
            base = Path(agent_report).parent
        else:
            base = Path(config.DATA_FRESHNESS_REPORT_DIR)
        path = base / f"FRESHNESS_{stamp}.supervision.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _summary(report, doc: dict, path: Path) -> str:
    counts = {"complete": 0, "incomplete": 0, "failed": 0, "absent": 0}
    for r in report.results:
        counts[r.health.value] = counts.get(r.health.value, 0) + 1
    return (f"FRESHNESS EXIT={report.exit_code} required={len(report.required)} "
            f"complete={counts['complete']} incomplete={counts['incomplete']} failed={counts['failed']} "
            f"absent={counts['absent']} review_findings={len(report.review_findings)} "
            f"supervisor_findings={len(report.supervisor_findings)} not_monitored={len(doc['not_monitored'])} "
            f"report={path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Registry-driven data-freshness monitor")
    ap.add_argument("--no-dry-run", action="store_true",
                    help="allow HITL re-acquisition approval prompts (default: dry-run)")
    ap.add_argument("--baseline", type=Path, default=None,
                    help="a reviewed baseline file to compare with, instead of the local agent state")
    ap.add_argument("--report-json", type=Path, default=None,
                    help="where to write the supervision report (default: beside the agent's markdown report)")
    args = ap.parse_args(argv)

    if args.baseline is not None and args.no_dry_run:
        print("REFUSED: --baseline is read-only input and cannot be combined with --no-dry-run", file=sys.stderr)
        return 2

    if args.baseline is not None:
        try:
            fingerprints = FS.load_baseline(args.baseline)
        except FS.BaselineError as exc:
            report = FS.refused_baseline_report()
            doc = FS.report_document(report, baseline=str(args.baseline), baseline_refusal=str(exc))
            path = _write_report(doc, args.report_json, None)
            print(f"BASELINE REFUSED: {exc}", file=sys.stderr)
            print(_summary(report, doc, path))
            return report.exit_code
        with tempfile.TemporaryDirectory(prefix="gvc-freshness-") as tmp:
            state = SharedState(state_file=Path(tmp) / "state.json")
            state.update_section(_SECTION, {k: {"last_seen": v} for k, v in fingerprints.items()})
            results = Orchestrator(state, dry_run=True).run_pipeline("database_monitor")
    else:
        results = Orchestrator(SharedState(), dry_run=not args.no_dry_run).run_pipeline("database_monitor")

    res = (results or {}).get(FS.AGENT_NAME)
    report = FS.supervise_agent_result(res)
    doc = FS.report_document(report, agent_result=res,
                             baseline=None if args.baseline is None else str(args.baseline))
    path = _write_report(doc, args.report_json, res.get("report") if isinstance(res, dict) else None)
    print(_summary(report, doc, path))
    for target, finding in report.review_findings:
        print(f"  REVIEW {target}: {finding}")
    for r in report.results:
        if r.reason is not None:
            print(f"  NOT QUALIFIED {r.target}: {getattr(r.reason, 'value', r.reason)}")
    for f in report.supervisor_findings:
        print(f"  SUPERVISOR {f.kind.value}: {f.detail}")
    return report.exit_code


if __name__ == "__main__":
    sys.exit(main())
