"""
database_freshness_monitor_agent.py -- Monzia Moodie

Registry-driven data-freshness monitor (BaseAgent). Supersedes DataFreshnessAgent's 4 hardcoded polls: it
iterates the WHOLE monitoring.registry, records per-source upstream + local status to SharedState
('database_freshness'), writes a DOCUMENTED markdown report, HITL-gates re-acquisition (records the source's
declared `acquire` path -- NO gcloud/dataproc against the deleted GCP project), and emits DATA_UPDATED to
TrainingLifecycleAgent for each changed source. `probe` and `root` are injectable so the agent is hermetic
under test; the orchestrator constructs it as cls(shared_state) (defaults -> real probe, repo root).
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from genomic_variant_classifier.agent_layer.agents.base_agent import BaseAgent
from genomic_variant_classifier.agent_layer.agents import database_freshness_detector as D
from genomic_variant_classifier.agent_layer.message_bus import DATA_UPDATED, PRIORITY_HIGH
from genomic_variant_classifier.monitoring import registry as R
from genomic_variant_classifier.agent_layer.config import DATA_FRESHNESS_REPORT_DIR, PROJECT_ROOT

_RECIPIENT = "TrainingLifecycleAgent"
_SECTION = "database_freshness"


class DatabaseFreshnessMonitorAgent(BaseAgent):
    def __init__(self, shared_state, probe=None, root: str | None = None,
                 report_dir: str | None = None) -> None:
        super().__init__(shared_state)
        self._probe = probe or D._default_probe
        # root: the REPOSITORY, scanned for local assets. report_dir: where OUTPUT goes.
        #   explicit report_dir -> that directory;
        #   explicit root only  -> <root>/reports/data_freshness: an injected root is a hermetic scope
        #                          (the documented test contract: nothing outside it is touched);
        #   neither (production) -> the ARTIFACT reports root, never the repository by default.
        self._root = root if root is not None else str(PROJECT_ROOT)
        if report_dir is not None:
            self._report_dir = Path(report_dir)
        elif root is not None:
            self._report_dir = Path(root) / "reports" / "data_freshness"
        else:
            self._report_dir = Path(DATA_FRESHNESS_REPORT_DIR)

    def run(self, dry_run: bool = False) -> dict:
        self._log_start(dry_run)
        prior = self._get_section(_SECTION)
        report = D.scan(prior, root=self._root, probe=self._probe)

        updates: dict[str, dict] = {}
        for u in report["upstream"]:
            entry = dict(prior.get(u.key, {}))
            entry["last_checked"] = self._now_iso()
            entry["status"] = u.status
            # A first observation is recorded as the fingerprint the next run compares with; it is NOT a change,
            # so it sends no DATA_UPDATED (AMS-M2: a first observation used to be reported, and notified, as one).
            if u.status in (D.CHANGED, D.FIRST_OBSERVATION) and u.current is not None:
                entry["last_seen"] = u.current
            updates[u.key] = entry
        if not dry_run:
            # A dry run stores no fingerprint: storing it consumed the change, so the next real run saw
            # 'unchanged' and never notified TrainingLifecycleAgent (AMS-M0 finding F11, witness W14).
            self._update_section(_SECTION, updates)

        report_path = self._write_report(report)
        changes = report["changes"]
        approved: list[str] = []
        for u in changes:
            src = R.by_key(u.key)
            if dry_run:
                self.logger.info("  [dry-run] would request approval to re-acquire %s via: %s",
                                 src.key, src.acquire)
                continue
            reacquire_approved = self._require_approval(
                f"Re-acquire {src.name} ({u.previous} -> {u.current})? operator step: {src.acquire}",
                dry_run=False,
            )
            if reacquire_approved:
                approved.append(src.key)
                self.logger.info("  Re-acquisition approved for %s. Operator step: %s", src.key, src.acquire)
            # notify regardless of approval -- TrainingLifecycle decides independently. ingest_approved is
            # STATED, and it is False: this agent detects a change and an approval only RE-ACQUIRES by an
            # operator step; the data are not in the pipeline (AMS-M0 finding F12, witness W13: the key was
            # absent). The consumer therefore records the source as pending, every one of them.
            self.send_message(
                to=_RECIPIENT, subject=DATA_UPDATED,
                payload={"source": src.key, "previous": u.previous, "current": u.current,
                         "detected_at": self._now_iso(), "acquire": src.acquire,
                         "ingest_approved": False, "reacquire_approved": reacquire_approved},
                priority=PRIORITY_HIGH,
            )

        result = {
            "action": "registry_freshness_scan",
            "sources": len(report["upstream"]),
            "changes_detected": len(changes),
            "first_observations": len(report["first_observations"]),
            "approved_reacquire": approved,
            "report": str(report_path),
            # Every source's classification, so a supervisor can account for each REQUIRED target from this
            # result alone (monitoring.freshness_supervision; AMS-M2). Counts cannot be supervised.
            "upstream": [u.as_dict() for u in report["upstream"]],
        }
        self._log_finish(result)
        return result

    def _write_report(self, report: dict) -> Path:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        out = self._report_dir / f"FRESHNESS_{ts}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# Data-source freshness report -- {ts}", "",
            f"{len(report['upstream'])} sources scanned; {len(report['changes'])} upstream change(s) detected; "
            f"{len(report['first_observations'])} first observation(s), which are not changes (no prior fingerprint).",
            "", "## Upstream", "",
        ]
        for u in report["upstream"]:
            lines.append(f"- **{u.key}** [{u.status}] {u.detail}")
        lines += ["", "## Local assets", ""]
        for l in report["local"]:
            sz = "" if l.size_bytes is None else f" ({l.size_bytes / 1e6:.1f} MB)"
            lines.append(f"- **{l.key}** [{l.status}]{sz} {l.detail}")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out
