"""
orchestrator.py — Agent Orchestrator
=====================================
Manages agent execution order, pipeline definitions, and the human-review
queue. Now also coordinates inter-agent message delivery between runs and
exposes the MessageBus inspection surface to the CLI.

Changes from existing implementation
--------------------------------------
  1. _deliver_pending_messages()  [NEW]
         Called before each pipeline run. Logs a summary of unread messages
         so you can see what cross-agent signals are waiting before agents
         execute. Messages are not moved or copied — agents read their own
         inboxes via get_actionable() during run(). This method is purely
         informational / audit.

  2. _report_message_status()  [NEW]
         Called after each pipeline run. Prints a concise per-agent inbox
         summary to the log so you always know the post-run message state.

  3. approve_message(msg_id) / reject_message(msg_id)  [NEW]
         Called by run_agents.py --approve-msg / --reject-msg.
         Delegates to MessageBus.approve() / .reject().

  4. print_inbox(agent_name)  [NEW]
         Called by run_agents.py --inbox <AgentName>.
         Delegates to MessageBus.print_inbox().

  5. print_all_pending_messages()  [NEW]
         Called by run_agents.py --pending-msgs.
         Delegates to MessageBus.print_all_pending().

  6. status() / summary  [EXTENDED]
         Now includes unread message count and pending-approval count
         alongside the existing review-item summary.

All existing pipeline definitions, execution logic, dry-run handling,
review-item management, and --status / --reviews / --candidates surfaces
are completely unchanged.
"""

from __future__ import annotations
from genomic_variant_classifier.agent_layer._lazy_agent import _Lazy

import logging
import sys
import time
from datetime import datetime, timezone

from genomic_variant_classifier.agent_layer.config import REQUIRE_HUMAN_APPROVAL
from genomic_variant_classifier.agent_layer.message_bus import MessageBus
from genomic_variant_classifier.agent_layer.shared_state import SharedState

logger = logging.getLogger("Orchestrator")

_TELEMETRY_CAP = 50  # per-agent run-telemetry records kept in agent_state.json (bounded)
logger.propagate = False
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%SZ",
        )
    )
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)

_DIVIDER = "=" * 60


def reported_outcome(result, error=None) -> tuple[str, str]:
    """(outcome, key): what an agent's run REPORTED, and under which key.

    ONE vocabulary for every agent (AMS-M1, finding F01). Eleven agents (the ten drift monitors
    and VersionMonitorAgent) report under 'status', the others under 'action'; run telemetry used to
    read str(result.get("action", "ok")), so every status-reporting agent was recorded "ok" whatever
    it reported -- 'awaiting_baseline', a red schema drift, a 'degraded' version monitor (AMS-M0
    witness W01). An outcome is never invented: a result with neither key is 'unreported'.
    """
    if error is not None:
        return "error", "exception"
    if not isinstance(result, dict):
        return "unreported", "none"
    if "action" in result:
        return str(result["action"]), "action"
    if "status" in result:
        return str(result["status"]), "status"
    return "unreported", "none"


# ---------------------------------------------------------------------------
# Pipeline definitions — unchanged
# ---------------------------------------------------------------------------

PIPELINE_DEFINITIONS: dict[str, list[str]] = {
    "data_freshness": ["DataFreshnessAgent"],
    "database_monitor": ["DatabaseFreshnessMonitorAgent"],
    "training": ["TrainingLifecycleAgent"],
    "interpretability": ["InterpretabilityAgent"],
    "model_insights": ["ModelInsightsAgent"],
    "data_readiness": ["DataReadinessAgent"],
    "agent_ops": ["AgentOpsMonitorAgent"],
    "finops": ["FinOpsAdvisorAgent"],
    "provision": ["ProvisioningAgent"],
    "literature": ["LiteratureScoutAgent"],
    "version_monitor": ["VersionMonitorAgent"],
    "adaptation": ["VersionMonitorAgent", "AdaptationAgent"],
    "full": [
        "DataFreshnessAgent",
        "TrainingLifecycleAgent",
        "InterpretabilityAgent",
        "LiteratureScoutAgent",
        "DatabaseFreshnessMonitorAgent",
        "ModelInsightsAgent",
        "DataReadinessAgent",
        "AgentOpsMonitorAgent",
        "FinOpsAdvisorAgent",
    ],
    "drift": [
        "SchemaDriftMonitorAgent",
        "ConceptDriftMonitorAgent",
        "LabelShiftMonitorAgent",
        "CalibrationDriftMonitorAgent",
        "InfrastructureDriftMonitorAgent",
        "FairnessSubgroupMonitorAgent",
        "AdversarialSubmissionMonitorAgent",
        "AnnotationPolicyMonitorAgent",
        "FeatureCoverageSentinelMonitorAgent",
        "ReclassificationSentinelMonitorAgent",
    ],
}

# Pipelines are organised by CADENCE, not exhaustiveness:
#   'full'             = the per-run framework bundle (data freshness, training lifecycle,
#                        interpretability, literature, database monitor) -- run around a training run.
#   'drift'            = the 10-agent drift suite -- scheduled MONTHLY (drift_monitor.yml); needs baselines.
#   'database_monitor' = registry-driven data freshness -- scheduled WEEKLY (data_freshness.yml).
# 'all' chains EVERY agent appearing in any pipeline (auto-maintained -> never drifts when an agent is added).
PIPELINE_DEFINITIONS["all"] = sorted(
    {a for agents in PIPELINE_DEFINITIONS.values() for a in agents}
)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class Orchestrator:
    """
    Runs agent pipelines in sequence and manages the human-review queue
    and inter-agent message bus.
    """

    def __init__(
        self,
        shared_state: SharedState,
        dry_run: bool = False,
    ) -> None:
        self._state = shared_state
        self._dry_run = dry_run
        self._bus = MessageBus(shared_state)

        # Lazy-import agent classes to avoid circular imports at module load
        self._agent_registry: dict[str, type] = {}
        self._register_agents()

        logger.info("Orchestrator initialised  [dry_run=%s]", dry_run)

    # ------------------------------------------------------------------
    # Agent registry — unchanged
    # ------------------------------------------------------------------

    def _register_agents(self) -> None:
        # >>> PHASE1_LAZY_REGISTRY <<<
        # Lazy registry: values are _Lazy("module:Class") -- NO agent module is
        # imported at construction. Each agent (and its heavy transitive deps) is
        # imported on first use in run_pipeline. Keys stay string literals so the
        # AST liveness checker (scripts/check_agents_active.py) still finds all agents.
        self._agent_registry = {
            "DataFreshnessAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.data_freshness_agent:DataFreshnessAgent"),
            "TrainingLifecycleAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.training_lifecycle_agent:TrainingLifecycleAgent"),
            "InterpretabilityAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.interpretability_agent:InterpretabilityAgent"),
            "LiteratureScoutAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.literature_scout_agent:LiteratureScoutAgent"),
            "VersionMonitorAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.version_monitor_agent:VersionMonitorAgent"),
            "ConceptDriftMonitorAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.concept_drift_monitor_agent:ConceptDriftMonitorAgent"),
            "LabelShiftMonitorAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.label_shift_monitor_agent:LabelShiftMonitorAgent"),
            "CalibrationDriftMonitorAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.calibration_drift_monitor_agent:CalibrationDriftMonitorAgent"),
            "InfrastructureDriftMonitorAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.infrastructure_drift_monitor_agent:InfrastructureDriftMonitorAgent"),
            "FairnessSubgroupMonitorAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.fairness_subgroup_monitor_agent:FairnessSubgroupMonitorAgent"),
            "AdversarialSubmissionMonitorAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.adversarial_submission_monitor_agent:AdversarialSubmissionMonitorAgent"),
            "AnnotationPolicyMonitorAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.annotation_policy_monitor_agent:AnnotationPolicyMonitorAgent"),
            "SchemaDriftMonitorAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.schema_drift_monitor_agent:SchemaDriftMonitorAgent"),
            "FeatureCoverageSentinelMonitorAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.feature_coverage_sentinel_monitor_agent:FeatureCoverageSentinelMonitorAgent"),
            "ReclassificationSentinelMonitorAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.reclassification_sentinel_monitor_agent:ReclassificationSentinelMonitorAgent"),
            "DatabaseFreshnessMonitorAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.database_freshness_monitor_agent:DatabaseFreshnessMonitorAgent"),
            "ModelInsightsAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.model_insights_agent:ModelInsightsAgent"),
            "DataReadinessAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.data_readiness_agent:DataReadinessAgent"),
            "AgentOpsMonitorAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.agent_ops_monitor_agent:AgentOpsMonitorAgent"),
            "FinOpsAdvisorAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.finops_advisor_agent:FinOpsAdvisorAgent"),
            "AdaptationAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.adaptation_agent:AdaptationAgent"),
            "ProvisioningAgent": _Lazy("genomic_variant_classifier.agent_layer.agents.provisioning_agent:ProvisioningAgent"),
        }

    # ------------------------------------------------------------------
    # Pipeline execution — extended with message delivery hooks
    # ------------------------------------------------------------------

    def run_pipeline(self, pipeline_name: str) -> dict[str, dict]:
        """
        Execute a named pipeline.

        Parameters
        ----------
        pipeline_name : str
            One of the keys in PIPELINE_DEFINITIONS.

        Returns
        -------
        dict[str, dict]
            Maps agent name → result dict returned by agent.run().
        """
        agent_names = PIPELINE_DEFINITIONS.get(pipeline_name)
        if not agent_names:
            raise ValueError(
                f"Unknown pipeline '{pipeline_name}'. "
                f"Available: {sorted(PIPELINE_DEFINITIONS)}"
            )

        # Check / prompt for unresolved review items (unchanged)
        self._check_review_items()

        logger.info(_DIVIDER)
        logger.info(
            "Starting pipeline: %s  (%d agents)", pipeline_name, len(agent_names)
        )
        logger.info(_DIVIDER)

        # --- NEW: log pre-run message state ---
        self._deliver_pending_messages(pipeline_name, agent_names)

        # --- Task 3: ScienceClaw artifact gate (integrity + authorization) ---
        self.enforce_artifact_gate(agent_names)

        results: dict[str, dict] = {}

        for agent_name in agent_names:
            agent_cls = self._agent_registry.get(agent_name)
            if not agent_cls:
                logger.error("Unknown agent '%s' -- not run.", agent_name)
                # Recorded as an error, not skipped silently: the pipeline asked for it (AMS-M1, F02).
                results[agent_name] = {"action": "error", "error": f"unknown agent '{agent_name}'"}
                continue

            # >>> PHASE1_GUARDED_CONSTRUCTION <<<
            _t0 = time.monotonic()
            _err = None
            try:
                # Construction may import the agent module on first use (lazy registry),
                # so it is inside the guard: a missing optional dependency or a broken
                # agent import is isolated to THIS agent and never crashes the pipeline.

                if hasattr(agent_cls, "from_default_baseline"):
                    # Drift agents expose from_default_baseline to load their reference
                    # baseline (e.g. schema_baseline.json) and run active detection
                    # instead of reporting awaiting_baseline; falls back gracefully.
                    agent = agent_cls.from_default_baseline(self._state)
                else:
                    agent = agent_cls(self._state)
                result = agent.run(dry_run=self._dry_run)
            except Exception as exc:
                logger.error(
                    "Agent %s raised an unhandled exception: %s",
                    agent_name,
                    exc,
                    exc_info=True,
                )
                _err = str(exc)
                result = {"action": "error", "error": str(exc)}

            results[agent_name] = result
            if not self._dry_run:
                self._record_run_telemetry(
                    agent_name, result, (time.monotonic() - _t0) * 1000.0, _err
                )

        # --- NEW: log post-run message state ---
        self._report_message_status()

        logger.info(_DIVIDER)
        logger.info("Pipeline complete. Agents run: %d", len(results))
        for name, res in results.items():
            # The label is DERIVED from what the agent reported: it used to print "[OK]" for every agent,
            # an agent that raised included ("[OK] ... action=error"; AMS-M0 finding F02, witness W02).
            outcome, key = reported_outcome(res)
            label = "[ERROR]" if outcome == "error" else "[OK]"
            severity = res.get("severity") if isinstance(res, dict) else None
            logger.info("  %-7s %-30s %s=%-25s%s", label, name, key, outcome,
                        f" severity={severity}" if severity is not None else "")
        logger.info(_DIVIDER)

        return results

    @staticmethod
    def errored_agents(results: dict[str, dict]) -> list[str]:
        """The agents of a run_pipeline() result whose reported outcome is 'error'."""
        return [name for name, res in results.items() if reported_outcome(res)[0] == "error"]

    def _record_run_telemetry(self, agent_name: str, result: dict,
                              duration_ms: float, error) -> None:
        """Append one run-telemetry record (status/duration/error) to the 'agent_runs' state section.

        Non-invasive: never changes the agent result and never raises -- a telemetry failure must not break a
        pipeline run. Capped at the last _TELEMETRY_CAP records per agent so state stays bounded. The caller
        records only real (non-dry-run) executions.
        """
        try:
            status, key = reported_outcome(result, error)
            severity = result.get("severity") if isinstance(result, dict) else None
            record = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "status": status,                      # what the agent REPORTED (see reported_outcome)
                "outcome_key": key,                    # 'action' | 'status' | 'exception' | 'none'
                "severity": severity if isinstance(severity, str) else None,
                "duration_ms": round(float(duration_ms), 1),
                "error": error,
            }

            def _append(state: dict) -> None:          # one locked read-modify-write
                runs = state.setdefault("agent_runs", {})
                runs[agent_name] = (list(runs.get(agent_name, [])) + [record])[-_TELEMETRY_CAP:]

            self._state.mutate(_append)
        except Exception as exc:  # telemetry must never break a pipeline run
            logger.warning("run-telemetry record failed for %s: %s", agent_name, exc)

    # ------------------------------------------------------------------
    # ScienceClaw artifact gate (Task 3) -- integrity + authorization
    # ------------------------------------------------------------------

    def enforce_artifact_gate(self, agent_names: list[str]) -> None:
        """
        Before agents run, gate each agent's actionable artifact-referencing
        messages. A message references an artifact when its payload carries BOTH
        artifact_id and artifact_sha256. For each such message the on-disk SHA-256
        is computed from the LEDGER ROW's uri and passed into the pure gate
        evaluate(). On DENY the message is rejected (so the agent will not act on
        it this run) and a human-review item is added. Messages without an
        artifact reference are untouched.
        """
        from genomic_variant_classifier.agent_layer.science_claw import (
            ScienceClawLedger,
            evaluate,
            compute_sha256,
        )

        led = ScienceClawLedger(self._state)
        entries = led.entries()
        for name in agent_names:
            for msg in self._bus.get_actionable(name):
                payload = msg.get("payload", {})
                if not (
                    isinstance(payload, dict)
                    and payload.get("artifact_id") is not None
                    and payload.get("artifact_sha256") is not None
                ):
                    continue
                row = led.lookup(payload["artifact_id"])
                computed = None
                if row is not None:
                    try:
                        computed = compute_sha256(row.get("uri"))
                    except (OSError, FileNotFoundError, TypeError):
                        computed = None
                verdict = evaluate(entries, msg, computed)
                if not verdict.allow:
                    self._bus.reject(msg["id"])
                    self._state.add_review_item(
                        "ScienceClaw gate DENY for artifact '%s': %s"
                        % (payload.get("artifact_id"), "; ".join(verdict.reasons))
                    )
                    logger.warning(
                        "ScienceClaw gate DENY: artifact '%s' message %s rejected (%s)",
                        payload.get("artifact_id"),
                        msg["id"][:8],
                        "; ".join(verdict.reasons),
                    )

    # ------------------------------------------------------------------
    # NEW: pre-run message delivery summary
    # ------------------------------------------------------------------

    def _deliver_pending_messages(
        self, pipeline_name: str, agent_names: list[str]
    ) -> None:
        """
        Log a summary of unread inter-agent messages before the pipeline
        executes. Agents read their own inboxes via get_actionable() during
        run() — this method is purely informational.

        Also warns if any messages are awaiting approval, so you can approve
        them before the pipeline runs (via --approve-msg <id>).
        """
        all_unread = 0
        all_pending_approval = 0

        for name in agent_names:
            inbox = self._bus.get_inbox(name)
            unread = [m for m in inbox if not m["read"]]
            pending = [
                m
                for m in unread
                if m.get("requires_approval") and m.get("approved") is None
            ]
            actionable = [
                m
                for m in unread
                if (not m.get("requires_approval")) or (m.get("approved") is True)
            ]

            if unread:
                logger.info(
                    "[INBOX]  %s inbox: %d unread  " "(%d actionable, %d awaiting approval)",
                    name,
                    len(unread),
                    len(actionable),
                    len(pending),
                )
                for m in unread:
                    approval_tag = ""
                    if m.get("requires_approval"):
                        if m.get("approved") is None:
                            approval_tag = " [[WAIT] awaiting approval -- use --approve-msg]"
                        elif m.get("approved"):
                            approval_tag = " [[OK] approved]"
                        else:
                            approval_tag = " [[X] rejected]"
                    logger.info(
                        "   -> [%s] %s -> %s  [%s]%s",
                        m["id"][:8],
                        m["from_agent"],
                        m["to_agent"],
                        m["subject"],
                        approval_tag,
                    )

            all_unread += len(unread)
            all_pending_approval += len(pending)

        if all_pending_approval > 0:
            logger.warning(
                "[!]  %d message(s) awaiting approval will NOT be acted on "
                "until approved.  Run: python run_agents.py --pending-msgs "
                "then: python run_agents.py --approve-msg <id>",
                all_pending_approval,
            )

    # ------------------------------------------------------------------
    # NEW: post-run message state report
    # ------------------------------------------------------------------

    def _report_message_status(self) -> None:
        """
        After the pipeline completes, log a concise per-agent inbox summary
        so you can see what new messages were generated by this run.
        """
        state = self._state.load()
        agent_msgs = state.get("agent_messages", {})

        if not agent_msgs:
            return

        total_unread = sum(
            1 for inbox in agent_msgs.values() for m in inbox if not m.get("read")
        )
        if total_unread == 0:
            return

        logger.info("-- Post-run message summary --")
        for agent_name, inbox in agent_msgs.items():
            unread = [m for m in inbox if not m.get("read")]
            if unread:
                logger.info("  %s: %d unread message(s)", agent_name, len(unread))
                for m in unread:
                    logger.info(
                        "   -> [%s] from %-30s  [%s]  priority=%s",
                        m["id"][:8],
                        m["from_agent"],
                        m["subject"],
                        m.get("priority", "normal"),
                    )

    # ------------------------------------------------------------------
    # NEW: MessageBus CLI delegates
    # ------------------------------------------------------------------

    def approve_message(self, msg_id: str) -> bool:
        """Approve a pending message by ID. Called by --approve-msg. Returns whether it was found."""
        if self._bus.approve(msg_id):
            logger.info("Message %s approved.", msg_id[:8])
            return True
        logger.error(
            "Message ID '%s' not found -- check --pending-msgs for IDs.",
            msg_id,
        )
        return False

    def reject_message(self, msg_id: str) -> bool:
        """Reject a pending message by ID. Called by --reject-msg. Returns whether it was found."""
        if self._bus.reject(msg_id):
            logger.info("Message %s rejected.", msg_id[:8])
            return True
        logger.error(
            "Message ID '%s' not found -- check --pending-msgs for IDs.",
            msg_id,
        )
        return False

    def print_inbox(self, agent_name: str) -> None:
        """Pretty-print an agent's full inbox. Called by --inbox."""
        known = list(self._agent_registry.keys())
        if agent_name not in known:
            print(f"Unknown agent '{agent_name}'. " f"Known agents: {', '.join(known)}")
            return
        print(f"\n[INBOX]  Inbox for {agent_name}:")
        self._bus.print_inbox(agent_name)

    def print_all_pending_messages(self) -> None:
        """Pretty-print all messages awaiting approval. Called by --pending-msgs."""
        print("\n[WAIT]  Messages awaiting approval:")
        self._bus.print_all_pending()

    def print_message_history(
        self,
        agent_name: str | None = None,
        limit: int = 20,
    ) -> None:
        """
        Print message history for one agent or all agents.
        Called by --msg-history [AgentName].
        """
        label = agent_name or "all agents"
        print(f"\n[LOG]  Message history ({label}, last {limit}):")
        msgs = self._bus.history(agent_name=agent_name, limit=limit)
        if not msgs:
            print("  (no messages)")
            return
        for m in msgs:
            read_tag = "[OK]" if m["read"] else "[NEW]"
            approval = ""
            if m.get("requires_approval"):
                if m.get("approved") is None:
                    approval = " [[WAIT]]"
                elif m.get("approved"):
                    approval = " [[OK]]"
                else:
                    approval = " [[X]]"
            print(
                f"  {read_tag} [{m['id'][:8]}] {m['timestamp'][:19]}  "
                f"{m['from_agent']:<30} -> {m['to_agent']:<30}  "
                f"[{m['subject']}]{approval}"
            )

    # ------------------------------------------------------------------
    # Existing: review items — unchanged
    # ------------------------------------------------------------------

    def _check_review_items(self) -> None:
        """Prompt the user if unresolved review items exist."""
        unresolved = self._state.unresolved_review_items()
        if not unresolved:
            return

        logger.warning("[!]  %d unresolved review item(s):", len(unresolved))
        for item in unresolved:
            logger.warning(
                "  [%d] %s -- %s",
                item["index"],
                item["message"],
                item["timestamp"],
            )

        if not sys.stdin.isatty():
            logger.warning("Non-TTY environment -- proceeding past unresolved items.")
            return

        print(f"\n[!]  {len(unresolved)} unresolved review item(s) exist.")
        try:
            answer = input("   Proceed anyway? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "n"

        if answer != "y":
            logger.info("Pipeline aborted by user (unresolved review items).")
            sys.exit(0)

    def resolve_review_item(self, index: int) -> bool:
        """Mark a review item as resolved. Called by --resolve. Returns whether it was found."""
        if self._state.resolve_review_item(index):
            logger.info("Review item [%d] marked as resolved.", index)
            return True
        logger.error("Review item [%d] not found.", index)
        return False

    # ------------------------------------------------------------------
    # Existing: status / reviews / candidates — extended for messages
    # ------------------------------------------------------------------

    def print_status(self) -> None:
        """Print a one-line system status summary. Called by --status."""
        print("\n-- Agent Layer Status --")
        print(f"  {self._state.summary()}")

    def print_reviews(self) -> None:
        """Print all unresolved review items. Called by --reviews."""
        items = self._state.unresolved_review_items()
        print("\n-- Unresolved Review Items --")
        if not items:
            print("  (none)")
            return
        for item in items:
            print(
                f"  [{item['index']}] {item['timestamp'][:19]}  " f"{item['message']}"
            )

    def print_candidates(self) -> None:
        """Print pending feature candidates. Called by --candidates."""
        state = self._state.load()
        candidates = state.get("training", {}).get(
            "pending_feature_candidates", []
        ) or state.get("literature", {}).get("feature_candidates", [])
        print("\n-- Pending Feature Candidates --")
        if not candidates:
            print("  (none)")
            return
        for i, c in enumerate(candidates):
            reviewed = "[OK]" if c.get("reviewed") else "*"
            print(
                f"  [{i}] {reviewed} {c.get('name', '?'):<35} "
                f"source={c.get('literature_source', '?'):<10} "
                f"relevance={c.get('relevance_score', 0):.2f}"
            )

    def mark_candidate_reviewed(self, index: int) -> bool:
        """Mark a feature candidate as reviewed. Called by --mark-candidate. Returns whether it was found."""
        def _mark(state: dict):
            candidates = state.get("training", {}).get("pending_feature_candidates", [])
            if 0 <= index < len(candidates):
                candidates[index]["reviewed"] = True
                return candidates[index].get("name", "?")
            return None

        name = self._state.mutate(_mark)
        if name is not None:
            logger.info(
                "Feature candidate [%d] '%s' marked as reviewed.",
                index,
                name,
            )
        else:
            logger.warning("Candidate index [%d] not found.", index)
        return name is not None
