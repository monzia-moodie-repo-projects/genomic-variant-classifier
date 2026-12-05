"""
training_lifecycle_agent.py — Model Training Lifecycle Manager
==============================================================
Manages the EWC continual learning loop: decides when to retrain, applies
EWC penalties, checkpoints the model, and coordinates with peer agents via
the MessageBus.

Messages consumed (inbox)
--------------------------
  DATA_UPDATED (from DataFreshnessAgent)
      New genomic data source release detected. If ingest_approved=True the
      data is already in the pipeline and retraining should be considered.
      If ingest_approved=False the ingest is still pending — this agent logs
      the signal and defers the retrain decision.

  FEATURE_INSTABILITY (from InterpretabilityAgent)
      SHAP audit found unstable or counterintuitive feature importances.
      Payload includes the flagged features. This agent logs them into the
      training section of SharedState and factors them into the next EWC run.

  FEATURE_CANDIDATE_ADDED (from LiteratureScoutAgent)
      A new feature candidate has been surfaced from literature and added to
      the queue. This agent logs it for inclusion in the next feature
      engineering review.

Message emitted (outbox)
------------------------
  CHECKPOINT_READY (to InterpretabilityAgent)
      Emitted after a successful training run and checkpoint save.
      Payload: {
          "checkpoint_path": "<path>",
          "trigger_reason":  "<str>",
          "trained_at":      "<iso>",
          "ewc_applied":     true | false,
          "data_sources":    ["gnomAD", ...]   // from triggering DATA_UPDATED
      }
      Priority          : HIGH
      Requires approval : True (triggers a full SHAP audit)

Processing order inside run()
------------------------------
  1. Collect actionable inbox messages.
  2. Process DATA_UPDATED → may set retrain flag + record data sources.
  3. Process FEATURE_INSTABILITY → log flagged features into SharedState.
  4. Process FEATURE_CANDIDATE_ADDED → log candidates into SharedState.
  5. Mark all processed messages as read.
  6. Retrain triggering is inbox-driven; statistical drift detection is owned
     by the dedicated DriftMonitorBase agents (no drift logic runs here).
  7. If retrain triggered and approved → train, checkpoint, emit CHECKPOINT_READY.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from genomic_variant_classifier.agent_layer.agents.base_agent import BaseAgent
from genomic_variant_classifier.agent_layer.config import (
    CHECKPOINT_DIR,
    DATAPROC_BUCKET,
    DATAPROC_CLUSTER_NAME,
    GCP_PROJECT_ID,
    GCP_REGION,
    GCS_CHECKPOINT_PREFIX,
    REQUIRE_HUMAN_APPROVAL,
)
from genomic_variant_classifier.agent_layer.message_bus import (
    CHECKPOINT_READY,
    DATA_UPDATED,
    FEATURE_CANDIDATE_ADDED,
    FEATURE_INSTABILITY,
    PRIORITY_HIGH,
    PRIORITY_NORMAL,
)
from genomic_variant_classifier.agent_layer.shared_state import SharedState

# RETIRED 2026-04-29 (INCIDENT_2026-04-29): remote Dataproc EWC retraining was decommissioned with the
# GCP project. EWC retraining is now operator-driven on Vast.ai (RTX 4090) per the run gates; the dead
# gcloud command is removed and no remote job is launched.
_MODEL_RETRAIN_SCRIPT = None  # RETIRED 2026-04-29

logger = logging.getLogger(__name__)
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

_INTERPRETABILITY_AGENT = "InterpretabilityAgent"


class TrainingLifecycleAgent(BaseAgent):
    """
    Manages EWC continual learning and coordinates retraining across the
    agent layer.
    """

    def __init__(self, shared_state: SharedState) -> None:
        super().__init__(shared_state)
        self._retrain_flag = False  # set by inbox processing
        self._data_sources: list[str] = []  # which sources triggered retrain
        self._trigger_reason = "scheduled"

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run(self, dry_run: bool = False) -> dict:
        self._log_start(dry_run)
        self._retrain_flag = False
        self._data_sources = []
        self._trigger_reason = "scheduled"

        # ----------------------------------------------------------
        # Step 1: Process inbox messages from peer agents
        # ----------------------------------------------------------
        processed_ids = self._process_inbox(dry_run)

        # ----------------------------------------------------------
        # Step 2: Decide whether to retrain
        # ----------------------------------------------------------
        retrained = False          # NOTHING in this agent trains: see _run_training
        checkpoint_path = None
        operator_review_item = None

        if self._retrain_flag:
            prompt = (
                f"Trigger EWC retraining? "
                f"(reason: {self._trigger_reason}"
                + (
                    f", sources: {', '.join(self._data_sources)}"
                    if self._data_sources
                    else ""
                )
                + ")"
            )
            approved = self._require_approval(prompt, dry_run=dry_run)

            if approved:
                # The approved retraining is handed to the operator: no training runs here, so no
                # checkpoint is announced (AMS-M0 finding F10: the newest PRE-EXISTING .pt file was
                # announced as CHECKPOINT_READY with ewc_applied=True and trained_at=now).
                operator_review_item = self._run_training(dry_run)
            elif dry_run:
                self.logger.info("  [dry-run] Retraining would be requested (reason: %s).",
                                 self._trigger_reason)
            else:
                self.logger.info("Retraining deferred (approval not granted).")
        else:
            self.logger.info("No retrain trigger -- skipping training run.")

        # Mark inbox messages as read now that we've acted (or decided not to). A dry run consumes
        # nothing (AMS-M1, finding F11): the next real run must see the same messages.
        if not dry_run:
            for msg_id in processed_ids:
                self.mark_message_read(msg_id)

        result = {
            "action": "ewc_lifecycle",
            "dry_run": dry_run,
            "retrain_triggered": self._retrain_flag,
            "retrained": retrained,
            "training_executed": False,
            "operator_retraining_requested": operator_review_item is not None,
            "operator_review_item": operator_review_item,
            "checkpoint": checkpoint_path,
            "trigger_reason": self._trigger_reason,
            "inbox_processed": 0 if dry_run else len(processed_ids),
        }
        self._log_finish(result)
        return result

    # ------------------------------------------------------------------
    # Inbox processing — NEW
    # ------------------------------------------------------------------

    def _process_inbox(self, dry_run: bool) -> list[str]:
        """
        Read actionable inbox messages and update internal state accordingly.

        Returns a list of message IDs that were processed, so run() can
        mark them as read after the training decision is made.
        """
        messages = self.get_actionable(dry_run=dry_run)
        processed_ids: list[str] = []

        for msg in messages:
            subject = msg["subject"]
            payload = msg.get("payload", {})
            sender = msg["from_agent"]
            msg_id = msg["id"]

            # ── DATA_UPDATED ───────────────────────────────────────
            if subject == DATA_UPDATED:
                source = payload.get("source", "unknown")
                ingest_approved = payload.get("ingest_approved", False)
                change_type = payload.get("change_type", "unknown")

                self.logger.info(
                    "[MSG]  DATA_UPDATED from %s -- source=%s  ingest_approved=%s",
                    sender,
                    source,
                    ingest_approved,
                )

                if ingest_approved:
                    # Data is in the pipeline — flag for retrain
                    self._retrain_flag = True
                    self._data_sources.append(source)
                    self._trigger_reason = "data_updated"
                    self.logger.info(
                        "  -> Ingest approved for %s -- retrain flagged.", source
                    )
                else:
                    # Ingest not yet approved — log signal but defer retrain
                    self.logger.info(
                        "  -> Ingest NOT yet approved for %s -- "
                        "retrain deferred until ingest completes.",
                        source,
                    )
                    if not dry_run:
                        # EVERY deferred source is kept (AMS-M0 finding F12, witness W13: the single
                        # 'pending_data_source' value was overwritten by each later source).
                        entry = {"source": source, "message_id": msg_id, "from": sender,
                                 "previous": payload.get("previous"), "current": payload.get("current"),
                                 "deferred_at": datetime.now(timezone.utc).isoformat()}

                        def _defer(state: dict, entry=entry) -> None:
                            training = state.setdefault("training", {})
                            pending = training.setdefault("pending_data_sources", [])
                            if entry["message_id"] not in {p.get("message_id") for p in pending}:
                                pending.append(entry)
                            training["pending_data_source"] = entry["source"]   # the latest, kept for readers

                        self._state.mutate(_defer)

            # ── FEATURE_INSTABILITY ────────────────────────────────
            elif subject == FEATURE_INSTABILITY:
                flagged = payload.get("flagged_features", [])
                reason = payload.get("reason", "SHAP instability detected")
                self.logger.info(
                    "[MSG]  FEATURE_INSTABILITY from %s -- %d feature(s) flagged.",
                    sender,
                    len(flagged),
                )
                for f in flagged:
                    self.logger.info("  -> Flagged feature: %s", f)

                # Persist instability flags into SharedState for next EWC run (one locked
                # read-modify-write; nothing in a dry run)
                def _flag(state: dict) -> int:
                    existing = state.setdefault("training", {}).setdefault("instability_flags", [])
                    known = {x.get("feature") for x in existing}
                    new_flags = [
                        {
                            "feature": f,
                            "reason": reason,
                            "severity": payload.get("severity"),
                            "integrity": payload.get("integrity") is True,
                            "from": sender,
                            "flagged_at": datetime.now(timezone.utc).isoformat(),
                            "resolved": False,
                        }
                        for f in flagged
                        if f not in known
                    ]
                    existing.extend(new_flags)
                    return len(new_flags)

                if not dry_run:
                    n_new = self._state.mutate(_flag)
                    if n_new:
                        self.logger.info(
                            "  -> %d new instability flag(s) written to SharedState.",
                            n_new,
                        )

                if payload.get("integrity") is True:
                    # A MODEL-INTEGRITY flag (ModelInsightsAgent: leakage suspicion, gene-disjoint
                    # violation, degenerate out-of-fold column) is a reason NOT to promote that run, never
                    # a reason to retrain: it is recorded above and put in front of a human.
                    if not dry_run:
                        self._state.add_review_item(
                            f"TrainingLifecycleAgent: model-integrity flag(s) from {sender} for "
                            f"{payload.get('run_dir', 'an unnamed run')}: {'; '.join(flagged)} -- do not "
                            f"promote that run until reviewed (report: {payload.get('report')})")
                # If SHAP found serious instability, flag for retrain
                elif payload.get("severity") == "high":
                    self._retrain_flag = True
                    self._trigger_reason = "feature_instability"
                    self.logger.info("  -> High-severity instability -- retrain flagged.")

            # ── FEATURE_CANDIDATE_ADDED ────────────────────────────
            elif subject == FEATURE_CANDIDATE_ADDED:
                candidate = payload.get("candidate_name", "unknown")
                source = payload.get("literature_source", "unknown")
                self.logger.info(
                    "[MSG]  FEATURE_CANDIDATE_ADDED from %s -- candidate=%s  source=%s",
                    sender,
                    candidate,
                    source,
                )
                # Log to SharedState for the next feature-engineering review (one locked
                # read-modify-write; nothing in a dry run)
                if not dry_run:
                    record = {
                        "name": candidate,
                        "source": source,
                        "added_at": datetime.now(timezone.utc).isoformat(),
                        "reviewed": False,
                    }
                    self._state.mutate(
                        lambda state, record=record: state.setdefault("training", {})
                        .setdefault("pending_feature_candidates", []).append(record))
                    self.logger.info(
                        "  -> Feature candidate '%s' queued for review.", candidate
                    )

            else:
                self.logger.warning(
                    "Unrecognised message subject '%s' from %s -- skipping.",
                    subject,
                    sender,
                )

            processed_ids.append(msg_id)

        return processed_ids

    # ------------------------------------------------------------------
    # Emit CHECKPOINT_READY — NEW
    # ------------------------------------------------------------------

    def _emit_checkpoint_ready(self, checkpoint_path: str, dry_run: bool, *,
                               trained_at: str, ewc_applied: bool) -> None:
        """
        Notify InterpretabilityAgent that a new checkpoint is ready for
        SHAP analysis.

        Not called while training is retired (see _run_training). trained_at
        and ewc_applied are REQUIRED from the training run that produced the
        checkpoint: they used to be filled in here as "now" and True whatever
        had happened (AMS-M0 finding F10).
        """
        payload = {
            "checkpoint_path": checkpoint_path,
            "trigger_reason": self._trigger_reason,
            "trained_at": trained_at,
            "ewc_applied": ewc_applied,
            "data_sources": self._data_sources,
        }
        self.send_message(
            to=_INTERPRETABILITY_AGENT,
            subject=CHECKPOINT_READY,
            payload=payload,
            priority=PRIORITY_HIGH,
        )
        self.logger.info(
            "-> CHECKPOINT_READY sent to %s  [checkpoint=%s]",
            _INTERPRETABILITY_AGENT,
            checkpoint_path,
        )

    # ------------------------------------------------------------------
    # EWC training logic — unchanged from existing implementation
    # ------------------------------------------------------------------

    def _run_training(self, dry_run: bool) -> str | None:
        """
        Hand an approved retraining to the operator and return the review-item
        text, or None in a dry run. Nothing is trained here.

        RETIRED 2026-04-29 (INCIDENT_2026-04-29): remote Dataproc training was
        decommissioned with the GCP project; EWC retraining is operator-driven
        on Vast.ai per the run gates. This method used to record
        training.last_run and then return the newest .pt file already in
        CHECKPOINT_DIR as if this run had produced it, and run() announced it
        as CHECKPOINT_READY with ewc_applied=True (AMS-M0 finding F10; the
        witness used a 90-day-old checkpoint). It now records only that
        retraining was REQUESTED, and asks a human to do it.
        """
        if dry_run:
            self.logger.info("  [dry-run] Would request operator retraining (reason: %s).", self._trigger_reason)
            return None

        self._log_section("EWC Training")
        now = datetime.now(timezone.utc).isoformat()
        text = (
            f"TrainingLifecycleAgent: EWC retraining approved (reason: {self._trigger_reason}"
            + (f"; sources: {', '.join(self._data_sources)}" if self._data_sources else "")
            + "). Nothing was trained: remote retraining is RETIRED (INCIDENT_2026-04-29). Run EWC "
            "retraining on Vast.ai per the run gates; no CHECKPOINT_READY is sent until a run produces one."
        )
        self._update_section(
            "training",
            {"retrain_requested_at": now, "trigger_reason": self._trigger_reason},
        )
        self._state.add_review_item(text)
        self.logger.warning(text)
        return text

    def _locate_latest_checkpoint(self) -> str | None:
        """
        Find the most recently modified checkpoint file in CHECKPOINT_DIR.
        Returns the path string, or None if no checkpoints found.
        """
        checkpoint_dir = Path(CHECKPOINT_DIR)
        if not checkpoint_dir.exists():
            self.logger.warning("Checkpoint directory not found: %s", checkpoint_dir)
            return None

        candidates = sorted(
            checkpoint_dir.glob("*.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            self.logger.warning("No .pt checkpoints found in %s", checkpoint_dir)
            return None

        return str(candidates[0])
