"""
shared_state.py — Persistent Shared State for Agent Layer
==========================================================
Single source of truth for all agent state. Uses atomic write (tmp → rename)
to avoid corruption if a run is interrupted mid-write.

The JSON file is the only coupling between agents — safe to inspect at any
time; edit it only while no agent runs.

AMS-M1 (Agent Management Science unit M1), 2026-12-05 -- two repairs, each with
an inverted test in tests/unit/test_ams_m1_containment.py:

  F04  A corrupt, truncated or non-object state file RAISES StateCorruptionError
       (the same class JsonStateStore raises). It used to read as the DEFAULT
       state, and the next ordinary write then replaced the file: every review
       item, every inter-agent message and the append-only ScienceClaw artifact
       ledger were lost without an error (measured: AMS-M0 witness W04).

  F05  Every read-modify-write holds an exclusive lock on a sidecar file
       (<state file>.lock) for its whole duration: mutate(fn) loads, applies fn
       and saves under one lock, and load() and save() take the same lock. Two
       processes sending 150 messages each used to store 147 of 300 (W05).
       A nested mutate() in the same thread RAISES instead of deadlocking or
       silently overwriting the outer write.

Schema (all keys)
-----------------
{
  // --- Existing keys (unchanged) ---
  "data_freshness": {
    "clinvar":       {"last_seen": "<etag-or-date>", "last_checked": "<iso>"},
    "gnomad":        {"last_seen": "<fingerprint>",  "last_checked": "<iso>"},
    "lovd":          {"last_seen": "<etag-or-date>", "last_checked": "<iso>"},
    "alphamissense": {"last_seen": "<etag>",          "last_checked": "<iso>"}
  },
  "training": {
    "last_run":        "<iso> | null",
    "last_checkpoint": "<path> | null",
    "trigger_reason":  "<str> | null"
  },
  "interpretability": {
    "last_run":       "<iso> | null",
    "last_report":    "<path> | null",
    "instability_flags": []
  },
  "literature": {
    "last_run":         "<iso> | null",
    "feature_candidates": []
  },
  "review_items": [
    {
      "index":     0,
      "message":   "<str>",
      "timestamp": "<iso>",
      "resolved":  false
    }
  ],

  // --- New key added for inter-agent messaging ---
  "agent_messages": {
    "<AgentName>": [
      {
        "id":               "<uuid4>",
        "from_agent":       "<str>",
        "to_agent":         "<str>",
        "subject":          "<str>",
        "payload":          {},
        "timestamp":        "<iso>",
        "priority":         "normal",
        "read":             false,
        "requires_approval": true,
        "approved":         null
      }
    ]
  }
}
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from genomic_variant_classifier.state.json_state_store import StateCorruptionError

#: How long a writer waits for another process's lock before it RAISES (seconds).
#: A wait that ended silently would be the lost update this lock exists to prevent.
LOCK_TIMEOUT_S = 120.0
_LOCK_POLL_S = 0.01

# Default state file path — sits alongside this module in agent_layer/
# Override by passing state_file= explicitly to SharedState().
_DEFAULT_STATE_FILE = Path(__file__).parent / "agent_state.json"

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


# ---------------------------------------------------------------------------
# Default state template
# ---------------------------------------------------------------------------


def _default_state() -> dict:
    """Return a fully-initialised default state dict."""
    return {
        # Existing sections
        "data_freshness": {
            "clinvar": {"last_seen": None, "last_checked": None},
            "gnomad": {"last_seen": None, "last_checked": None},
            "lovd": {"last_seen": None, "last_checked": None},
            "alphamissense": {"last_seen": None, "last_checked": None},
        },
        "training": {
            "last_run": None,
            "last_checkpoint": None,
            "trigger_reason": None,
        },
        "interpretability": {
            "last_run": None,
            "last_report": None,
            "instability_flags": [],
        },
        "literature": {
            "last_run": None,
            "feature_candidates": [],
        },
        "review_items": [],
        # --- New: inter-agent message bus ---
        "agent_messages": {},
        # --- ScienceClaw artifact provenance ledger (append-only, hash-chained) ---
        "artifact_ledger": [],
    }


# ---------------------------------------------------------------------------
# The inter-process lock (standard library only: fcntl on POSIX, msvcrt on Windows)
# ---------------------------------------------------------------------------

#: Lock paths this THREAD holds. A second acquisition of the same path in the same thread is a
#: nested read-modify-write: the inner save would be overwritten by the outer one. It raises.
_HELD = threading.local()


def _held() -> set:
    if not hasattr(_HELD, "paths"):
        _HELD.paths = set()
    return _HELD.paths


def _try_lock(fh) -> bool:
    """One non-blocking attempt at an exclusive lock on the first byte of fh."""
    if os.name == "nt":
        import msvcrt

        fh.seek(0)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl

    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def _unlock(fh) -> None:
    if os.name == "nt":
        import msvcrt

        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def _exclusive(state_path: Path, timeout_s: float, *, reentrant_read: bool) -> Iterator[bool]:
    """Hold the exclusive lock of state_path for the duration of the block.

    Yields True when this call acquired the lock, False when this thread already held it and
    `reentrant_read` allowed the nested use (a read inside a read-modify-write). A nested WRITE is
    refused: it raises RuntimeError. Waiting longer than timeout_s raises TimeoutError.
    """
    key = str(Path(state_path).resolve())
    if key in _held():
        if reentrant_read:
            yield False
            return
        raise RuntimeError(
            f"nested read-modify-write of {state_path} in one thread: the inner save would be "
            "overwritten by the outer one. Perform the whole change inside one mutate().")
    lock_path = Path(str(state_path) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+b")
    try:
        deadline = time.monotonic() + timeout_s
        while not _try_lock(fh):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"could not lock {lock_path} within {timeout_s:.0f} s: another process holds it. "
                    "Nothing was read or written.")
            time.sleep(_LOCK_POLL_S)
        _held().add(key)
        try:
            yield True
        finally:
            _held().discard(key)
            _unlock(fh)
    finally:
        fh.close()


# ---------------------------------------------------------------------------
# SharedState
# ---------------------------------------------------------------------------


class SharedState:
    """
    Atomic-write JSON state store shared across all agents.

    All reads go through load(); all writes go through save().
    Writes use a tmp-file + rename pattern to prevent partial writes.
    """

    def __init__(self, state_file: str | Path | None = None,
                 lock_timeout_s: float = LOCK_TIMEOUT_S) -> None:
        self._path = Path(state_file or _DEFAULT_STATE_FILE)
        self._lock_timeout_s = float(lock_timeout_s)

    # ------------------------------------------------------------------
    # Core load / save
    # ------------------------------------------------------------------

    def load(self) -> dict:
        """
        Load state from disk, under the state file's lock.

        If the file does not exist, returns a default state (does NOT write
        it to disk — that happens on the first save()).

        RAISES StateCorruptionError when the file exists but cannot be read,
        is not valid JSON, or does not hold a JSON object. Answering "default"
        for "damaged" is how one ordinary write used to erase every review
        item, message and ledger row (AMS-M0 finding F04). The damaged file is
        left untouched for the operator.

        Migrates older state files that are missing the agent_messages key
        so existing deployments upgrade transparently.
        """
        with _exclusive(self._path, self._lock_timeout_s, reentrant_read=True):
            return self._load_locked()

    def _load_locked(self) -> dict:
        if not self._path.exists():
            return _default_state()

        try:
            with self._path.open("r", encoding="utf-8") as f:
                state = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise StateCorruptionError(
                f"{self._path} exists but is not valid JSON: {exc}. It is left untouched; returning "
                "the default state here would report DAMAGE as ABSENCE, and the next write would "
                "replace every review item, message and ledger row.") from exc
        except OSError as exc:
            raise StateCorruptionError(f"{self._path} could not be read: {exc}") from exc
        if not isinstance(state, dict):
            raise StateCorruptionError(
                f"{self._path} holds a JSON {type(state).__name__}, not an object; it is left untouched.")

        return self._migrate(state)

    def mutate(self, fn: Callable[[dict], Any]) -> Any:
        """
        Read-modify-write under ONE exclusive lock: load, call fn(state) (which
        changes the dict in place), save, and return fn's result.

        This is the only safe way to change part of the state while another
        process may write: a separate load() then save() lets a concurrent
        writer's change be overwritten (AMS-M0 finding F05).
        """
        with _exclusive(self._path, self._lock_timeout_s, reentrant_read=False):
            state = self._load_locked()
            before = json.dumps(state, sort_keys=True, default=str)
            result = fn(state)
            if json.dumps(state, sort_keys=True, default=str) != before:   # nothing changed: nothing written
                self._save_locked(state)
            return result

    def save(self, state: dict) -> None:
        """
        Atomically write state to disk (tmp → rename), under the lock.

        Prefer mutate() for a change to part of the state; save() replaces the
        whole file with the dict given.

        Parameters
        ----------
        state : dict
            The full state dict to persist.
        """
        with _exclusive(self._path, self._lock_timeout_s, reentrant_read=False):
            self._save_locked(state)

    def _save_locked(self, state: dict) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_path = tempfile.mkstemp(dir=self._path.parent, suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, default=str)
            os.replace(tmp_path, self._path)
        except Exception:
            # Clean up tmp file on failure; re-raise so caller sees the error.
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    # ------------------------------------------------------------------
    # Migration — adds new keys to existing state files transparently
    # ------------------------------------------------------------------

    def _migrate(self, state: dict) -> dict:
        """
        Ensure all expected top-level keys exist, adding defaults for any
        that are missing. This allows zero-downtime upgrades when new keys
        are introduced (such as agent_messages).
        """
        defaults = _default_state()
        changed = False

        for key, default_value in defaults.items():
            if key not in state:
                logger.info("State migration: adding missing key '%s'.", key)
                state[key] = default_value
                changed = True

        # Nested migration: ensure sub-keys exist within existing sections
        for section in ("data_freshness",):
            section_defaults = defaults.get(section, {})
            for sub_key, sub_val in section_defaults.items():
                if sub_key not in state.get(section, {}):
                    state.setdefault(section, {})[sub_key] = sub_val
                    changed = True

        if changed:
            # Persist the migrated state immediately so the file stays current
            # (the caller holds the lock: load() and mutate() both do).
            try:
                self._save_locked(state)
                logger.info("State migration saved to %s.", self._path)
            except Exception as exc:
                logger.warning("State migration save failed: %s", exc)

        return state

    # ------------------------------------------------------------------
    # Convenience accessors (keep orchestrator / agent code clean)
    # ------------------------------------------------------------------

    def add_review_item(self, message: str) -> int:
        """
        Append a human-review item and return its index.

        These are the same review items surfaced by `run_agents.py --reviews`.
        """
        def _add(state: dict) -> int:
            items = state.setdefault("review_items", [])
            idx = len(items)
            items.append(
                {
                    "index": idx,
                    "message": message,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "resolved": False,
                }
            )
            return idx

        idx = self.mutate(_add)
        logger.warning("[!]  Pending review item added: %s", message)
        return idx

    def resolve_review_item(self, index: int) -> bool:
        """
        Mark review item at index as resolved.

        Returns True if found and resolved, False if index out of range.
        """
        def _resolve(state: dict) -> bool:
            for item in state.get("review_items", []):
                if item.get("index") == index:
                    item["resolved"] = True
                    return True
            return False

        found = self.mutate(_resolve)
        if found:
            logger.info("Review item [%d] resolved.", index)
        return found

    def unresolved_review_items(self) -> list[dict]:
        """Return all unresolved review items."""
        state = self.load()
        return [i for i in state.get("review_items", []) if not i.get("resolved")]

    def get_section(self, section: str) -> dict:
        """Return a top-level section of the state (e.g. 'training')."""
        return self.load().get(section, {})

    def update_section(self, section: str, updates: dict) -> None:
        """
        Merge updates into a top-level section and save.

        Parameters
        ----------
        section : str
            Top-level key in the state dict.
        updates : dict
            Keys/values to merge into state[section].
        """
        self.mutate(lambda state: state.setdefault(section, {}).update(updates))

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Return a human-readable one-line summary of the current state."""
        state = self.load()

        training_last = state.get("training", {}).get("last_run") or "never"
        interp_last = state.get("interpretability", {}).get("last_run") or "never"
        lit_last = state.get("literature", {}).get("last_run") or "never"
        unresolved = len(self.unresolved_review_items())

        # Message bus summary
        agent_msgs = state.get("agent_messages", {})
        total_unread = sum(
            1 for inbox in agent_msgs.values() for m in inbox if not m.get("read")
        )
        pending_approv = sum(
            1
            for inbox in agent_msgs.values()
            for m in inbox
            if m.get("requires_approval") and m.get("approved") is None
        )

        return (
            f"training={training_last[:10] if training_last != 'never' else 'never'} | "
            f"interpretability={interp_last[:10] if interp_last != 'never' else 'never'} | "
            f"literature={lit_last[:10] if lit_last != 'never' else 'never'} | "
            f"review_items_unresolved={unresolved} | "
            f"messages_unread={total_unread} | "
            f"messages_pending_approval={pending_approv}"
        )
