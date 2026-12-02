"""The C2 delivery protocol (owner ruling 2026-09-29; integrated 2026-09-30).

Ported from the owner's reviewed reference tests (tests/test_protocol.py, 62 tests; every refusal PINS its exact reason code), with
ONE deliberate change -- test_future_clock's reason, per the adopted policy -- and EXACT timing-boundary tests added for the adopted
policy (-60 s and +900 s accepted, -61 s and +901 s refused with distinct reasons, the observed age recorded).

Author: Monzia Moodie
"""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import unittest

from genomic_variant_classifier.source_monitor import c2_protocol as c

NOW = datetime(2026, 9, 29, 12, 0, tzinfo=timezone.utc)
DEST = c.Destination(10, 200, 27)
BOT = 100
NEW = c.DispatchHistory(c.History.NO_PRIOR_DISPATCH, "authenticated-run-history:test")
PRIOR = c.DispatchHistory(c.History.PRIOR_DISPATCH, "previous-writer:test")


def fixture():
    return {
        "schema": "gvc.monitor-receipt", "schema_version": 1, "issuer_role": "checker",
        "subject": {"repository": "owner/project", "repository_id": 10,
                    "workflow_id": 20, "workflow_path": ".github/workflows/source_monitor.yml",
                    "run_id": 123, "run_number": 9, "attempt": 1, "commit": "a" * 40},
        "evidence": {"state": "complete", "artifact_id": 30,
                     "archive_sha256": "b" * 64, "report_sha256": "c" * 64},
        "checker": {"commit": "d" * 40, "code_manifest_sha256": "e" * 64,
                    "policy_sha256": "f" * 64},
        "evaluation": {"run_id": 456, "attempt": 1,
                       "started_at": "2026-09-29T11:58:00Z",
                       "finished_at": "2026-09-29T11:59:00Z"},
        "decision": {"status": "completed", "verified": True,
                     "flags": {name: True for name in c.FLAGS},
                     "reviews": [{"target": "gnomad-public-releases", "kind": "newer",
                                  "raw_prefix": "release/4.1.2/"}], "reasons": []},
        "diagnostics": [],
    }


def bindings(p):
    return c.Bindings(deepcopy(p["subject"]), deepcopy(p["checker"]),
                      p["evaluation"]["run_id"], p["evaluation"]["attempt"])


class FakeChannel:
    def __init__(self, rows=(), fault=None, page_size=2):
        self.rows = list(rows)
        self.fault = fault
        self.page_size = page_size
        self.posts = 0
        self.reads = 0
        self.delayed = None

    def page(self, cursor):
        self.reads += 1
        if self.fault == "read":
            raise OSError("GET failed")
        i = 0 if cursor is None else int(cursor)
        end = i + self.page_size
        return c.Page(tuple(self.rows[i:end]), str(end) if end < len(self.rows) else None)

    def create_once(self, body, *, before_send):
        row = c.Comment(max([x.id for x in self.rows] + [0]) + 1, DEST.issue_id, BOT, body)   # the prepared request
        before_send()                     # the final freshness gate (owner ruling 2026-10-01); raises -> nothing sent
        self.posts += 1                   # counted only AFTER the gate: a transport invocation
        if self.fault == "drop_before_commit":
            raise TimeoutError("not committed in this test; caller cannot know")
        if self.fault == "delayed_visibility":
            self.delayed = row
            raise TimeoutError("may commit later")
        self.rows.append(row)
        if self.fault == "drop_after_commit":
            raise TimeoutError("response lost after commit")
        if self.fault == "bad_response":
            return c.Comment(row.id, 999, BOT, body)
        return row

    def reveal(self):
        if self.delayed:
            self.rows.append(self.delayed)
            self.delayed = None


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.p = fixture()

    def refusal(self, code, fn, *args, **kwargs):
        with self.assertRaises(c.Refusal) as raised:
            fn(*args, **kwargs)
        self.assertEqual(raised.exception.code, code)

    def send(self, channel, history=NEW, **kwargs):
        at = kwargs.pop("now", NOW)
        return c.deliver(channel, self.p, DEST, author_id=BOT, history=history, clock=lambda: at, **kwargs)

    def test_roundtrip(self):
        self.assertEqual(c.open_receipt(c.seal(self.p), bindings(self.p), NOW), self.p)

    def test_boolean_version(self):
        self.p["schema_version"] = True
        self.refusal("receipt.version", c.seal, self.p)

    def test_boolean_run_id(self):
        self.p["subject"]["run_id"] = True
        self.refusal("subject.integer", c.seal, self.p)

    def test_integer_flag(self):
        self.p["decision"]["flags"]["review_required"] = 1
        self.refusal("flags.type", c.seal, self.p)

    def test_duplicate_json_key(self):
        self.refusal("json.duplicate_key", c.strict_load, b'{"x":1,"x":2}')

    def test_nan(self):
        self.refusal("json.non_integer_number", c.strict_load, b'{"x":NaN}')

    def test_float(self):
        self.refusal("json.non_integer_number", c.strict_load, b'{"x":1.0}')

    def test_bom(self):
        self.refusal("json.bom", c.strict_load, b"\xef\xbb\xbf{}")

    def test_unknown_fields(self):
        self.p["extra"] = 1
        self.refusal("receipt.fields", c.seal, self.p)

    def test_oversize(self):
        self.refusal("receipt.size", c.strict_load, b" " * (c.LIMIT + 1))

    def test_checksum_changed(self):
        d = json.loads(c.seal(self.p))
        d["payload"]["diagnostics"] = ["changed"]
        self.refusal("receipt.checksum", c.open_receipt, c.canonical(d), bindings(self.p), NOW)

    def test_recomputed_checksum_cannot_change_subject_binding(self):
        expected = bindings(self.p)
        self.p["subject"]["attempt"] = 2
        self.refusal("binding.subject", c.open_receipt, c.seal(self.p), expected, NOW)

    def test_recomputed_checksum_cannot_change_checker(self):
        expected = bindings(self.p)
        self.p["checker"]["commit"] = "0" * 40
        self.refusal("binding.checker", c.open_receipt, c.seal(self.p), expected, NOW)

    def test_other_evaluation_run(self):
        expected = bindings(self.p)
        self.p["evaluation"]["run_id"] += 1
        self.refusal("binding.evaluation", c.open_receipt, c.seal(self.p), expected, NOW)

    def test_future_clock(self):
        # Owner policy 2026-09-30: the reference's "time.future" (5 min) became "receipt.future_timestamp" (60 s).
        self.refusal("receipt.future_timestamp", c.open_receipt, c.seal(self.p), bindings(self.p),
                     NOW - timedelta(hours=1))

    def test_reverse_evaluation_times(self):
        self.p["evaluation"]["started_at"] = "2026-09-29T12:00:00Z"
        self.refusal("time.reversed", c.seal, self.p)

    def test_verified_derived_from_four_flags(self):
        self.p["decision"]["flags"]["observation_complete"] = False
        self.refusal("flags.verified", c.seal, self.p)

    def test_unbound_review_refused(self):
        self.p["decision"]["flags"]["execution_authenticated"] = False
        self.p["decision"]["verified"] = False
        self.refusal("review.unbound", c.seal, self.p)

    def test_current_cannot_be_true_when_not_verified(self):
        self.p["decision"]["flags"]["observation_complete"] = False
        self.p["decision"]["verified"] = False
        self.refusal("flags.current", c.seal, self.p)

    def test_unavailable_is_not_all_false(self):
        self.p["decision"] = {"status": "unavailable", "verified": None, "flags": None,
                              "reviews": [], "reasons": [{"code": "checker.unavailable", "target": ""}]}
        self.assertEqual(c.event_kind(c.open_receipt(c.seal(self.p), bindings(self.p), NOW)),
                         "verification_unavailable")

    def test_unavailable_must_have_reason(self):
        self.p["decision"] = {"status": "unavailable", "verified": None, "flags": None,
                              "reviews": [], "reasons": []}
        self.refusal("decision.unavailable_reason", c.seal, self.p)

    def test_coordinator_cannot_claim_a_verification(self):
        self.p["issuer_role"] = "coordinator"
        self.refusal("decision.coordinator_cannot_verify", c.seal, self.p)

    def test_coordinator_fallback_is_distinct_and_bound(self):
        self.p["issuer_role"] = "coordinator"
        self.p["decision"] = {"status": "unavailable", "verified": None, "flags": None,
                              "reviews": [], "reasons": [{"code": "checker.unavailable", "target": ""}]}
        expected = c.Bindings(deepcopy(self.p["subject"]), deepcopy(self.p["checker"]),
                             456, 1, "coordinator")
        self.assertEqual(c.open_receipt(c.seal(self.p), expected, NOW), self.p)
        self.refusal("binding.issuer", c.open_receipt, c.seal(self.p), bindings(self.p), NOW)

    def test_receipt_changes_but_decision_does_not(self):
        old_receipt, old_decision = c.seal(self.p), c.decision_id(self.p)
        self.p["evaluation"]["finished_at"] = "2026-09-29T12:00:00Z"
        self.p["evaluation"]["run_id"] += 1
        self.p["diagnostics"] = ["age is now two minutes"]
        self.assertNotEqual(c.seal(self.p), old_receipt)
        self.assertEqual(c.decision_id(self.p), old_decision)

    def test_report_digest_is_in_decision(self):
        key = c.decision_id(self.p)
        self.p["evidence"]["report_sha256"] = "0" * 64
        self.assertNotEqual(key, c.decision_id(self.p))

    def test_archive_digest_is_distinct_and_bound(self):
        key = c.decision_id(self.p)
        self.p["evidence"]["archive_sha256"] = "1" * 64
        self.assertNotEqual(key, c.decision_id(self.p))

    def test_source_attempt_changes_decision(self):
        key = c.decision_id(self.p)
        self.p["subject"]["attempt"] += 1
        self.assertNotEqual(key, c.decision_id(self.p))

    def test_policy_changes_decision(self):
        key = c.decision_id(self.p)
        self.p["checker"]["policy_sha256"] = "0" * 64
        self.assertNotEqual(key, c.decision_id(self.p))

    def test_reason_code_changes_decision(self):
        key = c.decision_id(self.p)
        self.p["decision"]["reasons"] = [{"code": "claims.disagree", "target": "x"}]
        self.assertNotEqual(key, c.decision_id(self.p))

    def test_review_order_irrelevant_multiplicity_significant(self):
        r = self.p["decision"]["reviews"]
        r.append({"target": "x", "kind": "unsupported", "raw_prefix": "release/latest/"})
        key = c.decision_id(self.p)
        r.reverse()
        self.assertEqual(key, c.decision_id(self.p))
        r.append(deepcopy(r[0]))
        self.assertNotEqual(key, c.decision_id(self.p))

    def test_destination_missing(self):
        self.refusal("destination.missing", c.select_destination, [], DEST)

    def test_destination_ambiguous(self):
        self.refusal("destination.ambiguous", c.select_destination, [{}, {}], DEST)

    def test_destination_swapped(self):
        self.refusal("destination.changed", c.select_destination,
                     [{"repository_id": 10, "id": 201, "number": 27}], DEST)

    def test_destination_matches(self):
        self.assertEqual(c.select_destination(
            [{"repository_id": 10, "id": 200, "number": 27}], DEST), DEST)

    def test_first_post_and_repeat(self):
        channel = FakeChannel()
        self.assertEqual(self.send(channel).reason, "created")
        self.assertEqual(self.send(channel, PRIOR).reason, "matching_comment")
        self.assertEqual(channel.posts, 1)

    def test_dedup_later_receipt_with_same_decision(self):
        channel = FakeChannel()
        self.send(channel)
        self.p["evaluation"]["finished_at"] = "2026-09-29T12:00:00Z"
        self.p["diagnostics"] = ["changed prose"]
        self.assertEqual(self.send(channel, PRIOR).action, "acknowledged")
        self.assertEqual(channel.posts, 1)

    def test_lost_response_after_commit_reconciles(self):
        channel = FakeChannel(fault="drop_after_commit")
        self.assertEqual(self.send(channel).reason, "reconciled_after_post_error")
        self.assertEqual(channel.posts, 1)

    def test_lost_response_before_commit_stays_unknown(self):
        channel = FakeChannel(fault="drop_before_commit")
        self.assertEqual(self.send(channel).reason, "post_outcome_unknown")
        self.assertEqual(self.send(channel, PRIOR).reason, "prior_dispatch_unresolved")
        self.assertEqual(channel.posts, 1)

    def test_delayed_visibility_across_restart(self):
        channel = FakeChannel(fault="delayed_visibility")
        self.assertEqual(self.send(channel).action, "unknown")
        self.assertEqual(self.send(channel, PRIOR).action, "unknown")
        channel.reveal()
        self.assertEqual(self.send(channel, PRIOR).action, "acknowledged")
        self.assertEqual(channel.posts, 1)

    def test_unknown_history_never_posts(self):
        channel = FakeChannel()
        hist = c.DispatchHistory(c.History.UNKNOWN, "history-unavailable:test")
        self.assertEqual(self.send(channel, hist).action, "unknown")
        self.assertEqual(channel.posts, 0)

    def test_deleted_ack_does_not_authorize_repost(self):
        channel = FakeChannel()
        self.send(channel)
        channel.rows.clear()
        self.assertEqual(self.send(channel, PRIOR).action, "unknown")
        self.assertEqual(channel.posts, 1)

    def test_wrong_create_response_reconciles_actual_comment(self):
        channel = FakeChannel(fault="bad_response")
        self.assertEqual(self.send(channel).reason, "reconciled_after_post_error")
        self.assertEqual(channel.posts, 1)

    def test_later_page_ack(self):
        channel = FakeChannel([c.Comment(1, 200, 999, "unrelated"),
                               c.Comment(2, 200, 999, "unrelated"),
                               c.Comment(3, 200, BOT, c.render_comment(self.p, DEST))])
        self.assertEqual(self.send(channel).comment_id, 3)
        self.assertEqual(channel.reads, 2)
        self.assertEqual(channel.posts, 0)

    def test_forged_marker_cannot_suppress_delivery(self):
        channel = FakeChannel([c.Comment(1, 200, 999, c.render_comment(self.p, DEST))])
        self.assertEqual(self.send(channel).reason, "created")

    def test_modified_bot_ack_blocks(self):
        channel = FakeChannel([c.Comment(1, 200, BOT, c.render_comment(self.p, DEST) + "edited")])
        self.assertEqual(self.send(channel).reason, "comments.modified_ack")
        self.assertEqual(channel.posts, 0)

    def test_two_existing_acknowledgements_block(self):
        body = c.render_comment(self.p, DEST)
        channel = FakeChannel([c.Comment(1, 200, BOT, body), c.Comment(2, 200, BOT, body)])
        self.assertEqual(self.send(channel).reason, "comments.duplicate_ack")
        self.assertEqual(channel.posts, 0)

    def test_read_failure_is_not_absence(self):
        channel = FakeChannel(fault="read")
        self.assertEqual(self.send(channel).reason, "comments.read_failed")
        self.assertEqual(channel.posts, 0)

    def test_legacy_run_link_not_an_ack(self):
        channel = FakeChannel([c.Comment(1, 200, BOT, "https://github.com/owner/project/actions/runs/123")])
        self.assertEqual(self.send(channel).reason, "created")

    def test_simulation_cannot_post(self):
        channel = FakeChannel()
        self.assertEqual(self.send(channel, simulation=True).reason, "simulation")
        self.assertEqual((channel.posts, channel.reads), (0, 0))

    def test_manual_cannot_post(self):
        channel = FakeChannel()
        self.assertEqual(self.send(channel, automatic=False).reason, "manual_verification")
        self.assertEqual(channel.posts, 0)

    def test_cancelled_no_mutation(self):
        channel = FakeChannel()
        self.assertEqual(self.send(channel, cancelled=True).reason, "cancelled")
        self.assertEqual(channel.posts, 0)

    def test_partial_observation_keeps_real_review(self):
        self.p["decision"]["flags"]["observation_complete"] = False
        self.p["decision"]["flags"][c.FLAGS[-1]] = False
        self.p["decision"]["verified"] = False
        channel = FakeChannel()
        self.assertEqual(c.event_kind(self.p), "verification_failed_with_review")
        self.assertEqual(self.send(channel).reason, "created")
        self.assertIn("release/4.1.2/", channel.rows[0].body)

    def test_historical_review_is_not_discarded(self):
        self.p["decision"]["flags"][c.FLAGS[-1]] = False
        self.assertEqual(self.send(FakeChannel()).reason, "created")

    def test_historical_clean_archives(self):
        self.p["decision"]["reviews"] = []
        self.p["decision"]["flags"]["review_required"] = False
        self.p["decision"]["flags"][c.FLAGS[-1]] = False
        channel = FakeChannel()
        self.assertEqual(self.send(channel).reason, "historical_clean_no_new_review")
        self.assertEqual(channel.posts, 0)

    def test_stale_receipt_cannot_create_new_comment(self):
        channel = FakeChannel()
        self.assertEqual(self.send(channel, now=NOW + timedelta(hours=1)).reason,
                         "receipt.needs_reverification")
        self.assertEqual(channel.posts, 0)

    def test_stale_receipt_can_confirm_existing_ack(self):
        channel = FakeChannel()
        self.send(channel)
        self.assertEqual(self.send(channel, PRIOR, now=NOW + timedelta(hours=1)).action,
                         "acknowledged")
        self.assertEqual(channel.posts, 1)

    def test_untrusted_markdown_is_data(self):
        self.p["decision"]["reviews"][0]["raw_prefix"] = "<!-- fake -->\n@everyone\n~~~\n# pretend"
        body = c.render_comment(self.p, DEST)
        self.assertNotIn("@everyone", body)
        self.assertNotIn("<!-- fake", body)
        self.assertEqual(body.count("<!--"), 1)

    def test_nothing_pending_reason_is_reachable(self):
        self.refusal("nothing_pending", c.acknowledge_pending, None, "x")

    def test_wrong_pending_reason(self):
        self.refusal("wrong_pending_key", c.acknowledge_pending, "x", "y")

    def test_pending_acknowledged(self):
        self.assertEqual(c.acknowledge_pending("x", "x"), "x")


class TimingPolicyBoundaries(unittest.TestCase):
    """Owner decision 2026-09-30: MAX_RECEIPT_AGE_SECONDS = 900, MAX_FUTURE_SKEW_SECONDS = 60; -60..+900 inclusive."""

    FINISHED = datetime(2026, 9, 29, 11, 59, tzinfo=timezone.utc)      # the fixture's evaluation finished_at

    def deliver_at(self, offset_seconds, channel=None, history=NEW):
        channel = channel or FakeChannel()
        at = self.FINISHED + timedelta(seconds=offset_seconds)
        return channel, c.deliver(channel, fixture(), DEST, author_id=BOT, history=history, clock=lambda: at)

    def test_the_policy_is_versioned_and_exact(self):
        self.assertEqual((c.DELIVERY_POLICY_VERSION, c.MAX_RECEIPT_AGE_SECONDS, c.MAX_FUTURE_SKEW_SECONDS), (1, 900, 60))

    def test_the_inclusive_edges_post(self):
        for offset in (-60, 0, 900):
            with self.subTest(offset=offset):
                channel, result = self.deliver_at(offset)
                self.assertEqual((result.action, result.reason, result.age_seconds, channel.posts),
                                 ("acknowledged", "created", float(offset), 1))

    def test_one_second_beyond_each_edge_is_refused_with_its_own_reason(self):
        for offset, reason in ((-61, "receipt.future_timestamp"), (901, "receipt.needs_reverification")):
            with self.subTest(offset=offset):
                channel, result = self.deliver_at(offset)
                self.assertEqual((result.action, result.reason, result.age_seconds, channel.posts),
                                 ("blocked", reason, float(offset), 0))

    def test_the_allowance_does_not_extend_the_stale_limit(self):
        channel, result = self.deliver_at(960)
        self.assertEqual((result.reason, channel.posts), ("receipt.needs_reverification", 0))

    def test_admission_allows_60_seconds_ahead_and_refuses_61(self):
        p = fixture()
        self.assertEqual(c.open_receipt(c.seal(p), bindings(p), self.FINISHED - timedelta(seconds=60)), p)
        with self.assertRaises(c.Refusal) as raised:
            c.open_receipt(c.seal(p), bindings(p), self.FINISHED - timedelta(seconds=61))
        self.assertEqual(raised.exception.code, "receipt.future_timestamp")

    def test_an_expired_receipt_still_confirms_an_existing_acknowledgement(self):
        channel, first = self.deliver_at(0)
        _, later = self.deliver_at(901, channel=channel, history=PRIOR)
        self.assertEqual((first.reason, later.action, later.reason, channel.posts), ("created", "acknowledged", "matching_comment", 1))



class PostBoundaryGate(unittest.TestCase):
    """Owner ruling 2026-10-01: freshness is enforced IMMEDIATELY before the client initiates the POST; a local refusal is
    a DEFINITE no-attempt; post_issued is recorded only once the gate passed."""

    FINISHED = datetime(2026, 9, 29, 11, 59, tzinfo=timezone.utc)

    def test_the_clock_advancing_from_899_to_901_during_comment_reads_refuses_with_zero_transport_calls(self):
        clock = {"age": 899}

        class Advancing(FakeChannel):
            def page(self, cursor):
                clock["age"] += 1                            # each comment page read takes one second
                return FakeChannel.page(self, cursor)
        rows = [c.Comment(i, DEST.issue_id, 7, "unrelated") for i in range(1, 5)]     # 4 rows, page size 2 -> 2 reads
        channel, attempt = Advancing(rows), {}
        result = c.deliver(channel, fixture(), DEST, author_id=BOT, history=NEW, attempt=attempt,
                           clock=lambda: self.FINISHED + timedelta(seconds=clock["age"]))
        self.assertEqual((result.action, result.reason, result.age_seconds, channel.reads, channel.posts, attempt["post_issued"]),
                         ("blocked", "receipt.needs_reverification", 901.0, 2, 0, False))

    def test_a_gate_refusal_is_a_definite_no_attempt_never_unknown(self):
        channel, attempt = FakeChannel(), {}
        result = c.deliver(channel, fixture(), DEST, author_id=BOT, history=NEW, attempt=attempt,
                           clock=lambda: self.FINISHED + timedelta(seconds=-61))
        self.assertEqual((result.action, result.reason, channel.posts, attempt["post_issued"]),
                         ("blocked", "receipt.future_timestamp", 0, False))

    def test_a_timeout_after_the_gate_is_uncertain_and_recorded_as_issued(self):
        channel, attempt = FakeChannel(fault="drop_before_commit"), {}
        result = c.deliver(channel, fixture(), DEST, author_id=BOT, history=NEW, attempt=attempt, clock=lambda: self.FINISHED)
        self.assertEqual((result.action, result.reason, channel.posts, attempt["post_issued"], attempt["age_seconds"]),
                         ("unknown", "post_outcome_unknown", 1, True, 0.0))

    def test_a_failure_before_the_gate_is_a_definite_no_attempt(self):
        class FailsPreparing(FakeChannel):
            def create_once(self, body, *, before_send):
                raise ValueError("request preparation failed")          # before the gate: nothing was sent
        channel, attempt = FailsPreparing(), {}
        result = c.deliver(channel, fixture(), DEST, author_id=BOT, history=NEW, attempt=attempt, clock=lambda: self.FINISHED)
        self.assertEqual((result.action, result.reason, attempt["post_issued"]), ("blocked", "post.not_attempted", False))

    def test_a_channel_that_bypasses_the_gate_is_refused_and_recorded_as_issued(self):
        class Ungated(FakeChannel):
            def create_once(self, body, *, before_send):
                self.posts += 1
                return c.Comment(1, DEST.issue_id, BOT, body)             # posted WITHOUT calling before_send
        channel, attempt = Ungated(), {}
        with self.assertRaises(c.Refusal) as raised:
            c.deliver(channel, fixture(), DEST, author_id=BOT, history=NEW, attempt=attempt, clock=lambda: self.FINISHED)
        self.assertEqual((raised.exception.code, attempt["post_issued"]), ("post.gate_bypassed", True))


class OneNormalizedDecisionRendersEverything(unittest.TestCase):
    """Owner decision 2026-12-02 (C2 maintenance): the visible review list and the detailed JSON are rendered from the SAME
    normalized decision, and a reader takes the classification from event_kind after receipt verification -- an empty review
    list alone never reads as clean."""

    def _two_reviews(self):
        p = fixture()
        p["decision"]["reviews"] = [
            {"target": "gnomad-public-releases", "kind": "newer", "raw_prefix": "release/4.2/"},
            {"target": "gnomad-public-releases", "kind": "unsupported", "raw_prefix": "release/example/"},
        ]
        return p

    @staticmethod
    def _visible_and_detailed(body):
        lines = body.split("\n")
        start, end = lines.index("**Review items**"), lines.index("<details><summary>Full decision and provenance</summary>")
        visible = [json.loads(x[4:]) for x in lines[start + 1:end] if x.startswith("    ")]
        a, b = end, lines.index("</details>")
        detailed = json.loads("\n".join(x[4:] for x in lines[a + 1:b] if x))
        return visible, detailed["decision"]["reviews"]

    def test_review_permutations_render_identical_bytes_and_recover_one_acknowledgement(self):
        first = self._two_reviews()
        second = deepcopy(first)
        second["decision"]["reviews"].reverse()
        self.assertEqual(c.decision_id(first), c.decision_id(second))
        self.assertEqual(c.delivery_id(first, DEST), c.delivery_id(second, DEST))
        published = c.render_comment(first, DEST)
        self.assertEqual(published, c.render_comment(second, DEST))     # the reproduced defect: these bodies differed
        comment = c.Comment(100, DEST.issue_id, BOT, published)

        class RecordedPage:
            def page(self, cursor):
                assert cursor is None
                return c.Page((comment,), None)
        self.assertEqual(c.find_ack(RecordedPage(), second, DEST, BOT), comment)   # not comments.modified_ack

    def test_visible_order_equals_detailed_order_across_targets(self):
        # The checker's order is (target, kind, raw_prefix); canonical order is kind-first. With two targets they differ
        # (measured 2026-12-02); the visible list must follow the detailed, normalized order.
        p = fixture()
        p["decision"]["reviews"] = [
            {"target": "alpha", "kind": "newer", "raw_prefix": "release/9/"},
            {"target": "alpha", "kind": "unsupported", "raw_prefix": "release/x/"},
            {"target": "zeta", "kind": "newer", "raw_prefix": "release/2/"},
        ]
        visible, detailed = self._visible_and_detailed(c.render_comment(p, DEST))
        self.assertEqual(visible, detailed)
        self.assertEqual(detailed, sorted(p["decision"]["reviews"], key=c.canonical))
        self.assertNotEqual(visible, p["decision"]["reviews"])            # the input (checker) order is NOT what is shown

    def test_review_multiplicity_survives_rendering(self):
        p = self._two_reviews()
        p["decision"]["reviews"].append(dict(p["decision"]["reviews"][0]))
        visible, detailed = self._visible_and_detailed(c.render_comment(p, DEST))
        self.assertEqual(len(visible), 3)
        self.assertEqual(visible, detailed)

    def test_unavailable_decision_with_zero_reviews_never_reads_clean(self):
        for issuer in ("checker", "coordinator"):
            p = fixture()
            p["issuer_role"] = issuer
            p["evidence"] = {"state": "unavailable", "artifact_id": None, "archive_sha256": None, "report_sha256": None}
            p["decision"] = {"status": "unavailable", "verified": None, "flags": None, "reviews": [],
                             "reasons": [{"code": "checker.unavailable", "target": ""}]}
            self.assertEqual(c.event_kind(p), "verification_unavailable")
            body = c.render_comment(p, DEST)
            self.assertNotIn("No bound review items in this decision.", body)
            self.assertIn("Classification: `verification_unavailable` -- the checker's decision is unavailable; "
                          "no clean conclusion is issued.", body)
            self.assertIn("No review items, and no clean conclusion:", body)

    def test_failed_verification_without_reviews_never_reads_clean(self):
        p = fixture()
        p["decision"]["flags"] = dict(p["decision"]["flags"], observation_complete=False, review_required=False,
                                      current_monitoring_obligation_satisfied=False)
        p["decision"]["verified"], p["decision"]["reviews"] = False, []
        self.assertEqual(c.event_kind(p), "verification_failed")
        body = c.render_comment(p, DEST)
        self.assertNotIn("No bound review items in this decision.", body)
        self.assertIn("Classification: `verification_failed`", body)

    def test_a_current_clean_decision_reads_clean_and_says_why(self):
        p = fixture()
        p["decision"]["flags"] = dict(p["decision"]["flags"], review_required=False)
        p["decision"]["reviews"] = []
        self.assertEqual(c.event_kind(p), "current_clean")
        body = c.render_comment(p, DEST)
        self.assertIn("Classification: `current_clean` -- verified, no review items, and the monitoring obligation was "
                      "current when verified.", body)
        self.assertIn("**Review items**\n\nNo bound review items in this decision.\n\n", body)

    def test_every_classification_has_its_text(self):
        self.assertEqual(set(c.CLASSIFICATION_TEXT), {"current_clean", "historical_clean", "review_required",
                                                      "verification_failed", "verification_failed_with_review",
                                                      "verification_unavailable"})

    def test_the_current_renderer_differs_from_the_published_v1_only_by_the_classification(self):
        """The exact delta from the renderer that published every comment up to 2026-12-02 (tests/unit/_c2_render_v1.py):
        one Classification line, and -- for an empty list WITHOUT a clean conclusion -- the empty-list sentence. Everything
        else, including the visible list for canonical input and the identity marker, is byte-identical."""
        from tests.unit._c2_render_v1 import render_comment_v1
        unavailable = {"status": "unavailable", "verified": None, "flags": None, "reviews": [],
                       "reasons": [{"code": "checker.unavailable", "target": ""}]}
        flags = {name: True for name in c.FLAGS}
        cases = {
            "review_required": self._two_reviews()["decision"],
            "current_clean": {"status": "completed", "verified": True, "flags": dict(flags, review_required=False),
                              "reviews": [], "reasons": []},
            "historical_clean": {"status": "completed", "verified": True, "reviews": [], "reasons": [],
                                 "flags": dict(flags, review_required=False, current_monitoring_obligation_satisfied=False)},
            "verification_failed": {"status": "completed", "verified": False, "reviews": [], "reasons": [],
                                    "flags": dict(flags, claims_reconciled=False, review_required=False,
                                                  current_monitoring_obligation_satisfied=False)},
            "verification_failed_with_review": {"status": "completed", "verified": False, "reasons": [],
                                                "reviews": self._two_reviews()["decision"]["reviews"],
                                                "flags": dict(flags, claims_reconciled=False,
                                                              current_monitoring_obligation_satisfied=False)},
            "verification_unavailable": unavailable,
        }
        self.assertEqual(set(cases), set(c.CLASSIFICATION_TEXT))
        for kind, decision in cases.items():
            p = fixture()
            p["decision"] = deepcopy(decision)
            if kind == "verification_unavailable":
                p["evidence"] = {"state": "unavailable", "artifact_id": None, "archive_sha256": None, "report_sha256": None}
            self.assertEqual(c.event_kind(p), kind)
            current = c.render_comment(p, DEST)
            line = "Classification: `{}` -- {}\n\n".format(kind, c.CLASSIFICATION_TEXT[kind])
            self.assertEqual(current.count(line), 1, kind)
            stripped = current.replace(line, "", 1)
            if not p["decision"]["reviews"] and kind not in ("current_clean", "historical_clean"):
                stripped = stripped.replace("No review items, and no clean conclusion: " + c.CLASSIFICATION_TEXT[kind],
                                            "No bound review items in this decision.", 1)
            self.assertEqual(stripped, render_comment_v1(p, DEST), kind)
