# DECISION 2026-12-02 -- issue #27 stays open as the source-monitor decision register (a dated correction)

Author: Monzia Moodie. Owner decision of 2026-12-02 on issue #27 (decision file SHA-256
`9480b75ae0c3dec7630782b7870a748f2a90981d6a9848d3f827ec1f6be89bd7`, 278 lines): option A. This record supersedes ONE
instruction of an earlier record; it changes no source, policy, deployment, feature or production input.

## The correction

`docs/measurements/DECISION_2026-12-01_gnomad-4.1.2-monitoring-baseline.md` ends (line 75):

> Issue #27 is closed only from an authenticated run whose reconciled review set is empty.

That instruction is **superseded**. The 2026-12-01 record stays exactly as issued: the approval record
`docs/approvals/APPROVAL_2026-12-01_gnomad-4.1.2.json` cites it as evidence by commit, Git blob and SHA-256, so editing it would
break that evidence.

**Why it was wrong (the owner's words, abridged).** The instruction checked the condition for resolving the findings and missed
the publisher's dependency on the issue staying open. The publish job finds its destination through
`c2_github.select_destination`, which requires exactly one OPEN issue labelled `source-monitor-alert` and that it be the pinned
#27 (id 5600463137, `configs/source_monitor_deployment.json`). Once #27 was closed, every later verification would refuse with
`destination.missing` before any POST.

**The rule now:**

- **Findings** are resolved through the verifier's decision.
- **The destination** is managed through the deployment configuration.

These are independent lifecycles. #27 stays open as the deployment-pinned decision register. A new permanent issue would be a
genuine channel migration: a new pin, a label cutover and verification on the new deployment. Closing #27 without a replacement
is rejected.

## What was done (owner-run block RT, record `GVC_issue27_register_20261202T041127Z.json`, SHA-256 `7be5c5f2...`)

At 2026-12-02T04:13:20Z, one request each:

- **#27's title** became "Source monitor -- verified decisions and publication history" (with an em dash).
- **#27's description** became a standing notice followed by the original incident text, unchanged. The notice carries:
  - the owner's standing-destination paragraph;
  - the set-ay outcome, with the source run, the verifier run and the comment;
  - the maintenance rules below;
  - a line marking the original "Close manually once the finding is resolved." as superseded.
- **The label's description** became "Reserved for the one source-monitor decision register, #27. Never put it on any other
  issue."

**Read back exactly:**

- the description, 2,546 bytes, SHA-256 `aac5acfc...`;
- #27 open and labelled, and the only open labelled issue;
- the label's name and colour unchanged;
- all 15 comments unchanged.

## Set ay's outcome

The verifier checked source run 46796999731, attempt 1, at merge `4f8030a9`.

- **The decision:** `current_clean`. The observation was complete, the claims reconciled and the review set empty.
- **The delivery:** verifier run 46797035982, attempt 1, delivered it as comment 7333120067, acknowledged, with `post_issued: true`.
- **What it clears:** the two findings, `newer release/4.1.2/` and `unsupported release/lr/`, for that observation.
- **What it does not clear:** a decision about one source run attests to that observation only. Issue #21 (constraint
  qualification of 4.1.2) and issue #22 (cohort-v2 adoption) stay open, and production stays on gnomAD v4.1.

## How a decision is read (owner decision, adopted)

**The classification.** Read it from `c2_protocol.event_kind` AFTER the receipt is verified, never from the comment's wording.
The sentence "No bound review items in this decision." can appear on an empty list without a clean conclusion.

**Three facts stay visible and separate:**

- whether the observation qualified;
- whether the decision carried review items;
- whether the delivery was acknowledged.

| Evidence | What a reader may conclude |
|---|---|
| `current_clean`, delivery acknowledged | Clean at the checker's evaluation time; publication confirmed |
| `historical_clean` | A historical observation qualified; consult the current obligation separately |
| review required, delivery acknowledged | A qualified review item was delivered |
| empty list, verification unavailable or failed | No clean conclusion; show the verification reason |
| a qualified decision, delivery failed or unknown | Keep the scientific result; raise a delivery incident through an independent channel |

## Maintenance rules (owner decision, adopted)

1. `source-monitor-alert` is reserved for the single register. A second open labelled issue makes delivery refuse with
   `destination.ambiguous`. Actionable follow-up goes in a linked issue with a different label.
2. Maintain the description; never edit or duplicate the verifier's acknowledgment comments. An edited acknowledgment refuses
   with `comments.modified_ack`; a duplicated one with `comments.duplicate_ack`. Put human notes in the description or in a
   separate comment, and keep the run and attempt when summarizing a decision.
3. Detect delivery failure through an independent path. An issue cannot report that it has become unavailable to its own
   publisher.

**Recovery.** If #27 is closed by accident, reopen the same issue and restore the label if needed. Then inspect the failed
attempt's journal and outcome. A manually dispatched verification is a preview; the next automatic publication and its
acknowledgment demonstrate restored delivery.

## Why the two findings disappeared (the replay record)

The replay record is `records/verification/source-monitor-transitions/REC-96b130258069485cae8896d7345753ed/` (typed owner
`repository_records/monitor_transition.py`, verified by `tests/unit/test_monitor_transition_record.py`). It preserves, once by
digest:

- the source report, the verdict and the delivery outcome archives;
- the published comment;
- the predecessor capture of 2026-11-30 (scheduled run 46505055316, main `764baeab`) and its published decision;
- both committed interpretation policies.

GitHub's record of the run is referenced by digest only, because it carries an e-mail address.

| Level of assurance | Status |
|---|---|
| Publication: the authenticated receipt renders to the acknowledged comment | established (byte for byte, under the renderer that published it) |
| Observation: each capture replays under the policy that governed it | established (complete and reconciled) |
| Scientific exposure: the product consumed, the connector policy, the cohorts | NOT established by this record (issues #21 and #22) |

**The captures of 2026-11-30 and 2026-12-02 are byte-identical listings.** Each has one capture, with the same request and the
same 346-byte response (SHA-256 `cd47ded8...`), so the data did not change. Both captures were replayed under the predecessor
policy (baseline 4.1.1, semantics `gnomad-release-listing-v1`), the successor policy (baseline 4.1.2, semantics
`gnomad-release-listing-v2`) and the two mixed cells:

| Baseline | Semantics | Review items (either capture) |
|---|---|---|
| 4.1.1 | v1 | `newer release/4.1.2/`, `unsupported release/lr/` |
| 4.1.1 | v2 | `newer release/4.1.2/` (`release/lr/` a known namespace) |
| 4.1.2 | v1 | `unsupported release/lr/` |
| 4.1.2 | v2 | none |

**Both disappearances are policy changes, and they are additive:**

- the baseline advance clears the 4.1.2 witness;
- the v2 namespace clears `release/lr/`.

No data change, capture failure or consumer change is involved. These are the acceptance rows of the 2026-12-01 ruling, executed
on the real captures. A policy-induced reduction in alerts is not a data correction and says nothing about model validity.
