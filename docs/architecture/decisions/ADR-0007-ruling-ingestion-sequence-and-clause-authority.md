# ADR-0007 -- Ruling ingestion sequence and clause authority

**Author: Monzia Moodie**
**Status:** accepted
**Date:** 2026-12-09
**Authority:** normative
**Domains:** meta, historical_repository_record
**Measured at commit:** 2b312325

---

## Context

Two accepted records answer one question differently: which rulings are in force.

ADR-0001 (section "Rolling-name evidence files") says the owner's ruling files form a sequence: "the most recent
file is the current ruling, and each earlier one is superseded rather than overwritten by accident".

ADR-0006, section 5, says decision succession happens clause by clause:
- a clause of an earlier ruling stays in force until a later text acts on that clause;
- a withdrawal is permanent unless an explicit reinstatement creates a new revision;
- superseding a decision document does not reverse the transitions it performed.

Read literally, the two cannot both decide authority. A ruling with twenty operative clauses may receive a successor
that changes one of them; the other nineteen do not become inactive because a newer file exists. Owner ruling 8be995f2
(received 2026-12-09, SHA-256 (Secure Hash Algorithm, 256-bit)
`8be995f2b012062b8b8c48dd8763b3b68300c5111576e597435fd1c5f0457fef`), decision CQ-02, settles the conflict in favour of
ADR-0006 and asks for this narrow successor. Neither record's historical reasoning is rewritten.

## Decision

### 1. What the rolling-name rule governs

ADR-0001's rolling-name rule governs **document ingestion and historical sequence**:
- the order in which ruling files were received;
- their original filenames and receipt dates;
- the manifest fields ADR-0001 lists (SHA-256, byte count, line-ending kind, final newline);
- their content identities.

It does **not** govern clause authority. A newer document never retires an earlier clause by being newer:

    SuccessorDocument(B, A)  does not imply  for every clause c of A: Superseded(c)

Which clauses are effective is decided by the clause-level succession of ADR-0006, section 5, alone. ADR-0001's
sentence "the most recent file is the current ruling, and each earlier one is superseded" is superseded by this
section. Everything else in ADR-0001 stands as accepted.

### 2. Relations a preservation manifest records

A manifest of preserved rulings keeps these relations apart (ruling 8be995f2, CQ-02):

| Relation | Meaning |
|---|---|
| received after | chronological sequence |
| references | cites another ruling |
| refines | narrows or develops a specified clause |
| supersedes | replaces a specified operative proposition |
| withdraws | removes a specified proposition from current authority |
| reinstates | explicitly restores an earlier withdrawn proposition through a new revision |

Each relation except "received after" and "references" names the clause it acts on. A `superseded_by` index is
**derived** from these relations and is never edited independently. ADR-0001's document-level `supersedes` /
`superseded_by` edges become "received after" edges.

### 3. Preservation of the owner's rulings

The owner's rulings are preserved as a `VERIFICATION_RESULT` record under the existing records ontology (ADR-0004):
`records/verification/decision-preservation/REC-<identity>/`, using the existing record identity, artifact-instance
and disposition types (ruling 8be995f2, CQ-05). The record verifies ingestion and preservation; it is not another
normative authority.

The owner decided on 2026-12-09 (evaluation cr, questions 1 and 2):
- **Restricted custody (option b).** A ruling whose bytes carry link-tracking parameters or links into its drafting
  environment is kept in restricted custody. The repository publishes three things:
  - its SHA-256;
  - its permitted manifest fields;
  - a separately identified public derivative without those parameters and links.

  The derivative is never represented as byte-identical historical evidence. Measured at admission on 2026-12-09:
  - ruling dda67483 carries 28 such parameters;
  - ruling 8be995f2 carries 14 such parameters and 5 drafting-environment links;
  - ruling e3f4c3ef carries 1 drafting-environment link.
- **Five rulings.** The preservation holds five rulings: e3f4c3ef, 975b371e, dda67483, b08e4996 and 8be995f2.

**Before any original byte enters Git:**
- **Privacy.** The privacy and disclosure admission runs before the original bytes enter Git, its object database
  included.
- **Line endings.** A preserved artifact path is exempted from line-ending normalisation by a narrow `.gitattributes`
  rule placed after the general text rules.
- **Three-way equality.** The preservation is accepted only when three representations are equal: the admitted
  SHA-256 equals the staged blob's, which equals a fresh checkout's. The admitted SHA-256 is pinned independently of
  the bytes being staged.

## Consequences

**Documents:**
- `docs/research/DECISION_PROJECTION.md` records relations with their basis (explicit or semantic) and derives
  effective state from them, as before; its manifest table gains ruling 8be995f2.
- ADR-0001 declares its partial supersession by this record, and nothing else in it changes.

**Deliveries:**
- The preservation is a separate bounded delivery. It implements section 3 and adds the acceptance tests of ruling
  8be995f2, section 12.5.
- Structural validation of the projection stays bounded to the items ruling 8be995f2 (CQ-07) lists:
  - identifier uniqueness;
  - valid relation endpoints;
  - explicit withdrawal and reinstatement;
  - independently pinned preservation identities;
  - acyclic capability dependencies;
  - refusal of unsupported authority promotion.

  No workflow orchestration is built around the portfolio.
