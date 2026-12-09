# ADR-0006 -- Research portfolio and decision succession

**Author: Monzia Moodie**
**Status:** accepted
**Date:** 2026-12-09
**Authority:** normative
**Domains:** scientific_policy, project_state
**Measured at commit:** bf7b3c2b

---

## Context

Between 2026-12-07 and 2026-12-08 the owner adopted four rulings that expand the project from one variant
classifier into a portfolio of research programs. Each ruling is named here by the eight-character prefix of the
attachment identifier under which it was received (the project's established name for it), and identified by the
SHA-256 (Secure Hash Algorithm, 256-bit) digest of its bytes. The prefix is not a digest. Section numbers restart in
each part of a ruling, so a citation names the part.

| Ruling | Received as | SHA-256 | Content |
|---|---|---|---|
| e3f4c3ef | `evaluation_of_CatBoost_uncertainty_for_gvc.txt` | `98c9b2510bf803134a21a81d394c61af404a3d77adc922681167e4bfa6558c20` | quantitative inference: Q-R01 to Q-R24, work packages Q0 to Q7, three execution tracks |
| 975b371e | `decision.txt` | `3a8b5ccbde543d52bc802d3e5dad4e592d722c81fde8a3e447bcdcaaec900bf6` | four parts: A (lines 1 to 1293) D1 to D18; B (1295 to 2260) amendments S01 to S24; C (2264 to 3126) gates G0 to G5 and X01 to X16; D (3134 to 3782) Thresholds I to III |
| dda67483 | `decision.txt` | `e3cf235b5ccab13d610428a039fe681edfb1b4af91559926b642394eb1338f8c` | two parts: part 1 (lines 1 to 1138, sections 1 to 37) P01 to P26; part 2 (1141 to 3743, sections 1 to 45) R01 to R40 |
| b08e4996 | `decision.txt` | `e4b3cbf260e0fb581f00453cc6266d9907fcacb1a12802040ef573fee15287ee` | two parts: part 1 (lines 1 to 1633, sections 1 to 40) CO-01 to CO-16; part 2 (1637 to 2480, sections 1 to 29) CO-17 to CO-23 |

Measured at `bf7b3c2b`: `docs/ROADMAP.md` mentions none of these decisions, programs or gates; the four rulings
use one short identifier for several unrelated things (section 4); and two gate systems (G0 to G5 and Thresholds I
to III) answer the same question. Ruling b08e4996 (part 1, sections 27 to 29) approves a documentation-only reconciliation
and sets its conditions. This record states the architecture of that reconciliation. It does not record the status
of any program, capability or study: ADR-0003 assigns present state to the roadmap and forbids a decision record to
own chronology, status or measurement results.

## Decision

### 1. The portfolio describes; it never authorizes

The research portfolio describes the capabilities the project intends to develop. The existing operational and
scientific authorities decide what has been established and what execution is permitted. A portfolio entry,
whatever it says, cannot authorize scientific fitting, declare a source admitted, certify an artifact or promote a
scientific claim (ruling b08e4996, part 1, section 27). The portfolio documents therefore declare
`authority: descriptive` in the sense of ADR-0001, which cannot settle a question in any domain.

The intended derivation is one-directional (ruling b08e4996, part 1, section 28):

```
adopted decisions
  -> effective clause projection
  -> capability requirements
  -> required evidence and dependencies
  -> verified implementation and qualification
  -> derived portfolio and roadmap status
```

A capability's status is recorded once, by the authority that owns it, and every other document points at that
record instead of copying it.

### 2. Locations

| Document | Authority | Owns |
|---|---|---|
| `docs/research/PORTFOLIO.md` | descriptive | programs, capabilities and their dependencies, the gates and their obligations, the quantitative work packages, the first asthma study's criteria |
| `docs/research/DECISION_PROJECTION.md` | descriptive | the decision documents and their manifest fields, every adopted decision with its contextual identity, class, succession relations and effective state |
| `docs/ROADMAP.md` | descriptive (current program state, ADR-0003) | which program and capability work is active, next or blocked, with pointers to the two documents above |
| this record | normative | the grammar, the succession model, the gate architecture and the boundary of the reconciliation |

Ruling b08e4996 (part 1, section 28) proposed `docs/decisions/` as a logical location and asked that existing structures be
extended where they exist. `docs/research/` exists; no new directory is created. The statistical inference policy
(`docs/standards/STATISTICAL_INFERENCE_POLICY.md`) remains the authority for statistical guarantees, and the claims
authority (`information_sources/claims.py`) for claim admission. Neither document above restates them.

### 3. Identifier grammar

A new portfolio object receives a typed identifier: entity type plus stable semantic identity (ruling dda67483,
part 1, section 4.1; ruling b08e4996, part 1, section 28.1).

| Prefix | Entity |
|---|---|
| `PRG-` | research program |
| `WP-` | work package |
| `CAP-` | scientific or engineering capability |
| `INST-` | statistical instrument |
| `QUESTION-` | scientific question |
| `HYP-` | scientific hypothesis |
| `EST-` | estimand |
| `GATE-` | portfolio expansion gate |
| `DEC-` | scientific decision |
| `CL-` | operative clause |
| `STUDY-` | scientific study |

Rules:

1. A bare prefix is invalid. The body is upper-case letters, digits and single hyphens.
2. An identifier never encodes qualification status, priority, completion, owner, current gate, expected date,
   implementation location or scientific validity (ruling dda67483, part 1, section 6). Those change; the identity does not.
3. A token is a portfolio identifier only if one of the two portfolio documents defines it. The grammar alone does not
   make a token an identifier. This matters because the repository already uses the `GATE-` text in other namespaces,
   measured at `bf7b3c2b` over every tracked file: `GATE-1` (48 occurrences: the 2026-08-08 work unit on AUROC
   (area under the receiver operating characteristic curve) thresholds) and defect identifiers such as
   `GATE-ORDER-1` and `CALIBRATION-ALIGNMENT-AUROC-GATE-1`. Of these, `GATE-1` and the portfolio gate `GATE-I` differ
   in one glyph; the alias table resolves both by context.
4. Existing namespaces are retained, not replaced: claim, evidence-record, defect, execution-anchor and delivery
   identities (ruling dda67483, part 1, section 4.1). The engineering hypotheses under `docs/hypotheses/` (`HYP_` with an
   underscore, frontmatter checked by `validate_docs.py`) are a separate namespace from scientific hypotheses (`HYP-`).
5. The grammar is not enforced retroactively against preserved historical identifiers (ruling b08e4996, part 1,
   section 28.1).

### 4. Contextual aliases

Historical identifiers are never renamed (ruling dda67483, part 1, section 5). A historical identifier is resolved by its
source context, never by its text alone:

```
resolve(source context, historical identifier) -> canonical reference
```

An unqualified identifier that has more than one meaning is refused. The collisions measured in the four rulings and
the repository include `C1` (the statistical policy's bounded-mean instrument; a structural causal-model work package
in ruling 975b371e, part D, section 10; a conditional-calibration stage in ruling 975b371e, part A, section 21.1), `D1` (ruling
65dacb69's D1 to D5; ruling 975b371e's D1 to D18), `R1` (refinement R1 of evaluation cm; package R1 of ruling
975b371e, part C, section 16; decision R01 of ruling dda67483), `E0` (the execution authorization of study
GVC-AM-NSR-TRANSFER-2612; package E0 of ruling 975b371e, part C, section 17), `M` (mechanistic and causal discovery in ruling
975b371e, part C; multimodal representation in its part D) and `G1` (gate G1 of ruling 975b371e, part C; the preflight
gate of `CLAUDE.md`, `Run_Preflight_Local.ps1`). The full table is in `docs/research/DECISION_PROJECTION.md` and `docs/research/PORTFOLIO.md`,
each alias with its basis: ruled (the owner's text maps it) or proposed (a semantic match the owner has not ruled).

A historical decision's canonical reference is its contextual identity, written `ruling:identifier` (for example
`dda67483:P10`). A new `DEC-<PROGRAM>-<NNNN>` number is minted only where an owner ruling assigns it, as ruling
dda67483 (part 1, section 5) did for `Q-R01` to `Q-R24` (`DEC-QUANTITATIVE-0001` to `-0024`). Decision series are mapped
after their texts are read, by class (new decision, refinement, replacement, clarification, implementation
requirement, mathematical qualification requirement), never mechanically (ruling dda67483, part 1, section 5).

### 5. Decision succession

Option (a) of evaluation co's question 1 is adopted (ruling b08e4996, CO-01, part 1, section 5): a withdrawn clause stays withdrawn; it
returns only through an explicit reinstatement, which creates a new revision. Superseding a decision document does not
reverse the transitions that document performed.

Three identities are kept apart (ruling b08e4996, part 1, section 5.1): the decision document (immutable; its content identity
is its SHA-256), the semantic clause (the enduring subject or obligation) and the clause revision (one version of its
operative proposition). Clause history is append-only:

```
INTRODUCE -> ACTIVE
ACTIVE -> REPLACE -> new active revision
ACTIVE -> WITHDRAW -> inactive -> explicit REINSTATE -> new revision
```

A transition names the clause head it expects (compare-and-set), so two decisions cannot both amend one earlier state.
A correction to a withdrawn proposition is a new proposition. Both `EffectivePolicy(t0)` and `EffectivePolicy(t1)` remain
answerable; old decisions are never edited in place (ruling b08e4996, part 1, sections 6 and 6.1).

Succession relations are scoped and typed (ruling dda67483, part 2, section 7): `supersedes`, `refines`, `restricts`,
`extends`, `withdraws`, `clarifies`, `conflicts_with`, `implements`. The effective state of a clause is derived from
these relations, never from the most recent date alone. In `docs/research/DECISION_PROJECTION.md` a relation is
recorded with its basis: explicit (a later text names the earlier clause) or semantic (the later text decides the
same subject without naming it).

### 6. One gate system

Thresholds I to III are the sole portfolio expansion framework, named `GATE-I`, `GATE-II` and `GATE-III` (ruling
dda67483, P03 and R07, and part 1, section 4.1; ruling b08e4996, CO-13). Gates G0 to G5 are retired as a system; none of their obligations is dropped
silently. Every G0 to G5 obligation carries two dispositions, because the two rulings that require one ask different
questions:

| Column | Vocabulary | Source |
|---|---|---|
| What happened to the obligation | Retained, Mapped, Strengthened, Superseded, Withdrawn | ruling b08e4996, part 1, section 29 |
| Which layer now owns it | gate, capability specification, claims authority, existing authority, none | ruling dda67483, part 1, section 8 (its Mapped, Capability-specific, Claim-specific and Redundant) |

A gate governs major expansion commitments only (ruling dda67483, part 2, section 9): preparatory research proceeds
where its own prerequisites hold; program activation needs the gate and the program's obligations; scientific or
operational release needs capability and claims qualification. No gate is a single global maturity score.

### 7. State dimensions and readiness

A capability has four independent state dimensions (ruling dda67483, part 2, section 8): development phase,
qualification state, operational availability and authorization. The program lifecycle of ruling 975b371e (part D,
section 14) is a development-phase vocabulary only. Readiness is derived, never asserted:

```
R(c, s, t) = Q(c, s, t) and A(c, s, t) and D(c, s, t) and P(c, s, t)
```

with Q applicable qualification, A operational availability, D dependency readiness and P permission under the
relevant authority (ruling dda67483, part 2, section 8.1).

### 8. Documentation-only boundary

This reconciliation introduces declarative definitions only: no runtime dispatch, no authorization behavior, no
statistical library, no new dependency and no validator (ruling b08e4996, part 1, section 29; ruling dda67483, part 1,
section 27, and part 2, section 33). An executable portfolio validator is a separately identified delivery. The roadmap's 120,000-byte bound is not
raised (ruling b08e4996, part 1, section 4).

## Consequences

- `docs/research/PORTFOLIO.md` and `docs/research/DECISION_PROJECTION.md` are created; the roadmap summarizes and
  points at them and states no gate or obligation of its own.
- Every later ruling that adds, refines or withdraws a portfolio decision is reflected in the projection as relations
  and an effective state, not by editing the earlier entry.
- ADR-0001's preservation manifest for the ruling sequence (its lines 152 to 165) remains unimplemented in the
  repository (ADR-0005). The projection records the manifest's fields for the four rulings above (original name,
  SHA-256, bytes, line-ending kind, final newline); the bytes themselves are preserved in the owner's archive, not in
  the repository.

## Rejected alternatives

| Alternative | Reason |
|---|---|
| A portfolio entry as a second operational authority | ruling b08e4996, part 1, section 27 |
| A new `docs/decisions/` directory | an existing structure (`docs/research/`) serves; ruling b08e4996, part 1, section 28 |
| Renaming historical identifiers globally | ruling dda67483, part 1, section 5; ruling b08e4996, part 1, section 28.1 |
| Deleting G0 to G5 without an obligation-level disposition | ruling b08e4996, part 1, section 29 |
| Minting a canonical number for every historical decision | ruling dda67483, part 1, section 5 |
| Raising the roadmap's size bound | ruling b08e4996, part 1, section 4 |
| A runtime portfolio validator in this delivery | ruling b08e4996, part 1, section 29 |
