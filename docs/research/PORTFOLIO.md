# Research portfolio

**Author: Monzia Moodie**
**Authority:** descriptive
**Domains:** project_state
**Date:** 2026-12-09
**Measured at commit:** 2b312325
**Governed by:** `docs/architecture/decisions/ADR-0006-research-portfolio-and-decision-succession.md`

This document describes the research programs, capabilities, gates and studies the project intends to develop. It
is descriptive in the sense of ADR-0001: it cannot authorize scientific fitting, declare a source admitted, certify an
artifact or promote a scientific claim (ruling b08e4996, part 1, section 27). It records no present state of its own.
Where a capability's state is recorded, the "State recorded at" column names that record; where none exists, it says
so. Present program state is owned by `docs/ROADMAP.md` (ADR-0003).

Sources are cited as `ruling, part, section` (ADR-0006, Context, names the first four rulings, their parts and their
digests; ADR-0007 names ruling 8be995f2, whose two parts hold CQ-01 to CQ-09 and CQ-10 to CQ-17). Text quoted from a ruling is transliterated to ASCII (an en dash as "to", the Greek capital delta as
"Delta"). Abbreviations: AUROC, area under the receiver operating characteristic curve; FDR, false discovery rate;
FDP, false discovery proportion; HCP, hierarchical conformal prediction; PSI, percent spliced in; WIS, weighted
interval score.

## 1. Programs

The ten programs of ruling dda67483 (part 2, section 35). These are program identities, not ten implementation
commitments; a capability is activated by its own dependencies and resources.

| Program | Purpose (part 2, section 35) | Adopted present activity | Formal activation |
|---|---|---|---|
| `PRG-FOUNDATIONS` | Scientific integrity, identity, evidence and execution | Active critical path (part 1, section 31) | active |
| `PRG-VARIANT` | Variant interpretation and disease attribution | Active under current restrictions (part 1, section 31) | active |
| `PRG-QUANTITATIVE` | Molecular-effect inference and controlled discovery | Adopted research program (part 1, section 31); section 6 below | adopted (ruling e3f4c3ef, Q-R01) |
| `PRG-DISEASE` | Disease-specific prioritization and mechanistic investigation | The first asthma investigation, a bounded parallel lane (ruling b08e4996, CO-14); section 7 below | the lane is adopted (CO-14); the program identity is new in part 2, section 35 |
| `PRG-CAUSAL` | Causal identification and mechanism discrimination | Preparatory research (part 1, section 31) | at `GATE-I` (ruling 975b371e, part D, sections 4.3 and 19) |
| `PRG-MULTIMODAL` | Integrated molecular and biological representations | Targeted research (part 1, section 31) | isolated development at `GATE-I`, integrated at `GATE-II` (part D, section 7) |
| `PRG-PERTURBATIONAL` | Intervention and functional-assay evidence | Evidence and benchmark preparation (part 1, section 31) | at `GATE-II` (part D, sections 5.3 and 19) |
| `PRG-SPATIAL` | Cellular and tissue-context mechanisms | Preparatory research (part 1, section 31) | see the activation matrix, section 3.3 |
| `PRG-PROSPECTIVE` | Sealed prediction, independent confirmation and falsification | Long-term development (part 1, section 31) | at `GATE-III` (part D, section 19) |
| `PRG-TRANSLATIONAL` | Target nomination and therapeutic-mechanism investigation | Preparatory research (part 1, section 31) | at `GATE-III` (part D, sections 6.2 and 19) |

"Formal activation" cites the 975b371e text for its program names (C, P and the expansions of Threshold III); the
program identities on the left resolve those names through section 2.

## 2. Historical program and package aliases

Basis: **ruled**, the owner's text maps the identifier; **correspondence**, the owner's later text lists the same
programs in the same order with the same purposes; **proposed**, a semantic match I record and the owner has not ruled.
Packages proposed for programs that are not yet active are not adopted work packages; their canonical `WP-`
identifiers are assigned when the program is activated.

| Context | Historical identifier | Canonical reference | Basis |
|---|---|---|---|
| ruling 975b371e, part D, section 3.1 | Program C | `PRG-CAUSAL` | ruled (dda67483, part 1, section 5) |
| ruling 975b371e, part D, section 3.1 | Program M | `PRG-MULTIMODAL` | ruled (dda67483, part 1, section 5) |
| ruling 975b371e, part D, section 3.1 | Program P | `PRG-PERTURBATIONAL` | ruled (dda67483, part 1, section 5) |
| ruling 975b371e, part D, section 3.1 | Programs F, V, Q, S, T, D | `PRG-FOUNDATIONS`, `PRG-VARIANT`, `PRG-QUANTITATIVE`, `PRG-SPATIAL`, `PRG-TRANSLATIONAL`, `PRG-PROSPECTIVE` | correspondence (dda67483, part 1, section 31) |
| ruling 975b371e, part C, section 14 | Q-series | `PRG-QUANTITATIVE` | proposed (same purpose) |
| ruling 975b371e, part C, section 14 | M-series ("mechanistic and causal biological discovery") | `PRG-CAUSAL` | proposed (evaluation cn, finding A2) |
| ruling 975b371e, part C, section 14 | R-series (representation learning) | `PRG-MULTIMODAL` | proposed |
| ruling 975b371e, part C, section 14 | E-series (experimental evidence and perturbation biology) | `PRG-PERTURBATIONAL` | proposed |
| ruling 975b371e, part C, section 14 | T-series (translational disease and therapeutic research) | `PRG-TRANSLATIONAL` | proposed |
| ruling 975b371e, part C, section 14 | "Existing 1D program" | `PRG-FOUNDATIONS` (this context only: stages 1D-1c, 1D-1d and 1D-2 keep their historical identities, and `PRG-VARIANT` consumes the capabilities Foundations provides -- qualified sources, admitted information, certified populations, authorized execution -- without the 1D program being duplicated under it; no `PRG-1D` or `PRG-DATA` is created) | ruled (8be995f2, CQ-01) |
| ruling 975b371e, part C, sections 15.1, 16, 17 | M0 to M7, R0 to R7, E0 to E7 | proposed packages of `PRG-CAUSAL`, `PRG-MULTIMODAL`, `PRG-PERTURBATIONAL`; not adopted work packages | proposed |
| ruling 975b371e, part D, section 10 | C0 to C9 | proposed packages of `PRG-CAUSAL`; not adopted work packages. M0 to M7 (part C) propose a different decomposition of the same program; both are kept until activation | proposed |
| ruling e3f4c3ef, section 32 | Q0 to Q7 | `WP-QUANTITATIVE-00` to `WP-QUANTITATIVE-07` | ruled (dda67483, part 1, section 5) |
| ruling 975b371e, part D, section 1 | Threshold I, II, III | `GATE-I`, `GATE-II`, `GATE-III` | ruled (dda67483, part 1, sections 4.1 and 5) |
| ruling 975b371e, part C, section 7 | G0 to G5 | retired as a system; every obligation in section 4 | ruled (dda67483 P03, P04, R07; b08e4996 CO-13) |
| `docs/CHANGELOG.md`, 2026-08-08 | `GATE-1` | the work unit on four AUROC thresholds; not a portfolio gate | measured |
| dda67483, part 1, section 4.1 | `STUDY-ASTHMA-001` | the first asthma investigation (section 7) | ruled (example identifier) |

Identifiers that collide across contexts are listed in `docs/research/DECISION_PROJECTION.md`, section 2.

## 3. Gates

One gate system (ADR-0006, section 6). A gate governs major expansion commitments only: preparatory research proceeds
where its own prerequisites hold; program activation needs the gate and the program's obligations; scientific or
operational release needs capability and claims qualification (ruling dda67483, part 2, section 9). The gates are
capability requirements, not work-package completion labels: "A package marked complete does not establish readiness
if its essential scientific obligations remain unresolved" (ruling 975b371e, part D, section 4.1).

### 3.1 `GATE-I` -- foundational readiness

Ruling 975b371e, part D, section 4: 1D-2 + Q0 + Q1 + applicable Q2 contracts. The earliest stage at which a new
isolated major research program is warranted; it does not require the quantitative discovery program to be complete.

| Obligation | Acceptance evidence | Capability (section 5) | Source |
|---|---|---|---|
| Canonical identity isolation | Applicable cross-partition biological identity violations resolved | `CAP-CANONICAL-POPULATION-ISOLATION` | part D, 4.1 |
| Strict information admission | Fitted features and supervision comply with the declared regime | `CAP-INFORMATION-ADMISSION` | part D, 4.1 |
| Corrected predictive baseline | 1D-2 controlled comparisons completed | `CAP-CORRECTED-STRICT-BASELINE` | part D, 4.1 |
| Prediction binding | Predictions bound to canonical biological observations | `CAP-PREDICTION-BINDING` | part D, 4.1 |
| Calibration role binding | Training, tuning, calibration and test roles verified | `CAP-CALIBRATION-ROLE-BINDING` | part D, 4.1 |
| Shared statistical authorities | No conflicting rank, score or error-budget implementations | `CAP-SHARED-STATISTICAL-AUTHORITY` | part D, 4.1 |
| Mathematical qualification | Q0 reference oracles and adversarial witnesses pass | `CAP-MATHEMATICAL-REFERENCE-QUALIFICATION` | part D, 4.1 |
| Biological target semantics | Q2 estimand and measurement contracts operational | `CAP-BIOLOGICAL-TARGET-SEMANTICS` | part D, 4.1 |
| Reproducibility | Qualified runs can be independently replayed | `CAP-REPRODUCIBLE-REPLAY` | part D, 4.1 |
| Claims integration | Existing claims authority consumes applicable statistical certificates | `CAP-CLAIMS-CERTIFICATE-INTEGRATION` | part D, 4.1 |
| Fit authorization | Scientific fit authorization bound to the qualified identity and population authorities; pre-fit authorization kept separate from post-fit certification | `CAP-FIT-AUTHORIZATION` | carried from G2 (section 4, row G2.3); b08e4996 CO-08 |
| Shortcut analysis | Applicable curation and availability controls evaluated | `CAP-SHORTCUT-CONTROLS` | carried from G2 (section 4, row G2.6) |
| Statistical interpretation | Qualified for the declared population and estimand | claims authority | carried from G2 (section 4, row G2.7) |
| Historical reproducibility | Previous results remain replayable | existing authority (ADR-0004) | carried from G2 (section 4, row G2.8) |
| Operational reliability | Material failures detected rather than silently accepted | existing authority | carried from G2 (section 4, row G2.9) |

The last five rows are obligations of the retired gate G2, which ruling dda67483 (part 1, section 8) identifies with
Threshold I. Threshold I's own table omits them; the reconciliation carries them so that none is lost.

What becomes permissible at `GATE-I` (part D, section 4.2): a substantial new research program that operates within an
isolated research boundary, uses qualified inputs and canonical identities where available, does not depend on
unfinished quantitative biological guarantees, makes no unsupported scientific promotion claim, can produce meaningful
independent results and forces no premature change to the existing critical path. The program the ruling names is
`PRG-CAUSAL`. G2's clarification is retained: a corrected baseline that performs worse than Run 15 can still satisfy
the gate; its purpose is a trustworthy experimental foundation (ruling 975b371e, part C, section 10.2).

### 3.2 `GATE-II` -- scientific readiness

Part D, section 5: `GATE-I` + Q4 + applicable Q5 qualification. The requirement is a demonstrated biological result:
at least one complete experiment through every stage below.

| Stage | Required demonstration |
|---|---|
| Biological target | Precisely defined molecular quantity |
| Evidence | Qualified experimental measurements |
| Population | Canonically defined biological units |
| Model | Frozen predictive instrument |
| Comparator | Prespecified meaningful baseline |
| Calibration | Applicable predictive guarantee |
| Evaluation | Independent biological observations |
| Statistical comparison | Qualified inference on predictive performance |
| Scientific interpretation | Explicitly limited to supported propositions |
| Reproduction | Independent replay and verification |

Independence is assessed at the relevant scientific level: different database names are not evidence of independence
(part C, section 11), and the absence of known shared ancestry is not established independence (ruling dda67483, R14).
An experimentally measured Delta PSI target, or a qualified functional-assay target, would satisfy the gate (part D,
section 5.1). Warranted at `GATE-II`: deeper integration of causal, multimodal, perturbational, regulatory,
protein-biophysics and disease-gene research, and `PRG-PERTURBATIONAL` (part D, sections 5.3 and 19).

### 3.3 `GATE-III` -- discovery readiness

Part D, section 6: `GATE-II` + independent mechanistic validation + prospective hypothesis evaluation. Not every Q6 or
Q7 direction must be exhausted; the relevant scientific cycle must be completed.

| Capability | Required evidence |
|---|---|
| Multimodal biological inference | Independent benefit beyond simpler comparators |
| Mechanistic hypotheses | Explicit alternatives and quantitative predictions |
| Falsification | Prespecified discriminating observations |
| Prospective prediction | Frozen hypotheses preceding validation evidence |
| External validation | Independent experimental or cohort evidence |
| Contradiction handling | Negative and unresolved findings preserved |
| Replication | Evidence that results are not isolated successes |
| Scientific claims | Scope-limited adjudication by the claims authority |

Warranted at `GATE-III` (part D, section 6.2): spatial and single-cell mechanistic genomics, therapeutic target
discovery, drug-response and intervention prediction, computational pathology and genomics integration,
disease-specific mechanistic discovery programs, adaptive experimental design and cross-disease mechanism discovery.

Activation matrix (part D, section 7; "Now" is preparatory research, which needs no gate):

| Research area | Preparatory | Isolated development | Integrated development | Scientific promotion |
|---|---|---|---|---|
| Causal mechanistic inference | Now | `GATE-I` | `GATE-II` | Claim-specific independent validation |
| Perturbational biology | Now | `GATE-I` to `GATE-II` | `GATE-II` | Qualified intervention evidence |
| Multimodal representation | Now | `GATE-I` | `GATE-II` | Independent comparative evaluation |
| Regulatory genomics | Now | `GATE-I` | `GATE-II` | Context-specific validation |
| Protein biophysics | Now | `GATE-I` | `GATE-II` | Independent assay validation |
| Single-cell genomics | Now | `GATE-I` to `GATE-II` | `GATE-II` | Cell-context-specific validation |
| Spatial multiomics | Now | `GATE-II` | `GATE-II` to `GATE-III` | Independent spatial validation |
| Computational pathology | Now | `GATE-II` | `GATE-II` to `GATE-III` | Patient- and cohort-level validation |
| Therapeutic target discovery | Now | `GATE-II` | `GATE-III` | Independent disease and intervention evidence |
| Drug discovery | Now | `GATE-II` to `GATE-III` | `GATE-III` | Appropriate experimental validation |
| Autonomous experimental design | Now | `GATE-II` to `GATE-III` | `GATE-III` | Prospective utility demonstration |

The research areas are the ruling's own; several fall within one program (single-cell genomics and spatial multiomics
within `PRG-SPATIAL`; therapeutic target and drug discovery within `PRG-TRANSLATIONAL`). Regulatory genomics, protein
biophysics and computational pathology have no program of their own in ruling dda67483 (part 2, section 35); they are
capability areas consumed by several programs.

## 4. Retired gates G0 to G5: obligation-level dispositions

Every obligation of ruling 975b371e, part C, sections 7 to 13 (lines 2399 to 2629), with two dispositions (ADR-0006,
section 6): what happened to it (ruling b08e4996: Retained, Mapped, Strengthened, Superseded, Withdrawn) and which layer
now owns it (ruling dda67483, part 1, section 8: gate, capability specification, claims authority, existing authority,
none). Row identifiers (G0.1 and so on) are local to this table. No obligation is Withdrawn.

| Row | Obligation (part C) | Line | Disposition | Owning layer | Successor |
|---|---|---|---|---|---|
| Gen.1 | Gates are not a single global maturity score; programs reach gates separately | 2412 | Strengthened | gate | capability-level readiness R = Q and A and D and P (dda67483, part 2, section 8.1); capability dependency graph (975b371e, part D, section 13) |
| G0.1 | Exploratory research is warranted now and does not require the corrected baseline | 2419 | Retained | none (needs no gate) | preparatory research (dda67483, part 2, section 9; R10); part D, section 7, "Now" |
| G0.2 | Explicit research-only status | 2440 | Retained | capability specification | authorization dimension "research only" (dda67483, part 2, section 8) |
| G0.3 | Isolated dependencies | 2441 | Retained | capability specification | "operates within an isolated research boundary" (part D, section 4.2) |
| G0.4 | Reproducible experimental configurations | 2442 | Retained | capability specification | -- |
| G0.5 | Prespecified scientific questions | 2443 | Strengthened | capability specification | questions as first-class entities, `QUESTION-` (dda67483, R02, R03) |
| G0.6 | Positive and negative controls | 2444 | Strengthened | capability specification | a negative control bound to the failure it detects (b08e4996, part 1, section 7, RF8) |
| G0.7 | Clear criteria for promotion or termination | 2445 | Retained | capability specification | development phase and qualification state (dda67483, part 2, section 8) |
| G0.8 | Not represented as a scientifically qualified production capability | 2437 | Strengthened | claims authority | decision adoption, implementation, qualification and claim authorization kept apart (dda67483, part 1, section 3); the portfolio cannot promote a claim (b08e4996, part 1, section 27) |
| G1.1 | Canonical biological identity: stable, versioned entity and observation identities | 2455 | Mapped | gate | `GATE-I` canonical identity isolation |
| G1.2 | Population authority: reproducible eligibility and partition membership | 2456 | Mapped | gate | `GATE-I` canonical identity isolation |
| G1.3 | Prediction contracts: identity-bound model outputs | 2457 | Mapped | gate | `GATE-I` prediction binding |
| G1.4 | Analysis contracts: sealed estimands and exposure policies | 2458 | Strengthened | gate | `GATE-I` calibration role binding; theorem-specific exposure (975b371e S09); exposure as qualified information flow (b08e4996 CO-10) |
| G1.5 | Evidence authority: reproducible provenance and source qualification | 2459 | Retained | existing authority | evidence and records authorities (ADR-0004); `GATE-I` strict information admission |
| G1.6 | Statistical authority: versioned mathematical instruments | 2460 | Mapped | gate | `GATE-I` shared statistical authorities and mathematical qualification |
| G1.7 | Claims authority: scope-bound scientific adjudication | 2461 | Mapped | gate | `GATE-I` claims integration |
| G1.8 | A new subsystem consumes the existing canonical identities | 2466 | Retained | capability specification | "a new program is not an exemption from an existing scientific obligation" (dda67483, part 2, section 3.1) |
| G1.9 | A new subsystem needs no second biological identity authority | 2467 | Retained | existing authority | one semantic concept, one typed owner (ADR-0001); 975b371e S24; dda67483 R11 |
| G1.10 | A new subsystem produces evidence compatible with the claims authority | 2468 | Mapped | gate | `GATE-I` claims integration |
| G1.11 | A new subsystem does not silently change prediction or inference semantics | 2469 | Retained | capability specification | behavior-preserving extraction (e3f4c3ef, section 32.2) |
| G1.12 | Failure states are explicit and replayable | 2470 | Strengthened | capability specification | typed result states; valid vacuity distinct from execution failure (dda67483 P23) |
| G1.13 | Integration does not invalidate historical artifacts | 2471 | Retained | existing authority | preservation and authority succession (ADR-0004) |
| G1.14 | G1 permits a reusable subsystem before independent biological validation | 2474 | Superseded | none | eligibility by capability dependencies, not by gate (975b371e, part D, section 13; dda67483 P07, R09, R10) |
| G2.1 | G2 = 1D-1c -> 1D-1d -> 1D-2 with the foundational Q0 to Q2 requirements | 2486 | Mapped | gate | `GATE-I` = 1D-2 + Q0 + Q1 + applicable Q2 (dda67483, part 1, section 8: "G2 corresponds to Threshold I") |
| G2.2 | Information admission: strict feature regime enforced | 2499 | Mapped | gate | `GATE-I` strict information admission |
| G2.3 | Fit authorization bound to the qualified identity and population authorities | 2501 | Strengthened | gate | carried into `GATE-I`; pre-fit authorization separate from post-fit certification (b08e4996 CO-08) |
| G2.4 | Prediction identity: predictions and metadata bound canonically | 2502 | Mapped | gate | `GATE-I` prediction binding |
| G2.5 | Corrected baseline: reproducible controlled comparison completed | 2503 | Mapped | gate | `GATE-I` corrected predictive baseline |
| G2.6 | Shortcut analysis: applicable curation and availability controls evaluated | 2504 | Retained | gate | carried into `GATE-I`; Threshold I's own table omits it |
| G2.7 | Statistical interpretation qualified for the declared population and estimand | 2505 | Retained | claims authority | carried into `GATE-I` |
| G2.8 | Historical reproducibility: previous results remain replayable | 2506 | Retained | existing authority | carried into `GATE-I`; Threshold I's "qualified runs can be independently replayed" covers new runs only |
| G2.9 | Operational reliability: material failures detected | 2507 | Retained | existing authority | carried into `GATE-I`; the fail-loud discipline |
| G2.10 | Not required: every estimator better, every architecture investigated, Q5 to Q7 complete, every source integrated, an AUROC threshold, a universally superior model; a worse-than-Run-15 baseline can satisfy it | 2510 | Retained | gate | `GATE-I` notes (section 3.1) |
| G3.1 | G3 corresponds to Q4 and the applicable portions of Q5 | 2542 | Mapped | gate | `GATE-II` = `GATE-I` + Q4 + applicable Q5 (identical wording, part D, section 5) |
| G3.2 | Qualified prediction + independent outcome + appropriate statistical evaluation | 2554 | Strengthened | gate | `GATE-II` ten-stage complete workflow |
| G3.3 | Independence at the relevant scientific level; database names insufficient | 2562 | Strengthened | claims authority | evidence ancestry; absence of known overlap is not independence (dda67483 R12 to R14); three graphs kept apart (b08e4996 CO-09) |
| G3.4 | G3 permits major biological inference programs | 2564 | Mapped | gate | `GATE-II` warranted list (part D, section 5.3) |
| G4.1 | Controlled discovery lists with declared error control | 2581 | Mapped | capability specification | `WP-QUANTITATIVE-05` (975b371e D2, S08, S10) |
| G4.2 | Hypothesis-family identities | 2582 | Mapped | capability specification | `WP-QUANTITATIVE-02` (975b371e D7) |
| G4.3 | Selection-valid reporting | 2583 | Mapped | capability specification | `WP-QUANTITATIVE-05` (975b371e D10; dda67483 P18) |
| G4.4 | Multilevel discovery semantics: variant, gene and pathway claims distinct | 2584 | Mapped | capability specification | `WP-QUANTITATIVE-06` (975b371e D14) |
| G4.5 | Context-specific reliability | 2585 | Mapped | capability specification | `WP-QUANTITATIVE-05` (975b371e D3, S11, S12) |
| G4.6 | Competing explanations | 2586 | Mapped | gate | `GATE-III` mechanistic hypotheses with explicit alternatives; hypothesis contracts (dda67483 R28) |
| G4.7 | Independent validation separate from discovery | 2587 | Mapped | gate | `GATE-III` external validation |
| G4.8 | G4 permits an integrated mechanistic discovery program | 2595 | Superseded | none | activation matrix (part D, section 7): integrated causal development at `GATE-II` |
| G5.1 | Prospective workflow: evidence at t0, frozen hypothesis, prespecified predictions, independent evidence at t1, confirmation, refinement or falsification | 2607 | Strengthened | gate | `GATE-III` prospective prediction; sealed predictions (dda67483 R32) with availability and ingestion time kept apart (R33) |
| G5.2 | Failed hypotheses retained | 2617 | Mapped | gate | `GATE-III` contradiction handling |
| G5.3 | G5 permits adaptive design, automated hypothesis generation, evidence acquisition, intervention prioritization, active learning, drug-target discovery | 2619 | Superseded | none | activation matrix (part D, section 7) |
| G5.4 | Research into these methods need not wait for G5 | 2629 | Retained | none (needs no gate) | preparatory research "Now" (part D, section 7) |

## 5. Capabilities and dependencies

Dependencies are recorded between capabilities, not programs (ruling dda67483, P07). The capabilities below are those
the gates require; their identifiers are introduced by this document under ADR-0006, section 3, except the two that
ruling dda67483 (part 1, section 4.1) names.

| Capability | What it is | Provided by | Depends on | State recorded at |
|---|---|---|---|---|
| `CAP-INFORMATION-ADMISSION` | Fitted features and supervision comply with the declared regime | stage 1D-1c.4 (enforced admission) | -- | `docs/ROADMAP.md`, section 5, stage 1D-1c |
| `CAP-CANONICAL-POPULATION-ISOLATION` | No prohibited cross-partition identity components, components on the full identity graph before eligibility projection | stage 1D-1d | `CAP-INFORMATION-ADMISSION` | `docs/ROADMAP.md`, section 5, 1D-1d |
| `CAP-PREDICTION-BINDING` | Predictions and metadata bound to canonical observations | the 1D population-authority integration (`prediction_contract.py`) | `CAP-CANONICAL-POPULATION-ISOLATION` | `docs/ROADMAP.md`, section 6 (PREDICTION-METADATA-POSITIONAL-BINDING-1) |
| `CAP-CALIBRATION-ROLE-BINDING` | Training, tuning, calibration and test roles verified | the 1D population-authority integration | `CAP-CANONICAL-POPULATION-ISOLATION` | `docs/ROADMAP.md`, section 6 (CALIBRATION-PARTITION-ROLE-BINDING-1) |
| `CAP-FIT-AUTHORIZATION` | Pre-fit scientific authorization bound to identity and population, composed from four separate accomplishments (8be995f2, CQ-06): stage 1D-1c.5 qualifies the train-serve implementation on fixtures and its execution contract; stage 1D-1d certifies canonical population identity and partition isolation; authorization composes every applicable pre-fit certificate; post-fit certification qualifies the fitted artifact and its claims after 1D-2 executes. The actual fitted artifact is never required before its creation is authorized. The source-binding and feature-semantics obligations the execution authority holds stay named here | `models/execution.py` readiness gates (with its source-binding and feature-semantics checks); stage 1D-1c.5 (implementation qualification only) | `CAP-INFORMATION-ADMISSION`, `CAP-CANONICAL-POPULATION-ISOLATION` | `docs/ROADMAP.md`, sections 5 and 6 (FIT-AUTHORIZATION-IDENTITY-GRAPH-BINDING-1) |
| `CAP-SHORTCUT-CONTROLS` | Annotation-availability negative control; length, family and curation matching | the shortcut and ascertainment audit | `CAP-CANONICAL-POPULATION-ISOLATION` | `docs/ROADMAP.md`, section 5, evaluation infrastructure |
| `CAP-CORRECTED-STRICT-BASELINE` | 1D-2: the corrected strict baseline and the prespecified controlled comparisons | stage 1D-2 | all six capabilities above | `docs/ROADMAP.md`, section 5, 1D-2 |
| `CAP-MATHEMATICAL-REFERENCE-QUALIFICATION` | Q0 reference oracles and adversarial witnesses pass | `WP-QUANTITATIVE-00`; the statistical qualification unit | -- | no qualification record exists |
| `CAP-SHARED-STATISTICAL-AUTHORITY` | One rank, score and error-budget implementation | `WP-QUANTITATIVE-01`; the calibration authority repair (b08e4996 CO-06) | `CAP-MATHEMATICAL-REFERENCE-QUALIFICATION` | no qualification record exists |
| `CAP-BIOLOGICAL-TARGET-SEMANTICS` | Q2 estimand and measurement contracts operational | `WP-QUANTITATIVE-02` | -- | no qualification record exists |
| `CAP-CLAIMS-CERTIFICATE-INTEGRATION` | The existing claims authority consumes theorem-bound statistical certificates | `WP-QUANTITATIVE-01` (975b371e S01) | `CAP-SHARED-STATISTICAL-AUTHORITY` | no qualification record exists |
| `CAP-REPRODUCIBLE-REPLAY` | Qualified runs can be independently replayed | the evidence and records authorities (ADR-0004) | -- | no qualification record exists for this use |
| `CAP-CONFORMAL-JOINT-TOLERANCE` | Simultaneous calibration-conditional ranks, two instrument profiles (8be995f2, CQ-03, CP-1): common-axis joint ranks where one qualified scalar conformity ordering is shared; separate-axis simultaneous ranks (the Frechet-optimal allocation; valid under any cross-axis dependence, with each axis's own rank law still required) otherwise. Measured (evaluation cr, CR-1): at n = 1,000 and the adopted six targets the Frechet vector (517, 616, 715, 811, 906, 951) is also the minimum under independence, so no dependence-robust per-axis rank vector needs fewer than its 4,516 ranks | `WP-QUANTITATIVE-00` (oracle), `WP-QUANTITATIVE-05` (production) | `CAP-MATHEMATICAL-REFERENCE-QUALIFICATION` | no qualification record exists |

Readiness of a capability for a purpose is derived, R = Q and A and D and P (ADR-0006, section 7); no row above
asserts it. The proposed dependency-closure blocker model (ruling b08e4996, part 1, section 35) is recorded as target
architecture only: it is "not authorization to weaken the existing no-known-defect launch rule", which stays operative.

## 6. The quantitative program: `WP-QUANTITATIVE-00` to `WP-QUANTITATIVE-07`

Three successive scope statements, each preserved. The effective content is the latest, ruling dda67483 (part 2,
section 36), whose workstreams correspond one to one, in order, with Q0 to Q7; the earlier statements remain the
history of each package. "The new refinements should be integrated into these workstreams rather than creating a
second quantitative program" (part 2, section 36); no Q8 is added (ruling 975b371e, part B, section 25).

| Package | e3f4c3ef, section 32 (deliverable; promotion condition) | 975b371e, part A, section 39 | 975b371e, part B, section 25 | dda67483, part 2, section 36 (effective) |
|---|---|---|---|---|
| `WP-QUANTITATIVE-00` (Q0) | Mathematical and numerical qualification; exact counterexamples and reference agreement | Exact ranks, joint probability oracle, dual guarantees, WIS bound, typed infinite scores, exact discovery-resolution witnesses | Mathematical oracles, exact joint ranks, typed extended scores, sharp scoring bounds, discovery resolution and noncomposition witnesses | Mathematical reference qualification: exact ranks, bounds and numerical semantics |
| `WP-QUANTITATIVE-01` (Q1) | Shared score authority and set semantics; existing classification behavior preserved | Shared score substrate, statistical guarantee contracts, error-budget binding and task-independent calibration | Shared score substrate, theorem-specific certificates, canonical error budgets and identity binding | Shared score authority: task-independent score calibration |
| `WP-QUANTITATIVE-02` (Q2) | Quantitative target and measurement contracts; invalid target states refused | Quantitative target contracts, measurement enclosures and canonical hypothesis identities | Biological estimands, measurement enclosures, hypothesis identities and partially identified loss contrasts | Molecular target contracts: exact, censored and partially identified outcomes |
| `WP-QUANTITATIVE-03` (Q3) | Synthetic distributional benchmark; reproducible controlled comparisons | Synthetic benchmarks for simultaneous coverage, selection, overlapping groups and dependence failures | Synthetic qualification of reliability, discovery, censoring, dependence, selection and shift | Synthetic qualification: positive, negative and adversarial controls |
| `WP-QUANTITATIVE-04` (Q4) | First independent molecular target; source, population and split qualification | First qualified measured molecular target | First independently qualified molecular target | First real molecular target: qualified Delta PSI or suitable functional-assay target |
| `WP-QUANTITATIVE-05` (Q5) | Hierarchical and selection-aware validation; applicable guarantees established | Hierarchical, conditional, simultaneous and selective calibration; controlled discovery | Simultaneous, hierarchical, context-conditional and selective reliability; controlled discovery | Hierarchical and selective inference: group-aware coverage and controlled discovery |
| `WP-QUANTITATIVE-06` (Q6) | Multimodal and joint-effect modeling; independent scientific benefit demonstrated | Multimodal distributions, joint molecular effects and multilevel discovery | Multimodal distributions, multilevel discovery, joint effects and transportability | Multimodal joint inference: joint molecular outcomes and shared uncertainty |
| `WP-QUANTITATIVE-07` (Q7) | Prospective mechanistic validation; frozen hypotheses and independent evidence | Prospective mechanistic hypotheses, sequential discovery and independent adjudication | Prospective mechanistic falsification, adaptive evidence acquisition and independent replication | Prospective quantitative discovery: sealed predictions and independent confirmation |

The promotion conditions of ruling e3f4c3ef (second column) are not superseded by any later statement and remain each
package's promotion condition.

Placement of the four decisions of evaluation cm (ruling 975b371e, part A, section 39.1):

| Decision | Immediate qualification | Production integration |
|---|---|---|
| D1 | `WP-QUANTITATIVE-00` | `WP-QUANTITATIVE-05` |
| D2 | `WP-QUANTITATIVE-00` and `-03`, mathematical and synthetic qualification | `WP-QUANTITATIVE-05` |
| D3 | `WP-QUANTITATIVE-03`, theorem-faithful reference and adversarial qualification | `WP-QUANTITATIVE-05` |
| D4a | `WP-QUANTITATIVE-00` | `WP-QUANTITATIVE-01` |
| D4b | existing inference qualification plus `WP-QUANTITATIVE-00` integration checks | `WP-QUANTITATIVE-03` and `-04` where applicable |

Execution (ruling e3f4c3ef, section 33; ruling 975b371e S23): three parallel tracks that converge only after their
own prerequisites pass. Track A, existing scientific repairs: 1D source qualification, canonical isolation, strict
baseline. Track B, quantitative method qualification: Q0 mathematical oracles, Q1 shared authority, Q3 synthetic
benchmark. Track C, independent biological evidence: source census, target qualification, independent assay
population. The 1D critical path is protected (Q-R23: disrupting it is rejected); Q1 is staged after the relevant
interfaces are stable and genome-scale conditional calibration is deferred until reference qualification (975b371e,
part B, section 26).

The first molecular milestone (ruling dda67483, part 2, section 39; R40; b08e4996 CO-15): after its own prerequisites,
a bounded molecular-effect prediction and discovery study, Delta PSI preferred if its measurement semantics, support,
identity and evidence justify it, otherwise a functional-assay target; methods compared: a simple regularized model, a
tree-based point predictor, quantile regression, conformalized quantile regression, group-aware calibration, a
censored-outcome method, a direct paired scoring contrast and a controlled discovery procedure.

## 7. `STUDY-ASTHMA-001`: the first asthma investigation

Program `PRG-DISEASE`. A bounded parallel scientific lane (ruling b08e4996, CO-14): it does not wait for unrelated
classifier development, and it requires its own qualified sources, implementation identity, reference-set
independence, complete pair plan and sealed scientific contract (part 1, section 32). The pinned DANDELION
implementation reproduction, the ranking benchmark and statistical confirmation are separate products, and the
authors' pair-level procedure stays distinct from the project's minimum-score gene ranking extension.

Completion criteria (ruling b08e4996, CO-23, part 2, section 24). The first column is sufficient for the contracted
first-study objectives, subject to existing qualification requirements; the second column must not become a
prerequisite.

| Required for the first study | Separate successor research |
|---|---|
| Qualified source identities | Adaptive assay acquisition |
| Phenotype and burden-mask compatibility | Directional partial conjunction |
| Complete frozen exposure plan | Locus-weighted confirmation |
| Independent reference adjudication | Experiment portfolio optimization |
| Pinned DANDELION execution | Advanced causal models |
| Burden-only comparator | Quantitative multimodal predictors |
| Complete-family confirmation | e-value closed testing |
| Prespecified endpoint and sensitivity analyses | Additional diseases |

Obligations attached to the first column:

- Complete-family confirmation: every genome-wide confirmation is bound to the complete sealed hypothesis family, and a
  ranking endpoint to a complete ranking over the contracted universe or a certified top-K extraction from one (CO-17;
  part 2, section 3).
- Phenotype and burden-mask compatibility certificate (part 2, section 22): the FinnGen Data Freeze 13 endpoint
  definition; the actual UK Biobank burden phenotype identifier; case and control definitions; ancestry; the burden
  mask's variant consequences and deleteriousness rules; the minor-allele-frequency threshold; the statistic; a
  compatibility verdict (established, limited or unresolved); the precise proposition the combination supports.
  Phenotype-name equality is not compatibility.
- Reference independence (part 2, section 23): the Backman et al. burden association for SLC27A3, if reused in the
  ranking inputs, is ineligible as independent reference evidence for that benchmark; an independently qualified study
  can establish eligibility separately. The DANDELION authors' follow-up experiments need explicit ascertainment-reuse
  treatment before use as a comparative reference.
- Source identity: accession GCST90085447's contents, phenotype and burden-mask identity are not yet established; the
  next acquisition operation must establish them (part 2, section 21). Ruling 8be995f2 (CQ-08) records the published
  method's statement of them: Backman et al. (2021) as the burden source, accession GCST90085447, a mask of rare putative
  loss-of-function and likely deleterious missense variants at a maximum minor-allele frequency of 1%. That settles
  the published-method question only; the downloadable artifact, its phenotype coding, statistic, completeness and
  row identities remain to be established. The FinnGen DF13 `J10_ASTHMA` individual count on its endpoint page is not
  the association artifact's case count until reconciled with the release manifest. A significance-filtered burden
  table is never the complete comparator (CQ-08, section 15.4).
- Source-selection chronology (CQ-09): these source facts are entered as acquisition and admission evidence before any
  ranking outcome is inspected; the published method, the pinned reproduction, the DF13 benchmark extension and the
  complete-family confirmation stay four separate identities.
- Implementation identities (CQ-11; evaluation cr, CR-6): the publisher-designated code, the qualified DANDELION
  0.1.0 environment from CRAN (the Comprehensive R Archive Network) and the project's benchmark extension are compared,
  never presumed equivalent. The comparison establishes whether the publisher's code yields a complete ranking or only
  a significance set (the published product is a 21-gene set), as CO-17 requires for a ranking endpoint.
- Execution-to-result binding (CQ-10; evaluation cr, CR-3), before the first benchmark result is released: the
  sealed contract, the completed execution's observed identities and the endpoint calculation are bound together;
  the endpoint is the qualified `recovery_contrast`, identified by its symbol-closure digest; a callback stays a
  unit-test device only; an impossible recovery count is refused; the effective burden inputs are compared with the
  admitted source values.
- Reference independence, extended (evaluation cr, CR-7): evidence whose provenance is the DANDELION publication or its
  derivatives (its 21 nominations; its knockout and mouse validations) is adjudicated as dependent before the reference
  freezes.
- Secondary reference-sensitivity diagnostics, each prespecified before the reference is evaluated and none a primary
  endpoint: the exact stratified decomposition under within-stratum placement (CQ-12); the discordant-conditional
  analysis with the ascertainment odds parameter Gamma, which needs exchangeability only between the two discordant
  classes of a stratum (evaluation cr, CR-2); sharp bounds over declared admissible reference revisions (CQ-13).
  Strata are never selected after the reference is seen.

The first deliverable (part 1, section 32.1): burden-only top 20 (primary comparator); DANDELION-integrated top 20
(primary integrated ranking); shared, gained and displaced nominations; independent reference-positive recovery (the
ranking endpoint); exposure coverage; leave-exposure-locus-out influence (prespecified sensitivity analysis); conjunction
and Holm results (separate confirmation); mechanistic hypotheses (exploratory, not established causation). A negative
ranking result is still a successful investigation if the protocol was validly executed; operational success is not
conditional on the integrated method outperforming burden-only ranking.

Open Targets Platform is a source of typed evidence, never a single authoritative answer: each imported association
keeps its source, study, method, release and reuse relationships (part 1, section 33).
