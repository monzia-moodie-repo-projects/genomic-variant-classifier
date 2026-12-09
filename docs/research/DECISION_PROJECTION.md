# Decision projection

**Author: Monzia Moodie**
**Authority:** descriptive
**Domains:** project_state
**Date:** 2026-12-09
**Measured at commit:** 2b312325
**Governed by:** `docs/architecture/decisions/ADR-0006-research-portfolio-and-decision-succession.md`

This document projects the adopted portfolio decisions into one place: which decision documents exist, what each
decision says, how later decisions relate to it, and what is effective now. It is descriptive in the sense of ADR-0001
and authorizes nothing. It does not restate statistical guarantees (the statistical inference policy owns them) or
claim admission (the claims authority owns it).

Conventions (ADR-0006, sections 4 and 5):

- A decision's canonical reference is its contextual identity, `ruling:identifier` (for example `dda67483:P10`), except
  `Q-R01` to `Q-R24`, which ruling dda67483 (part 1, section 5) maps to `DEC-QUANTITATIVE-0001` to `-0024`.
- Titles and dispositions are copied from the rulings, transliterated to ASCII (an en dash as "to", an em dash as "--").
- Class follows ruling dda67483 (part 1, section 5): new decision, refinement, replacement, clarification,
  implementation requirement, mathematical qualification requirement; "restriction" is a refinement that narrows scope.
- A relation's basis is **explicit** when a later text names the earlier decision or its exact subject, and
  **semantic** otherwise. The P and R series are related en bloc by the owner: R01 to R40 "extend and refine the
  preceding P01 to P26 rulings" (dda67483, part 2, section 41); their item-level pairings below are semantic.
- Effective state: active; active, as refined; superseded by a named decision; satisfied (an instruction carried out);
  proposed (not yet ruled). No decision in these rulings has been withdrawn.
- Refinements an evaluation adopts under the owner's standing instruction (to proceed with the superior option) are
  recorded with that basis and stay open to the owner's revision: evaluation cr's CR-1 to CR-7 (section 12).

## 1. Decision documents

The manifest fields ADR-0001 (lines 161 to 165) requires, measured on the received bytes. The bytes are not in the
repository: ADR-0001's preservation manifest remains unimplemented (ADR-0005); ADR-0007, section 3, sets the
preservation, with restricted custody for bytes that carry link-tracking parameters or drafting-environment links
(the owner's decision of 2026-12-09). Each ruling is named by the eight-character prefix of its attachment
identifier, which is not a digest.

| Ruling | Received as | Received | Audited in | SHA-256 | Bytes | Newlines | Line ending | Final newline |
|---|---|---|---|---|---:|---:|---|---|
| e3f4c3ef | `evaluation_of_CatBoost_uncertainty_for_gvc.txt` | 2026-12-07 | evaluation cm | `98c9b2510bf803134a21a81d394c61af404a3d77adc922681167e4bfa6558c20` | 130,777 | 2,429 | CRLF | yes |
| 975b371e | `decision.txt` | 2026-12-07 | evaluation cn | `3a8b5ccbde543d52bc802d3e5dad4e592d722c81fde8a3e447bcdcaaec900bf6` | 235,843 | 3,782 | CRLF | yes |
| dda67483 | `decision.txt` | 2026-12-08 | evaluation co | `e3cf235b5ccab13d610428a039fe681edfb1b4af91559926b642394eb1338f8c` | 147,580 | 3,743 | CRLF | no |
| b08e4996 | `decision.txt` | 2026-12-08 | evaluation cp | `e4b3cbf260e0fb581f00453cc6266d9907fcacb1a12802040ef573fee15287ee` | 123,205 | 2,480 | CRLF | no |
| 8be995f2 | `decision.txt` | 2026-12-09 | evaluation cr | `8be995f2b012062b8b8c48dd8763b3b68300c5111576e597435fd1c5f0457fef` | 88,887 | 2,046 | CRLF | yes |

Succession among the documents: 975b371e part A is the "successor ruling to Q-R01 to Q-R24" and preserves all 24;
part B adds S01 to S24 "without creating a competing decision system"; dda67483 part 1 answers evaluation cn's
questions on 975b371e, and part 2 retains its 26 decisions "subject to the refinements and replacements below";
b08e4996 part 1 adopts evaluation co's refinements RF1 to RF8 and adds CO-01 to CO-16, and part 2 keeps them operative
and adds CO-17 to CO-23; 8be995f2 part 1 rules evaluation cp's CP-1 to CP-5 and adds CQ-01 to CQ-09 ("Preserve CO-01 to
CO-23 except where these refinements explicitly restrict, replace, or close an obligation"), and part 2 retains them
and adds CQ-10 to CQ-17.

## 2. Identifiers with more than one meaning

Resolved by `resolve(source context, identifier)`; an unqualified use is refused (ADR-0006, section 4).

| Identifier | Context | Meaning |
|---|---|---|
| `C0` | study GVC-AM-NSR-CENSUS-1130 | the census anchor C0 |
| `C1` | `docs/standards/STATISTICAL_INFERENCE_POLICY.md` | the convex stop-loss bounded-mean instrument |
| `C1` | 975b371e, part A, section 21.1 | conditional-calibration stage C1, the exhaustive score inversion oracle |
| `C1` | 975b371e, part D, section 10 | proposed causal package C1, structural causal models and causal graph validation |
| `B`, `C`, `P` | stage 1D-1c.1C, set "au" | fitted-member projection protocols (B1 marginal resampling, C common fold median, P capability-aware) |
| `A`, `B`, `C` | e3f4c3ef, section 33 | execution tracks A (existing repairs), B (quantitative method qualification), C (independent biological evidence) |
| `D1` | ruling 65dacb69 | its decision D1 (of D1 to D5) |
| `D1` | 975b371e, part A | simultaneous calibration-conditional rank certification |
| `D`, `P`, `X`, `F`, `A` | `docs/ROADMAP.md`, section 2 | phases of the phase model |
| `D`, `P`, `F`, `S`, `T` | 975b371e, part D, section 3.1 | proposed programs (prospective discovery, perturbational, foundations, spatial, translational) |
| `E0` | study GVC-AM-NSR-TRANSFER-2612 | the execution authorization E0 |
| `E0` | 975b371e, part C, section 17 | proposed perturbation package E0 |
| `G1` | `CLAUDE.md` | the preflight gate `Run_Preflight_Local.ps1` |
| `G1` | 975b371e, part C, section 9 | retired gate G1, stable foundational contracts |
| `GATE-1` | `docs/CHANGELOG.md`, 2026-08-08 | the work unit on four AUROC (area under the receiver operating characteristic curve) thresholds |
| `GATE-I` | ADR-0006 | portfolio gate I (Threshold I) |
| `K2` | ruling 65dacb69 | its K2 betting authority, which 975b371e (part A, section 26.1) cites |
| `M0` to `M2` | the agent layer | Agent Management Science containment stages AMS-M0 to AMS-M2 |
| `M0` to `M7` | 975b371e, part C, section 15.1 | proposed mechanistic and causal packages |
| `M` | 975b371e, parts C and D | mechanistic and causal discovery (part C); multimodal representation (part D) |
| `P01` to `P26` | dda67483, part 1, section 33 | portfolio decisions ("temporary references", not permanent identifiers) |
| `Q1` | e3f4c3ef, section 32 | quantitative package Q1, `WP-QUANTITATIVE-01` |
| `Q1` | b08e4996, part 1, Part III | evaluation co's question 1, answered by CO-01 |
| `Q1`, `Q2` | evaluation cr, section 7 | the owner's answers of 2026-12-09: restricted custody (option b); a fifth ruling preserved |
| `R0` | study GVC-AM-NSR-TRANSFER-2612 | the result lock R0 |
| `R1` to `R3` | evaluation cm, section 1 | refinements R1 to R3 (later decided as D1 to D3) |
| `R1` to `R7` | evaluation cr, section 4 | refinements R1 to R7, recorded here as CR-1 to CR-7 |
| `R0` to `R7` | 975b371e, part C, section 16 | proposed representation packages |
| `R01` to `R40` | dda67483, part 2, section 41 | successor portfolio decisions ("temporary references") |
| `S01` to `S24` | 975b371e, part B, section 28 | amendments to D1 to D18 |
| `T0`, `T1` | study GVC-AM-NSR-TRANSFER-2612 | the release-selection and protocol anchors |
| `X01` to `X16` | 975b371e, part C, section 32 | expansion rulings |

## 3. Quantitative decisions: ruling e3f4c3ef, section 38

Series relation: extended by 975b371e part A (D1 to D18) and part B (S01 to S24) [explicit: part A is "Successor
ruling to Q-R01 to Q-R24"].

| Id | Canonical | Decision | Disposition | Class | Relations | Effective state |
|---|---|---|---|---|---|---|
| Q-R01 | `DEC-QUANTITATIVE-0001` | Establish unified quantitative biological inference | Adopt | decision | -- | active |
| Q-R02 | `DEC-QUANTITATIVE-0002` | Reuse the existing conformal rank authority | Mandatory | decision | -- | active |
| Q-R03 | `DEC-QUANTITATIVE-0003` | Extract task-independent score calibration | Adopt | decision | -- | active |
| Q-R04 | `DEC-QUANTITATIVE-0004` | Separate biological estimands and measurement processes | Mandatory | decision | -- | active |
| Q-R05 | `DEC-QUANTITATIVE-0005` | Distinguish prediction sets from distributions | Mandatory | decision | -- | active |
| Q-R06 | `DEC-QUANTITATIVE-0006` | Preserve raw quantile evidence | Mandatory | decision | -- | active |
| Q-R07 | `DEC-QUANTITATIVE-0007` | Reject unrestricted post-calibration sorting as validity-preserving | Adopt | decision | qualified by a permanent witness, the exact 2/5 post-sorting counterexample (975b371e, part A, section 36) [semantic] | active |
| Q-R08 | `DEC-QUANTITATIVE-0008` | Use outward nesting as the transparent reference | Adopt | decision | -- | active |
| Q-R09 | `DEC-QUANTITATIVE-0009` | Qualify single nested-score conformal families | Adopt | decision | -- | active |
| Q-R10 | `DEC-QUANTITATIVE-0010` | Represent empty and full-support states explicitly | Mandatory | decision | -- | active |
| Q-R11 | `DEC-QUANTITATIVE-0011` | Separate leakage, exchangeability and inference units | Mandatory | decision | refined by S11, separate context, sampling and leakage groups [semantic] | active |
| Q-R12 | `DEC-QUANTITATIVE-0012` | Extend hierarchical calibration to continuous outcomes | Adopt | decision | restricted by S05: the scalar joint law does not carry to weighted hierarchical scores [semantic] | active |
| Q-R13 | `DEC-QUANTITATIVE-0013` | Introduce measurement and score enclosures | Adopt | decision | extended by D12 and S16 [semantic] | active |
| Q-R14 | `DEC-QUANTITATIVE-0014` | Establish bounded proper-score inference | Adopt where applicable | decision | refined by the sharp WIS constant (975b371e, part A, section 42.1) and S15 [semantic] | active |
| Q-R15 | `DEC-QUANTITATIVE-0015` | Benchmark distributional ensembles | Research | decision | -- | active |
| Q-R16 | `DEC-QUANTITATIVE-0016` | Benchmark monotonic neural quantile heads | Research | decision | -- | active |
| Q-R17 | `DEC-QUANTITATIVE-0017` | Qualify selected-candidate predictive inference | Required before selected-coverage claims | decision | extended by D10 [semantic] | active |
| Q-R18 | `DEC-QUANTITATIVE-0018` | Develop joint molecular-effect prediction | Research | decision | -- | active |
| Q-R19 | `DEC-QUANTITATIVE-0019` | Establish prospective quantitative hypothesis validation | Adopt | decision | extended by D16 and R32 [semantic] | active |
| Q-R20 | `DEC-QUANTITATIVE-0020` | Develop mechanism-discriminating experimental design | Advanced research | decision | extended by D18, S20 and CO-11 [semantic] | active |
| Q-R21 | `DEC-QUANTITATIVE-0021` | Introduce pyconformal as a production dependency | Defer | decision | -- | active (deferral) |
| Q-R22 | `DEC-QUANTITATIVE-0022` | Replace the existing classification architecture | Reject | decision | -- | active (rejection) |
| Q-R23 | `DEC-QUANTITATIVE-0023` | Disrupt the current 1D critical path | Reject | decision | clarified by S23 and R39 [semantic] | active (rejection) |
| Q-R24 | `DEC-QUANTITATIVE-0024` | Run isolated quantitative qualification in parallel | Adopt | decision | clarified by S23 [semantic] | active |

## 4. Ruling 975b371e, part A: D1 to D18 (section 42)

| Id | Decision | Disposition | Class | Relations | Effective state |
|---|---|---|---|---|---|
| D1 | Simultaneous calibration-conditional rank certification | Adopt with marginal-rank floor | new decision | refined by S02, S03, S04; restricted by S05; refined by P10, P11, P12 and R16, R17, R18; restricted by CO-02 [semantic] | active, as refined |
| D2 | Controlled molecular-effect discovery | Adopt; permit qualified alternatives to conformal selection | new decision | refined by S07, S08, S09, S10; P13, P16, P17, P18, P19; R19, R20, R23, R24, R25; extended by CO-03, CO-17, CO-18, CO-21 [semantic] | active |
| D3 | Conditional calibration over overlapping groups | Adopt; separate from dependence qualification | new decision | refined by S11, S12, S13; mathematical requirement S14 [semantic] | active |
| D4a | Typed infinite scores | Adopt with member and group identity | new decision | -- | active |
| D4b | Variance-adaptive betting | Adopt under compatible estimands and sampling assumptions | new decision | restricted by S17, S18 (C1 stays primary for heterogeneous independent bounded means); restricted by P20, R26, R27; refined by CO-04 and CO-19 [semantic] | active, restricted |
| D5 | Unified statistical guarantee authority | Adopt | new decision | replaced by S01: theorem-bound certificates consumed by the existing claims authority, not a standalone authority (part B, section 4, finding A) [explicit by subject] | superseded by S01 |
| D6 | Statistical error-budget ledger | Adopt | new decision | extended by CO-05 [semantic] | active |
| D7 | Canonical hypothesis-family identity | Adopt | new decision | extended by R02, R03 [semantic] | active |
| D8 | Certified rank-vector optimization | Adopt as staged research | new decision | refined by S06; restricted by P11, P12, R18; global rank optimality not pursued yet (b08e4996, part 1, section 10.2) [semantic] | active (staged research) |
| D9 | Discovery-resolution feasibility authority | Adopt | new decision | refined by P16, R23 [semantic] | active |
| D10 | Selected-effect interval reliability | Adopt as Q5 research | new decision | -- | active (research) |
| D11 | Group-family feasibility and support analysis | Adopt | new decision | refined by S12, S13 [semantic] | active |
| D12 | Conservative calibration for partially identified outcomes | Adopt | new decision | refined by S07, S16, P14, R21; extended by CO-20 [semantic] | active |
| D13 | Sequential discovery policies | Research | new decision | -- | active (research) |
| D14 | Multilevel mechanistic discovery error control | Research | new decision | -- | active (research) |
| D15 | Guarantee composition and noncomposition registry | Adopt | new decision | extended by S08 ("This should be added to D15's noncomposition rules", part B, section 9.1) [explicit] | active |
| D16 | Prospective discovery ledger | Adopt | new decision | extended by R32, R33 [semantic] | active |
| D17 | Efficient conditional-calibration algorithms | Research after reference qualification | new decision | -- | active (research) |
| D18 | Scientific information gain and discovery efficiency | Advanced research | new decision | -- | active (research) |

Two further rulings of part A: section 42.1 replaces the loose WIS (weighted interval score) range constant 28/19 with
the sharp constant 1 for the symmetric quantile grid and bounded-support convention, keeping both derivations (active;
generalized by S15); section 42.2: conformal selection, conditional calibration and betting inference are not promoted
beyond their qualified sampling assumptions (active).

## 5. Ruling 975b371e, part B: S01 to S24 (section 28)

| Id | Amendment | Disposition | Class | Relations | Effective state |
|---|---|---|---|---|---|
| S01 | Replace a standalone guarantee authority with theorem-bound certificates consumed by the existing claims authority | Adopt | replacement | replaces D5 [explicit by subject] | active |
| S02 | Correct repeated-endpoint joint-rank behavior | Adopt | mathematical qualification requirement | of D1 | active |
| S03 | Preserve nominal marginal rank floors | Adopt | clarification | of D1 (its disposition already keeps the marginal floor) | active |
| S04 | Support heterogeneous coverage tolerances across levels | Adopt | refinement | of D1 | active |
| S05 | Separate scalar rank reliability from weighted hierarchical group-risk reliability | Mandatory | mathematical qualification requirement | restricts D1 and Q-R12 to their theorem's scope | active |
| S06 | Optimize rank vectors using independently frozen scientific utility | Research | refinement | of D8 | active (research) |
| S07 | Introduce conservative censored-outcome discovery evidence | Research with validity qualification | refinement | of D2 and D12; adopted with a declared assumption by P13 | active, as refined by P13 |
| S08 | Refuse automatic FDR inheritance after arbitrary filtering | Mandatory | refinement | of D15 [explicit] | active |
| S09 | Introduce theorem-specific exposure policies | Adopt | implementation requirement | of D2 (the analysis contract's exposure policies) | active |
| S10 | Qualify dependence-robust discovery comparators | Adopt | refinement | of D2 | active |
| S11 | Separate context, sampling and leakage groups | Mandatory | refinement | of D3 and Q-R11 | active |
| S12 | Publish conditional-calibration support and informativeness | Adopt | implementation requirement | of D3 and D11, enforced by the claims authority | active |
| S13 | Qualify group-function basis reduction | Research | refinement | of D3 and D11 | active (research) |
| S14 | Preserve theorem-specific solver and tie semantics | Mandatory | mathematical qualification requirement | of D3 | active |
| S15 | Adopt the general sharp weighted pinball-score bound | Adopt | refinement | of the WIS ruling (part A, section 42.1) | active |
| S16 | Develop direct partially identified paired-loss contrasts | Adopt as research | refinement | of D12; refined by P15 and R22 | active (research) |
| S17 | Distinguish common-mean, finite-population and computational betting | Mandatory | refinement | of D4b | active |
| S18 | Preserve C1 for heterogeneous independent bounded means | Mandatory | clarification | of D4b | active |
| S19 | Establish biological transportability experiments | Research | new decision | -- | active (research) |
| S20 | Introduce evidence-acquisition utility research | Advanced research | new decision | extends Q-R20 and D18 | active (advanced research) |
| S21 | Establish mechanistic contradiction and falsification experiments | Adopt | new decision | extends D14 and D16 | active |
| S22 | Add scientific progress metrics | Adopt | new decision | -- | active |
| S23 | Preserve the 1D critical path and three parallel tracks | Mandatory | clarification | of Q-R23 and Q-R24 | active |
| S24 | Avoid duplicated statistical and scientific authorization authorities | Mandatory | clarification | of S01; restated by R11 | active |

## 6. Ruling 975b371e, part C: X01 to X16 (section 32)

| Id | Recommendation | Class | Relations | Effective state |
|---|---|---|---|---|
| X01 | Replace blanket sequential expansion restrictions with dependency-directed eligibility | new decision | refined by P26, R09, R10 [semantic] | active |
| X02 | Permit isolated advanced research immediately | new decision | refined by R10 [semantic] | active |
| X03 | Establish explicit developmental gates G0 to G5 | new decision | superseded by P03, P04, R07 and CO-13: Thresholds I to III with obligation-level dispositions [explicit] | superseded; every obligation dispositioned in `docs/research/PORTFOLIO.md`, section 4 |
| X04 | Use 1D-2 as the principal major-program expansion review | new decision | refined by part D, section 21: the earliest formal expansion point is 1D-2 + Q0 to Q1 + applicable Q2 [semantic] | active, as refined |
| X05 | Do not require completion of Q7 before establishing another program | new decision | restated by part D, section 21 [semantic] | active |
| X06 | Prefer distinct scientific programs over indefinite expansion of the Q-series | new decision | implemented by the ten programs (dda67483, part 2, section 35) | active |
| X07 | Prepare the mechanistic and causal discovery program now | new decision | `PRG-CAUSAL` preparatory research | active |
| X08 | Formally establish the M-series after G2 qualification | new decision | refined by part D, sections 4.3 and 19: `PRG-CAUSAL` at `GATE-I`, which G2 corresponds to (dda67483, part 1, section 8) [semantic] | active, as refined |
| X09 | Prepare a targeted biological representation research program in parallel | new decision | `PRG-MULTIMODAL` targeted research | active |
| X10 | Establish substantial experimental and perturbation research after G3 | new decision | refined by part D, sections 5.3 and 19: `PRG-PERTURBATIONAL` at `GATE-II`, which G3 corresponds to (identical wording) [semantic] | active, as refined |
| X11 | Use asthma as an early integrated mechanistic vertical slice | new decision | extended by CO-14 and CO-23: `STUDY-ASTHMA-001` [semantic] | active |
| X12 | Preserve shared identity, evidence, inference and claims authorities | clarification | restated by S24 and R11 | active |
| X13 | Protect capacity for both scientific results and advanced research | new decision | planning heuristics, not measurements (evaluation cn, finding A5) | active |
| X14 | Permit earlier expansion when it removes blockers or captures valuable scientific opportunities | new decision | restated by part D, section 17 [semantic] | active |
| X15 | Require program-specific scientific promotion criteria | new decision | the activation matrix's scientific-promotion column (part D, section 7) and the claims authority [semantic] | active |
| X16 | Measure maturity through independently demonstrated scientific capabilities | new decision | refined by P26 and R09 [semantic] | active |

Part D (section 21) answers when programs begin: preparatory research now; isolated major-program research now where
dependencies permit; formal activation of another major computational program after 1D-2, Q0 to Q1 and applicable Q2;
first, causal mechanistic inference and identification (`PRG-CAUSAL`); a deeply integrated biological program after Q4
and applicable Q5; next, perturbational and interventional biology (`PRG-PERTURBATIONAL`); substantial translational
expansion after independent mechanistic and prospective validation; completing Q0 to Q7 is not required. The gate
criteria themselves are in `docs/research/PORTFOLIO.md`, section 3.

## 7. Ruling dda67483, part 1: P01 to P26 (section 33)

| Id | Decision | Class | Relations | Effective state |
|---|---|---|---|---|
| P01 | Adopt namespaced canonical identifiers. | new decision | refined by R04, R05; implemented by CO-12 and ADR-0006, section 3 | active |
| P02 | Preserve historical references through contextual aliases. | new decision | refined by R04; implemented by CO-12 and ADR-0006, section 4 | active |
| P03 | Adopt Thresholds I to III as the sole portfolio expansion framework. | new decision | supersedes X03; refined by R07; implemented by CO-13 and ADR-0006, section 6 | active |
| P04 | Reconcile G0 to G5 obligations individually before retiring the competing framework. | new decision | refined by R07; implemented by CO-13 and `docs/research/PORTFOLIO.md`, section 4 | active |
| P05 | Separate developmental phase from assurance state. | new decision | extended by R08 (two dimensions become four) | active, as extended by R08 |
| P06 | Bind qualification to specification, population, evidence and authority. | new decision | refined by R09 | active |
| P07 | Represent dependencies at the capability level. | new decision | implemented by `docs/research/PORTFOLIO.md`, section 5 | active |
| P08 | Keep the initial ROADMAP integration documentation-only. | new decision | restated by R37; implemented by this documentation-only delivery | active |
| P09 | Proceed with set tc unchanged. | new decision | restated by R38 | satisfied: set tc merged unchanged on 2026-12-08 (pull request #99) |
| P10 | Adopt the corrected joint-rank oracle and improved feasible vector. | refinement | of D1 and S02; refined by R16; restricted by CO-02 | active |
| P11 | Separate feasibility, local optimality and global optimality claims. | refinement | of D1 and D8; refined by R17, R18 | active |
| P12 | Prevent calibration-outcome-dependent rank optimization without appropriate justification. | mathematical qualification requirement | of D8 | active |
| P13 | Adopt censored surrogate discovery under precise containment and exchangeability assumptions. | refinement | of S07 and D12; refined by R19 | active |
| P14 | Distinguish deterministic censoring from statistical measurement uncertainty. | clarification | of D12; refined by R20, R21 | active |
| P15 | Prefer direct paired-contrast enclosures. | refinement | of S16; refined by R22 | active |
| P16 | Record finite discovery resolution before expensive fitting. | refinement | of D9; refined by R23 | active |
| P17 | Retain randomized discovery as a separately identified research instrument. | new decision | -- | active (research) |
| P18 | Adopt simultaneous FDP bounds for exploratory filtering. | refinement | of S08; refined by R24 | active |
| P19 | Qualify local intersection tests for the applicable dependence structure. | mathematical qualification requirement | of P18; refined by R24, R25 | active |
| P20 | Reject common-mean betting for the running heterogeneous-mean estimand. | restriction | of D4b; refined by R26, R27 | active |
| P21 | Distinguish theorem validity from simulation evidence. | clarification | -- | active |
| P22 | Introduce theorem-to-instrument applicability contracts through existing authorities. | implementation requirement | refined by R15 | active |
| P23 | Distinguish valid vacuity from execution failure. | clarification | -- | active |
| P24 | Evaluate new programs by scientific leverage and opportunity cost. | new decision | -- | active |
| P25 | Preserve the distinction between computational agreement and independent biological evidence. | clarification | refined by R12, R13, R14 | active |
| P26 | Activate future major programs according to actual capability dependencies. | refinement | of X01 and X04; refined by R09, R10 | active |

## 8. Ruling dda67483, part 2: R01 to R40 (section 41)

| Id | Decision | Class | Relations | Effective state |
|---|---|---|---|---|
| R01 | Retain the federated portfolio architecture. | clarification | retains part 1, section 10 | active |
| R02 | Add scientific questions as first-class semantic entities. | new decision | extends D7 | active |
| R03 | Separate questions, hypotheses, estimands, methods, results and claims. | new decision | extends D7 | active |
| R04 | Adopt typed canonical identifiers with contextual historical aliases. | refinement | of P01, P02; implemented by CO-12 | active |
| R05 | Separate semantic identity from content identity and revision. | refinement | of P01 | active |
| R06 | Introduce scoped decision succession. | new decision | refined by CO-01; ADR-0006, section 5 | active |
| R07 | Consolidate G0 to G5 into the existing Thresholds I to III framework. | refinement | of P03, P04; implemented by CO-13 | active |
| R08 | Separate phase, qualification, availability and authorization. | refinement | of P05 | active |
| R09 | Derive readiness from applicable evidence and dependencies. | refinement | of P06, P26 | active |
| R10 | Allow independent preparatory research without premature program activation. | refinement | of P26 and X02 | active |
| R11 | Preserve existing scientific authorities. | clarification | of S24 and X12 | active |
| R12 | Represent evidence ancestry and known dependence. | new decision | refined by CO-09 | active |
| R13 | Reject scalar evidence independence as a universal scientific representation. | new decision | -- | active |
| R14 | Distinguish absence of known overlap from established independence. | clarification | of R12; refines P25 | active |
| R15 | Qualify instruments by estimand and applicable theorem. | refinement | of P22 | active |
| R16 | Adopt the corrected joint rank law and improved local candidate. | refinement | of P10; restricted by CO-02 | active |
| R17 | Distinguish numerical approximation from certified enclosure. | refinement | of P11 and P21 | active |
| R18 | Separate feasibility from optimization optimality. | refinement | of P11 | active |
| R19 | Generalize censored discovery to deterministic admissible sets. | refinement | of P13 | active |
| R20 | Preserve unresolved biological observations. | implementation requirement | of P14 | active |
| R21 | Distinguish deterministic from probabilistic measurement intervals. | refinement | of P14 | active |
| R22 | Prefer direct joint score-contrast enclosures. | refinement | of P15 | active |
| R23 | Introduce discovery resolution as a prefit design diagnostic. | refinement | of P16 | active |
| R24 | Qualify simultaneous FDP procedures by local-test dependence assumptions. | refinement | of P18, P19 | active |
| R25 | Retain a dependence-robust closed-testing reference. | refinement | of P19; extended by CO-03 | active |
| R26 | Reject common-mean inference for heterogeneous running-mean targets. | refinement | of P20 | active |
| R27 | Retain an independent conservative sequential reference. | refinement | of P20; refined by CO-04 | active |
| R28 | Introduce competing mechanistic hypothesis contracts. | new decision | -- | active |
| R29 | Develop mechanism discrimination as a flagship capability. | new decision | -- | active |
| R30 | Use mature causal systems before building proprietary causal infrastructure. | new decision | -- | active |
| R31 | Introduce experiment discrimination before unsupported probabilistic experiment optimization. | new decision | refined by CO-11 | active |
| R32 | Establish prospective sealed scientific predictions. | refinement | of D16 | active |
| R33 | Represent evidence availability and ingestion time separately. | implementation requirement | of R32 | active |
| R34 | Introduce portfolio-level research exposure tracking. | new decision | refined by CO-10 | active |
| R35 | Adopt minimum sufficient qualification for declared scientific purposes. | new decision | -- | active |
| R36 | Investigate dependency-aware differential qualification without weakening current controls. | new decision | -- | active (research; current full-suite procedures stay until a narrower policy is adopted) |
| R37 | Keep the initial portfolio integration documentation-only. | clarification | of P08 | active |
| R38 | Do not modify set tc for these expansion decisions. | clarification | of P09 | satisfied: set tc merged unchanged on 2026-12-08 |
| R39 | Preserve the existing critical path toward canonical isolation and strict evaluation. | clarification | of S23 and Q-R23 | active |
| R40 | Prioritize a bounded quantitative molecular-effect milestone when authorized. | new decision | extended by CO-15 | active |

## 9. Ruling b08e4996

### 9.1 Evaluation co's refinements RF1 to RF8 (part 1, section 7)

| Id | Refinement | Disposition | Additional requirement | Class | Relations | Effective state |
|---|---|---|---|---|---|---|
| RF1 | Exact joint rank certification | Adopt | Bind the common score axis and sampling design | refinement | restricted by CO-02 | active |
| RF2 | Fast closed testing | Adopt | Collapse the Bonferroni calculation further; qualify e-value closure | refinement | extended by CO-03 | active |
| RF3 | Running-mean empirical Bernstein | Adopt as a reference | Add exact rational AM-GM and constrained-product alternatives | refinement | the primary candidate becomes the AM-GM envelope (CO-04); RF3 is a reference arm | active as a reference arm |
| RF4 | Implication-based dispatch | Adopt | Use scoped logical requirements rather than an unrestricted implication lattice | refinement | -- | active |
| RF5 | Unit-level evidence overlap | Adopt | Separate qualified linkage, provenance, and statistical independence | refinement | refined by CO-09 | active |
| RF6 | Portfolio, exposure, discrimination | Adopt | Strengthen multi-experiment design and exposure semantics | refinement | refined by CO-10, CO-11 | active |
| RF7 | Clause succession | Adopt with modification | No automatic resurrection | refinement | modified by CO-01 (no automatic resurrection) | active, as modified |
| RF8 | Nonvacuous negative control | Adopt | Bind test obligations to the scientific failure they are intended to detect | refinement | -- | active |

### 9.2 CO-01 to CO-16 (part 1, section 39)

| Id | Decision | Class | Relations | Effective state |
|---|---|---|---|---|
| CO-01 | Permanent withdrawal; explicit reinstatement through a new revision | new decision | modifies RF7; refines R06; ADR-0006, section 5 | active |
| CO-02 | Bind the joint-rank certificate to its common scalar conformity axis | restriction | of D1, P10, R16 and RF1; refined by CP-1 (8be995f2, CQ-03) and CR-1 | active |
| CO-03 | Qualify arithmetic-mean e-value closed testing | new decision | extends R25 and RF2 | active |
| CO-04 | Qualify exact AM-GM running-mean envelopes; box-constrained envelopes as stronger research | refinement | of R27 and RF3, within the scope of D4b; its open box-constrained question closed by CP-5 (8be995f2, CQ-03) | active |
| CO-05 | Extend exact alpha arithmetic with family-level allocation governance | refinement | extends D6 | active |
| CO-06 | Consolidate calibration integrity repairs around one authoritative representation | implementation requirement | the calibration authority repair | active |
| CO-07 | Investigate and qualify inherited pip configuration and exclusive installation boundaries | implementation requirement | the installer's environment boundary (the workflow-hygiene delivery); refined by CP-2 (8be995f2, CQ-03) and CR-4 | active |
| CO-08 | Separate pre-fit scientific authorization from actual fitted-artifact certification | refinement | of the readiness gates; `GATE-I` fit authorization | active |
| CO-09 | Separate provenance, dependence, and mechanistic graph semantics | refinement | of R12 and RF5 | active |
| CO-10 | Expand exposure governance from chronology to qualified information flow | refinement | of R34 and RF6 | active |
| CO-11 | Qualify complementary experiment-portfolio optimization | refinement | of R31 and RF6 | active |
| CO-12 | Reconcile program and capability identities through contextual aliases | implementation requirement | of P01, P02, R04; ADR-0006, sections 3 and 4 | active |
| CO-13 | Retain one high-level gate system with obligation-level historical reconciliation | implementation requirement | of P03, P04, R07; ADR-0006, section 6 | active |
| CO-14 | Advance the first asthma investigation as a bounded parallel scientific lane | new decision | extends X11; `STUDY-ASTHMA-001` | active |
| CO-15 | Prioritize an independent quantitative molecular-assay pilot after its own prerequisites | new decision | extends R40 | active |
| CO-16 | Preserve the existing scientific training and deployment refusals until their authorities are qualified | clarification | the existing training and deployment refusals (`docs/ROADMAP.md`, section 5) | active |

### 9.3 CO-17 to CO-23 (part 2, section 1)

| Id | Decision | Integration priority | Class | Relations | Effective state |
|---|---|---|---|---|---|
| CO-17 | Bind every genome-wide confirmation to the complete sealed hypothesis family | Before the asthma confirmation analysis | implementation requirement | `STUDY-ASTHMA-001`; the analysis contract and the confirmation authority; extended by CQ-10 and CR-3 | active |
| CO-18 | Introduce resource-bounded p-value transport and certified Holm inversion over numerical enclosures | Statistical qualification | new decision | refined by CP-3 (8be995f2, CQ-03) and CQ-16 | active |
| CO-19 | Qualify adaptive, unequal-probability, model-assisted finite-population confidence sequences | Statistical research; subsequent assay pilot | new decision | refined by CP-4 (8be995f2, CQ-03), CQ-14 and CQ-16 | active |
| CO-20 | Introduce contamination-robust rank and weighted-mass calibration for uncertain molecular outcomes | Quantitative program | new decision | extends D12 | active |
| CO-21 | Add prespecified locus-weighted confirmation and directional partial-conjunction testing | Disease-gene research | new decision | successor research to `STUDY-ASTHMA-001` (CO-23) | active |
| CO-22 | Preserve experimentally measured molecular entities separately from their computationally projected representations | Molecular evidence admission | new decision | molecular evidence admission | active |
| CO-23 | Establish explicit science-delivery dependencies and bounded completion criteria for the first asthma investigation | Immediate ROADMAP reconciliation | new decision | `docs/research/PORTFOLIO.md`, section 7; extended by CQ-08 to CQ-13, CR-2, CR-6 and CR-7 | active |

## 10. Evaluation cp's refinements, as ruled (8be995f2, CQ-03, part 1, section 5)

Classification and decision are copied from the ruling; CP-2 is engineering correctness, CP-5 a measured decision
against further implementation.

| Id | Classification | Decision | Class | Relations | Effective state |
|---|---|---|---|---|---|
| CP-1 | Mathematical qualification | Adopt dependence-robust rank allocation | mathematical qualification requirement | refines CO-02; `CAP-CONFORMAL-JOINT-TOLERANCE` gains a separate-axis profile; certified optimal among all dependence-robust allocations by CR-1; scope narrowed by CQ-16 | active |
| CP-2 | Engineering correctness | Implement within workflow hygiene | implementation requirement | refines CO-07 (engineering correctness, not research); the bootstrap refined by CR-4 | active (the workflow-hygiene delivery) |
| CP-3 | Numerical qualification | Adopt source-rounding semantics and certified enclosures | mathematical qualification requirement | refines CO-18; scope narrowed by CQ-16 (representation enclosure is not statistical validity) | active (the statistical qualification unit) |
| CP-4 | Statistical research | Adopt certified range-optimal sampling as a research instrument | new decision | refines CO-19; refined by CQ-14 (integer tickets) and CQ-16 | active (research instrument) |
| CP-5 | Research disposition | Decline further production development of the box-constrained arm | clarification | closes the box-constrained question CO-04 left open; the mathematical reference is kept, no production implementation | active (measured rejection) |

## 11. Ruling 8be995f2: CQ-01 to CQ-17

### 11.1 CQ-01 to CQ-09 (part 1, section 19)

| Id | Decision | Class | Relations | Effective state |
|---|---|---|---|---|
| CQ-01 | Resolve the existing 1D program to `PRG-FOUNDATIONS` | clarification | resolves the 975b371e part C alias; `docs/research/PORTFOLIO.md`, section 2 | active |
| CQ-02 | Explicitly reconcile ADR-0001 document succession with ADR-0006 clause succession | refinement | supersedes ADR-0001's document-level currency sentence [explicit]; ADR-0007 | active |
| CQ-03 | Adopt CP-1 to CP-5 with differentiated engineering and research dispositions | new decision | rules CP-1 to CP-5 (section 10) | active |
| CQ-04 | Retire the tracked ROADMAP DOCX and in-place generation contract | implementation requirement | resolves ROADMAP-DOCX-STALE-1; `scripts/make_roadmap_docx.py` | satisfied by set cr |
| CQ-05 | Preserve the four ruling texts through the existing records ontology, subject to disclosure admission and exact-byte verification | implementation requirement | preservation of the owner's rulings; extended by the owner's answers of 2026-12-09 (restricted custody; a fifth ruling); ADR-0007, section 3 | active (the ruling-preservation delivery) |
| CQ-06 | Separate pre-fit implementation qualification, population isolation, authorization, and post-fit certification | clarification | of `CAP-FIT-AUTHORIZATION` and CO-08; `docs/research/PORTFOLIO.md`, section 5 | active |
| CQ-07 | Preserve the descriptive status of the decision projection; qualify structural validation separately | clarification | of ADR-0006 (descriptive projection); bounds structural validation | active |
| CQ-08 | Advance asthma acquisition using the newly verified accession, burden-mask description, and FinnGen endpoint definition | new decision | extends CO-23; `STUDY-ASTHMA-001` source acquisition | active |
| CQ-09 | Preserve source-selection chronology and the separation of reproduction, extension, and confirmation | implementation requirement | extends CO-23 and CO-17 | active |

### 11.2 CQ-10 to CQ-17 (part 2, section 21)

Part 2's register opens with "CQ-01 to CQ-09: Retained: Existing delivery sequence".

| Id | Decision | Placement | Class | Relations | Effective state |
|---|---|---|---|---|---|
| CQ-10 | Bind the sealed contract, actual execution, and scientific endpoint | Asthma execution boundary | implementation requirement | extends CO-17; refined by CR-3 | active (before the first benchmark result) |
| CQ-11 | Acquire publisher-designated DANDELION reproducibility code and resolve burden-source provenance | Asthma source acquisition | implementation requirement | extends CQ-08; refined by CR-6 | active |
| CQ-12 | Exact stratified reference-recovery decomposition | Secondary disease-gene sensitivity analysis | new decision | secondary diagnostic; complemented by CR-2 | active (secondary) |
| CQ-13 | Sharp bounds over permitted reference revisions | Existing endpoint authority | new decision | secondary diagnostic of the existing endpoint authority | active (secondary) |
| CQ-14 | Certified integer implementation of optimized acquisition probabilities | CP-4 statistical qualification | refinement | of CP-4 | active (research) |
| CQ-15 | Sequential inference over interval-observed finite-population outcomes | Subsequent assay and adjudication research | new decision | successor assay and adjudication research | active (research) |
| CQ-16 | Narrow optimality and applicability claims | Statistical qualification records | clarification | narrows the claims of CP-1, CP-3, CP-4 and CP-5 | active |
| CQ-17 | Dependency-based execution sequencing and scoped evidence reuse | Existing project governance | clarification | of P08 and R36: dependency-based sequencing; the full-suite requirement stays | active |

## 12. Evaluation cr's refinements CR-1 to CR-7 (2026-12-09)

Adopted by evaluation cr under the owner's standing instruction; open to the owner's revision. Each was measured; the
code and its observed run are in the evaluation's reference package.

| Id | Refinement | Relation | Placement | Effective state |
|---|---|---|---|---|
| CR-1 | The minimum total rank under INDEPENDENT axes (a lower bound for every dependence-robust construction) equals the Frechet total, 4,516, with the same vector: the CP-1 allocation is optimal among all dependence-robust per-axis rank vectors | refines CP-1 and CQ-16 | `CAP-CONFORMAL-JOINT-TOLERANCE` | active |
| CR-2 | Discordant-conditional exact stratified analysis with an ascertainment odds parameter Gamma (Fisher noncentral hypergeometric); needs exchangeability only between the two discordant classes of a stratum; Gamma* is the exact conditional lower confidence bound of the common odds ratio | complements CQ-12 | `STUDY-ASTHMA-001` secondary diagnostics | active (secondary) |
| CR-3 | The endpoint is identified by the symbol-closure digest of `recovery_contrast`; the run intent's contract, environment and tree are compared with the sealed contract, the observed environment and the running checkout; an impossible count is refused | refines CQ-10 | the asthma execution boundary | active |
| CR-4 | The qualified pip installs itself from the verified wheel into an environment created without pip, offline, isolated, in an allow-listed environment; the bundled pip (25.0.1 on the owner's Python 3.12.10, which has no `--resume-retries`) never runs | refines CP-2 and CO-07 | the workflow-hygiene delivery | active |
| CR-5 | Measured preservation facts: privacy scan clean for five rulings; two lack a final newline; tracking parameters and drafting-environment links counted | refines CQ-05 | the ruling-preservation delivery | active |
| CR-6 | Three implementation identities (publisher code, CRAN 0.1.0, the extension) are compared; the publisher's output is a 21-gene set, so a complete ranking must be established for Delta H(20) | refines CQ-11 | asthma source acquisition | active |
| CR-7 | Reference evidence derived from the DANDELION publication (its nominations and validations) is adjudicated as dependent; a temporal-holdout reference stratum as a prespecified secondary | refines CO-23 (reference independence) | `STUDY-ASTHMA-001` | active |
