# GenAssoc / genomic-variant-classifier - Living Roadmap

**Version: 2026-12-10 (v28: set ct -- workflow hygiene: the WMI containment of the legacy Windows runtime, every child pytest launched, plugin-scoped and kept whole, pip from its verified wheel under one isolation policy, Requires-Python judged on the actual interpreter, the installer's preflight and reservation; four defects registered)  |  Owner: Monzia Moodie**

Repo: github.com/monzia-moodie-repo-projects/genomic-variant-classifier

*Authoritative source of truth for PRESENT STATE and INTENDED FUTURE. History is not kept here: it is in the two
archives below, in `docs/CHANGELOG.md` (newest first, one entry per session) and in `docs/sessions/`.*

> **AUTHORITY SUCCESSION, 2026-11-16 (owner ruling aa999b96, section 20).** The predecessor of this document is
> preserved verbatim at
> [`docs/archive/legacy/ROADMAP_2026-08-23_to_2026-11-16.md`](docs/archive/legacy/ROADMAP_2026-08-23_to_2026-11-16.md) --
> 118,940 bytes, 1,192 lines, git blob object identifier `771a678b5512a8616df31079eb4fdf98847b218c`, byte-identical to
> what was live at `1fba4cb8`. It had reached 99.1% of the 120,000-byte bound that `tests/unit/test_roadmap_claims.py`
> enforces, almost all of it a dated changelog (2026-09-23 to 2026-11-15). The ruling: preserve the bytes, write a
> concise living roadmap, and do NOT raise the bound.
>
> **The first succession, 2026-08-23.** Its predecessor is preserved verbatim at
> [`docs/archive/legacy/ROADMAP_2026-03_to_2026-08-22.md`](docs/archive/legacy/ROADMAP_2026-03_to_2026-08-22.md) --
> 466,826 bytes, git blob object identifier `990088a61365ef3de3a02fd34327c7c5f3134731`, byte-identical to what was live
> at `f2b93ff`.
>
> **Nothing was deleted.** Git blobs are content-addressed: identical bytes yield the identical object identifier
> regardless of path, and the test re-derives both identities from the bytes on disk on every run.

# 1. Project identity & goals

GVC investigates human variant effects, disease-gene associations and candidate molecular mechanisms. Its
variant-prediction subsystem is an ACMG/AMP-style (American College of Medical Genetics and Genomics / Association for
Molecular Pathology) variant pathogenicity classifier over a ClinVar GRCh38 table of 4,399,089 variants after cleaning,
of which 1,490,324 are binary-labelled under the current review-status policy (both measured 2026-07-24,
docs/measurements/), 91 features, 13-model ensemble whose one authoritative score is the stored convex blend (exact
kernel; the logistic stacker is a research candidate) + STRING-DB GNN + KAN. The four protein-structure features are
quarantined (`quarantine_policy.py`).

**Dual goal (both first-class):** classify variants and infer disease categories and phenotypes; and empirically measure,
compare and validate machine-learning algorithms on large complex data, including KAN (Kolmogorov-Arnold Network), GNN
(graph neural network) and GraphGPS, even at small performance differences.

**Research questions.** How variant effects depend on molecular context; which genes warrant disease-specific follow-up;
which molecular consequence an observation supports; and which predictive methods generalise across populations and
genes, and why they fail. A prediction concerns a variant in a defined context, a gene ranking prioritises follow-up,
and a mechanism needs independent biological evidence. Disease and phenotype attribution and functional-assay validation
are research objectives, not current claims.

**Disease-gene inference (the science stage, `inference/`; its history is in the predecessor archive, entries of
2026-10-04 to 2026-10-09).** Ranking and confirmation are separate operations: an adapter for the DANDELION R package
ranks genes by their minimum pair score over a frozen pair plan (DANDELION 0.1.0, igraph and qvalue are pinned in
`renv.lock`, R 4.6.1), and an exact gene-level conjunction test with inclusive Holm adjustment confirms. The first
application is planned: asthma (FinnGen J10_ASTHMA, provisional), with burden-only ranking as the comparator and Delta
H(20), known-positive recovery among each method's top 20 genes, as the primary endpoint. No analysis contract is sealed
and the comparison has not been run: the repository holds no contract or run record.

**Default stance: implement / keep / study. Never drop models or features on marginal-AUROC grounds.**

# 2. Phase model and maturity

| **Phase** | **Name** | **Scope** | **State** |
| --- | --- | --- | --- |
| F | Foundation | Bug-fixed core, ensemble + GNN + KAN, real ClinVar | DONE (engineering) |
| D | Data expansion and scientific repair | Package 1D: information admission, evidence semantics, isolation | IN PROGRESS |
| P | Performance/infra | Polars layer; Rust inference service | NOT STARTED |
| A | Advanced modeling | Julia training, VAE, Bayesian UQ, GraphGPS | NOT STARTED |
| X | Productionization | REST API, Docker, clinical evaluation and report | NOT STARTED |

"Foundation: DONE" is an ENGINEERING statement (owner ruling 7f4b69d0, section 15). Engineering maturity -- correct and
loud execution, reproducible locked environments, content-bound artefacts and exact rosters, guarded delivery -- is
established. Scientific maturity is reported separately:

| Question | Scientific maturity | State (2026-11-16) |
|---|---|---|
| Is the target scientifically defined? | no | binary ClinVar label; clinical, gene-disease and molecular-effect targets not yet separated |
| Is the information regime enforced? | partly | every ensemble fit now declares an explicit fit context (stage 1D-1c.1C); admission of the fitted roster is still shadow: 47 names statically reachable unadmitted under the strict regime (docs/census/ADMISSION_SHADOW_1D1b2.json); enforcement is 1D-1c.4 |
| Is absence kept apart from evidence? | partly | epoch 2 of the feature builder (`gvc.features/2`) keeps the allele-frequency family NaN where unobserved, and each fitted member projects it inside its own fit; under absence epoch 1 fabricates a value for 89 of 91 features (docs/census/SOURCE_ABSENCE_1D1b2.json); epoch 2 removes the six AF features from that count, so 83 still do; the AF feed into production is set "av" |
| Is the evaluation population valid? | partly | splits are gene-disjoint by SYMBOL only; 327 of Run 15's 16,964 split components span partitions (docs/census/POPULATION_ISOLATION_1D1b4.json); canonical isolation is 1D-1d, grouping (a): every independently resolved HGNC locus (owner ruling aa999b96) |
| Is graph information source-bound? | no | shadow only (1D-1b.3, 1D-1b.4); the GNNs still build their graphs with the legacy code |
| Does performance generalise to held-out genes under the admitted regime? | not measured | the leakage-free baseline ladder (1D-2) is the next scientific milestone |
| Are molecular or clinical claims independently supported? | no | none is made; the claims authority exists in shadow (1D-1b.4) |

A source has three separate statuses, never one: IMPLEMENTED (the connector exists), SCIENTIFICALLY ADMISSIBLE (its
census disposition under a regime) and OPERATIONALLY POPULATED (a materialisation shows its values reach the rows).

# 3. Current state snapshot

**Every number here names the artifact it is read FROM, and is maintained against it.** The table is re-derived, not
frozen: `tests/unit/test_roadmap_claims.py` and `tests/unit/test_roadmap_counters_agree.py` fail on any drift.

| Quantity | Value | Measured from |
|---|---|---|
| Tabular feature contract | **91** | `EXPECTED_TABULAR_FEATURE_COUNT`, and `len(TABULAR_FEATURES)` agrees |
| Phase-2 features (declared, not yet computed) | **0** | `PHASE_2_FEATURES` is empty |
| Phase-4 features | 4 | `PHASE_4_FEATURES` |
| Sequence features | 1 | `SEQUENCE_FEATURES` |
| Base-model roster | **13** | `len(VariantEnsemble().base_estimators)` on a live instance |
| Registered agents | **22** | `Orchestrator._register_agents()` -> `_agent_registry` |
| Test suite | **10,391 collected** | `tests/EXPECTED_SUITE_SIZE`, and the README badge agrees |
| Feature-semantics epochs | 2 | `models/feature_semantics.py`: `gvc.features/1` (historical) and `gvc.features/2` (three-valued AF) |
| Strict admission | 55 features admitted, 47 entries not | `docs/census/ADMISSION_SHADOW_1D1b2.json` (36 features + 11 non-tabular information sources: 6 graph relations, 3 edge attributes, 2 supervision labels) |

**The roster is BUILT, not declared.** There is no roster constant; `_build_estimators` produces `base_estimators`.
Each member's measured missing-value capability is `models/member.py` `ESTIMATOR_CAPABILITIES`, re-measured by the suite.

# 4. Data sources

Wired and populated in Run 15: ClinVar (labels and cohort), gnomAD v4 (allele frequency, LOEUF, pLI, mis_z, syn_z),
AlphaMissense, SpliceAI, dbNSFP (SIFT, CADD, REVEL, GERP, PolyPhen), STRING-DB v12 (GNN), Reactome. Implemented but not
populated, or partial: ESM-2, PhyloP, GTEx, 1000 Genomes, dbSNP, OMIM, ClinGen, FinnGen, MaxEntScan, VEP coding context,
EVE, LOVD (tiny coverage). Quarantined: AlphaFold structure. Blocked: HGMD (paid; label leakage). The per-source history and
the candidate verdicts are in the archives.

The computational predictors (stage 1D-1c.2A, docs/census/PREDICTOR_SOURCES_1D1c2.json) are read from a dbNSFP index that
filled every absent SIFT, PolyPhen-2, REVEL and CADD score with its default before caching and reduced each transcript list
to an extreme (DBNSFP-INDEX-DEFAULT-BAKED-1, PREDICTOR-TRANSCRIPT-COLLAPSE-1). The raw dbNSFP 5.4a academic release
(CC BY-NC-ND 4.0, under the owner's licence) was acquired on 2026-11-18 and is held outside the checkout: the GRCh38 table's
MD5 equals the publisher's (d2ad53e1; SHA-256 90d57358); it is not yet qualified or consumed. The publisher's transcript-aware REVEL v1.3 (Zenodo 10.5281/zenodo.7072866, verified) is acquired and registered
(`revel_v1_3`), not yet consumed. The cohort declares no transcript; ClinVar's own Name does (COHORT-TRANSCRIPT-UNDECLARED-1).
dbNSFP 5.4a's table (508 columns, read on the owner's machine) carries per transcript the protein position (`aapos`), the
VEP consequence (`HGVSp_VEP`, Ensembl 116 = GENCODE v50), a `MANE` flag and the predictor scores, as aligned lists; it also
carries ClinVar's own annotation (nine `clinvar_*` columns, `clinvar_clnsig` the classification among them), which no
feature may read.

The allele-frequency source is typed in `information_sources/allele_frequency.py` (two logical sources in one file; the
strict selection, claim eligibility and arms A/B/C separate; docs/census/AF_REPAIR_1D1c1.json). Its primary statistic is a
mixed, unfiltered, ClinVar-ascertained extract; strict admission does not certify FILTER or denominator quality.

# 5. Current execution and next milestones

**Package 1D, stage 1D-1c (the scientific repair; owner rulings b937681e, 482cd291, 4bef3910, aa999b96):**

| Unit | State |
|---|---|
| 1D-1c.1 A, B -- column identity, typed AF evidence | MERGED 2026-11-16 (pull request #77) |
| 1D-1c.1C set "au" -- model-facing core: semantic epochs, fitted member projections (P capability-aware, C common fold median, B research arm), the member adapter, the fit context, serving through member projections | MERGED 2026-11-16 (pull request #78) |
| 1D-1c.1C set "au.1" -- corrective revision (owner ruling ff77015c): content-keyed code identity, the B1 sample verified at every transform and its claim corrected, deployment admitted per recorded fit protocol | MERGED 2026-11-17 (pull request #79) |
| 1D-1c.1C set "av" -- data-facing: the explicit qualified preparation (verified, declared sources; the strict AF selection fed to the single builder; the canonical epoch-2 matrix, content-addressed), the GRCh38 reference-status authority (content-addressed reuse; novel variants validated against the pinned sequence), rosters compiled by the admission authority, the source binding of a fitted ensemble, the fresh-process end-to-end proof (ruling aa999b96 revised section 15), the real-data record `docs/census/QUALIFIED_PREPARATION_1D1c1C.json`; REVISION C (owner ruling 6fa240c0): trust boundaries made exact -- the matrix and the reference status valid by construction and immutable, three identities (logical, representation, payload) and a two-level store with exclusive publication, source bytes re-hashed at consumption, the reference pin declared, exact replay labelled | MERGED 2026-11-18 (pull request #80) |
| 1D-1c.2A set "aw" -- the computational-predictor source audit (owner ruling e755519d): the publisher's REVEL v1.3 acquired and verified (MD5 as published, SHA-256 measured), the full dbNSFP index and the pilot's join measured, ABSENCE-AS-EVIDENCE-1 corrected (revision c, owner ruling ace92e09: 1,299,101 positives from no index score or an unmatched 0.5, of which 1,242,065 have no publisher score in the GRCh38 view -- 1,238,371 of those outside REVEL's domain -- and 57,036 have one), four defects registered with witnesses, three datasets registered, two label-blind CANDIDATE selections measured (ClinVar's preferred name by allele and amino-acid pair, 191,427 missense rows; the MANE Select transcript of the cohort's gene, 160,973; the 163 differing rows are policy disagreements, all with another amino-acid change), the append-only state SOURCE_ROW_WITHOUT_VALUE (counted only where it occurs, so no sealed record changes); the record `docs/census/PREDICTOR_SOURCES_1D1c2.json` | MERGED 2026-11-19 (pull request #81) |
| 1D-1c.2A the dbNSFP containment (the owner's containment ruling of 2026-11-21) -- the legacy reader refuses a configured source it cannot read, a raw table with repeated allele keys and a non-numeric, non-finite or out-of-domain score (`DbNSFPSourceError`) instead of returning defaults (DBNSFP-PARSE-FAILURE-SILENT-DEFAULTS-1 retired); an explicit source takes precedence over a sibling index and no cache is written; one chromosome normaliser in both interfaces, so a chromosome read first no longer hides the others | MERGED 2026-11-22 (pull request #82) |
| 1D-1c.2A the dbNSFP read follow-up (decision C of that ruling) -- chromosome membership by one normalisation, read by a literal set of the stored spellings (row groups pruned); stored keys normalised once; every source failure one error type with its cause; the index validated once per distinct value; every answer equal to the containment's | MERGED 2026-11-23 (pull request #83) |
| 1D-1c.2B the allele -> transcript -> protein-consequence qualification and transcript-aware REVEL (owner ruling ace92e09: a clinical-context arm from ClinVar's preferred name and a prespecified arm from the GRCh38 locus, candidates kept apart from qualified contexts, agreement a sensitivity cohort; the ruling of 2026-11-21: a publisher row binds only on the full consequence for the identical versioned transcript, and source observation, release consequence, protein comparison, selection and use are five separately auditable facts; research record aa.2 (2026-11-25 to 2026-11-27; research packages outside `src/`, nothing admitted): the AlphaMissense transcript partition of 82,332 product-transcript keys (82,213 distinct publisher transcripts) frozen, 78,325 keys compared on six facts by an independent reader that derives its own key universe, the other 4,007 keys excluded with a keyed reason (534 no publisher-release coding model, 2,864 no target model, 609 a non-coding target), the product census and the Run 15 AlphaMissense column measured (section 10); the Run 15 AlphaMissense four-arm feature shadow comparison (study GVC-SHADOW-RUN15-0606, 2026-11-28 to 2026-11-29; no model fitted): one verified publisher row for the MANE Select coding-sequence target keeps 138,188 of 189,517 historically supported nuclear values, never a higher one (section 10); its evidence record published 2026-11-30 -- the freezes, their RFC 3161 tokens, the approved root, the receipts and the frozen code and tests, with a disposition for every object the freezes name and a machine-checkable claims table (`records/measurements/preregistered-studies/REC-61d096aaf39043cda3a450d1a5ee1251`, reader guide `docs/measurements/MEASUREMENT_2026-11-30_run15-shadow-evidence-family-reader-guide.md`); the Run 15 score-free `no_source_row` census (study GVC-AM-NSR-CENSUS-1130) completed 2026-11-30 under C0: 49,183 study observations, 918,414 records including controls; deviation C0-D1 disclosed (evidence record `records/measurements/preregistered-studies/REC-2cb5d60494664529ab711816d589d1a4`, reader guide `docs/measurements/MEASUREMENT_2026-12-02_no-source-row-census-evidence-record-reader-guide.md`); the release-transfer census GVC-AM-NSR-TRANSFER-2612: its release selection T0 anchored 2026-12-02, the selected December 2026 `variant_summary` archive acquired 2026-12-03 and sealed in owner custody (section 10), its protocol T1 anchored 2026-12-04 (FreeTSA genTime 06:25:39 UTC; issue #88 comment 7403446567) and published by the second commit of the T1 delivery at `studies/GVC-AM-NSR-TRANSFER-2612/T1/` (protocol `GVC_T1_package_20261203/PROTOCOL.md`); executed 2026-12-05 under the execution authorization E0 `95fdd02a...` (FreeTSA genTime 12:05:46 UTC), attempt A1 completed and reconciled, result lock R0 `d3d68a92...` timestamped (genTime 14:05:01 UTC) and released: in the primary stratum every one of 29,229 `no_source_row` alleles has no canonical-transcript counterpart (C/N = 29,229/29,229; November 49,170/49,183), including 195 of 195 at targets elsewhere in the Run 15 ledger and 189 of 189 at previously unrepresented targets (section 10); its evidence record -- T0, E0, R0, the four anchor folders, the attempt's receipts, report.json, the reconciliation and entry-manifest results, the verification records and the independent recount, with one disposition for each of the 230 digests the four freezes name -- `records/measurements/preregistered-studies/REC-ccd9ee0fc88942ccbbaecdd01977989b`, reader guide `docs/measurements/MEASUREMENT_2026-12-05_transfer-T1-evidence-record-reader-guide.md`); 2C SIFT, PolyPhen-2 and CADD source qualification (from dbNSFP 5.4a, acquired 2026-11-18); 2D derived-feature semantics (epoch `gvc.features/3`); 2E qualification. 1D-1c.3 EVE identity and the 310-row population reconciliation; 1D-1c.4 enforced admission; 1D-1c.5 train-serve certification | AFTER |
| 1D-1d canonical leakage-disjoint evaluation (components on the full identity graph before any eligibility projection) | AFTER 1D-1c |
| 1D-2 the corrected strict baseline and the controlled comparisons (P, C, B, AF-free; source-shift; rare benign) | AFTER 1D-1d |

**Evaluation infrastructure, in parallel (no fit, no feature, source or admission change):**

| Unit | State |
|---|---|
| Reliability set 1R -- family-weighted class coverage with explicit support states; exact fixed-quota predicted-class deferral and truth-class routing (descriptive, not risk control); the Clopper-Pearson text corrected and a graded risk refused; four silent coercions in the coverage and calibration inputs removed | MERGED 2026-11-24 (pull request #85, main b7983ab6) |
| Set ax -- the evaluation-interface repairs (owner rulings 410b9765 and 3bebb5f6): risk control, the analysis contract's independence relationships, calibration and the conformal estimators. 19 defects registered with executable witnesses (`docs/census/EVALUATION_INTERFACE_DEFECTS_ax.json`); each repair removes its witness and registration and adds the inverted test | REGISTERED (commit 1); risk control REPAIRED (commit 2: typed evidence per grid point, certified and pointwise masks, non-monotonicity recorded); independence REPAIRED (commit 3: the contract records relationships between declared inputs, the claims authority's upstream rule decides); the estimator boundary REPAIRED (commit 4: probabilities, labels, the class axis and strata validated; per-class threshold provenance under a declared small-group rule); calibration REPAIRED (commit 5: bound completed-run values only, AUROC descriptive, declared split role and purpose with an exposure record for a final claim, unbound files refused and inspected only forensically, threshold provenance in the public report); all 19 repaired |
| Set ay -- source monitor (owner rulings of 2026-12-01, decision file 4354bec0): gnomAD (Genome Aggregation Database) 4.1.2 approved as the RELEASE-MONITORING BASELINE only (successor record `docs/approvals/APPROVAL_2026-12-01_gnomad-4.1.2.json`, supersedes the 4.1.1 record); `release/lr/` recognised exactly as the separately versioned gnomAD long-read product (interpretation semantics v2) | MERGED AND VERIFIED via pull request #92 at `4f8030a9`, tree `7602b6bf`. Source run 46796999731/1 produced a complete, reconciled observation with zero review items; verifier run 46797035982/1 published and acknowledged the decision on #27 (comment 7333120067). The two ay findings are resolved for that observation. Issue #27 remains open as the deployment-pinned decision register (the closure instruction of the 2026-12-01 record is superseded by `docs/measurements/DECISION_2026-12-02_issue-27-decision-register.md`). Issues #21 and #22 track qualification and adoption; production stays on v4.1 |
| Set bj -- the source-monitor decision register (owner decision of 2026-12-02 on issue #27, file 9480b75a): #27 retitled, its standing notice and the label's reserved description set by the owner-run block RT; the set-ay replay record (`records/verification/source-monitor-transitions/`, typed owner `repository_records/monitor_transition.py`: publication and observation replay established, scientific exposure not; both findings attributed to the policy amendment on byte-identical captures); C2 maintenance: one normalized decision renders the whole comment, a classification line, the specific refusal code in the delivery outcome, history replayed under the renderer that published it | MERGED AND VERIFIED via pull request #93 at `c403615d`, tree `dde66c60`; the after-merge verification, the branch deletion and the cleanup passed on the owner's machine 2026-12-02 |
| Set cd -- scientific interpretation and uncertainty authorities (owner rulings 8c4fbb16, b90a0592, 0f7f6db1 and 9e4b64f3, 2026-12-06): the claims authority's upstream independence rule bound to one sealed contract and one canonical document (CLAIMS-INDEPENDENCE-ORDER-1); open defects registered with executable witnesses (`docs/census/REGISTERED_DEFECTS_cd.json`, twelve); one conformal rank authority (`conformal/rank_policy.py`; CONFORMAL-RANK-NUMERIC-POLICY-1); grouped conformal as assignment regions (GROUPED-CONFORMAL-BOUNDARY-1); the probability simplex, randomization and calibration-score boundaries; APS tie policies as separately identified instruments (stable-v1 the default, strict-v1 a comparator, block-v1 a candidate) with tie-aware RAPS ranks (CONFORMAL-APS-TIE-ORDER-1); transactional conformal fits; RISK-DENOMINATOR-UNBOUND-1 reopened and completed (immutable risk evidence); group-aware calibration (`conformal/group_calibration.py`: HCP, random member, maximum, fraction, two class targets; CONFORMAL-CALIBRATION-UNIT-MISMATCH-1 repaired; immutable, verified calibration publication); METHODS.md sections 1.3 and 4; the statistical inference policy (`docs/standards/STATISTICAL_INFERENCE_POLICY.md`) | MERGED 2026-12-07 (pull request #97, merge commit e16abed3 after the owner's validation; merge verification `GVC_delivery_cd_merge_verified_20261207T124431Z.json`, branch deleted `GVC_branches_deleted_20261207T170431Z.json`, workspaces removed `GVC_cleanup_20261207T171254Z.json`) |
| Set tc -- generator toolchain pip 26.3 with pip-tools 7.7.0 (ruling D3 of evaluation ck, CI-PIP-RESUME-BYPASS-1): pip 26.1.2 crashed on a cut-short download instead of resuming (CI run #1032; 20 fault scenarios measured on Linux and Windows, 7 conforming; pip 26.3, 20); the toolchain record regenerated and reproduced from its own installation; one resumption budget (`deps/profiles.py` RESUME_RETRIES, enforced by the installer and both workflows); the train-test lock command pins the build backend of source-only distributions during generation (--build-constraint; bodies unchanged); `tests/unit/test_pip_download_resumption.py` tests the installed pip against a local index | MERGED 2026-12-08 (pull request #99, merge commit bf7b3c2b after the owner's validation; merge verification `GVC_delivery_tc_merge_verified_20261208T224128Z.json`, branch deleted `GVC_branches_deleted_20261208T232933Z.json`, workspaces removed `GVC_cleanup_20261208T233205Z.json`); the owner's `.venv312` aligned to pip-tools 7.7.0 (`GVC_venv312_piptools_20261208T235804Z.json`; owner decision of 2026-12-08: keep 7.7.0) |
| Shortcut and ascertainment audit (annotation-availability-only negative control; length, family and curation matching beside the declared estimand) | AFTER 1D-1d (needs canonical identities) |
| Family-level coverage claims on real predictions | AFTER 1D-1d and a qualified protein-family manifest; synthetic qualification only until then |

**No scientific training is reachable, and no non-scientific fit is deployable.** A load through `model_admission` must
be admitted for the fit protocol the predictor records: the decision names the protocols it admits, a scientific fit
only by default (`require_admitted_fit`, set "au.1"). No scientific `FitContext` can be constructed (`models/fit_context.py`), and
`models/execution.py` `scientific_fit_context(intent)` refuses, naming the five readiness gates that have no certifying
authority yet (`READINESS_GATES`); the launchers require `--execution-protocol` and refuse a scientific run before
reading data. Historical replay of the epoch-1 pipeline is named as such and is never a
scientific artifact. The qualified preparation (`information_sources/qualified_preparation.py`, set "av") is explicit
(`PreparationMode.QUALIFIED`; nothing inferred), refuses an undeclared source, a non-missing incoming `allele_freq` and the
legacy join's 1000 Genomes and FinnGen columns, and records that training is refused. Its matrix is qualified for the
allele-frequency family ONLY (QUALIFIED-FRAME-PROVENANCE-1, stated in every receipt's `scope`): every other column is the
builder's value from the caller's frame, so it is not a source-qualified biological feature matrix, and its source
binding licenses exact replay only (`BINDING_SCOPE`; general inference on a new population is stage 1D-1c.5).

**Standing preconditions for any run** (unchanged): zero known defects before launch, an all-models smoke test with no skip
flags, a freshly generated preflight, and the wall-clock estimate stated and accepted before any command expected to exceed
fifteen minutes.

**Research portfolio (owner rulings e3f4c3ef, 975b371e, dda67483, b08e4996 and 8be995f2; ADR-0006 and ADR-0007).**
The definitions live in
`docs/research/PORTFOLIO.md` (programs, capabilities and dependencies, gates `GATE-I` to `GATE-III` with every obligation
of the retired gates G0 to G5 dispositioned, the quantitative work packages, the first asthma study's criteria) and the
decisions in `docs/research/DECISION_PROJECTION.md` (every adopted decision with its contextual identity, succession
relations and effective state). Both are descriptive: a portfolio entry authorizes no fit, source, artifact or claim.
Present state:

| Program | State |
|---|---|
| `PRG-FOUNDATIONS` | active: the critical path above (1D-1c, then 1D-1d, then 1D-2); the "existing 1D program" of ruling 975b371e is this program (CQ-01) |
| `PRG-VARIANT` | active under the refusals above (no scientific training is reachable) |
| `PRG-QUANTITATIVE` | adopted (Q-R01 to Q-R24); evaluation cp's CP-1 to CP-5 ruled (CQ-03: CP-2 is engineering, CP-5 declined as development); no work package started. `WP-QUANTITATIVE-00` (mathematical reference qualification) proceeds in parallel with the statistical qualification unit and the calibration authority repair; Q1 waits for stable interfaces |
| `PRG-DISEASE` | `STUDY-ASTHMA-001`, a bounded parallel lane (CO-14, CO-23): no analysis contract sealed and no comparison run (section 1); next, source acquisition (accession GCST90085447's downloadable artifact, phenotype coding and completeness; the FinnGen Data Freeze 13 association artifact; the publisher-designated DANDELION code, CQ-08 and CQ-11) and reference adjudication, independent of classifier development. Before the first benchmark result is released, the execution-to-result binding (CQ-10) |
| `PRG-CAUSAL`, `PRG-MULTIMODAL`, `PRG-PERTURBATIONAL`, `PRG-SPATIAL`, `PRG-TRANSLATIONAL`, `PRG-PROSPECTIVE` | preparatory research only; nothing in the repository |

No gate is reached. `GATE-I` (1D-2 + Q0 + Q1 + applicable Q2) has fifteen obligations, none yet met; the portfolio's
capability table names where each capability's state is recorded. Set cq (the reconciliation: ADR-0006, the two portfolio
documents, this section) MERGED 2026-12-09 (pull request #100, merge commit 2b312325 after the owner's validation; merge
verification `GVC_delivery_cq_merge_verified_20261209T124557Z.json`, branch deleted
`GVC_branches_deleted_20261209T134950Z.json`, workspace removed `GVC_cleanup_20261209T135135Z.json`). Set cr (ruling
8be995f2 recorded: CQ-01 to CQ-17, CP-1 to CP-5 ruled, evaluation cr's CR-1 to CR-7; ADR-0007; the Word copy retired) is
MERGED 2026-12-10 (pull request #101, merge commit 6ab993bb at 05:15 UTC; preservation of the stopped V1's evidence
`GVC_delivery_cr_failed_v1_preserved_20261210T133037Z.json` and `..._20261210T195905Z.json`, byte-identical; merge verification
`GVC_delivery_cr_merge_verified_20261210T142743Z.json`; branch deleted `GVC_branches_deleted_20261210T195345Z.json`; both
workspaces removed `GVC_cleanup_20261210T202516Z.json`). Set ct (workflow hygiene; owner ruling 28457cdb of 2026-12-10,
section 20 and CR-26 to CR-30, with evaluation ct's refinements) is BUILT 2026-12-10 on branch
`repairs/workflow-hygiene-20261210`, awaiting the owner's validation and pull request.
Next, in the ruling's partial order (CQ-17): workflow hygiene (CP-2 with CR-4, CO-07), the ruling preservation
(ADR-0007, section 3; five rulings, restricted custody where the owner decided it) and asthma source acquisition, then
sets ce and cf, the calibration authority repair and 1D-1c.2B/2C.

# 6. Open register

Present-state items, by identifier; each is recorded in full where it was filed.

- **Windows validation and owner-block findings (2026-11-27/28; 2026-12-09).** WIN-WMI-QUERY-CRASH-1: collection on Python 3.12.10 died in ntdll after a cancelled WMI query from the same PID (20 s earlier); the unchanged validation then passed. SECOND OCCURRENCE 2026-12-09: set cr's V1 stopped when a child pytest of `tests/unit/test_github_workflow_command_isolation.py` died with 0xC000070A; the unchanged rerun passed. The located cause (a strongly supported hypothesis, not an established root cause): CPython 3.12.10's `PC/_wmimodule.cpp` worker uses the caller's stack structure after the caller's timeout; python/cpython GH-130727 (merged 2025-05-20) copies it, in 3.13 and 3.14.0 onwards, never in 3.12 (the earlier citation of #125315 corrected). CONTAINED by set ct, by explicit policy and pinned scope (`deps/wmi_containment.py`; `deps/profiles.py` LEGACY_WMI_CONTAINMENT): the tests, every child pytest, the environment observation, the environment check and every pip the installer and the observation start, on CPython 3.12.10 for Windows, replace `platform._wmi_query` with CPython's own OSError fallback; never a scientific run. Python 3.14.11 is the succession target (diagnostic program B0 to B8; stage B1's census in evaluation ct). Preserve failed receipts and rerun the unchanged candidate after diagnostics.
- **Set ct, resolved 2026-12-10 (each with a test that failed before its repair).** ENVIRONMENT-ACTUAL-REQUIRES-PYTHON-1 (CR-26): Requires-Python was judged on the lock's interpreter only (a lock target 3.12.3, a host 3.12.10 and `>=3.12.3,<3.12.9` were SATISFIED; `pip check` 26.3 says "No broken requirements found." of `<3.0`); `environment_contract.requires_python_issues` judges both, an empty or malformed field refused. ENVIRONMENT-TARGET-PREFLIGHT-1 (CR-27): the installer now refuses a wrong interpreter before anything exists, from facts read without `platform.uname()`, and reserves its folder by one exclusive creation. CR-28: validating a target's completeness no longer observes the host (2 host queries per call before). CHILD-OUTPUT-TAIL-1: 28 tail-only assertions in 13 files (and three head-only ones) now keep the child's whole output in files and report head and tail (`repository_hygiene/child_output.py`). CR-30: a child pytest loads only the plugins it names, whatever PYTEST_DISABLE_PLUGIN_AUTOLOAD the invoker set; all 11 child launches go through the root conftest's `child_pytest`, which can admit the child's exact test identities. CR-4 and CR-14: pip comes from its verified wheel (the bundled pip never runs) and every pip runs `--isolated` with PIP_CONFIG_FILE the null device in an allow-listed environment (`deps/pip_isolation.py`); `pip config list` must print nothing. CR-18: the roadmap export's provenance compares raw bytes (`git hash-object --no-filters`). CO-07: `data_freshness.yml` and `teardown_abort_diagnostic.yml` install through the locked installer (no unhashed install in any workflow, tested).
- **V2-RECEIPT-LINE-1.** Promotion refused the V1 run record and accepted VALIDATION_RECEIPT.json. Name the required artifact in the prompt and diagnostic; verify schema, digest and candidate identity. The wrong-artifact refusal is required.
- **CLEANUP-TIMING-1.** Record measurement and deletion separately by target, retaining stop state and the resolved link count. Derive the single confirmation prompt from the exact measured plan. The am attempt stopped safely on 16 items plus four links; two workspace inventories took 17.7 s and 21.6 s. Revision B then passed (record 05a15ce3): inventory 23.0 s, deletion 161.1 s (122,827 files) and 225.2 s (127,643 files), 7:16.5 in all; the earlier complete cleanup's 50:56 was mostly the confirmation prompt waiting, so the 1 h 40 min estimate derived from it was 14 times too high. Estimate from measured phases only.
- **INLINE-SPLIT-PASTE-1.** Joining two inline fragments fused tokens and failed PowerShell parsing before execution. Distribute one digest-pinned, parse-checked script per block; keep any inline copy whole.
- **Observed wall times (single runs, rounded).** Research-scope V1 failed 52:23, repeat passed 108:27 (6,507.46 s); collection probe 1:44; V2 wrong artifact 0:23, accepted 0:38; DM 24:54; DG 2:13; am cleanup stopped 0:52, revision B passed 7:16. Previous complete cleanup 50:56. Shadow-record delivery (au), as the owner reported them: V1 passed 16:32:29 to 18:30:11 UTC (1:57:42), 3,985 targeted tests passed -- measured; the prepared 3,991 was a prediction, superseded, because the targeted set omitted the six tests of tests/unit/test_readme_package_inventory.py that the full suite ran; V2 0:45; cleanup 5:08; DM 27:12 (its record: targeted 3,987 passed, 6 skipped, 5 xfailed in 24:18); DG 2:26; CLEANUP 3:32 (4.10 GB, 122,829 files). All times are finished_utc minus started_utc of each block's own record. Operational estimates are separate from these observations.

- **Decided 2026-12-06 (owner ruling b90a0592, Part II).** DECISION-POLICY-OVERLAP-1: overlapping single-side optima do not
  make a policy infeasible; thresholds are chosen by joint constrained optimization (two-tail joint policy primary, the
  exclusive five-band optimization a research arm). Not yet implemented: `evaluation/decision_policy.py` still refuses an
  overlap.
- **Registered 2026-12-06 (set cd; executable witnesses, `docs/census/REGISTERED_DEFECTS_cd.json`).**
  AGENT-HEARTBEAT-NEWEST-TIMESTAMP-1, AGENT-LOG-LOCALTIME-AS-UTC-1, FRESHNESS-HTTP-STATUS-AS-FINGERPRINT-1,
  FRESHNESS-RESULT-OBSERVATION-BINDING-1, FRESHNESS-OBSERVATION-ACKNOWLEDGMENT-ORDER-1 and FRESHNESS-CRASH-EXIT-COLLISION-1
  (repairs: set ce, AMS-M3); FIT-AUTHORIZATION-IDENTITY-GRAPH-BINDING-1 (before scientific authorization promotion);
  DECISION-POLICY-POSTVALIDATION-MUTATION-1 (decision-policy successor); RISK-BERNOULLI-HOMOGENEITY-SCOPE-1 (statistical
  qualification unit); BENCHMARK-LEGACY-CONTAINMENT-1 (EB-0; it also leaves tracemalloc tracing after a failed fold);
  CALIBRATION-PARTITION-ROLE-BINDING-1 (the dedicated conformal partition cannot be written or read under its role) and
  PREDICTION-METADATA-POSITIONAL-BINDING-1 (metadata attached by position) for the 1D population-authority integration.
  Repaired within set cd: CONFORMAL-CALIBRATION-UNIT-MISMATCH-1 (group-aware calibration) and RISK-DENOMINATOR-UNBOUND-1
  (reopened as an incomplete repair and completed; registered first as RISK-EVIDENCE-POSTVALIDATION-MUTATION-1, an
  identifier withdrawn by ruling 0f7f6db1, section 29). Approved and recorded here without a repository witness:
  PREANCHOR-INVENTORY-CONTAINMENT-1 (the owner-side anchor kit's inventory helpers accepted a `../outside` path twice and
  ignored an unlisted file; outside the repository; the next anchor kit verifies exact membership, containment and
  uniqueness, and Windows reserved names), IDENTITY-UNICODE-DATABASE-1 (no repository identifier consults the interpreter's
  Unicode database at 42b30a91; set cf's identity contract fixes a code-point policy before one does) and
  CI-ALERT-STALE-EVENT-ORDER-1 (set ce).
- **Statistical inference policy (2026-12-06; rulings 0f7f6db1, 9e4b64f3 and 04a8a30e).** `docs/standards/STATISTICAL_INFERENCE_POLICY.md`:
  C1, the convex stop-loss bound, is the primary instrument for a bounded mean of independent, not necessarily identical
  units (it equals the earlier three-way envelope, which is withdrawn), with the direct critical-sum test for a risk
  decision and the Buehler-optimal heterogeneous Bernoulli bound for units binary by construction; the Hoeffding-Bentkus
  forms are preserved references; the relative-entropy interval is a numerically inverted reference; endpoint certification
  (exact rational grid endpoints, enclosed logarithms, rational or outward-rounded storage) is mandatory for scientific use
  and `BOUND_VERSIONS` names bound, interpolation, budget, arithmetic, representation and design; ordinary Hoeffding is the
  regression comparator; Clopper-Pearson for identically distributed trials only; the exact sign-flip for the sharp null.
  Implementation: the statistical-method qualification unit (it consumes the existing conformal and risk-control
  authorities; it does not become another statistical library), with the sharper missing-loss bounds, the exact AUROC
  completion bounds and heterogeneous Bernoulli inference. Approved research: error spending and confidence sequences for
  computational repetitions; robust predictive values under label shift; EB-0 benchmark containment and the comparative
  experiment program.
- **Hierarchical predictive inference (approved research, ruling 9e4b64f3).** Weighted hierarchical calibration over
  canonical components with an independently justified test-mass bound (a gene-balanced target without duplicating
  exchangeable units), exact batch ranks for several new groups and the two-level group-fraction batch guarantee, a joint
  class-profile group score, conservative calibration from score enclosures, certified minimal HCP thresholds at genome
  scale, selection-conditional inference for nominated candidates, Generalized HCP and HCP-squared; prioritized as the
  ruling's section 21 lists them.
- **Decided 2026-11-18 (owner rulings e755519d, ace92e09).** SIFT, PolyPhen-2 and CADD come from dbNSFP under the owner's
  academic licence (5.4a, acquired); the project is strictly research and non-commercial. Stage 2B keeps two transcript
  policies with separate identities (clinical-context reconstruction from ClinVar's preferred name; a prespecified policy
  resolved from the GRCh38 locus as the primary prospective candidate) and their agreement as a sensitivity cohort; a
  different score under the two is a policy disagreement, not a source conflict. If LOEUF, SIFT and CADD are still
  unqualified at the first strict fit, `admission.compiled_roster` gives 49 features (measured: loeuf, gene_is_constrained,
  sift_score, sift_deleterious, cadd_phred and cadd_high withheld).
- **Registered at stage 1D-1c.2A (executable witnesses).** DBNSFP-INDEX-DEFAULT-BAKED-1, PREDICTOR-TRANSCRIPT-COLLAPSE-1,
  COHORT-TRANSCRIPT-UNDECLARED-1; DBNSFP-PARSE-FAILURE-SILENT-DEFAULTS-1 was retired by the containment (pull request
  #82, 37 registered defects). The legacy reader now refuses parse failure and repeated raw allele keys. Historical
  parquet indices retain default fills and within-row extremes. Explicit raw sources take precedence over sibling indices.
  ABSENCE-AS-EVIDENCE-1 was corrected at 2A. SIFT and CADD stay
  strict in principle and are withheld from a scientific fit until qualified.
- **The dbNSFP read follow-up (merged 2026-11-23, pull request #83).** One normalisation decides chromosome membership:
  `_index_chrom` is applied to the distinct stored labels and the rows are read with a literal set of the matching stored
  spellings (dictionary-typed columns decoded); stored keys are normalised once in both interfaces; every failure of a
  configured source raises `DbNSFPSourceError` with its cause, while a valid absent allele still returns the defaults; the
  index is validated once per distinct value. Measured on the real historical index (2,687,077 rows, three row groups) and
  the whole ClinVar cohort, Linux sandbox, the locked pandas 2.3.3 / pyarrow 23.0.1 (Windows not measured): every answer
  equal to main's, the cohort's 26,394,534 values bit for bit; a one-chromosome read plans 1 of 3 row groups (8.1-14.1 MB
  of 36.2 MB); against main, scalar lookup median 0.51 -> 0.27 s per call, a 2,300-row frame 5.2 -> 2.8 s, the cohort
  25.5 -> 14.8 s, peak memory 1.9 -> 1.3 GiB (frame) and 4.4 -> 2.8 GiB (cohort). The frame path stays well above the
  pre-containment 0.47 s: its cost is validating every row of the requested chromosomes on each call (profiled), which a
  set-based join alone does not remove; 1D-1c.2B should validate a release once and join against it.
- **Ruled 2026-11-16 (ff77015c), LOEUF.** An unknown `gene_is_constrained` stays refused for a finite-requiring member
  until the constraint-source stage qualifies LOEUF (observed versus unobserved from upstream provenance, gene and
  transcript identity, release; label-blind). At the first strict baseline: admit a qualified LOEUF family, or compile a
  versioned roster withholding `loeuf` and its whole dependent closure from every estimator alike, through admission's
  least fixed point (`admission.compiled_roster`, set "av"). Measured: `loeuf` has three dependents (`gene_is_constrained`,
  `gnn_score`, `hetero_gnn_score`), but the GNN scores are already not admitted under either regime (they depend on the
  retired `n_pathogenic_in_gene`), so the closure that drops out today is `loeuf` and `gene_is_constrained` (strict roster
  55 -> 53 names). No structural zero with an
  indicator, no threshold of an imputed LOEUF. Continuous LOEUF is the preferred candidate; thresholds 0.35 (historical)
  and 0.45 (gnomAD v4.1.1) are separate identities.
- **Open, P0 before any deployment (executable witnesses, tests/unit/test_open_serving_defects_1d1c1c_r1.py).**
  RUNTIME-SERVING-IMAGE-1 (the API image is Python 3.11 against the 3.12 fitting locks, and installs neither torch nor
  imodelsx, so 4 of the 12 tabular members cannot be deserialized there); DOCKER-RUNTIME-BASE-UNPINNED-1 (the runtime
  stage's base image is a tag, not a digest); SERVING-LEGACY-ROSTER-1 (a projected pipeline declares the whole epoch
  contract, not its members' fitted roster: a smaller admitted roster is refused at serving).
- **Blocking a full mainline run.** GNN-FEATURE-ORDER-1 (members fitted before the GNN scores are injected);
  MAXTRAIN-SPLIT-REPERSIST-1; GENE-IDENTITY-SPLIT-1 (live splits group gene-symbol strings; 1D-1d).
- **Registered with executable witnesses or in the census ledger.** The gnomAD defects of 1D-1c.1, GNN-EARLY-STOP-ROW-SPLIT-1,
  GENE-FIELD-PROSE-1, KAN-NONFINITE-MISSING-INPUT-1 (measured; repaired by the member projection), LOEUF-SENTINEL-1 (the
  model feature `loeuf` is filled with 1.0 and Run 15's metadata carries 57,556 rows at exactly 1.0; constraint stage),
  CONSTRAINTPOLICY-1 (LOEUF threshold 0.35 kept for comparability; gnomAD v4.1.1 recommends 0.45). Repaired in set
  "au.1": CODE-IDENTITY-STALE-CACHE-1, MARGINAL-RESAMPLING-SAMPLE-UNBOUND-1, ENGINEERING-FIT-DEPLOYABLE-1;
  PROTOCOL-B-CONDITIONAL-BLINDING-CLAIM-1 (claim withdrawn: protocol B1 is a marginal-resampling diagnostic; missingness
  stays recoverable from the projected AF with the other features, witnessed).
- **Engineering, recorded.** DRIFT-SOURCE-KERNEL-HAS-NO-PRODUCTION-CALLER-1, SILENT-FALLBACKS-1, REPORT-PROVENANCE-ABSENT-1,
  WINDOWS-RSCRIPT-NOT-ON-PATH-1, SOURCE-SCANS-ENTER-IGNORED-DIRS-1, DATA-CENSUS-TOOL-1, INSTRUMENT-DIR-FD-AUDIT-EVENTS-1,
  ESM2-REAL-MODE-FIXTURE-1, ESM2-LIVE-UNIPROT-DEFAULT-1, AGENT-LOGGING-IN-LIBRARY-1,
  CI-INSTALLS-DEV-RANGES-1, METRICORIGIN-1, TEARDOWN-1, the S4Vectors 0.50.1 known limitation (requalification triggers in
  the predecessor archive). FRESHNESS-DRY-RUN-1 was retired by AMS-M1 (next item).
- **The data-freshness monitor can fail: AMS-M2 (2026-12-05; the owner's monitoring-obligation ruling of that day, which
  directs reuse of the source monitor's separation and no new status vocabulary).** MEASURED at 674a58bc:
  `scripts/run_data_freshness.py` returned 0 unconditionally (an agent that raised included), and the detector classified a
  first observation as "changed"; the scheduled job's hosted runner starts with no state (the state file is ignored by git),
  so all seven probeable sources were "changed" every week and the job was green. Now a first observation is its own status
  and sends no DATA_UPDATED; the agent reports every source's classification; `monitoring/freshness_supervision.py` accounts for
  each probeable source through the existing `source_monitor.monitor_supervisor` (one new shared reason,
  `config.baseline_absent`); and the script exits with that supervisor's projection: 0 compared and unchanged, 1 a change
  to review, 2 not qualified (unreachable, no baseline, a refused baseline file, an agent error, a missing or malformed
  result). The sources the registry declares MANUAL are named in every report as not monitored. The owner's two
  observations of 2026-12-05 (17:59Z, 30 seconds apart) then showed three probes that could not observe what they claimed:
  ClinVar's fingerprint was the newest file NAME, the undated `clinvar_papu.vcf.gz` every week (measured in NCBI's listing:
  `clinvar_20261129.vcf.gz` sorts before it), so no release could ever change it -- it is now the newest dated release
  (`release_pattern`); AlphaFold (HTTP 404) and LOVD (HTTP 400) answered with an error both times, and gnomAD constraint probed
  gnomad's own exome index -- the three are MANUAL until a probe of their own is measured; and an answered HTTP error is now
  `response.http_status` (profile `data-freshness` r2), never `transport.unreachable`. The scheduled job compares the four
  probed sources (ClinVar, AlphaMissense, gnomAD, ESM-2) with the reviewed `configs/data_freshness_baseline.json`; its
  AlphaMissense value is the MD5 of the very bytes the F1, C0 and T0 freezes bind (SHA-256 0516cfd7...). As in the source
  monitor, a change exits 1 and fails the run until findings reach a durable review queue; a new ClinVar release is reviewed
  by advancing the baseline in a pull request. gnomAD release identity stays with `source_monitor.gnomad_release_check`; the
  freshness gnomAD probe sees one object rewritten, never a new release. Not established: that an unchanged fingerprint means
  unchanged content; that a baseline describes the data in use (monitoring is not source approval); the job's own
  liveness; delivery of any finding.
- **The agent layer: census AMS-M0 and containment AMS-M1 (2026-12-05; the owner's two authorizations of that day).**
  The census of `agent_layer/` at 6641882d (27 findings, F01 to F27, each reproduced by an executable witness or read in
  the code; record `CENSUS_2026-12-05_AMS-M0_agent-layer-defects_6641882d`, SHA-256 a2ae6fa4..., owner custody) is
  contained for its two Critical and ten High findings, each by an inverted test in
  `tests/unit/test_ams_m1_containment.py` that fails on 6641882d and passes after the repair: telemetry records what each
  agent reported (F01); a failed pipeline or an unknown identifier exits non-zero (F02); a damaged state file raises and is
  never overwritten (F04: it read as the default state, and the next write would have replaced every review item and the
ScienceClaw ledger); every state write is one locked
  read-modify-write (F05); the approval switch fails closed (F06); no retraining or CHECKPOINT_READY is reported that did not
  happen (F10); dry runs consume no obligation (F11, which extends and retires FRESHNESS-DRY-RUN-1; F13 with it); message
  payloads have contracts checked at send and at receipt (F12); a failed SHAP audit is reported as failed and keeps its request
  (F14); cross-sample SHAP dispersion is recorded, not flagged (F15); the ClinVar header is read from the archive's first line
  (F17); detectors report "unmeasured" instead of green without input (F20). Awaiting the owner's scientific review: a
  run-to-run SHAP stability statistic, and the 42 of 51 expected high-importance names that are not model features (pinned by
  the test). Open, registered from the census (its witnesses join the next agent-layer delivery): F03 (unresolved review
  items do not stop an unattended run; an interactive refusal exits 0), F07 (three authorities name the state file; the
  carried item and CONFIG-DEAD-PATHS-1), F08 (a DENY leaves a message that needs no approval actionable), F09 (the gate does
  not verify the ledger's chain), F16 (a total literature fetch outage recorded as a completed scout; case-insensitive
  patterns extract common words), F18 (the version monitor's "degraded" counts 3 of 8 targets), F19 (plan mode re-plans the
  same candidates every run; a "python" candidate measures the running interpreter), F21 (drift baselines resolved against
  the working directory; extends AGENT-ROOT-ANCHOR-1), F22 (an unknown urgency maps to green; latent), F23 (the Vast offer
  normaliser reads memory bandwidth as video memory), F24 (four agents ignore the artifact root; provisioning writes
  `docs/provisioning/` on every run; extends OUTPUT-ROOT-CONFLATION-1), F25 (logging configured in seven library modules;
  extends AGENT-LOGGING-IN-LIBRARY-1), F26 (the correctness harness's determinism stage fits two random forests, not the
  ensemble, and an unrunnable stage leaves it passed), F27 (documentation that contradicts the code: the AgentOps
  agent's header says no run telemetry exists, the version monitor's header names it `literature_scout_agent.py` and it logs
  and stores under that name, `run_agents.py` says "full: All four agents"; the AgentOps detector's header and the version
  monitor's header-hash key were corrected with F01 and F17).
- **Repaired at reliability set 1R (2026-11-24, tests/unit/test_conformal_reliability_1r.py).** COVERAGE-SILENT-COERCION-1,
  CALIBRATE-NULL-GENE-POOL-1, CALIBRATE-SILENT-ROW-DROP-1, RISK-CONTROL-CP-GRADED-ROUNDING-1, RISK-CONTROL-CP-DOCSTRING-1;
  each was measured on 2b55f06f first (docs/CHANGELOG.md, 2026-11-24).
- **Measured 2026-11-27 (aa.2), for epoch `gvc.features/3` (1D-1c.2D/2E).** Five consumer defects, each reproduced on
  main b7983ab6 with synthetic records; entry into the census ledger with executable witnesses is part of that epoch's
  first unit. AM-CONTIG-MT-SPELLING-1: `data/alphamissense.py` normalises contigs with `str.lstrip("chr")`, so `M`,
  `chrM` and a malformed `hchrM` reach the source while the cohort's `MT` receives 0.5 (June 6 Run 15 metadata: 987 of
  1,732 literal-MT observations had a source key). AM-SCORE-COORDINATE-ROW-SPLIT-1: the score connector keeps the
  maximum score per allele across transcripts while `data/protein_coords.py` keeps the first row, so one feature row can
  carry the score of one publisher row and the coordinate of another, and row order changes the coordinate.
  PROTEIN-COORD-PARTIAL-CACHE-1: a coordinate index warmed on one cohort answers nothing for another cohort that a
  clean index answers. AM-JOIN-PATHS-INCOMPATIBLE-1: `real_data_prep._join_alphamissense` raises ValueError on
  repeated keys, and a connector call after a successful direct join raises KeyError. ESM2-CACHE-KEY-CONTEXT-1: the
  variant-score key omits the peptide (two sequences share it) and storing a second model's embedding for one sequence
  evicted the first. The repair is one selected publisher observation supplying both score and coordinate, chosen
  before any value is read; nothing currently runnable is affected, because no scientific fit is reachable.
- **Registered 2026-12-03 (verified on tree `81d0212b`; executable witnesses join the next defect delivery).**
  GENOMICLM-CACHE-KEY-CONTEXT-1: observed -- `data/genomic_lm.py` keys the score cache's STORED rows with the current
  connector's `model_name` (`_cache_lookup`, `_cache_append`), not the row's own `model_name` column, so a row computed by one
  model is returned for another and, on append, a second model's row at a coordinate deletes the first's; the key also omits
  the window content and the checkpoint revision. Possible effect: a score attributed to the wrong model. Historical impact:
  untraced (it needs two model names sharing one cache file). REPRESENTATION-ROW-ORDER-FRAMING-1: observed --
  `evaluation/representation_artifact.py` `hash_row_order` hashes the newline-joined keys, so `['a\nb','c']` and
  `['a','b\nc']` (equal row count) share a digest, as do `[]` and `['']`; empty and duplicate keys are not refused. Possible
  effect: two different row orders bound to one identity. Historical impact: untraced. Both repairs belong to one
  representation-identity contract (length-framed keys, refused empty, control-character and duplicate keys).
- **Registered 2026-12-09 (set cr; measured at `2b312325`; executable witness, `docs/census/REGISTERED_DEFECTS_cr.json`).**
  EVALUATION-ENDPOINT-CONTRACT-BINDING-1: observed --
  `inference/evaluation_boundary.py` `evaluate()` accepts any callable as `calculate_endpoint` and checks only that it
  returns a dictionary, and it never compares the run intent's `contract_sha256`, `environment_sha256` or
  `implementation_tree` with a sealed contract, the observed environment or the running checkout (the module's own test
  fixture seals placeholders and is evaluated). Three witnesses pass on `main` (evaluation cr, CR-3: an endpoint at k = 50,
  an impossible count, placeholder identities). Possible effect: an endpoint other than the contracted Delta H(20)
  released as "evaluated". Historical impact: none -- no confirmatory asthma evaluation has run. Repair before the first
  benchmark result (CQ-10): the endpoint identified by the symbol-closure digest of `recovery_contrast`.
- **Registered 2026-12-10 (set ct; measured at `6ab993bb`; executable witnesses, `docs/census/REGISTERED_DEFECTS_ct.json`).**
  EXPOSURE-TRACE-CONSUMPTION-BINDING-1 (CR-21): `assess_execution` parses the exposure trace and then hashes it by reopening
  the directory; files replaced between the two reads give trace A's verdict under trace B's identity (reproduced through the
  entry point). Repair in the endpoint-binding delivery (CQ-10, CR-12): one consumption boundary that hashes the bytes it parsed.
  CODE-IDENTITY-LITERAL-NORMALIZATION-1, CODE-IDENTITY-LATE-BINDING-1 and CODE-IDENTITY-CLASS-CONTEXT-1 (CR-22): the existing
  symbol closure (`code_identity.py`, blob 18197be9) gives one digest to two programs with different results -- a blank line
  inside a string literal, a later reassignment of a module-level name, a class attribute read through `self`; and the census's
  method-only digest of `DataPrepPipeline._load_and_label` survives reducing the null-key guard it calls to `return None`.
  Repair: a VERSIONED closure schema and strengthened consumers, never a migration of sealed historical digests; a change in an
  imported module is a documented scope limitation of a symbol closure.
- **Registered 2026-12-11 (set ct, third commit; measured at `c1ea8877`; executable witnesses,
  `docs/census/REGISTERED_DEFECTS_ct4.json`; owner ruling cdbde108, CR-60 to CR-62).** Four defects of the Confidence-Based
  Performance Estimation (CBPE) boundary -- what CBPE is given and what is concluded from its output, not nannyml's method.
  CBPE-RAW-ANALYSIS-LABEL-ERASURE-1: `run_performance_estimation` projects the analysis table to its scores, so a table carrying
  y_true is estimated as unlabelled and the estimator's own refusal is unreachable. CBPE-PREDICTION-IDENTITY-1: no
  prediction-unit identity -- decisions reconstructed as score >= 0.5, features joined by row position, labels cast with
  astype(int). CBPE-RESULT-COMPLETENESS-1: a missing metric, a missing alert column or no analysis chunk reads as "no alert".
  CBPE-CHUNK-AGGREGATION-SCOPE-1: the summary is the unweighted mean of chunk estimates, and without a period column reference
  chunks count as analysis. No CBPE estimate has been released. Repair: a separate monitoring-qualification unit after set ct
  and before any affected estimate or release claim -- identity keyed by an admitted unit roster (CR-60), typed incompleteness
  (CR-61), declared chunk-level, pooled and conditional estimands (CR-62), and a calibration-transfer sensitivity instrument
  with falsifiable qualification (CR-63); applicability under CR-25, never a global exemption.
- **Adopted 2026-12-10 (CR-25, owner ruling 007f6893, Part VIII): the applicability of a known defect is three-valued** --
  applicable, demonstrably non-applicable, unresolved -- per execution purpose (source metadata acquisition, score-blind source
  qualification, synthetic numerical qualification, a DANDELION scientific investigation, scientific classifier fitting,
  production deployment). A known defect is excluded from an execution's blockers only when its non-applicability is
  established; an applicable or unresolved one remains a blocker for the affected scientific claim. This refines, and does not
  weaken, the standing preconditions of section 5.
- **Scheduled.** The legacy-roadmap carry-forward audit: 47 of the 55 item identifiers in the first archive were not
  mentioned in the roadmap when measured on 2026-09-28; absence is not resolution.

# 7. Modeling & infra roadmap

- Ensemble: RF, XGBoost, LightGBM, SVM (nystrom + bagged_rbf), LR, GBM, 1D-CNN, TabularNN; CatBoost; MC-Dropout; Deep
  Ensemble; KAN; combined by the stored convex blend. Per-model comparison every run, under a declared projection protocol.
- GNN (Phase D/A): bf16 AMP, PyG SparseTensor/CSR, GraphGPS, Laplacian PE/RWSE, 3-channel STRING weights. GPU-only.
- After the corrected baseline: AF and LOEUF representation and ablation experiments, native-versus-imputed missingness,
  the marginal-resampling sensitivity experiment B1 (conditional resampling B2 only once its assumptions are testable;
  differences between protocols are effects of declared interventions, not causal estimates of ascertainment), source
  and coverage shift, missingness by mechanism stratum, and independent rare-benign and molecular-effect benchmarks.
- Performance (P): Polars; Rust inference service. Advanced (A): Julia, VAE, Bayesian UQ. Productionization (X).

# 8. Standing disciplines

- Measure first (no estimate without a probe); ALL-MODELS smoke before training; pre-flight gate.
- Guarded, reversible installers; validation, branch publication, merge verification and branch deletion as separate owner steps.
- Incremental checkpointing; irreversible or cloud commands in separate blocks.
- Never drop models or features; scope ambiguity -> STOP and ask with options.
- Keep this roadmap current, present state only; discharge history to the archive by succession, never by raising the bound.

# 9. Blockers

- HGMD Professional - procurement.
- dbGaP / TOPMed / controlled TCGA / CPTAC-protected - need an institutional Signing Official.

# 10. Changelog since the succession

`docs/CHANGELOG.md` is the per-session record. Entries from 2026-09-23 to 2026-11-15 are in the predecessor archive.

- **2026-11-16 -- authority succession.** The predecessor preserved verbatim (address and blob identity above).
- **2026-11-16 -- PACKAGE 1D, STAGE 1D-1c.1C, SET "au": the fitted member owns its projection.** Owner ruling aa999b96,
  audited in AUDIT_OF_RULING_1D1c1C_2026-11-16.md. Two feature-semantics epochs (`gvc.features/1` historical
  and default; `gvc.features/2` with the allele-frequency family NaN wherever unobserved and `af_is_absent` renamed
  `af_is_observed_zero` through an explicit census translation). Every tabular member owns a fitted projection (schema 2)
  fitted on exactly its own fitting rows, imputing the family jointly into model-projected names, with no availability
  indicator; protocols P (capability-aware, the primary benchmark), C (common fold median, the control) and B
  (availability-blinded draw, research only and never served). `VariantEnsemble.fit` requires an explicit fit context;
  serving executes only the members' own projections and binds each projection identity. The inference service's import
  closure is measured at 25 modules, all shipped. 9,336 -> 9,436 collected (+104 / -4 by node identity).
- **2026-11-16 -- SET "au.1": the corrective revision of set "au" (owner ruling ff77015c, the owner's independent
  audit).** The projection's code identity is computed from the source bytes as they are at every transform (a cache
  keyed by content; it was keyed by symbol and returned a stale digest after an edit). Protocol B is renamed B1,
  marginal resampling, and its fitted sample is re-verified (digest, count, domain, order) at every transform; its claim
  is corrected. A load is admitted only for the fit protocols the decision names. Three serving defects registered.
  9,436 -> 9,464 collected (+33 / -5 by node identity; the 5 are renamed).
- **2026-11-17 -- SET "av": the data-facing stage 1D-1c.1C (owner rulings aa999b96 sections 13-15 and revised sections 10
  and 15, ff77015c sections 11-13).** The qualified preparation feeds the strict AF selection to the single builder and
  persists the label-blind canonical epoch-2 matrix (89 columns: the contract without the two label-derived columns),
  content-addressed and bound to its sources, policy, population and code; built in chunks of a row-local builder (an
  executable proof over the builder's source, and bit-identical to one call). The GRCh38 reference status is reused only
  by exact source, rule, reference and population; a novel variant is validated against the pinned sequence by the same
  rule. Rosters are compiled by the admission authority; a fitted ensemble is bound to its canonical matrix and refuses
  any other, also in a fresh process. On the real files: 1,028,224 + 459,512 + 500 + 1,778 = 1,490,014 and 1,487,736
  sequence-resolved, the selection and reference digests equal to the allele-frequency ledger's. The first owner run found
  CANONICAL-IDENTITY-ENVIRONMENT-1 (the record's digest differed on Windows): numpy's log10 bits depend on processor
  dispatch and the platform's math library (measured: 27,950 of 1,028,224 real rows, at most 2 ULP), so the identity seals
  every column but af_log10, which is certified within 4 ULP of a 113-bit reference at preparation and at every reuse.
  REVISION C (owner ruling 6fa240c0; audit AUDIT_OF_RULING_6fa240c0_2026-11-17.md), every defect reproduced against the
  candidate's code first: REFERENCE-VERDICT-ZIP-TRUNCATION-1 (a reference digest covered only the first rows; the
  preparation accepted 1 reason for 320 verdicts) -- the digest refuses unequal lengths and a `ReferenceStatus` is valid by
  construction; a reference status under another pin was accepted -- the pin is declared and compared; a `Parsed`
  wrapper's digest was trusted -- its bytes are hashed again where consumed (integrity.require_verified_bytes); an
  in-place edit of the live matrix changed predictions under an unchanged identity, and a matrix contradicting its receipt
  could be constructed -- `CanonicalMatrix` is valid by construction, bytes-backed and re-verified at bind, score and
  write; one logical identity could not hold a second certified `af_log10` representation, success was reported over a
  missing or corrupt payload, and a fixed temporary name let one writer publish another's bytes -- three identities
  (logical, representation, payload), `<logical>/<payload>.parquet` with its record, exclusive publication by a unique
  temporary file and a hard link, and a record without its intact payload refused. Measured on the real files: one
  identity (9619b172) holds the AVX-512 payload (0.575 ULP) and the baseline payload (1.552 ULP) side by side; the record
  reproduces byte for byte on both paths. The 4-ULP bound is the project's registered permissible error, not a numpy
  guarantee. 9,464 -> 9,555 collected (+91 / -0). Merged 2026-11-18 (pull request #80, main e15190f1).
- **2026-11-18 -- SET "aw": stage 1D-1c.2A, the computational-predictor source audit (owner ruling e755519d; audit
  AUDIT_OF_RULING_e755519d_2026-11-18.md).** The publisher's REVEL v1.3 copied from the project's Drive and verified (MD5
  equal to Zenodo's; SHA-256 815801d8); all 82,100,677 rows validated (no row without a score; 509,942 without a GRCh38
  position; every transcript identifier unversioned). The full dbNSFP index holds each predictor's default exactly on
  15.5 M (REVEL), 16.4 M (SIFT), 18.8 M (PolyPhen-2) and 44,611 (CADD) rows against neighbouring counts of about 44,000,
  17,400, 13,000 and 19,000; at the pilot's alleles the fabricated 0.5 encodes nonsense and canonical-splice variants
  (AUROC 0.738 for the label over all rows, but 0.489 within missense and 0.500 within nonsense) and the publisher has a 0.5
  at 66 of 129,779 (transcript unverified). Two label-blind candidate selections are measured; the record reproduces byte
  for byte. Nothing in production changes; no model is fitted. Revision b: the record's parts are written as canonical
  bytes on every platform (the owner's V1 differed only in their Windows line ends). Revision c (owner ruling ace92e09):
  the absence count and the selections carry exactly the meaning their computation supports, with the domain, GRCh37 and
  locus measurements behind them. 9,555 -> 9,593 collected (+38 / -0). Merged 2026-11-19 (pull request #81, main
  57791f13).
- **2026-11-21 -- the dbNSFP containment (the owner's containment ruling of 2026-11-21; its decisions A and B).** The
  legacy reader `data/dbnsfp.py` reads only the source it is given: a configured source that cannot be read, a raw table
  with repeated allele keys or a malformed, non-finite or out-of-domain score, and a historical index with a missing key,
  an invalid allele or a non-finite score each raise `DbNSFPSourceError` (DBNSFP-PARSE-FAILURE-SILENT-DEFAULTS-1
  retired; 38 -> 37 registered defects); positions are validated as integer text; no cache is written; one chromosome
  normaliser serves both interfaces. Two commits, re-authored to the owner (decision B; the trees are the ruling's).
  The census records are re-derived (ledger e6d2e91f -> 9d5c8e66; semantic digest c19eb103 unchanged). Measured before
  publication: bit-identical joins over the whole ClinVar cohort (26,394,534 values), so the predictor-source record
  re-measured identical (95ccc414). 9,593 collected, unchanged (+3 / -3 by node identity). Merged 2026-11-22 (pull
  request #82, main 0c0233c8).
- **2026-11-22 -- the dbNSFP read follow-up (decision C of that ruling).** Recorded in section 6. Ledger 9d5c8e66 ->
  8ae60493 (summary counts unchanged). 9,593 -> 9,645 collected (+52 / -0). Merged 2026-11-23 (pull request #83, main
  c85461d9).
- **2026-11-23 -- the status brought current (ROADMAP-STATUS-STALE-1).** The version line, the execution table, this
  changelog and docs/CHANGELOG.md had not recorded the merges after 2026-11-18. Documentation only. Merged 2026-11-24
  (pull request #84, main 2b55f06f).
- **2026-11-24 -- reliability set 1R (evaluation infrastructure).** Recorded in sections 5 and 6 and in docs/CHANGELOG.md.
  9,645 -> 9,731 collected (+86 / -0). Merged 2026-11-24 (pull request #85, main b7983ab6).
- **2026-11-25 to 2026-11-27 -- AlphaMissense research record aa.2 (stage 1D-1c.2B, research only).** Owner rulings
  of 2026-11-25 and 2026-11-27; research packages `gvc_stage2b_ai` and `gvc_stage2b_aj` outside `src/` (no repository
  module imports them). The issued partition is frozen (SHA-256 bd102f6c; rebuilt byte-identical under policy/4 with an
  independent fact reader that derives its own key universe and receipts that name each physical publisher row).
  Score-free product census: canonical 71,697,556 rows on 71,034,269 alleles (663,287 rows above one per allele),
  isoform 144,559,028 rows on 56,661,771 alleles; 93 accession positions on 72 accessions carry two reference letters
  (1,252 rows, all equal to their GENCODE v32 peptide, 620 different from UniProt 2021_02); FDX2 ENST00000393708.3 is
  numbered 3 residues higher in the canonical than in the isoform product (1,170 alleles; GENCODE v32 and 50 peptide
  editions). Reported to the publisher (2026-11-25 to 2026-11-27) and to GENCODE (ticket 902226, residue 1 of 175
  incomplete-start transcripts). Run 15 AlphaMissense column (June 6 rerun, read-only): every stored value is reproduced
  by the legacy maximum-or-0.5 rule (0 of 1,490,014 differ); 1,300,498 values are 0.5, one of them a publisher score;
  reading `MT` as `M` would change 987 values (618 in training), a transcript choice at most 112 more; the matrix column
  is (raw - mean) / population SD bit for bit. Run 15 stays INVALIDATED_EVALUATION; model effects need the four-arm
  refit. aa.3 (score use) stays closed.
- **2026-11-27 -- the status update (documentation only).** The version line and the 1R row had not recorded pull
  request #85; the aa.2 record, the five consumer defects and the 4,007-key reconciliation were not yet here.
  Merged 2026-11-27 (pull request #86, main 5192459a).
- **2026-11-27 -- the research scope (documentation and one test file).** From the owner's revision of the public
  framing (README, section 1, METHODS.md, package metadata), reviewed against the code: the dual goal and the three
  design rules kept, the information-source layer's admission stated as shadow, the disease-gene science stage given its
  status, and the README's package list made complete (information_sources/ was missing) and checked by
  tests/unit/test_readme_package_inventory.py. 9,731 -> 9,737 collected (+6 / -0). Merged 2026-11-28 (pull request #87,
  main 4c051db9).
- **2026-11-28 to 2026-11-29 -- the Run 15 AlphaMissense four-arm feature shadow comparison (study
  GVC-SHADOW-RUN15-0606, stage 1D-1c.2B, research only; owner rulings of 2026-11-28 and e571209c).** Run 15's
  AlphaMissense column under the historical rule (maximum over every publisher row at the allele, else 0.5) against one
  publisher row bound by the existing binding authority to the sole GENCODE v50 MANE Select coding sequence at the
  GRCh38 allele, crossed with the `MT` -> `chrM` alias. The protocol was frozen and timestamped (F0: RFC 3161 token from
  FreeTSA, 2026-11-29 05:46:54 UTC, and GitHub issue #88) before the score-free Stages 1 and 2, and their ledgers (F1,
  12:23:39 UTC, an issue #88 comment) before the one score pass, which verified F1 before its first score-bearing read.
  Nuclear evidence retention: of 189,517 historically supported nuclear observations, 138,188 bind (0.72916), 51,327
  abstain conclusively (no publisher row for the target transcript 49,183; a crosswalk contradiction 1,070; no MANE
  Select coding sequence 1,007; two or more such sequences 67) and 2 are unresolved (one transcript's seal refusal).
  Bound rows: the unique historical maximizer 136,877, one of tied maximizers 1,277, a lower-scoring row 34; values
  equal on 138,154 and lower on 34 (total 2.0791), never higher. Mean encoded change +0.0054664 with absence as 0.5,
  between -0.011778 and +0.022711 for absence 0 to 1. Every control held: exact historical replay, the alias control 618
  / 260 / 109, no mitochondrial binding, a zero row-level residual. No model was fitted; Run 15 stays
  INVALIDATED_EVALUATION, and aa.3 (score use) stays closed. Record:
  docs/measurements/MEASUREMENT_2026-11-29_run15-alphamissense-four-arm-shadow.md (the machine evidence stays in the
  owner's custody, cited by SHA-256). 9,737 collected, unchanged.
- **2026-11-29 -- the operational register (documentation only).** Section 6 gains the Windows validation and
  owner-block findings of the shadow comparison above (WIN-WMI-QUERY-CRASH-1, V2-RECEIPT-LINE-1, CLEANUP-TIMING-1,
  INLINE-SPLIT-PASTE-1, observed wall times), applied unchanged in its own commit from the patch the study's first
  freeze names (SHA-256 bc317a13). Both merged 2026-11-30 (pull request #89, main f34d0a6a).
- **2026-11-30 -- the study's evidence record (owner ruling of 2026-11-29, decision file 4a2abac4).** One
  EXECUTION_MEASUREMENT record, `records/measurements/preregistered-studies/REC-61d096aaf39043cda3a450d1a5ee1251`: 148 artifacts
  published verbatim and an inventory of 186 objects -- every one of the 121 digests F0 or F1 names, and every member of
  the study's packages -- each with one route: published here, an upstream reference, or the owner's custody (56 objects,
  hash and size only: the two GitHub creation responses, the per-row streams, the score-pass results, upstream products).
  Typed owner `repository_records/preregistered_study.py`; a standard-library verifier of the study's RFC 3161 tokens and
  their certificate and signature profile (`timestamp_token.py`; not a general RFC 3161 validator);
  a publication guard that reads the Git objects (`publication_guard.py`). The claims table (63 counts, 29 closures, 8
  ratios, each count read again from F0, F1, an F1-sealed census or the merged report's exact phrase, each with its score
  basis: score-free, prior-known or score pass; the alias control's F0 expectation, F1 reachability and score-pass value changes
  are kept apart) is rendered into the
  reader guide `docs/measurements/MEASUREMENT_2026-11-30_run15-shadow-evidence-family-reader-guide.md`. Revision 3's
  verifier, run under revision 4's release checks, accepts exactly the two counterexamples its failure record lists.
  9,737 -> 9,800 collected (+63 / -0).
- **2026-11-30 -- set ax opened: the evaluation-interface defect register (owner rulings 410b9765 and 3bebb5f6).** 19 defects in
  risk control (the pointwise `controls` mask, a non-finite grid or tolerance, a caller-supplied denominator, graded losses
  bounded as binary events, probabilities read as set membership, an impossible abstention, the Hoeffding-Bentkus inversion's
  documentation, a monotonicity gate that refuses a valid fixed-sequence certificate), the analysis contract (independence as
  a boolean authority; undeclared, conflicting and duplicate relationships), calibration (an AUROC (area under the receiver operating
  characteristic curve) gate standing in for alignment, score-domain coercion, an undeclared split purpose) and the conformal estimators (fallback provenance, strata
  truncation, the class universe, a NaN probability), each with an executable witness. 9,800 -> 9,823 collected (+23 / -0).
  Commit 2 repairs the eight risk-control defects: `control_risk` certifies the frozen grid's suffix from typed evidence per
  grid point (`BinaryEvents` from `positive_class_events`, whose trials are the eligible observations; `BoundedLosses` from
  `bounded_unit_losses`), Clopper-Pearson takes integer events only, the report (schema gvc.risk-control/2) carries
  `pointwise_pass` and `certified_mask` (no `controls`), the grid's digest and reference, the bound's version and the declared
  unit, and records empirical-risk and upper-bound increases instead of refusing them. 9,823 -> 9,842 (+32 / -13).
  Commit 3 repairs the four contract defects: the analysis contract (schema version 2) records each relationship once, between
  declared inputs, with one or more sources, and refuses undeclared parties, duplicates and contradictions; the
  `independence_claimed` boolean is retired, and `claims.upstream_independence_rule` requires every pair among the claim's
  parties. 9,842 -> 9,850 (+16 / -8).
  Commit 4 repairs the four estimator defects: probability matrices must be finite and real, labels class indices on the fitted
  axis, prediction matrices the fitted width and strata one per row; Mondrian records `threshold_provenance_` for every class of
  the axis (absent classes included) under a declared `small_group_rule` ('pooled_fallback', historical, or 'classwise', the
  finite-sample within-group rank with conservative inclusion), and counts unseen strata at prediction. 9,850 -> 9,861 (+17 / -6).
  Commit 5 repairs the three calibration defects, the last: `calibrate_completed_run` consumes the bound selected score and
  label directly, takes the gene from the writer's own annotation or a join by source observation with an exact universe,
  records AUROC descriptively (a correctly bound constant predictor is calibrated, AUROC 0.5) and the digest of every
  calibrated observation, and requires a declared split role and purpose (historical replay, method development on the
  validation split, or a final held-out claim with an unexposed exposure record); an unbound file is refused at the
  scientific entry and only inspected forensically, as a separate type written to separate files that the scientific writer
  and reader refuse; the report carries each class's threshold source, kind and rank. 9,861 -> 9,876 (+21 / -6).
- **2026-12-01 -- set ay: the gnomAD 4.1.2 monitoring baseline and the release/lr/ namespace (owner rulings of 2026-12-01).** The
  source monitor had been red on every scheduled run since 2026-09-27 for two review items: `release/4.1.2/` (newer than the
  approved 4.1.1) and the unsupported name `release/lr/`. The owner approved 4.1.2 as the monitoring baseline only (a
  constraint-only release whose rank and bin fields changed; no identified scientific consumer of those fields; production
  stays v4.1) and recognised `release/lr/` as the gnomAD long-read product, whose child releases are outside this monitor.
  Found while building it: the replay handler admitted only TODAY's baseline, so advancing the approval would have made every
  historical report an "unsupported replay"; each authenticated run is now replayed under its own baseline and semantics
  (run 8 keeps its 4.1.2 witness and fingerprint). Then, on the pull request (#92), both pytest jobs failed: superseding 4.1.1
  had dropped its record's evidence commit from the list CI's shallow checkout fetches, so two real-Git tests could not read it,
  while every full-history clone passed (CI-EVIDENCE-FETCH-1). The check now lists and verifies the evidence of every record,
  superseded ones included, and a CI-shaped shallow rehearsal joins every validation. The owner's A1BG witness is reproduced
  and recorded (`docs/measurements/MEASUREMENT_2026-12-01_gnomad-4.1.2-release-witness.md`). 9,876 -> 9,893 collected
  (+21 / -4).
- **2026-12-02 -- the `no_source_row` census evidence record (owner decision of 2026-12-02, file ed6f3838, Delivery 1).**
  The census GVC-AM-NSR-CENSUS-1130 ran on 2026-11-30 under C0 (anchored 16:46:43 UTC; issue #88 comment 7285226239) and is
  published once, with its own verifier profile (`repository_records/preregistered_census.py`, dispatched by the manifest's
  schema; the F0/F1 profile and its obligations unchanged): one C0 anchor, two implementation receipts, one reconciliation
  result and deviation C0-D1 with its own provenance (the frozen reconcile.py, quadratic, stopped after 11 minutes having
  written nothing; C0-D1 +4 -0 lines, two indexes; made after both record files existed and A's tally had been seen; the 17
  frozen census tests re-run live under both programs). 49,170 of 49,183 `no_source_row` observations have no canonical
  counterpart (99.97357%), 25.94490% of the 189,517 historically supported nuclear observations; 295 borrowed a row of another
  gene; 2,146 parent losses lie outside the census. The 918,414 records, previously only in the analysis sandbox, are now in
  owner custody; B's deleted database is recorded by the 8-character prefix that was all that was ever recorded.
  The reader guide records a dated observation on the parent's frozen Stage 2 genome-receipt check (no bracketing; only the
  first extraction compared), with the historical receipts passing the stronger check. 9,941 -> 9,964 collected (+23 / -0).
  Revision 2 (2026-12-03): GitHub's runner, which has no analysis sandbox, failed both live census runs on pull request #94; the
  parent's frozen Stage 2 fixture names three sandbox paths (revision 4's planner, the aj package, the A4 adjudication), now
  relocated in the test's temporary copy to the parent record's published, byte-verified files, with a test that no executed
  file names a sandbox path; the CI-shaped rehearsal now runs with the sandbox hidden. 9,964 -> 9,965 collected (+1 / -0).
  MERGED AND VERIFIED via pull request #94 at `6641882d`, tree `81d0212b`; the after-merge verification (record `06d9bf25`),
  the branch deletion (`e2b677e2`) and the cleanup (`85a6ba1a`) passed on the owner's machine 2026-12-03.
- **2026-12-02 -- set bj: issue #27 the decision register, the set-ay replay record, C2 maintenance (owner decision of
  2026-12-02, file 9480b75a).** The 2026-12-01 instruction to close #27 after a clean run missed that the publisher's destination
  check requires #27 open; the owner kept #27 as the register (retitled, a standing notice, the label reserved; owner-run block
  RT) and superseded the instruction in a dated correction. The set-ay transition is preserved as a replay record: the receipt
  renders byte for byte to the acknowledged comment; the 2026-11-30 and 2026-12-02 captures are byte-identical, and replaying
  both under the predecessor and successor policies attributes the two cleared findings entirely to the policy amendment
  (baseline 4.1.1 -> 4.1.2 clears the 4.1.2 witness; semantics v2 clears release/lr/). C2 maintenance: a permutation of the same
  reviews rendered different bodies and blocked acknowledgment recovery (comments.modified_ack), latent today but reachable
  with a second target; the comment now renders from one normalized decision and names its classification, the delivery outcome
  records the specific refusal code, and historical comments replay under the renderer that published them
  (`tests/unit/_c2_render_v1.py`; the qualification-record test had compared them with the current renderer).
  9,893 -> 9,941 collected (+48 / -0).
- **2026-12-03 to 2026-12-04 -- the December acquisition and the T1 anchor (owner rulings 49f93bc6, 378f3a41, b032a7e2,
  41855e2c, 1ce92909 and the placement ruling b007a8f3 of 2026-12-04).** The census record above merged and verified (pull
  request #94). The selected object of T0 was acquired once: `variant_summary_2026-12.txt.gz` from the official NCBI URL,
  458,604,222 bytes, SHA-256 `7d914c8f4bb038110e3a3f79ae6771459a0c4df5b457f72a484fd16cc0cbf647`, acquisition receipt
  `13d192de52c45303fdcbc973d42f975b8445a1c3e01361a84174c8004030ae3b`, custody inventory
  `b212dd307fc8a9647a2f7da4766ff62c98fcc22723565d9250de7aeaa15cbf5e`, sealed read-only in the owner's custody; no row has been
  read. The first verified acquisition from the official NCBI URL had the recorded size and SHA-256. Pre-download, download and
  post-download metadata agreed. Two gzip implementations accepted the stream. The adjacent publisher MD5 URL returned 404. The
  study pins the acquired bytes and records the client's debug-build warning (Git for Windows curl 8.23.0, a debug-enabled
  libcurl). The SHA-256 identifies what arrived and lets T1 detect any later change; it is not an independently authenticated
  publisher digest. T1 (protocol, code, synthetic controls, frozen manifest `2c04079e...`, 11,171 bytes) was anchored on
  2026-12-04: FreeTSA reply `37d14bad...` (genTime 06:25:39 UTC, after the request at 06:25:37 and before the comment) and
  issue #88 comment 7403446567 (06:26:12 UTC), both verified independently -- the reply by OpenSSL and by a second
  implementation, with eight negative controls refused, the comment by an unauthenticated read-back equal to its creation
  response (verification record `82ab1c3d...`, in the owner's custody). The second commit of this delivery publishes the
  manifest and its package byte for byte; execution needs a separate written authorization.
  Commit 2: `studies/GVC-AM-NSR-TRANSFER-2612/T1/` holds the manifest beside `GVC_T1_package_20261203/` (26 members, the
  original name, so the owner's verifier's folder-name and exact-membership rules both hold), `-text` (STUDY-FREEZE-PRESERVED-1)
  and outside the Docker context; the protocol is
  [`PROTOCOL.md`](../studies/GVC-AM-NSR-TRANSFER-2612/T1/GVC_T1_package_20261203/PROTOCOL.md).
  A reader can reproduce three different things, and they are not the same claim: (1) from a clone, that these are the frozen
  bytes -- the manifest's SHA-256, every member's, and Git's subtree `cbd8a97c...` (computed
  from the anchored bytes before the commit existed; `tests/unit/test_transfer_t1_freeze.py`); (2) in a disposable copy under
  the declared interpreter, the frozen code's behaviour on its synthetic inputs (73 tests, 35 of 35 mutants killed) and the
  rehearsal's feasibility -- development evidence, not a result (the rehearsal used historical B as a stand-in December with the
  genome base set to REF); (3) after an authorized execution, the December measurements, by replaying the pinned source and
  custody inputs. 9,965 -> 9,973 collected (+8 / -0).
- **2026-12-05 -- the agent-layer census AMS-M0 and the containment AMS-M1 (the owner's authorizations of 2026-12-05:
  measurement only, then a narrow repair unit with one inverted test per Critical and High finding).** Recorded in section
  6. The orchestrator's state file, which also holds the messages, is now read and written under one inter-process lock
  (standard library: `fcntl` or `msvcrt` on a `<state>.lock` sidecar), a damaged file raises `StateCorruptionError`, and each
  message subject has a payload contract (`PAYLOAD_SCHEMAS`). No source file outside `agent_layer/` and the AgentOps detector
  changes; no model, feature, source or admission changes; no agent trains anything. 9,973 -> 10,009 collected (+37 / -1 by
  node identity; the one removed identity is a renamed test).
- **2026-12-05 -- the data-freshness monitor can fail (AMS-M2).** Recorded in section 6. Changes
  `scripts/run_data_freshness.py`, the freshness detector and agent, one shared reason in `source_monitor/reason_catalog.py`
  (no interpretation ingredient: the source monitor's bound files are unchanged), and the new
  `monitoring/freshness_supervision.py`; the workflow file is unchanged except its comment in `source_monitor.yml`. No model,
  feature, source, admission or deployment changes. 10,009 -> 10,049 collected (+47 / -7 by node identity; corrected 2026-12-05
  from +41 / -1: six workflow-pin identities carry `source_monitor.yml` line numbers, which the comment moved).
- **2026-12-05 -- T1 executed, locked and released (study GVC-AM-NSR-TRANSFER-2612; the owner's E0 of 2026-12-05).** E0
  `95fdd02af4118553eae3192d33084c1b24eccb98d1cfd2c46398618c6e84a523` was timestamped at 12:05:46 UTC and verified
  independently before any December row was read. Attempt A1 ran the adapter and genome steps on the owner's computer (CPython
  3.14.6) and the frozen stages in the workspace (12:59:32 to 13:38:43 UTC); census implementations A and B wrote identical
  records (3,433,567 each), the sharded reconciliation closed, and the entry manifest found nothing missing, relabelled or
  unexpected. R0 `d3d68a924889eabe88bc75c8a955326d85877ebce37a605c9213181945994514` (118 outputs) was timestamped at 14:05:01
  UTC (reply `776cebfb...`), verified independently (OpenSSL, `freeze_anchor.py`, a second implementation, eight negative
  controls refused) and released. Result, under E0's interpretation rule (no threshold; reported regardless of direction):
  primary stratum `absent_from_both` S 104,719, G 104,111, N 29,229, C 29,229 (C/N = 1/1); R4 extension cells reported
  separately -- elsewhere in the Run 15 ledger 195 of 195, previously unrepresented 189 of 189; secondary stratum C/N
  580,943/581,048; the replay control reproduces each of the 49,177 November alleles still present, with 0 selection or
  witness disagreements. An independent recount from the released ledgers agrees exactly. The outputs are in owner custody
  (retention pack manifest `fbfc7ad7...`, 135 members); the result document is
  `RESULT_2026-12-05ca_T1-GVC-AM-NSR-TRANSFER-2612_A1-released` (owner custody). No score was read; scientific fitting and
  aa.3 stay closed; Q-y1 stays open.
- **2026-12-05 -- the T1 evidence record (the owner's ruling of 2026-12-05, 09:52 Eastern, on handoff 2026-12-05cb question 4).**
  `records/measurements/preregistered-studies/REC-ccd9ee0fc88942ccbbaecdd01977989b/` under the new transfer profile
  (`repository_records/preregistered_transfer.py`, schema `gvc.preregistered-transfer-record`, dispatched by
  `preregistered_census.parse_study_record`): 95 published files; 281 objects (63 published here, 27 the T1 freeze under
  `studies/`, 52 resolved in the F0/F1 or census record, 139 in owner custody by digest and size; none cited by digest alone:
  the nine owner decision files were measured from the session's `<prefix>-decision.txt` attachments -- the owner names every
  decision file `decision.txt` -- and the two executables from the paths E0 records, each SHA-256 verified first).
  `verify` re-proves from a clone: the four tokens and their order (T0 2026-12-02T15:05:17Z < T1 2026-12-04T06:25:39Z < E0
  12:05:46Z < R0 14:05:01Z), each freeze's commitment to the previous one, the start, completion and release receipts against
  E0 and R0, every R0 output's digest and byte count, the reconciliation's 16 shard results, and 77 claims with their closures
  and ratios (primary C/N 100.00000%; November C0 99.97357%, read from the census record). `StudyObject` gained one hook,
  `_check_size` (the base rule unchanged). 10,049 -> 10,078 collected (+29 / -0).
- **2026-12-05 -- the freshness probes observe what they claim; the reviewed baseline (the owner's freshness-baseline block,
  17:59Z, reviewed).** Recorded in section 6. `monitoring/registry.py` (ClinVar's `release_pattern`; AlphaFold, LOVD and gnomAD
  constraint MANUAL), the detector (`release_fingerprint`; an answered HTTP status kept), one shared reason
  `response.http_status` (no interpretation ingredient: the source monitor's bound files are unchanged), the freshness profile
  r1 -> r2, `configs/data_freshness_baseline.json` (new) and `data_freshness.yml` (`--baseline`). No model, feature, source,
  admission or deployment changes. 10,078 -> 10,099 collected (+23 / -2 by node identity).
- **2026-12-06 -- set cd (owner rulings 8c4fbb16 and b90a0592; the owner's answers of 09:22 Eastern).** Recorded in sections
  5 and 6. The personal email address in four files replaced by the GitHub no-reply address. Claims: payload schema version 2
  names the contract's declared inputs; a strict parse (no duplicate key, number or non-finite constant; exact fields;
  declared parties; one canonical record order) and a required `contract_id`; a pair recorded twice is UNKNOWN, never the last
  record read. Conformal: one rank authority; the ruling's grid reproduced (3,996 cases: decimal 0 discrepancies, binary64 230,
  all higher, Fraction of the float 547); calibration schema /3 records the alpha policy and the rank used (the reader accepts
  /2 as legacy-binary64-v1); grouped regions checked against exhaustive enumeration on 900 random blocks; rows must sum to one
  within the prediction contract's tolerance; APS ties declared (bit-identical without ties).
  10,099 -> 10,164 collected (+66 / -1 by node identity).
  Continued under rulings 0f7f6db1 and 9e4b64f3: APS tie policies are separately identified instruments (stable-v1 the
  conventional default; strict-v1 a comparator, not oracle-pivotal by the ruling's exact 11/15 counterexample; block-v1
  H + u M a qualification candidate) with RAPS ranks ordered, competition and end-of-block; RAPS refuses a negative or
  non-finite penalty; conformal_quantile refuses a non-finite score; ordinal probabilities are type-checked before
  conversion; split, Mondrian and ordinal fits are transactional; risk evidence is immutable (RISK-DENOMINATOR-UNBOUND-1
  completed). Group-aware calibration repairs CONFORMAL-CALIBRATION-UNIT-MISMATCH-1: the row rank only as a historical
  replay, a declared contract (grouping, member identity, sampling target, method) for every new calibration, exact
  masses, the coverage profile of the issued sets, both class targets kept apart, an immutable result and a verified
  publication. Two defects registered (partition roles; positional metadata). 10,164 -> 10,227 collected (+66 / -3 by
  node identity).
  Revised under ruling 04a8a30e before promotion: the training-conditional rank states its assumption (iid group scores
  given the frozen predictor; finite exchangeability alone fails, 916/1001 < 0.95, now an executable negative control) and
  the statistical inference policy names C1 the primary bounded-mean instrument (the three-way envelope withdrawn), the
  direct critical-sum risk test, the heterogeneous Bernoulli bound for binary-by-construction units, the scope of finite-look
  spending with planned-prefix examination, and the finite-population, calibration-conditional group-risk and
  large-rational research. 10,227 -> 10,228 collected (+1).
- **2026-12-07 -- set tc: the generator toolchain moves to pip 26.3 and pip-tools 7.7.0 (ruling D3 of evaluation ck;
  CI-PIP-RESUME-BYPASS-1).** Continuous integration run #1032 failed on a cut-short xgboost download. Measured against a
  local index with 20 fault scenarios: pip 26.1.2 conformed in 7 (every cut-short body a ProtocolError traceback, also
  under `PIP_RETRIES` and `PIP_DEFAULT_TIMEOUT`), pip 26.3 in 20, on Linux and on Windows (owner block W1, twice). The
  toolchain record regenerates itself from its own installation; one resumption budget (`RESUME_RETRIES` 5) is enforced by
  the installer and declared by both workflows; the train-test lock command passes the build constraint to generation
  (bodies unchanged); pip 26.3 leaves one big5-encoded joblib test file uncompiled (no correctness effect). No model,
  feature, source, admission or deployment changes; no score read. 10,228 -> 10,235 collected (+45 / -38 by node identity:
  seven new tests; 38 workflow-pin identities carry `ci.yml` and `drift_monitor.yml` line numbers, which the edits moved).
- **2026-12-09 -- set cq: the research portfolio reconciled, documentation only (owner rulings e3f4c3ef, 975b371e,
  dda67483 and b08e4996; evaluations cm to cp).** ADR-0006 records the architecture: the portfolio describes and never
  authorizes; typed identifiers with contextual aliases resolved by source context; clause-level decision succession with
  permanent withdrawal (CO-01); one gate system, Thresholds I to III as `GATE-I` to `GATE-III`, with all 49 obligations
  of the retired gates G0 to G5 dispositioned (20 mapped, 16 retained, 10 strengthened, 3 superseded, none withdrawn;
  five G2 obligations carried into `GATE-I`, whose own table omits them); four state dimensions with derived readiness.
  `docs/research/PORTFOLIO.md` defines the ten programs, thirteen capabilities, the gates, the quantitative work packages
  `WP-QUANTITATIVE-00` to `-07` and `STUDY-ASTHMA-001`; `docs/research/DECISION_PROJECTION.md` projects 180 adopted
  decisions in eight series (and evaluation cp's five proposals) with their relations and effective state. Section 5
  states each program's present activity; set tc recorded as merged; ROADMAP-DOCX-STALE-1 registered; the set bj and set ax
  entries of this section returned to date order. No code, model, feature, source, admission or deployment change.
  10,235 collected (unchanged).
- **2026-12-09 -- set cr: ruling 8be995f2 reconciled; ADR-0007; the tracked Word copy of this roadmap retired (owner ruling
  8be995f2, CQ-01 to CQ-17; evaluation cr; the owner's answers of 2026-12-09).** `docs/research/PORTFOLIO.md`: the "existing
  1D program" resolved to `PRG-FOUNDATIONS` in its context only (CQ-01); `CAP-FIT-AUTHORIZATION` separates implementation
  qualification (1D-1c.5), population isolation (1D-1d), authorization and post-fit certification (CQ-06);
  `CAP-CONFORMAL-JOINT-TOLERANCE` gains a separate-axis profile (CP-1), certified optimal among all dependence-robust
  per-axis rank vectors (CR-1: 4,516 ranks also under independence); `STUDY-ASTHMA-001` gains the source facts, the
  source-selection chronology, the implementation identities, the execution-to-result binding, the extended reference
  independence and the prespecified secondary diagnostics (CQ-08 to CQ-13, CR-2, CR-3, CR-6, CR-7).
  `docs/research/DECISION_PROJECTION.md`: ruling 8be995f2's manifest row; CP-1 to CP-5 as ruled; CQ-01 to CQ-17; CR-1 to
  CR-7; the CO relations they refine. ADR-0007 (normative): ADR-0001's rolling-name rule governs ingestion and sequence,
  never clause authority (CQ-02); typed preservation relations with a derived `superseded_by`; the owner's rulings to be
  preserved as a verification record, five of them, in restricted custody where their bytes carry link-tracking
  parameters or drafting-environment links (owner decision of 2026-12-09). `docs/ROADMAP.docx` removed and
  `scripts/make_roadmap_docx.py` re-contracted (CQ-04; ROADMAP-DOCX-STALE-1 resolved): output required and outside the
  repository, pandoc only unless a labelled fallback is asked for, no silent renderer switch, a refused (not truncated)
  table row, a provenance record beside every export. EVALUATION-ENDPOINT-CONTRACT-BINDING-1 registered with an executable
  witness (section 6; `docs/census/REGISTERED_DEFECTS_cr.json`). No model, feature,
  source, admission or deployment change. 10,235 -> 10,253 collected (+18: `tests/unit/test_make_roadmap_docx.py` 14, the
  witness file 4).
- **2026-12-10 -- set ct: workflow hygiene (owner ruling 28457cdb, section 20 and CR-26 to CR-30; rulings 007f6893 CR-18,
  CR-21, CR-22 and CR-25; evaluations cs and ct).** WIN-WMI-QUERY-CRASH-1 contained on CPython 3.12.10 for Windows by explicit
  policy and pinned scope (`deps/wmi_containment.py`; platform.py and _wmi.pyd pinned by SHA-256, measured independently of the
  interpreter): the tests, every child pytest, the environment observation and the environment check, and every pip the
  installer and the observation start (pip's user agent and `pip check` read the host's facts). Every child pytest is
  started by the root conftest's `child_pytest` (contained where the session is, only the plugins it names, its whole output
  kept, its identities admissible); CHILD-OUTPUT-TAIL-1 resolved. `scripts/install_locked_profile.py`: a preflight without
  `platform.uname()` refuses a wrong interpreter before anything exists, an exclusive reservation, pip from its verified wheel
  under one isolation policy (`deps/pip_isolation.py`), `pip config list` empty. Requires-Python judged on the actual
  interpreter (CR-26); target validation without host queries (CR-28); raw-byte roadmap provenance (CR-18); two workflows moved
  to the locked installer (CO-07). Four defects registered with witnesses (`docs/census/REGISTERED_DEFECTS_ct.json`); CR-25's
  three-valued applicability adopted. No model, feature, source, admission or deployment change; scientific fitting stays
  closed. A second commit (2026-12-11) repairs PLATFORM-WMI-QUERY-VERSION-1: four of the set's tests read or planted
  `platform._wmi_query`, which CPython 3.11 does not have (pull request #102's pytest (3.11) job: 4 failed, 10,277 passed);
  they now read it as the root conftest does and plant it with `raising=False`, and an AST guard refuses either form
  anywhere. A third commit (2026-12-11, owner ruling cdbde108, CR-48 to CR-59) follows validation revision 3's stop (a drift
  test's UNCONTAINED child died with 0xC000070A; the Windows Application Error record, collected read-only: the base
  interpreter, ntdll.dll offset 0xc6cf0): the containment runner gains a command-string mode (`-c`, no `__main__.__file__`)
  and `verification_child_argv`, which routes a verification child from the parent's LIVE containment state, never from the
  inherited marker; the three NannyML import probes, the source-absence census's two children and 57 launch sites in 39 test
  files go through it, and a guard reviews every remaining use of the interpreter's path (a census of every child the suite
  starts: 227 children of the interpreter from 78 sites). `child_output.run` records each child's process id, creation time
  and exact bytes before it can fail (CR-51). `scripts/verify_drift_libs.py` judges a DECLARED profile and target against the
  lock (DRIFT-EXPECTED-PROFILE-1 resolved, CR-57). Four CBPE boundary defects registered with witnesses
  (`docs/census/REGISTERED_DEFECTS_ct4.json`; repaired after set ct, CR-60 to CR-63). 10,253 -> 10,391 collected (+151 / -13
  by node identity).
