# T1 protocol -- GVC-AM-NSR-TRANSFER-2612

**Author: Monzia Moodie.** Freeze T1 of the score-free temporal transfer of the `no_source_row` census to the December 2026
ClinVar `variant_summary` archive. This document, the code it names and the T1 manifest are frozen together and anchored
before any December row is read. Execution needs a separate written authorization from the owner after the anchor.

## 1. Authority

| Item | Identity |
|---|---|
| T0 (release-selection freeze) | `T0_GVC-AM-NSR-TRANSFER-2612.json`, SHA-256 `064a579349bd22d1edda5c05960c48461de823d1ef8ca7184e63db15e6a3e3f7`, 13,373 bytes |
| T0 reply (FreeTSA, RFC 3161 time-stamp token) | SHA-256 `d7c02fa79953400b889d0bb2b2f28d952b0549b8e63184c42f8fc45ebfa367ae`; issue #88 comment 7349719180 |
| Ruling 2026-12-02a (T0 authority) | `9262298a-decision.txt`, SHA-256 `ed6f38389ea02ed4ef8ac6bf651c5bc855a816d78a17e59a94981b06e0a5358c` |
| Ruling 2026-12-02b (T0 authority) | `403b48c9-decision.txt`, SHA-256 `feb8ccc5009e3126f31b1f29162d374cd0c2b2de4bf9fa7a36ccaf6193fb58d9` |
| Ruling 49f93bc6 (R3, R4, R5; acquisition wording; delivery order) | SHA-256 `e56412fdf2dd7105339d31eab56c911592092a78d7e1068e092adfe169e6d5ce` |
| Ruling 378f3a41 (crosswalk check; exact census; resampling scope) | SHA-256 `57fbb179608fbed2e9ea0d1180852a432d2c5d7e051720ad1604240b3c11755e` |
| Owner addendum, 2026-12-03 12:57 Eastern (17:57 UTC) | reporting order: exact primary, then leave-one-target-out, then uniform target resampling |
| Ruling b032a7e2 (registration order; signed per-target decomposition) | SHA-256 `11bf1831a87a03c64d09683b4dbdf515dae5ff85866a2ad118b3023b4772710b` |
| Ruling 41855e2c ("proceed with T1") | SHA-256 `c105fe613ea3777436c2d5c8d25a4cbe9f01ba65d3448b96ec441ace63566d58` |
| Ruling 1ce92909 ("stop expanding the registration; finish T1") | SHA-256 `92373112a5e77bac8bdf8a79366b5c465e7829ad8e337e649c07c63a325c4f46` |

Scientific fitting and decision aa.3 (AlphaMissense score use) stay closed; question Q-y1 stays open. No score column of the
AlphaMissense product is ever decoded (columns 9 and 10 by the selected-arm producer; columns 8 to 10 by both census
implementations).

## 2. The selected object

The official NCBI (National Center for Biotechnology Information) ClinVar monthly tab-delimited archive
`variant_summary_2026-12.txt.gz`, first verified acquisition:

| Field | Value |
|---|---|
| Size | 458,604,222 bytes |
| SHA-256 | `7d914c8f4bb038110e3a3f79ae6771459a0c4df5b457f72a484fd16cc0cbf647` |
| Acquisition receipt `ACQUISITION_RECEIPT.json` | SHA-256 `13d192de...` (the full digest is in the T1 manifest) |
| Custody inventory `receipt-sha256.txt` | SHA-256 `b212dd30...` (the full digest is in the T1 manifest) |
| Custody folder | `Downloads\GVC_T0_source_20261203T145554Z` on the owner's computer, sealed read-only |

Provenance statement (the owner's wording, ruling 49f93bc6 section 1): *The first verified acquisition from the official
NCBI URL had the recorded size and SHA-256. Pre-download, download and post-download metadata agreed. Two gzip
implementations accepted the stream. The adjacent publisher MD5 URL returned 404. The study pins the acquired bytes and records
the client's debug-build warning.* The SHA-256 identifies what arrived and lets T1 detect any later change; it is not an
independently authenticated publisher digest. Execution depends on the local reader, decompressor, parser and study code, not
on the download client. The adapter rehashes the archive through the same file handle it reads, and publishes nothing unless
the digest and byte count equal the pins.

## 3. Fixed measurement (unchanged from F1 and C0)

The canonical AlphaMissense product `0516cfd7...`, the canonical crosswalk `bd102f6c...`, GENCODE (Encyclopedia of DNA
Elements gene annotation) v50 annotation `83fba3e9...`, release models v32 (GTF `da9dc827...`, protein-coding transcripts
`34a37d17...`, translations `cfc212cf...`), the revision-4 selector `locus_plan.py` `5370b9df...` (policy
`gvc.shadow.locus-mane-select-cds/3`) run from its archive `4d7ada93...`, the Stage-2 producer `stage2.py` `d7a52d4d...`
(its state precedence, binding authority and adjudication), the C0 census implementations A `d5a784c2...` and B
`1e86a370...`, and the C0-D1 reconciliation program `5465c48e...`. The GRCh38 reference FASTA `1e74081a...` with index
`1411003e...` is read only by the pinned genome reader `gvc_as_genome_bases.py` `f09f04e3...`. Full digests are in the T1
manifest.

## 4. Universes and strata (T0)

- **D**: eligible normalized nuclear single-nucleotide-variant alleles of the December archive under the T1 adapter
  (section 5).
- **B**: the cleaned Run 15 GRCh38 cohort `clinvar_grch38_clean.parquet` `8d8747eb...` (4,399,089 rows), projection chrom,
  pos, ref, alt.
- **S**: the three Run 15 splits (`meta_train` `d2c73394...`, `meta_val` `f385c6e3...`, `meta_test` `43fe2694...`),
  observation multiplicity kept before reduction to distinct keys.
- **Strata**: `absent_from_both` (primary), `baseline_only` (prespecified secondary), `split_replay` (historical replay
  control), `split_only_reconcile` (reconciled before any novelty claim; never primary). S minus B is computed over the whole
  history, independently of December.
- **Historical key normalization** (`t1_membership.py`): contig spelled c or `chr`+c for c in 1-22, X, Y; position a positive
  integer; REF and ALT single A, C, G or T after ASCII upper-casing (the Stage-1 normalization); every other row counted by
  reason, never matched.
- **Possible historical member** (unresolved membership, ruling 403b48c9 section 4): a December key is a possible member when
  a row of the B quarantine (`clinvar_grch38_structural.parquet` `173eb8ad...`, the 21,091 rows removed when B was built from
  `clinvar_grch38.parquet` `4f00f2fc...`, 4,420,180 rows) has the same contig and position, the same REF where the quarantined
  REF is a single base, and a VariationID equal to a VariationID of one of that key's December source rows. Position alone
  never matches. Possible membership never moves an allele between strata; it feeds the identification bounds (section 9).

## 5. Adapter (`t1_adapter.py`; rulings 403b48c9 section 3, 9262298a, 49f93bc6)

Frozen before any December row is read (the policy text is the module docstring):

1. **Header**: the first line begins `#AlleleID`; each of 13 required identity columns (`#AlleleID`, `VariationID`, `Type`,
   `Assembly`, `ChromosomeAccession`, `Chromosome`, `Start`, `Stop`, `ReferenceAllele`, `AlternateAllele`, `PositionVCF`,
   `ReferenceAlleleVCF`, `AlternateAlleleVCF`) appears exactly once; order not assumed; the header line's SHA-256 recorded;
   every data row has the header's field count.
2. **Decoding**: only the required identity columns are converted (strict ASCII). No clinical field is converted or kept.
3. **Assembly**: `Assembly == GRCh38` enters; every other value is counted by value.
4. **Contig**: 1-22, X, Y enter; `MT` gives `contig_mt_out_of_scope`; anything else `contig_out_of_scope`.
5. **Accession**: `ChromosomeAccession` must equal that contig's GRCh38 RefSeq accession (the table is verified against the
   pinned MANE v1.5 summary `d10ace27...` by the test suite) or be `na` (counted, allowed); otherwise
   `accession_incompatible`.
6. **Primary key**: the VCF (Variant Call Format) triple (`PositionVCF`, `ReferenceAlleleVCF`, `AlternateAlleleVCF`):
   canonical positive decimal position, REF and ALT each exactly one of A, C, G, T, REF different from ALT. The legacy triple
   (`Start`, `ReferenceAllele`, `AlternateAllele`) is compared like-for-like.
7. **Precedence** (first match): primary eligible and legacy identical -> `eligible_snv` (`agree`); primary eligible, legacy not
   eligible -> `eligible_snv` (`legacy_not_snv`); both eligible but different -> `conflicting_representation` (leaves D, kept in
   the discrepancy ledger); primary not eligible, legacy eligible -> `primary_not_snv_legacy_snv` (leaves D; counted);
   primary position missing (`""`, `na`, `-1`) -> `missing_placement`; otherwise `not_snv`.
8. **Outputs**: `alleles.tsv` (one row per distinct key with source row count and custody ordinals), `source_ledger.tsv` (every
   GRCh38 row: ordinal, AlleleID, VariationID, disposition, comparison, key), `discrepancies.tsv`, `adapter_receipt.json`.
   Accounting must close (GRCh38 rows = sum of dispositions; eligible rows = sum of allele source rows).

## 6. Molecular decision per December allele (`t1_selected.py`; ruling 9262298a)

One changed axis -- the population. The selector runs from the verified revision-4 archive bytes exactly as Stage 1 ran it
(choice digests recomputed, raw echoes checked); the pinned `stage2.py` functions `phase_c` (product scan), `phase_d` (the
complete canonical crosswalk, every state kept for presence decisions), `Binder` (the one binding authority) and
`selected_cell` (arm `11`, the frozen precedence) decide every allele. Each decision records the planner state, the full
selection tuple (annotation digest, policy, candidates), the target, the genome base and reference verdict, the product rows
at the allele with their physical row identities, support, the flow flags and the selected-arm state, reason and detail.

**Flow** (9262298a section 4; 403b48c9 section 3): S = alleles with at least one product row at the allele (score-free legacy
allele support); G = S with a chosen target and genome base equal to REF; N = G with selected-arm `no_source_row`; C = N with
census disposition `no_counterpart`. The all-input flow keeps every allele (planner states, reference verdicts, support);
the parent-comparable flow is S -> G -> N -> C in Stage 2's order (support before the reference verdict). The decisions
ledger and the plan are written gzip-compressed with a fixed level and a zero time stamp (byte-identical on a repeated run); the
receipt records both the compressed and the decompressed digests (the plain ledger measured 3.78 GB at production scale). Nothing
per allele is held in memory except the genome bases: the allele table (strictly increasing order checked) and the plan are
re-read in lockstep on every pass.

**Genome bases** (device step): the FASTA is on the owner's computer only. `t1_genome_driver.py` runs the pinned reader in
sequence -- one hash, the extractions, one hash -- and records its own start and end instants (UTC, microseconds) in
`instants.json`. `audit_genome` refuses unless: one FASTA identity and metadata across every receipt; the reader, index and
positions pins match; each receipt's completion (whole seconds) lies inside its driver window; the first hash ended before
the first extraction began; the last hash began after the last extraction ended; the two hash receipts are distinct; every
allele has a base. This is stronger than Stage 2's frozen audit (9262298a section 1).

## 7. Census on December units (`t1_census_a.py`, `t1_census_b.py`, C0 question order unchanged)

Units: `POP` = N; `PC` (positive control) = selected-arm `bound`; `NC` (negative control) = selected-arm `no_source_row` with
zero product rows at the allele. A supported `no_source_row` outside N is impossible under the pinned precedence and is
refused, never dropped. Implementation A executes the pinned C0 implementation A and the pinned Stage-2 producer it reuses;
implementation B shares no code with A or the binding authority and reuses only the pinned C0 implementation B's own readers,
consequence function and mawk program, reading the product through `gzip -dc | cut -f1-4,7 | mawk`. Records follow schema
`gvc.census.nsr-record/1` (split `D`, observation identifier = allele key) with one added field, `allele_row_genes` (the
unversioned v32 gene, or null, of every exact-allele product row in custody order). Both publish only on success.

**Reconciliation**: the pinned C0-D1 `reconcile.py` (bytes unchanged) must close (A equals B, controls pass). It holds both
record sets in memory, which is feasible for C0's 918,414 records but not for about 3.3 million records per implementation, so
`t1_reconcile_sharded.py` runs it over 16 key shards (shard = the first 16 hexadecimal digits of SHA-256 of the observation
identifier, modulo 16; both files split by the same rule) and combines the shard results. The combination is exact because every
compared quantity is a property of one record or one key and a record line contains its key: counts add, the additive multiset
screens add modulo 2^256, and primary reconciliation, the controls and the status hold globally exactly when they hold in every
shard. Each shard's full result is kept. Implementation B records its working SQLite database by digest and size and removes
it, as C0's B did; it builds its units with one insert and indexes every table it probes per unit (the rehearsal found two
quadratic probes in the first adaptation). **Entry-manifest check**
(`t1_reconcile_inputs.py`; 9262298a acceptance row 1): an independent reading of the decisions ledger recomputes the S, G
and N flags from the ledger's own fields and the expected units, and compares the key universe and population label of each
implementation's records (missing, unexpected, relabelled must all be empty).

## 8. Report (`t1_report.py`) -- frozen reporting order

Every rate is `numerator/denominator` text with its integer counts; a zero denominator is shown as undefined; no float
reaches the report; exact census results never receive a sampling interval. Exact rationals are written in full, however many
digits (an equal-target mean has a denominator up to the least common multiple of the targets' allele counts). The report
reads the membership and the decisions together line by line (same published order; the same key and ordinal on every line)
into a columnar form, keeps census records for N only, and joins each historical observation to its plan line while streaming
the plan. Findings are issued only when the
reconciliation status is `closed`.

1. **Primary (exact)**, per stratum and overall: the all-input and parent-comparable flows; C/N (primary explanatory), N/S
   (absence burden), C/S (attributable burden), G/S and N/G, with C/S = (G/S)(N/G)(C/N) verified exactly when every
   denominator is positive; `other_gene_only` among N and among C. **R5 weighting**: C/N and C/S by allele, equal target
   transcript and equal target gene (alleles pooled within gene), with mapped and unmapped counts; the transcript-gene
   bijection on N (both directions); within-target constancy of `no_counterpart`. The target-protein-family endpoint is
   **unevaluable** (no qualified family mapping; T0). **R4 exposure**: four strata x target category (in the C0 target set /
   elsewhere in the Run 15 chosen-target ledger / previously unrepresented / no unique target, typed by selector state /
   historical exposure unresolved), as the population flow and as the explanation within `no_source_row`, margins by
   distinct union; every C0 target must lie in the Run 15 chosen-target ledger. **Crosswalk check** (378f3a41): z_t from the
   pinned reverse crosswalk for every target of the union of November and December N, compared with both populations'
   census dispositions; zero per-target disagreements required; owner-form and three-term decompositions; target
   composition with the declared reference level c = p_November and turnover masses; the signed per-target parts
   (December-only / November-only / shared; b032a7e2).
2. **First sensitivity**: concentration (sum n)^2 / sum n^2, number of targets, targets contributing events and non-events,
   largest target weight; leave-one-target-out, exact rationals, the largest absolute change with the SET of targets attaining
   it.
3. **Secondary sensitivity** ("target-resampling sensitivity range", observed target pool only): for the equal-target
   endpoint whose target fractions are all 0 or 1, the exact Binomial law (no Monte Carlo); otherwise and for the
   allele-weighted endpoint, numpy PCG64 with seed 20261203 and 10,000 replicates, exact replicate statistics, the inverse-CDF
   (cumulative distribution function) quantile rule (smallest k with k/B >= p) at 1/40 and 39/40 with the Monte Carlo
   order-statistic band; the paired November-December contrast resamples the union of targets carrying (e0, n0, e1, n1)
   (seed 20261204), undefined replicates counted. Rates whose denominators include non-unique-target alleles keep the exact
   full-population value; any resampling of them carries the narrower target-mappable label.

Further sections: **membership** identification bounds for C/N in the primary stratum, [a/(a+b+d), (a+c)/(a+b+c)];
**replay** (split_replay keys only): each historical observation reaches its Stage-1 plan record through its ledger line
(`plan_line`), with the ledger and manifest walked together line by line (equal lengths, same observation on every line),
the plan digest recomputed, and the plan record required to echo the observation's raw fields and carry the ledger's state
and digest; selection tuples (annotation digest, policy, state, all candidates) are compared only after exact key agreement,
then the Stage-2 witness (genome base, support, state, reason, physical row); missing witnesses (coverage) and witnessed
disagreements (concordance) are counted separately and listed; **attribution** (cross-gene diagnostic: forced /
known-possible / uncertainty-inclusive upper) beside the frozen reason, never changing membership or endpoints;
**hypotheses** H1 `exact_row_present` in N (a contradiction witness), H2 `transcript_absent_from_product`, H3 `missense`
absences with the count of evaluable opportunities (zero opportunities is distinguished from an observed zero).

Outcome rule (T0): a result is issued even when the prior finding does not recur. Interpretation is limited to the measured
release.

## 9. Optional R3 panel (`t1_panel.py`; 49f93bc6 sections 2 and 4; 378f3a41)

Separately runnable so historical archive availability cannot postpone the primary transfer. Named panel: the official
monthly `variant_summary` editions 2026-07, 2026-08, 2026-09, 2026-10, 2026-11 (acquired only after the T1 anchor, each
under its own acquisition receipt; a July digest match establishes July identity only) and the terminal 2026-12 edition
(the T1 archive). Each month is read by the same adapter. States per December key and month: `+` eligible that month; `?`
missing edition, or the key named only by an unresolved representation that month; `-` qualified absence. Reported: first
definite month, feasible first-presence months, reappearance (established / possible / ruled_out_on_panel, exhaustive
completion of unknown months), and the panel ledger per month (basename, archive digest and size, adapter receipt digest,
parser schema and adapter code digest, scan completion, eligibility accounting). R3 never reassigns a stratum.

## 10. Execution order (after the anchor AND a separate written authorization)

1. `t1_run.py preflight t1_config_production.json` -- every fixed input re-measured against its pin.
2. On the owner's computer (its Linux shell; Python 3.10.12 measured): `t1_adapter.py ARCHIVE 7d914c8f... 458604222 OUT` on
   the sealed custody copy in place -- the archive (458,604,222 bytes) exceeds the 400 MB per-file transfer limit, so it is never
   staged; the adapter rehashes it through its own file handle and publishes nothing unless digest and size equal the pins
   (packed keys: 840 MB peak on a synthetic 9,000,000-row archive). Its outputs are compressed with gzip on the computer, staged,
   decompressed and checked against `adapter_receipt.json`.
3. `t1_run.py prepare CONFIG ADAPTER_DIR ROOT` -- adapter outputs verified; the membership in its own process; the positions
   file.
4. On the owner's computer: `t1_genome_driver.py READER f09f04e3... FASTA FAI POSITIONS OUT CONTIG_GROUPS...`; the output
   folder (bases, receipts, `instants.json`) is staged.
5. `t1_run.py execute CONFIG ROOT GENOME_DIR` -- each of the selected decisions, census A, census B, the sharded reconciliation
   and the report runs in its own interpreter process, its exit status, wall time and peak memory recorded; the entry-manifest
   check runs on both record files; every pin of a later step is read from the receipt of the step that produced it.
6. Optional, independently: the R3 panel.

**Environment**: Python 3.12 (the CI-pinned interpreter: Python 3.12.3, pytest 9.0.3, numpy 2.4.4, pandas 2.3.3, scipy 1.17.1)
or 3.13; **below 3.14**, because the pinned C0 implementation B binds a sequence to the `?1` SQLite placeholder, deprecated in
Python 3.12 and an error from 3.14. SQLite and mawk versions are recorded in the receipts. One large job at a time.

## 11. Acceptance (synthetic controls; `tests/`)

The tests (`test_run.txt` records the run) all pass under the CI-pinned interpreter with `-W error::DeprecationWarning`. They
cover the acceptance rows of rulings 9262298a, 403b48c9 and 49f93bc6, including: both implementations omitting the same allele
is caught by the entry manifest; a supported `no_source_row` outside N is refused, never dropped; the entry manifest recomputes
the flow flags; the same allele under a new VariationID is one allele; a second ALT at a coordinate is its own allele; a December
archive whose bytes differ from the pin publishes nothing; genome-receipt substitutions, overlaps and late hashes are refused;
the replay joins each historical observation to its plan line through the ledger and compares the whole selection tuple; the
sharded reconciliation equals the whole-file run and detects one differing record; the execution driver runs end to end
(preflight, prepare, genome driver, execute) on the synthetic world; the historical acceptance through the ordinary aggregation
path on the C0 records `2783cc90...` (49,170/49,183; 3,756/3,761; counterpart-present target allele counts [6, 4, 1, 1, 1];
transcript-gene bijection over 3,761 targets); the exact binomial range; the leave-one-target-out tie sets and sign; the
decomposition identities; the membership bounds against exhaustive enumeration; the R3 automata against brute force.
**Mutation check** (`mutation_t1.py`; `mutation_run.txt`): every listed mutant must be killed by a failing test (a collection or
fixture error never counts).

**Production-scale rehearsal** (`REHEARSAL_LOG.json`): the whole chain on historical data -- the cleaned baseline B itself as a
stand-in December archive, with the genome verdict substituted (every base equal to REF, because the reference FASTA is on the
owner's computer only) -- to measure time, memory and disk. It is not a study result. Defects it found before freezing, each
repaired above: the adapter's and the membership's memory; the decision ledger's size; one process for all steps; census B's
quadratic unit update and unindexed stable-identifier probe, and its collected records; the reconciliation's memory; the
report's memory and its digit limit. With the repairs, implementations A and B wrote byte-identical records (3,278,275 records)
and the replay of Run 15's own alleles reproduced every Stage-1 selection (1,413,582 compared) and every Stage-2 witness
(919,486 compared) with zero disagreements. The final rehearsal ran end to end in about 46 minutes in the workspace (adapter
55 s; membership 65 s; selected decisions 625 s; census A 322 s; census B 910 s; sharded reconciliation 436 s; report 222 s),
each step in its own process under a 6 GB address-space limit; the largest peak resident memory was census A's, 4,808 MB.

**Production measurements already made (no December data)**: the Stage-1 trio has 1,490,014 observations, 1,490,014 plan lines,
0 exclusions and 16,556 Run 15 chosen targets; B keys 4,098,783 distinct eligible alleles of 4,399,089 rows; S keys 1,413,582;
S minus B over the whole history is empty; the adapter, run on B written as an archive, yields exactly B's 4,098,783 keys.

## 12. Changes to frozen code

None. Every pinned producer is executed from its pinned bytes; T1 code only supplies the December population and the
reporting. Any deviation after the anchor is a dated, disclosed deviation recorded before the affected outcome is read.
