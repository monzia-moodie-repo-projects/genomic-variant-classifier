# MEASUREMENT 2026-12-05 -- reader guide to the evidence record of the transfer study GVC-AM-NSR-TRANSFER-2612 (T1, attempt A1)

Author: Monzia Moodie. Written 2026-12-05 under the owner's ruling of 2026-12-05 (09:52 Eastern) on handoff 2026-12-05cb,
question 4 ("A published T1 evidence record (new). ... I agree"). The study was **executed on 2026-12-05** (attempt A1) and this
record **publishes it on the same day**. Nothing here changes T0, T1, E0, R0, the frozen programs or any output, and no
AlphaMissense score was read to write it.

## What the record is

`records/measurements/preregistered-studies/REC-ccd9ee0fc88942ccbbaecdd01977989b/` holds:

- `artifacts/`: 95 files, the exact bytes the study produced:
  - `freezes/`: T0 (the release selection), E0 (the execution authorization) and R0 (the result lock). T1 (the protocol) is not
    copied: it was published byte for byte before execution under `studies/GVC-AM-NSR-TRANSFER-2612/T1/`, and the record resolves
    it there (route `study_freeze`, 27 files, exact membership checked);
  - `t0-anchor/`, `t1-anchor/`, `e0-anchor/`, `r0-anchor/`: the four timestamp anchor folders (FreeTSA, RFC 3161 (Request for
    Comments 3161)). The two GitHub comment-creation responses (`.http`) are withheld, as in the earlier records;
  - `receipts/`: the start receipt, the completion receipt, the release receipt and the interpretation header;
  - `outputs/run/`: `report.json`, the reconciliation result and the entry-manifest check, each at the path R0 gives it;
  - `verification/`: the independent verification records of the T1, E0 and R0 anchors;
  - `recount/`: the independent recount program (it shares no code with the frozen report program) and its printed output.
- `manifest.json`: an inventory of 281 objects, each with ONE route:
  - 63 published here, verbatim;
  - 27 the T1 freeze, published before execution under studies/;
  - 52 resolved in the F0/F1 record or the census record;
  - 139 held in owner custody, by digest and size;

  Every one of the 323 digest pointers the four freezes name (T0 40, T1 81, E0 66, R0 136) has exactly one entry.

**Beyond the byte set first approved, and approved separately.** The set approved at 09:52 Eastern was the R0 document and the E0 and R0 anchor folders, the release
receipt and interpretation header, `report.json`, the reconciliation and entry-manifest results, the verification records and the
recount. T0, E0 and the T0 and T1 anchor folders, and the start and completion receipts, are added because the chain cannot be
verified from a clone without them: R0 commits E0 by digest, E0 commits T1's reply, T1 commits T0, and R0 names the start and
completion receipts. The owner approved publishing these five items on 2026-12-05 at 12:10 Eastern: "Yes, publish the five
items beyond the list I approved."

**No object is cited by digest alone.** The transfer profile has a route `cited` (size null) for an object whose size is recorded
nowhere; this record uses it for none. The nine owner decision files the freezes name (bab0d853, 87a27478, 2026-12-02a
(9262298a), 2026-12-02b (403b48c9), 1ce92909, 378f3a41, 41855e2c, 49f93bc6 and b032a7e2) are measured from the copies the owner
attached to the record keeper's session -- he names every decision file `decision.txt`, so each arrived as
`<prefix>-decision.txt`, the prefix being the label the freezes use -- and the owner's CPython 3.14.6 and OpenSSL 4.1.0
executables from the files at the paths E0 records, staged read-only on 2026-12-05. Each object's SHA-256 was verified against the
digest its freeze names before its byte count was taken; all eleven are held in owner custody.

**The empty file.** R0 names ten outputs that are empty: nine captures of standard error that stayed empty, and implementation B's
negative-control hit list. The
transfer profile admits size 0 for exactly the SHA-256 of the empty string, and for nothing else.

The typed owner is `src/genomic_variant_classifier/repository_records/preregistered_transfer.py`, chosen by the manifest's `schema`
(`gvc.preregistered-transfer-record`) through `preregistered_census.parse_study_record`. The F0/F1 and census profiles are
unchanged: `StudyObject` gained one hook, `_check_size`, whose base rule is the previous one.

## What the transfer profile requires

Each item is a required part of the manifest and a stage of `verify`; a manifest that omits one does not parse.

1. **Four anchored freezes.** Each token verifies offline against its nonce-bearing request, the exact freeze bytes and the
   published root (DER (Distinguished Encoding Rules) SHA-256 `a6379e7cecc05faa3cbf076013d745e327bbbaa38c0b9af22469d4701d18aabc`),
   and carries exactly that root. The genTimes are strictly ordered:
   - T0 2026-12-02T15:05:17Z;
   - T1 2026-12-04T06:25:39Z;
   - E0 2026-12-05T12:05:46Z;
   - R0 2026-12-05T14:05:01Z.
2. **Each later freeze commits the earlier one.** T1 commits T0's manifest, byte count and reply; E0 commits T1's manifest, byte
   count and reply and the root; R0 commits T1, E0's manifest, request and reply, and E0's genTime.
3. **The attempt.** The start receipt (named by R0) names E0, its request and its reply, and its own clock (12:24:42Z) is after the
   E0 token; the completion receipt (named by R0) is before the R0 token; the release receipt names R0, its request and reply,
   and the 118 outputs it re-verified, after the R0 token; the interpretation header names the release receipt and carries E0's
   interpretation rule verbatim.
4. **Sealed outputs.** Every output R0 names is inventoried with R0's digest and byte count; a published output sits at
   `artifacts/outputs/<the path R0 gives it>`. The reconciliation result and entry-manifest check are the bytes R0 records; the
   reconciliation is closed, controls pass, the two implementations' 3,433,567 records are identical, the program is the one T1
   pins, and each of the 16 shard results is an output R0 seals.
5. **One disposition per object across the family.** An object the F0/F1 record or the census record already inventories resolves
   there; its digest, size, role, disclosure and archive members must equal that record's entry.

## The result, at the right scale

The claims table below is rendered from the record. The interpretation rule (E0, decision 87a27478 line 283) asks for R4's
population-flow counts and explanation counts per frozen T0 stratum, "elsewhere in the Run 15 chosen-target ledger" and
"previously unrepresented" reported separately, a zero denominator unevaluable, and no threshold.

- **Primary stratum (absent_from_both):** every one of the 29,229 December no_source_row alleles has no canonical crosswalk
  counterpart (C/N = 29,229/29,229). In November's census C0 the same fraction was 49,170/49,183 observations. The units differ
  (December counts distinct alleles; C0 counted historical observations), so the two are reported side by side, not pooled.
- **R4 cells of the primary stratum:** in the C0 target set 28,845; elsewhere in the Run 15 chosen-target ledger 195; previously
  unrepresented 189; the two no-unique-target cells have N = 0, so their fractions are unevaluable.
- **Secondary stratum (baseline_only):** C/N = 580,943/581,048. **Replay (split_replay):** 49,164/49,177.
  **split_only_reconcile** is empty: every fraction there is unevaluable.

<!-- claims-table:begin -->
| Claim | Count | Unit | Population | Evidence |
|---|---:|---|---|---|
| absent_from_both (PRIMARY: absent from the Run 15 baseline and splits): alleles with allele support (S) | 104,719 | alleles | absent_from_both alleles with allele support (S) | `run/report.json` (sealed by R0) `/flow/absent_from_both/parent_comparable/S` |
| absent_from_both (PRIMARY: absent from the Run 15 baseline and splits): alleles with a unique MANE Select target and a matching reference base (G) | 104,111 | alleles | absent_from_both alleles with a unique MANE Select target and a matching reference base (G) | `run/report.json` (sealed by R0) `/flow/absent_from_both/parent_comparable/G` |
| absent_from_both (PRIMARY: absent from the Run 15 baseline and splits): alleles whose target transcript has no publisher row at the allele (N, no_source_row) | 29,229 | alleles | absent_from_both alleles whose target transcript has no publisher row at the allele (N, no_source_row) | `run/report.json` (sealed by R0) `/flow/absent_from_both/parent_comparable/N` |
| absent_from_both (PRIMARY: absent from the Run 15 baseline and splits): alleles no_source_row with no canonical crosswalk counterpart (C) | 29,229 | alleles | absent_from_both alleles no_source_row with no canonical crosswalk counterpart (C) | `run/report.json` (sealed by R0) `/flow/absent_from_both/parent_comparable/C` |
| baseline_only (PRESPECIFIED SECONDARY: in the baseline, not in the splits): alleles with allele support (S) | 2,221,380 | alleles | baseline_only alleles with allele support (S) | `run/report.json` (sealed by R0) `/flow/baseline_only/parent_comparable/S` |
| baseline_only (PRESPECIFIED SECONDARY: in the baseline, not in the splits): alleles with a unique MANE Select target and a matching reference base (G) | 2,211,076 | alleles | baseline_only alleles with a unique MANE Select target and a matching reference base (G) | `run/report.json` (sealed by R0) `/flow/baseline_only/parent_comparable/G` |
| baseline_only (PRESPECIFIED SECONDARY: in the baseline, not in the splits): alleles whose target transcript has no publisher row at the allele (N, no_source_row) | 581,048 | alleles | baseline_only alleles whose target transcript has no publisher row at the allele (N, no_source_row) | `run/report.json` (sealed by R0) `/flow/baseline_only/parent_comparable/N` |
| baseline_only (PRESPECIFIED SECONDARY: in the baseline, not in the splits): alleles no_source_row with no canonical crosswalk counterpart (C) | 580,943 | alleles | baseline_only alleles no_source_row with no canonical crosswalk counterpart (C) | `run/report.json` (sealed by R0) `/flow/baseline_only/parent_comparable/C` |
| split_replay (HISTORICAL REPLAY: in the baseline and the splits): alleles with allele support (S) | 189,473 | alleles | split_replay alleles with allele support (S) | `run/report.json` (sealed by R0) `/flow/split_replay/parent_comparable/S` |
| split_replay (HISTORICAL REPLAY: in the baseline and the splits): alleles with a unique MANE Select target and a matching reference base (G) | 188,399 | alleles | split_replay alleles with a unique MANE Select target and a matching reference base (G) | `run/report.json` (sealed by R0) `/flow/split_replay/parent_comparable/G` |
| split_replay (HISTORICAL REPLAY: in the baseline and the splits): alleles whose target transcript has no publisher row at the allele (N, no_source_row) | 49,177 | alleles | split_replay alleles whose target transcript has no publisher row at the allele (N, no_source_row) | `run/report.json` (sealed by R0) `/flow/split_replay/parent_comparable/N` |
| split_replay (HISTORICAL REPLAY: in the baseline and the splits): alleles no_source_row with no canonical crosswalk counterpart (C) | 49,164 | alleles | split_replay alleles no_source_row with no canonical crosswalk counterpart (C) | `run/report.json` (sealed by R0) `/flow/split_replay/parent_comparable/C` |
| split_only_reconcile (in the splits, not in the baseline): alleles with allele support (S) | 0 | alleles | split_only_reconcile alleles with allele support (S) | `run/report.json` (sealed by R0) `/flow/split_only_reconcile/parent_comparable/S` |
| split_only_reconcile (in the splits, not in the baseline): alleles with a unique MANE Select target and a matching reference base (G) | 0 | alleles | split_only_reconcile alleles with a unique MANE Select target and a matching reference base (G) | `run/report.json` (sealed by R0) `/flow/split_only_reconcile/parent_comparable/G` |
| split_only_reconcile (in the splits, not in the baseline): alleles whose target transcript has no publisher row at the allele (N, no_source_row) | 0 | alleles | split_only_reconcile alleles whose target transcript has no publisher row at the allele (N, no_source_row) | `run/report.json` (sealed by R0) `/flow/split_only_reconcile/parent_comparable/N` |
| split_only_reconcile (in the splits, not in the baseline): alleles no_source_row with no canonical crosswalk counterpart (C) | 0 | alleles | split_only_reconcile alleles no_source_row with no canonical crosswalk counterpart (C) | `run/report.json` (sealed by R0) `/flow/split_only_reconcile/parent_comparable/C` |
| all December alleles: alleles with allele support (S) | 2,515,572 | alleles | all alleles with allele support (S) | `run/report.json` (sealed by R0) `/flow/all/parent_comparable/S` |
| all December alleles: alleles with a unique MANE Select target and a matching reference base (G) | 2,503,586 | alleles | all alleles with a unique MANE Select target and a matching reference base (G) | `run/report.json` (sealed by R0) `/flow/all/parent_comparable/G` |
| all December alleles: alleles whose target transcript has no publisher row at the allele (N, no_source_row) | 659,454 | alleles | all alleles whose target transcript has no publisher row at the allele (N, no_source_row) | `run/report.json` (sealed by R0) `/flow/all/parent_comparable/N` |
| all December alleles: alleles no_source_row with no canonical crosswalk counterpart (C) | 659,336 | alleles | all alleles no_source_row with no canonical crosswalk counterpart (C) | `run/report.json` (sealed by R0) `/flow/all/parent_comparable/C` |
| absent_from_both, R4 cell elsewhere_in_run15: alleles with allele support (S) | 74,508 | alleles | absent_from_both alleles in R4 cell elsewhere_in_run15 with allele support (S) | `run/report.json` (sealed by R0) `/exposure/population_flow/absent_from_both/cells/elsewhere_in_run15/S` |
| absent_from_both, R4 cell elsewhere_in_run15: alleles whose target transcript has no publisher row at the allele (N, no_source_row) | 195 | alleles | absent_from_both alleles in R4 cell elsewhere_in_run15 whose target transcript has no publisher row at the allele (N, no_source_row) | `run/report.json` (sealed by R0) `/exposure/population_flow/absent_from_both/cells/elsewhere_in_run15/N` |
| absent_from_both, R4 cell elsewhere_in_run15: alleles no_source_row with no canonical crosswalk counterpart (C) | 195 | alleles | absent_from_both alleles in R4 cell elsewhere_in_run15 no_source_row with no canonical crosswalk counterpart (C) | `run/report.json` (sealed by R0) `/exposure/population_flow/absent_from_both/cells/elsewhere_in_run15/C` |
| absent_from_both, R4 cell in_C0_target_set: alleles with allele support (S) | 28,859 | alleles | absent_from_both alleles in R4 cell in_C0_target_set with allele support (S) | `run/report.json` (sealed by R0) `/exposure/population_flow/absent_from_both/cells/in_C0_target_set/S` |
| absent_from_both, R4 cell in_C0_target_set: alleles whose target transcript has no publisher row at the allele (N, no_source_row) | 28,845 | alleles | absent_from_both alleles in R4 cell in_C0_target_set whose target transcript has no publisher row at the allele (N, no_source_row) | `run/report.json` (sealed by R0) `/exposure/population_flow/absent_from_both/cells/in_C0_target_set/N` |
| absent_from_both, R4 cell in_C0_target_set: alleles no_source_row with no canonical crosswalk counterpart (C) | 28,845 | alleles | absent_from_both alleles in R4 cell in_C0_target_set no_source_row with no canonical crosswalk counterpart (C) | `run/report.json` (sealed by R0) `/exposure/population_flow/absent_from_both/cells/in_C0_target_set/C` |
| absent_from_both, R4 cell no_unique_target:ambiguous_mane_cds: alleles with allele support (S) | 38 | alleles | absent_from_both alleles in R4 cell no_unique_target:ambiguous_mane_cds with allele support (S) | `run/report.json` (sealed by R0) `/exposure/population_flow/absent_from_both/cells/no_unique_target:ambiguous_mane_cds/S` |
| absent_from_both, R4 cell no_unique_target:ambiguous_mane_cds: alleles whose target transcript has no publisher row at the allele (N, no_source_row) | 0 | alleles | absent_from_both alleles in R4 cell no_unique_target:ambiguous_mane_cds whose target transcript has no publisher row at the allele (N, no_source_row) | `run/report.json` (sealed by R0) `/exposure/population_flow/absent_from_both/cells/no_unique_target:ambiguous_mane_cds/N` |
| absent_from_both, R4 cell no_unique_target:ambiguous_mane_cds: alleles no_source_row with no canonical crosswalk counterpart (C) | 0 | alleles | absent_from_both alleles in R4 cell no_unique_target:ambiguous_mane_cds no_source_row with no canonical crosswalk counterpart (C) | `run/report.json` (sealed by R0) `/exposure/population_flow/absent_from_both/cells/no_unique_target:ambiguous_mane_cds/C` |
| absent_from_both, R4 cell no_unique_target:no_mane_cds: alleles with allele support (S) | 570 | alleles | absent_from_both alleles in R4 cell no_unique_target:no_mane_cds with allele support (S) | `run/report.json` (sealed by R0) `/exposure/population_flow/absent_from_both/cells/no_unique_target:no_mane_cds/S` |
| absent_from_both, R4 cell no_unique_target:no_mane_cds: alleles whose target transcript has no publisher row at the allele (N, no_source_row) | 0 | alleles | absent_from_both alleles in R4 cell no_unique_target:no_mane_cds whose target transcript has no publisher row at the allele (N, no_source_row) | `run/report.json` (sealed by R0) `/exposure/population_flow/absent_from_both/cells/no_unique_target:no_mane_cds/N` |
| absent_from_both, R4 cell no_unique_target:no_mane_cds: alleles no_source_row with no canonical crosswalk counterpart (C) | 0 | alleles | absent_from_both alleles in R4 cell no_unique_target:no_mane_cds no_source_row with no canonical crosswalk counterpart (C) | `run/report.json` (sealed by R0) `/exposure/population_flow/absent_from_both/cells/no_unique_target:no_mane_cds/C` |
| absent_from_both, R4 cell previously_unrepresented: alleles with allele support (S) | 744 | alleles | absent_from_both alleles in R4 cell previously_unrepresented with allele support (S) | `run/report.json` (sealed by R0) `/exposure/population_flow/absent_from_both/cells/previously_unrepresented/S` |
| absent_from_both, R4 cell previously_unrepresented: alleles whose target transcript has no publisher row at the allele (N, no_source_row) | 189 | alleles | absent_from_both alleles in R4 cell previously_unrepresented whose target transcript has no publisher row at the allele (N, no_source_row) | `run/report.json` (sealed by R0) `/exposure/population_flow/absent_from_both/cells/previously_unrepresented/N` |
| absent_from_both, R4 cell previously_unrepresented: alleles no_source_row with no canonical crosswalk counterpart (C) | 189 | alleles | absent_from_both alleles in R4 cell previously_unrepresented no_source_row with no canonical crosswalk counterpart (C) | `run/report.json` (sealed by R0) `/exposure/population_flow/absent_from_both/cells/previously_unrepresented/C` |
| baseline_only, R4 cell elsewhere_in_run15: alleles with allele support (S) | 1,601,414 | alleles | baseline_only alleles in R4 cell elsewhere_in_run15 with allele support (S) | `run/report.json` (sealed by R0) `/exposure/population_flow/baseline_only/cells/elsewhere_in_run15/S` |
| baseline_only, R4 cell elsewhere_in_run15: alleles whose target transcript has no publisher row at the allele (N, no_source_row) | 12,331 | alleles | baseline_only alleles in R4 cell elsewhere_in_run15 whose target transcript has no publisher row at the allele (N, no_source_row) | `run/report.json` (sealed by R0) `/exposure/population_flow/baseline_only/cells/elsewhere_in_run15/N` |
| baseline_only, R4 cell elsewhere_in_run15: alleles no_source_row with no canonical crosswalk counterpart (C) | 12,329 | alleles | baseline_only alleles in R4 cell elsewhere_in_run15 no_source_row with no canonical crosswalk counterpart (C) | `run/report.json` (sealed by R0) `/exposure/population_flow/baseline_only/cells/elsewhere_in_run15/C` |
| baseline_only, R4 cell in_C0_target_set: alleles with allele support (S) | 557,115 | alleles | baseline_only alleles in R4 cell in_C0_target_set with allele support (S) | `run/report.json` (sealed by R0) `/exposure/population_flow/baseline_only/cells/in_C0_target_set/S` |
| baseline_only, R4 cell in_C0_target_set: alleles whose target transcript has no publisher row at the allele (N, no_source_row) | 556,868 | alleles | baseline_only alleles in R4 cell in_C0_target_set whose target transcript has no publisher row at the allele (N, no_source_row) | `run/report.json` (sealed by R0) `/exposure/population_flow/baseline_only/cells/in_C0_target_set/N` |
| baseline_only, R4 cell in_C0_target_set: alleles no_source_row with no canonical crosswalk counterpart (C) | 556,765 | alleles | baseline_only alleles in R4 cell in_C0_target_set no_source_row with no canonical crosswalk counterpart (C) | `run/report.json` (sealed by R0) `/exposure/population_flow/baseline_only/cells/in_C0_target_set/C` |
| baseline_only, R4 cell no_unique_target:ambiguous_mane_cds: alleles with allele support (S) | 511 | alleles | baseline_only alleles in R4 cell no_unique_target:ambiguous_mane_cds with allele support (S) | `run/report.json` (sealed by R0) `/exposure/population_flow/baseline_only/cells/no_unique_target:ambiguous_mane_cds/S` |
| baseline_only, R4 cell no_unique_target:ambiguous_mane_cds: alleles whose target transcript has no publisher row at the allele (N, no_source_row) | 0 | alleles | baseline_only alleles in R4 cell no_unique_target:ambiguous_mane_cds whose target transcript has no publisher row at the allele (N, no_source_row) | `run/report.json` (sealed by R0) `/exposure/population_flow/baseline_only/cells/no_unique_target:ambiguous_mane_cds/N` |
| baseline_only, R4 cell no_unique_target:ambiguous_mane_cds: alleles no_source_row with no canonical crosswalk counterpart (C) | 0 | alleles | baseline_only alleles in R4 cell no_unique_target:ambiguous_mane_cds no_source_row with no canonical crosswalk counterpart (C) | `run/report.json` (sealed by R0) `/exposure/population_flow/baseline_only/cells/no_unique_target:ambiguous_mane_cds/C` |
| baseline_only, R4 cell no_unique_target:no_mane_cds: alleles with allele support (S) | 9,793 | alleles | baseline_only alleles in R4 cell no_unique_target:no_mane_cds with allele support (S) | `run/report.json` (sealed by R0) `/exposure/population_flow/baseline_only/cells/no_unique_target:no_mane_cds/S` |
| baseline_only, R4 cell no_unique_target:no_mane_cds: alleles whose target transcript has no publisher row at the allele (N, no_source_row) | 0 | alleles | baseline_only alleles in R4 cell no_unique_target:no_mane_cds whose target transcript has no publisher row at the allele (N, no_source_row) | `run/report.json` (sealed by R0) `/exposure/population_flow/baseline_only/cells/no_unique_target:no_mane_cds/N` |
| baseline_only, R4 cell no_unique_target:no_mane_cds: alleles no_source_row with no canonical crosswalk counterpart (C) | 0 | alleles | baseline_only alleles in R4 cell no_unique_target:no_mane_cds no_source_row with no canonical crosswalk counterpart (C) | `run/report.json` (sealed by R0) `/exposure/population_flow/baseline_only/cells/no_unique_target:no_mane_cds/C` |
| baseline_only, R4 cell previously_unrepresented: alleles with allele support (S) | 52,547 | alleles | baseline_only alleles in R4 cell previously_unrepresented with allele support (S) | `run/report.json` (sealed by R0) `/exposure/population_flow/baseline_only/cells/previously_unrepresented/S` |
| baseline_only, R4 cell previously_unrepresented: alleles whose target transcript has no publisher row at the allele (N, no_source_row) | 11,849 | alleles | baseline_only alleles in R4 cell previously_unrepresented whose target transcript has no publisher row at the allele (N, no_source_row) | `run/report.json` (sealed by R0) `/exposure/population_flow/baseline_only/cells/previously_unrepresented/N` |
| baseline_only, R4 cell previously_unrepresented: alleles no_source_row with no canonical crosswalk counterpart (C) | 11,849 | alleles | baseline_only alleles in R4 cell previously_unrepresented no_source_row with no canonical crosswalk counterpart (C) | `run/report.json` (sealed by R0) `/exposure/population_flow/baseline_only/cells/previously_unrepresented/C` |
| absent_from_both, elsewhere_in_run15: no_source_row alleles with no counterpart whose row at the allele is on another gene only | 2 | alleles | absent_from_both no_source_row alleles, elsewhere_in_run15, no_counterpart, other_gene_only | `run/report.json` (sealed by R0) `/exposure/within_no_source_row/absent_from_both/cells/elsewhere_in_run15\|no_counterpart\|other_gene_only/alleles` |
| absent_from_both, elsewhere_in_run15: no_source_row alleles with no counterpart whose row at the allele is on another transcript of the same gene | 193 | alleles | absent_from_both no_source_row alleles, elsewhere_in_run15, no_counterpart, same_gene_other_transcript | `run/report.json` (sealed by R0) `/exposure/within_no_source_row/absent_from_both/cells/elsewhere_in_run15\|no_counterpart\|same_gene_other_transcript/alleles` |
| absent_from_both, in_C0_target_set: no_source_row alleles with no counterpart whose row at the allele is on another gene only | 87 | alleles | absent_from_both no_source_row alleles, in_C0_target_set, no_counterpart, other_gene_only | `run/report.json` (sealed by R0) `/exposure/within_no_source_row/absent_from_both/cells/in_C0_target_set\|no_counterpart\|other_gene_only/alleles` |
| absent_from_both, in_C0_target_set: no_source_row alleles with no counterpart whose row at the allele is on another transcript of the same gene | 28,758 | alleles | absent_from_both no_source_row alleles, in_C0_target_set, no_counterpart, same_gene_other_transcript | `run/report.json` (sealed by R0) `/exposure/within_no_source_row/absent_from_both/cells/in_C0_target_set\|no_counterpart\|same_gene_other_transcript/alleles` |
| absent_from_both, previously_unrepresented: no_source_row alleles with no counterpart whose row at the allele is on another gene only | 1 | alleles | absent_from_both no_source_row alleles, previously_unrepresented, no_counterpart, other_gene_only | `run/report.json` (sealed by R0) `/exposure/within_no_source_row/absent_from_both/cells/previously_unrepresented\|no_counterpart\|other_gene_only/alleles` |
| absent_from_both, previously_unrepresented: no_source_row alleles with no counterpart whose row at the allele is on another transcript of the same gene | 188 | alleles | absent_from_both no_source_row alleles, previously_unrepresented, no_counterpart, same_gene_other_transcript | `run/report.json` (sealed by R0) `/exposure/within_no_source_row/absent_from_both/cells/previously_unrepresented\|no_counterpart\|same_gene_other_transcript/alleles` |
| absent_from_both: no_source_row alleles whose only row at the allele is on another gene | 90 | alleles | absent_from_both no_source_row alleles, other gene only | `run/report.json` (sealed by R0) `/flow/absent_from_both/parent_comparable/other_gene_only_among_N/events` |
| absent_from_both: H1 falsifiers (exact row present) | 0 | alleles | absent_from_both no_source_row alleles, h1 exact row present | `run/report.json` (sealed by R0) `/hypotheses/absent_from_both/H1_exact_row_present` |
| absent_from_both: H2 falsifiers (counterpart absent from the product) | 0 | alleles | absent_from_both no_source_row alleles, h2 transcript absent | `run/report.json` (sealed by R0) `/hypotheses/absent_from_both/H2_transcript_absent_from_product` |
| absent_from_both: H3 evaluable opportunities | 0 | alleles | absent_from_both no_source_row alleles, h3 opportunities | `run/report.json` (sealed by R0) `/hypotheses/absent_from_both/H3_evaluable_opportunities` |
| absent_from_both: census versus reverse-crosswalk disagreements | 0 | alleles | absent_from_both no_source_row alleles, crosswalk disagreements | `run/report.json` (sealed by R0) `/crosswalk/absent_from_both/decomposition/disagreement_count` |
| Reconciled census population (entrants) | 659,454 | alleles | all alleles whose target transcript has no publisher row at the allele (N, no_source_row) | `run/reconcile/reconcile_result.json` (sealed by R0) `/population/entrants` |
| Reconciled: no canonical counterpart | 659,336 | alleles | all no_source_row alleles, no_counterpart | `run/reconcile/reconcile_result.json` (sealed by R0) `/population/by_disposition/no_counterpart` |
| Reconciled: counterpart without rows at the site | 114 | alleles | all no_source_row alleles, site_absent_on_transcript | `run/reconcile/reconcile_result.json` (sealed by R0) `/population/by_disposition/site_absent_on_transcript` |
| Reconciled: counterpart without the exact allele | 4 | alleles | all no_source_row alleles, allele_absent_at_site | `run/reconcile/reconcile_result.json` (sealed by R0) `/population/by_disposition/allele_absent_at_site` |
| Reconciled: counterpart absent from the product | 0 | alleles | all no_source_row alleles, transcript_absent_from_product | `run/reconcile/reconcile_result.json` (sealed by R0) `/population/by_disposition/transcript_absent_from_product` |
| Reconciled: exact row present (would contradict Stage 2) | 0 | alleles | all no_source_row alleles, exact_row_present | `run/reconcile/reconcile_result.json` (sealed by R0) `/population/by_disposition/exact_row_present` |
| Census records written by implementation A | 3,433,567 | records | census records of attempt A1 (population, positive-control and negative-control units) | `run/reconcile/reconcile_result.json` (sealed by R0) `/reconciliation/records_A` |
| Census records written by implementation B | 3,433,567 | records | census records of attempt A1 (population, positive-control and negative-control units) | `run/reconcile/reconcile_result.json` (sealed by R0) `/reconciliation/records_B` |
| Records that differ between A and B | 0 | records | census records of attempt A1 (population, positive-control and negative-control units) | `run/reconcile/reconcile_result.json` (sealed by R0) `/reconciliation/records_differing` |
| Positive-control units | 1,826,113 | records | positive-control census records | `run/reconcile/reconcile_result.json` (sealed by R0) `/controls/PC_units` |
| Negative-control units | 948,000 | records | negative-control census records | `run/reconcile/reconcile_result.json` (sealed by R0) `/controls/NC_units` |
| The December 2026 variant_summary archive, compressed bytes (T1 pin) | 458,604,222 | bytes | the December 2026 ClinVar variant_summary archive | T1 `/fixed_inputs/pins/archive_bytes` |
| The December 2026 variant_summary archive, compressed bytes (T1 source) | 458,604,222 | bytes | the December 2026 ClinVar variant_summary archive | T1 `/source/bytes` |
| Records of the controlled execution ledger that R0 accounts for | 5 | ledger records | the T1 execution ledger at the lock | R0 `/attempt_history/ledger_records` |
| November census C0: no_source_row observations (entrants) | 49,183 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele | family record REC-2cb5d604 claim `pop` |
| November census C0: no canonical counterpart | 49,170 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, no canonical counterpart | family record REC-2cb5d604 claim `no_counterpart` |

| Ratio (2026-12-05 retrospective) | Numerator / denominator | Value |
|---|---|---:|
| absent_from_both (PRIMARY): no counterpart, among no_source_row alleles | 29,229 abf_c / 29,229 abf_n | 100.00000% |
| absent_from_both (PRIMARY): no_source_row, among allele-supported alleles | 29,229 abf_n / 104,719 abf_s | 27.91184% |
| absent_from_both (PRIMARY): no counterpart, among allele-supported alleles | 29,229 abf_c / 104,719 abf_s | 27.91184% |
| baseline_only (SECONDARY): no counterpart, among no_source_row alleles | 580,943 bo_c / 581,048 bo_n | 99.98193% |
| split_replay (REPLAY): no counterpart, among no_source_row alleles | 49,164 sr_c / 49,177 sr_n | 99.97356% |
| all December alleles: no counterpart, among no_source_row alleles | 659,336 all_c / 659,454 all_n | 99.98211% |
| November census C0: no counterpart, among no_source_row observations | 49,170 c0_no_counterpart / 49,183 c0_pop | 99.97357% |
<!-- claims-table:end -->

## What this record does not establish

- It does not show that no_counterpart explains no_source_row in any later release; it describes the December 2026 release only.
- It does not make a claim about predictions, clinical performance or pathogenicity, and it reads no score.
- It does not publish the nine owner decision files or the two executables; it establishes their identity (digest and byte count)
  only.
- The start, completion and release instants inside the receipts are self-reported by the programs that wrote them; only the four
  token times are cryptographic.

## Reproduce

From a clone: `python -c "from genomic_variant_classifier.repository_records import preregistered_census as pc; from pathlib import Path; r = pc.parse_study_record(Path('records/measurements/preregistered-studies/REC-ccd9ee0fc88942ccbbaecdd01977989b/manifest.json').read_bytes()); print(r.verify('.'))"`.
The root's trust rests on its fingerprint, obtained outside this tree (FreeTSA publishes it); a root packaged beside a token
establishes no trust by itself.
