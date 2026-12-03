# MEASUREMENT 2026-12-02 -- reader guide to the evidence record of the census study GVC-AM-NSR-CENSUS-1130

Author: Monzia Moodie. Written 2026-12-02 under the owner decision of 2026-12-02 (decision file SHA-256
ed6f38389ea02ed4ef8ac6bf651c5bc855a816d78a17e59a94981b06e0a5358c), Delivery 1. The census was **executed on 2026-11-30**;
this record **publishes it on 2026-12-02**. The scientific account is
[the merged measurement of 2026-11-30](MEASUREMENT_2026-11-30_no-source-row-census.md), published here byte for byte as it was
delivered that day (SHA-256 `178c428d3fefcc2ed241d698fcd8fb8f7f2fefca07e4e8b2d882b7cb4a8306ce`). Nothing here changes C0, the
census programs, the records or the result, and no AlphaMissense score was read to write it.

## What the record is

`records/measurements/preregistered-studies/REC-2cb5d60494664529ab711816d589d1a4/` holds:

- `artifacts/`: 47 files, the exact bytes the census produced. They are grouped as follows:
  - `freezes/` (C0);
  - `c0-anchor/` (the C0 anchor folder; its GitHub creation response is withheld, as the parent's are);
  - `package/` (the 11 members of the frozen package, at C0's digests);
  - `implementations/` (A's and B's receipts and run logs, and B's one-line row-count table);
  - `reconciliation/` (the result and its run log);
  - `deviation-c0-d1/` (the program used, and its equivalence witness).
- `manifest.json`: an inventory of 68 objects, each with ONE route:
  - 45 are published here;
  - 6 are held in owner custody, cited by digest and size:
    - the 918,414 records;
    - B's transcript list;
    - the two owner rulings C0 cites;
    - the gzip form of Stage 1's observation manifest;
    - the GitHub creation response;
  - 17 resolve in the parent record. These are the C0 inputs the parent already inventories, so each object has one
    disposition across the family.

  Every one of the 32 pointers C0 names has exactly one entry.

The typed owner is `src/genomic_variant_classifier/repository_records/preregistered_census.py`. The profile is chosen by the
manifest's `schema` (`gvc.preregistered-census-record`). It is never inferred from which parts happen to be present. The F0/F1
profile of `preregistered_study.py` is unchanged: its record parses, verifies and refuses exactly as before. Both profiles share
the stage-1 reader (`read_published`), the object contract (the census declares its own pointer grammar and one more route,
`family`), the ratio and closure evaluators and the chronology events.

**The inventory is post-study** (`inventory_preregistered: false`). C0 is never rebuilt or re-timestamped to carry it.

## What the census profile requires

Each item below is a required part of the manifest and a stage of `verify`. A manifest that omits one does not parse, and a record
built without one does not construct.

1. **One anchored freeze.** The C0 token verifies offline against its nonce-bearing request, the exact C0 bytes and the published
   root (the root approved for F0, DER (Distinguished Encoding Rules) SHA-256
   `a6379e7cecc05faa3cbf076013d745e327bbbaa38c0b9af22469d4701d18aabc`).
   - Its genTime is 2026-11-30T16:46:43Z.
   - Implementation A started after it, at 17:03:06Z. That start time is self-reported in `implementations/A_started.txt`.
2. **Two implementations.**
   - Each receipt names a C0 package member as its program, by digest: A `census_stream.py` `d5a784c2...`; B `census_sql.py`
     `1e86a370...`.
   - Each states that AlphaMissense columns 8 to 10 were never decoded.
   - Both name the same records: SHA-256 `2783cc90...`, 283,131,840 bytes, 918,414 lines, held in owner custody.
3. **One reconciliation.** The result has schema `gvc.census.nsr-result/1`. It:
   - is closed, and its controls pass;
   - finds 0 differing records;
   - names those same records as both inputs;
   - keeps C0's frozen populations (49,183, 138,188 and 731,043; the C0 stop rule).
4. **Deviations.** The program that produced the result is C0's frozen `reconcile.py`, or exactly one declared deviation's
   program. A declared deviation must be the one that produced it. The merged report must quote that program's full digest.

## Deviation C0-D1, with its own provenance

- **The frozen program** (C0 member `reconcile.py`, `3f5d03ff...`) ran its SQL (Structured Query Language) anti-joins over an
  unindexed text column. It took 1.92 s, 7.54 s and 30.78 s at 5,000, 10,000 and 20,000 records, about 18 hours extrapolated
  to 918,414. The full frozen run was started and stopped after 11 minutes, having written nothing.
- **C0-D1** (`deviation-c0-d1/reconcile.py`, `5465c48e...`) adds four lines (two `CREATE INDEX` statements and two comments) and
  removes none. The record declares +4 -0, and `verify` measures it again from the two programs' bytes.
- **When it was made:** after both record files existed, after A's tally had been seen and after A's and B's files were found
  byte-identical. It is a disclosed deviation, not a preregistered amendment.
- **Equivalence evidence:**
  - the historical witness `deviation-c0-d1/C0-D1_equivalence.txt`: three real prefixes and a deliberately mismatched pair, with
    byte-identical outputs;
  - **live, on every test run:** the 17 frozen census tests pass under the frozen program AND under C0-D1. Each run is a subprocess
    from a temporary copy. The four sandbox paths the fixtures name (the census fixture's one, and three in the parent's
    Stage 2 fixture; see the dated observation of 2026-12-03 below) are pointed at a copy of the parent's artifacts, each by an
    asserted single replacement in that temporary copy. The published bytes are unchanged.
- **The chronology** (self-reported, from the run logs and the report):
  - A 17:03:06 to 17:07:12Z;
  - B 17:07:19 to 17:20:29Z;
  - C0-D1 and the 60-second reconciliation before the measurement ended at 17:33:07Z.

## Deleted intermediates: recorded identity, not recoverability

| Object | Recorded identity | Size | Deleted | Why |
|---|---|---:|---|---|
| B's records file `records_B.jsonl` | full SHA-256 `2783cc90...` | 283,131,840 | 2026-11-30 | byte-identical to A's (compared before deletion); the custody copy carries this digest |
| B's SQLite reference database | only the prefix `3ad70d8a` was ever recorded | 555,495,424 | 2026-11-30 | an intermediate of B; this entry states the recorded identity and does not claim it can be recovered |

The 918,414 records existed only in the analysis sandbox until 2026-12-02. They were then copied to owner custody and verified
there:

- `records_A.jsonl`: SHA-256 `2783cc90...`, 918,414 lines;
- B's transcript list `b_tx.tsv`: `839a8551...`.

## What the census establishes, at the right scale

Every row of this table is derived from the record. The parent's two denominators are read from the parent record's own
verified claims (its F1 manifest digest is the one C0 commits).

| Original Run 15 quantity | Numerator / denominator | Result |
|---|---:|---:|
| No canonical counterpart, among `no_source_row` observations | 49,170 / 49,183 | 99.97357% |
| `no_source_row`, among historically supported nuclear observations | 49,183 / 189,517 | 25.95176% |
| No canonical counterpart, among historically supported nuclear observations | 49,170 / 189,517 | 25.94490% |
| Other-gene-only, among `no_source_row` observations | 295 / 49,183 | 0.59980% |
| Other-gene-only, among historically supported nuclear observations | 295 / 189,517 | 0.15566% |
| Parent support losses covered by this census | 49,183 / 51,329 | 95.81913% |

**Almost every investigated target-row absence is attributable to canonical transcript coverage.** This mechanism affected about
one quarter of historically supported nuclear observations in Run 15.

- The 295 other-gene-only cases are a distinct failure of molecular attribution. The only product row at the allele belongs to
  another gene.
- The remaining 2,146 parent support losses (51,329 minus 49,183) belong to other reasons and stay outside this census.
- The split of the 13 counterpart cases into 7 version-different (all `outside_cds`) and 6 version-exact (4 synonymous, 1 stop
  gained, 1 initiation codon) was **observed after the study began**, not preregistered.

## A dated verifier observation (2026-12-02): the parent's Stage 2 genome-receipt check

Owner decision 2026-12-02 found two acceptance gaps in the parent's frozen `stage2.py` (`phase_b`, lines 266 to 314, at
`c403615d`). They were reproduced here on the frozen code with made-up test receipts:

- **Not bracketed:** it requires at least two qualifying hash reports but does not check that they bracket the extraction in
  time. A duplicated hash report (the same completion time and content under another name) was accepted.
- **Only the first extraction compared:** it compares only the FIRST extraction receipt's FASTA metadata with the hash runs. A
  second extraction reporting a different FASTA size and modification time was accepted.

**Bounded historical impact.** The historical receipts pass the stronger check:

- hash completions 08:13:48 and 08:15:28 UTC on 2026-11-29;
- extraction completions 08:14:12 and 08:15:02;
- all four with FASTA size 3,151,425,851 bytes and the same nanosecond modification time;
- both hash receipts naming the pinned FASTA digest.

This verifies the ordering of the recorded **completions**. The receipts carry no start instants, so it does not prove the
ordering of starts or continuous immutability.

The frozen program is preserved verbatim. The stronger check, with explicit start and end instants in new receipts, belongs to the
transfer study's verifier.

## A dated reproducibility observation (2026-12-03): sandbox paths in the parent's frozen Stage 2 fixture

The parent's frozen `stage2/tests/fixture.py`, which the census fixture imports, names three paths of the analysis sandbox. Each
is read when the census's synthetic world is built:

- revision 4's planner;
- the aj package;
- the A4 adjudication.

GitHub's runner has no sandbox, so on 2026-12-03 it failed both live runs of the 17 frozen census tests on pull request #94
(`ModuleNotFoundError: No module named 'locus_plan'`). Every machine that had passed them could still read the sandbox, the
CI-shaped rehearsal included. That rehearsal now runs with the sandbox hidden.

The parent record publishes all three with the bytes the run needs:

- `artifacts/revision4/locus_plan.py`: the F1 planner, at the digest its manifest verifies (`5370b9df...`); the sandbox copy
  the fixture names has the same bytes (measured 2026-12-03);
- `artifacts/crosswalk/gvc_stage2b_aj/`: all 12 modules equal Stage 2's own pins;
- `artifacts/a4/adjudication.py`: equal to Stage 2's pin.

The repository test now points its temporary copy at those files. Each line is replaced exactly once, and Stage 2 still refuses
any module whose bytes differ from its pin. A further test, which runs on every platform, requires two things: no file the live
run executes names a sandbox path, and each relocated file holds the bytes required above. The record's frozen bytes are
unchanged.

## The claims table

Rendered from the record by `census_claims_table_markdown`, so no number here is a second, hand-edited copy (a test compares the
two). Every claim is score-free.

<!-- claims-table:begin -->
| Claim | Count | Unit | Population | Evidence |
|---|---:|---|---|---|
| C0's frozen census population (POP) | 49,183 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele | C0 `/populations/POP` |
| C0's frozen positive-control population (PC) | 138,188 | observations | historically supported nuclear observations bound in arm 01 | C0 `/populations/PC` |
| C0's frozen negative-control population (NC) | 731,043 | observations | negative-control observations of the census (C0 population NC) | C0 `/populations/NC` |
| Census records written by implementation A | 918,414 | records | census records (one per population, positive-control and negative-control observation) | `reconciliation/result_20261130.json` `/reconciliation/records_A` |
| Census records written by implementation B | 918,414 | records | census records (one per population, positive-control and negative-control observation) | `reconciliation/result_20261130.json` `/reconciliation/records_B` |
| Records that differ between A and B | 0 | records | census records (one per population, positive-control and negative-control observation) | `reconciliation/result_20261130.json` `/reconciliation/records_differing` |
| Census population (entrants) | 49,183 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele | `reconciliation/result_20261130.json` `/population/entrants` |
| Census population observations reconciled between A and B | 49,183 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele | `reconciliation/result_20261130.json` `/population/reconciled` |
| Positive-control observations | 138,188 | observations | historically supported nuclear observations bound in arm 01 | `reconciliation/result_20261130.json` `/controls/PC_units` |
| Negative-control observations | 731,043 | observations | negative-control observations of the census (C0 population NC) | `reconciliation/result_20261130.json` `/controls/NC_units` |
| Positive controls failing any check | 0 | observations | historically supported nuclear observations bound in arm 01 | `reconciliation/result_20261130.json` `/controls/PC_consequence_not_missense + /controls/PC_exact_rows_not_the_adjudicated_row + /controls/PC_not_exact_row_present + /controls/PC_unreconciled` |
| Negative controls failing any check | 0 | observations | negative-control observations of the census (C0 population NC) | `reconciliation/result_20261130.json` `/controls/NC_rows_at_allele_present + /controls/NC_unreconciled` |
| No canonical crosswalk counterpart (no_counterpart) | 49,170 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, no canonical counterpart | `reconciliation/result_20261130.json` `/population/by_disposition/no_counterpart` |
| Counterpart absent from the product (transcript_absent_from_product) | 0 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, counterpart without product rows | `reconciliation/result_20261130.json` `/population/by_disposition/transcript_absent_from_product` |
| Counterpart without rows at the site (site_absent_on_transcript) | 11 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, counterpart without rows at the site | `reconciliation/result_20261130.json` `/population/by_disposition/site_absent_on_transcript` |
| Counterpart without the exact allele (allele_absent_at_site) | 2 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, counterpart without the exact allele | `reconciliation/result_20261130.json` `/population/by_disposition/allele_absent_at_site` |
| Exact row present (would contradict Stage 2) | 0 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, exact row present | `reconciliation/result_20261130.json` `/population/by_disposition/exact_row_present` |
| No counterpart; the row at the allele is on another transcript of the same gene | 48,875 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, no canonical counterpart, same gene other transcript | `reconciliation/result_20261130.json` `/population/by_class/no_counterpart\|same_gene_other_transcript` |
| No counterpart; the only row at the allele is on another gene | 295 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, no canonical counterpart, other gene only | `reconciliation/result_20261130.json` `/population/by_class/no_counterpart\|other_gene_only` |
| Site absent: outside the publisher-release CDS | 7 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, site absent, outside_cds | `reconciliation/result_20261130.json` `/population/by_class/site_absent_on_transcript\|outside_cds` |
| Site absent: synonymous | 3 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, site absent, synonymous | `reconciliation/result_20261130.json` `/population/by_class/site_absent_on_transcript\|synonymous` |
| Site absent: initiation codon | 1 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, site absent, initiation_codon | `reconciliation/result_20261130.json` `/population/by_class/site_absent_on_transcript\|initiation_codon` |
| Allele absent: synonymous | 1 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, allele absent, synonymous | `reconciliation/result_20261130.json` `/population/by_class/allele_absent_at_site\|synonymous` |
| Allele absent: stop gained | 1 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, allele absent, stop_gained | `reconciliation/result_20261130.json` `/population/by_class/allele_absent_at_site\|stop_gained` |
| No counterpart, train split | 34,762 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, no canonical counterpart, train | `reconciliation/result_20261130.json` `/population/by_split/train/no_counterpart` |
| No counterpart, validation split | 5,064 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, no canonical counterpart, validation | `reconciliation/result_20261130.json` `/population/by_split/val/no_counterpart` |
| No counterpart, test split | 9,344 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, no canonical counterpart, test | `reconciliation/result_20261130.json` `/population/by_split/test/no_counterpart` |
| No counterpart and the target's stable identifier in no crosswalk version | 49,170 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, no canonical counterpart, stable identifier absent | `reconciliation/result_20261130.json` `/population/stable_id_in_crosswalk_by_disposition/no_counterpart/false` |
| Counterpart at the exact transcript version | 6 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, counterpart, AM_VERSION_EXACT | `reconciliation/result_20261130.json` `/population/counterpart_states/AM_VERSION_EXACT` |
| Counterpart at a different, non-equivalent transcript version | 7 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, counterpart, AM_VERSION_DIFFERS_NOT_EQUIVALENT | `reconciliation/result_20261130.json` `/population/counterpart_states/AM_VERSION_DIFFERS_NOT_EQUIVALENT` |
| H1 falsifiers (exact row present) | 0 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, exact row present | `reconciliation/result_20261130.json` `/population/hypotheses/H1_exact_row_present` |
| H2 falsifiers (counterpart absent from the product) | 0 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, counterpart without product rows | `reconciliation/result_20261130.json` `/population/hypotheses/H2_transcript_absent_from_product` |
| H3 falsifiers (missense allele absent where the counterpart exists) | 0 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele, missense allele absent at a counterpart | `reconciliation/result_20261130.json` `/population/hypotheses/H3_missense_absent` |
| Target genes of the census population | 3,761 | genes | target genes of the census population | `reconciliation/result_20261130.json` `/population/units_of_analysis/gene/units` |
| Loci of the census population | 47,242 | loci | loci of the census population | `reconciliation/result_20261130.json` `/population/units_of_analysis/locus/units` |
| Population units in implementation A's receipt | 49,183 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele | `implementations/receipt_A.json` `/units/POP` |
| Positive controls with the exact row present, in A's tally | 138,188 | observations | historically supported nuclear observations bound in arm 01 | `implementations/receipt_A.json` `/tally/PC\|exact_row_present\|-` |
| Negative controls with no row at the allele, in A's tally | 731,043 | observations | negative-control observations of the census (C0 population NC) | `implementations/receipt_A.json` `/tally/NC\|no_rows_at_allele\|-` |
| AlphaMissense data rows read by implementation A | 71,697,556 | publisher rows | AlphaMissense_hg38.tsv.gz data rows | `implementations/receipt_A.json` `/am_data_rows` |
| AlphaMissense data rows read by implementation B | 71,697,556 | publisher rows | AlphaMissense_hg38.tsv.gz data rows | `implementations/receipt_B.json` `/am_data_rows` |
| Parent study: historically supported nuclear observations | 189,517 | observations | historically supported nuclear observations (arm 00 reached a publisher row) | parent record claim `supported` |
| Parent study: support lost in arm 01 (conclusive abstentions and unresolved) | 51,329 | observations | historically supported nuclear observations that lose support in arm 01 | parent record claim `lost` |
| Parent study: conclusive: no publisher row for the target transcript at the allele | 49,183 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele | parent record claim `reason_no_source_row` |
| Parent study: bound: one verified physical row supplies the selected value | 138,188 | observations | historically supported nuclear observations bound in arm 01 | parent record claim `bound` |
| Parent study: publisher data rows in the canonical AlphaMissense product | 71,697,556 | publisher rows | AlphaMissense_hg38.tsv.gz data rows | parent record claim `publisher_rows` |

| Ratio (2026-12-02 retrospective) | Numerator / denominator | Value |
|---|---|---:|
| No canonical counterpart, among no_source_row observations | 49,170 no_counterpart / 49,183 pop | 99.97357% |
| no_source_row, among historically supported nuclear observations | 49,183 pop / 189,517 parent_supported | 25.95176% |
| No canonical counterpart, among historically supported nuclear observations | 49,170 no_counterpart / 189,517 parent_supported | 25.94490% |
| Other gene only, among no_source_row observations | 295 other_gene_only / 49,183 pop | 0.59980% |
| Other gene only, among historically supported nuclear observations | 295 other_gene_only / 189,517 parent_supported | 0.15566% |
| Parent support losses covered by this census | 49,183 pop / 51,329 parent_lost | 95.81913% |
<!-- claims-table:end -->

## What this record does not establish

- It does not show that the census explains all parent support loss: 2,146 losses lie outside it.
- It does not show recoverability of B's deleted database.
- It does not show anything about predictions, clinical performance or pathogenicity.
- It does not qualify family-level prediction coverage. The ROADMAP reserves that for a later qualification gate.

## Next

Prepare and freeze one release-transfer census:

- **T0, the release selection, is anchored:** 2026-12-02 15:05:17 UTC, issue #88 comment 7349719180.
- **T1, the protocol,** comes next.
- **Execution requires a separate authorization.**
