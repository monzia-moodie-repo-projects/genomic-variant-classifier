# MEASUREMENT 2026-11-30 -- reader guide to the evidence record of study GVC-SHADOW-RUN15-0606

Author: Monzia Moodie. Retrospective, written 2026-11-30 under the owner rulings of 2026-11-29 (decision file SHA-256
4a2abac48aa7ec35d2c35cd82a350f09b5853b7a4ba12ad1e3acef0b59a8198c) and 2026-11-30 (decision file SHA-256
38190a105104d905c20ea63bbdcbe535d5eb8451947af934e1add207ae521c77). This guide explains the committed evidence record of the
Run 15 AlphaMissense four-arm shadow comparison; the scientific account is still
[the merged measurement](MEASUREMENT_2026-11-29_run15-alphamissense-four-arm-shadow.md). Nothing here changes F0, F1, the
estimands or the results, and no score was read to write it.

## What the record is

`records/measurements/preregistered-studies/REC-61d096aaf39043cda3a450d1a5ee1251/` holds:

- `artifacts/`: 148 files, the exact bytes the study produced (`-text` in `.gitattributes`): both freezes, both RFC 3161
  (Request for Comments 3161) requests and replies, the approved FreeTSA root, the anchor captures, every stage receipt and
  census, the frozen protocol, amendments, planner, verifier, binding authority, score-pass reader SOURCE and their tests,
  in the groups the study produced them (`freezes/`, `f0-anchor/`, `f1-anchor/`, `revision4/`, `revision3/`, `review-tools/`,
  `a4/`, `stage1/`, `stage2/`, `genome/`, `crosswalk/`, `mane/`, `score-reader/`, `score-pass/`).
- `manifest.json`: an inventory of 186 objects. Every one of the 121 digests F0 or F1 names has exactly one entry, and so does
  every member of the study's packages. Each entry carries the full SHA-256 (Secure Hash Algorithm, 256-bit), the size, the
  artifact role, the freeze pointers that name it, the archives that hold it, and ONE resolution route: `repository` (published
  here, verbatim), `upstream` (a publisher reference) or `custody` (held by the owner, cited by digest and size).

The typed owner is `src/genomic_variant_classifier/repository_records/preregistered_study.py`; the record role is
EXECUTION_MEASUREMENT, placed by `roles.py`. **The inventory is post-study** (`inventory_preregistered: false`): it describes the
freezes and was not itself frozen. F0 and F1 were not rebuilt or re-timestamped.

### What is withheld, and why

56 objects are not published; each is `HASH_ONLY_PUBLIC`, so a reader can tell deliberate withholding from an incomplete archive.

| Object | Bytes | SHA-256 | Reason |
|---|---:|---|---|
| F0 anchor folder `github-issue-create-response.http` | 4,800 | fd4c2f4854a77063c54ae61f0b3f15096bb29014d35b938b8982b6a6bbf312a3 | authenticated HTTP transport metadata retained in owner custody |
| F1 anchor folder `github-comment-create-response.http` | 3,937 | 2dc5064a... (full digest in the manifest) | the same |
| `GVC_mane15_acquire_20261119T093129Z.json` (named by F1) | 20,104 | 19b92c6e... | holds six identifiers of the owner's private cloud storage -- the locations of his copies of six public NCBI files, whose content digests the record publishes; withheld by ruling (2026-11-30); the address and digests of each public file it acquired are in the inventory |
| `score-pass/results.json`, `recheck_score_pass.json` | | 1f49c7b1..., fc09d001... | machine-readable score-pass results; the merged report stays the public account (ruling 2026-11-30: a reviewed exact-aggregate projection is a separate, later unit) |
| the per-row streams of Stages 1 and 2 and of the score pass, the Run 15 metadata parquets | | | row-identified cohort data; the score-pass streams and the parquets carry scores |
| the AlphaMissense product, GENCODE v50, the MANE v1.5 summary and genomic annotation | | | upstream products, by publisher reference |
| the GRCh38 FASTA and its index, the GENCODE v32 files, the derived binding tables | | | custody: no exact upstream reference is recorded for them |
| the superseded revision-2 archive and its unpublished members, one machine-local log | | | hash reference by default |

The publication guard (`publication_guard.py`) checks the Git objects that become public: every commit of the delivery, the
whole object store, and every new blob -- for the withheld captures' header names (plainly, lower-cased and in base64 at every
alignment), for any run of 64 or more bytes shared with the withheld header blocks that was not already public, and for the
private storage identifiers of the withheld MANE record, which are derived at run time from the original and never stored. A pass
means that these declared detectors found nothing and every byte comparison held. It complements the reading of all 148 published
artifacts; it cannot prove the absence of every possible representation of sensitive content.

## Claim 1 -- the chronology, checked offline

From a clone alone, `python -m pytest tests/unit/test_preregistered_study_record.py tests/unit/test_timestamp_token.py` verifies
both tokens against their nonce-bearing requests, the exact freeze bytes and the published root, with a standard-library verifier
(`timestamp_token.py`; OpenSSL is used as a cross-check where installed). That verifier covers the preserved study evidence and the
certificate and signature profile it uses (one signer certificate issued directly by the approved root; ECDSA, the Elliptic Curve
Digital Signature Algorithm, on P-384 with SHA-512, and RSA, the Rivest-Shamir-Adleman scheme); it is not a general RFC 3161 or
certificate-path validator, and its one-bit mutation sweep is regression evidence for these exact objects, not a conformance
result. The signature check ignores the untrusted copy of the root inside each reply; the record's exact-byte check still detects an
altered reply. OpenSSL 3.0.13 and a second library (asn1crypto with cryptography) verified the same replies independently when they
were made. The same check, by hand:

```
cd records/measurements/preregistered-studies/REC-61d096aaf39043cda3a450d1a5ee1251/artifacts
openssl ts -verify -queryfile f0-anchor/F0.tsq -in f0-anchor/F0.tsr -CAfile ROOT.pem
openssl ts -verify -data freezes/F0_GVC-SHADOW-RUN15-0606.json -in f0-anchor/F0.tsr -CAfile ROOT.pem
openssl ts -verify -data freezes/F1_GVC-SHADOW-RUN15-0606.json -in f1-anchor/F1.tsr -CAfile ROOT.pem
```

**`ROOT.pem` must come from outside this tree.** A root packaged beside a token is convenient for replay and establishes no
trust by itself. Obtain FreeTSA's root certificate yourself (the study fetched it from https://freetsa.org/files/cacert.pem on
2026-11-29T05:32:57Z), convert it to DER (`openssl x509 -in ROOT.pem -outform DER -out root.der`) and compare its SHA-256 with
the fingerprint the study approved: **a6379e7cecc05faa3cbf076013d745e327bbbaa38c0b9af22469d4701d18aabc**. The record also
requires the copy of the root inside each token to equal that DER.

F1 commits F0's manifest, request, reply and root digests and F0's genTime; the record test re-derives each. The tokens and the
digest citations order the stages:

| Event | Lower bound | Upper bound |
|---|---|---|
| F0 existed | none | F0 token, 2026-11-29T05:46:54Z |
| F0 registered (issue #88) | F0 token | GitHub's record, 05:47:22Z |
| Stage 1 ran | **self-reported only**, 05:55:43Z: its receipt quotes F0's manifest digest, not the F0 reply's | F1 token (F1 seals the receipt) |
| Stage 2 ran | its receipt quotes the F0 reply's digest: after 05:46:54Z | F1 token, 12:23:39Z |
| F1 existed | it quotes the F0 reply's digest | F1 token, 12:23:39Z |
| F1 registered (comment 7255786451) | F1 token | GitHub's record, 12:24:12Z |
| first score-bearing read | the attempts log quotes the F1 reply's digest; its order (F1 verified 12:30:14Z, first read 12:30:25Z) is self-reported | the log's completion, self-reported, 12:51:57Z |
| score pass receipt | it quotes the F1 reply's digest | PR #89 merged 2026-11-30T00:28:43Z (GitHub's record; the report quotes only the digest prefix 84d0672d) |

The defensible claim is the merged report's: **the historical score-bearing pass verified F1 before its first score-bearing read**,
with the prior-known aggregates and the incidental header exposure disclosed. Known before F1, and recorded in it: the aggregates
F0 lists as prior results, the score-free Stage-2 census, and two publisher rows printed while checking the file header
(chr1:69094, OR4F5; no cohort observation there). A token shows that a digest existed by a time; it cannot show that nobody read
scores earlier.

## Claim 2 -- the method, and its behaviour on synthetic input

Every frozen source and test resolves to the digest the freezes name (the inventory check). Revision 4 is the frozen
implementation F0 names; revision 3 is published only as a negative control. The record test runs the frozen tests as
subprocesses from a temporary copy -- they are evidence, not a supported interface, and nothing on a production import path
imports them:

- revision 4's package (`revision4/GVC_shadow_comparison_v4.zip`): of its 34 tests, 33 pass and the one that needs the pinned
  GENCODE v50 annotation reports a skip;
- **the revision-3 counterexamples**: revision 4's release checks, run against revision 3's verifier, FAIL on exactly the two
  counterexamples `revision3/RELEASE_CHECK_FAILURE_v3.json` lists as accepted (a literal-MT row bound in arm 11 only; an in-scope
  literal-MT observation labelled `no_mane_cds`) and pass on the others; revision 4 passes all of them;
- **the 0.5 distinction**: a genuine publisher 0.5 bound in a selected arm changes no byte against the default 0.5 encoding, and
  the verifier still counts it as a state change, never as an unchanged cell (`test_equal_value_coverage_change`);
- the A4 classification tests (`a4/`): 12 pass.

The Stage 1, Stage 2 and score-pass tests (`stage1/code/`, `stage2/tests/`, `score-reader/tests/`) are published verbatim but
need the original layout and pinned inputs (they name the study's working paths); their status is **requires controlled inputs**,
separate from the fully local tests above. Objects named by no freeze are labelled with the date they were written: 2026-11-19
for the public NCBI files the MANE acquisition record lists, 2026-11-28 for the members of the superseded revisions 2 and 3 (as
their archives record it), 2026-11-29 for the anchor captures and the post-F1 checks, such as
`score-pass/recheck_score_pass.py`.

## Claim 3 -- the cohort result needs controlled inputs

A public reader can verify the arithmetic below and inspect the method. Full row-by-row replay additionally needs the exact
June 6 population and source inputs: the Run 15 metadata parquets, the AlphaMissense product, GENCODE v50 and v32, the MANE
v1.5 files, the GRCh38 FASTA and its index, the crosswalk and binding tables. The manifest names each by SHA-256 and size with its
route; the custody boundary is exactly the set of objects whose route is not `repository`.

## The claims table

Every number below is rendered from `manifest.json` by `claims_table_markdown`, and the record test requires this section to equal
that rendering byte for byte. A count is read again from its source: a pointer into F0 or F1, a pointer into an artifact F1 seals
by digest, or an exact phrase of the merged report. Each count also states its score basis: score-free, prior-known (a
score-derived count known before F0 and recorded by a freeze), or measured by the score pass. The closures must hold; for example,
the conclusive abstentions are exactly their reasons, and every arm-01 binding refusal lies within historical support, so the
1,065 / 5 crosswalk split describes the supported refusals.

The alias control shows why the score basis matters. Its counts (618 / 260 / 109 by split) are value changes, and each stage
contributes a different fact: **F0** recorded them as previously known expectations; **F1**, which read no score, established only
reachability -- how many more observations reach a publisher row once a literal `MT` also reaches `chrM` (arm 10 minus arm 00);
**the score pass** measured the value changes and the genuine-0.5 control. The record never equates F0's counts with F1's
reachability directly: two closures pass through the score-pass counts (F0's expectation equals the measured changes; every newly
reachable observation changed value, so none newly reached a row whose maximum equals the 0.5 default), and the typed owner refuses
any closure that relates a prior-known count to score-free counts without a score-pass count between them. Reaching a row is
necessary for a change; whether the stored 0.5 changes depends on the row's value, which no score-free stage read.

Each ratio names the
populations of its numerator and denominator: substituting the all-nuclear denominator for the historically supported one is
refused by name. The same numerator, 138,188, answers two different questions: retention among historically supported
observations, and qualified coverage of all nuclear observations.

<!-- claims-table:begin -->
| Claim | Count | Unit | Population | Evidence | Score basis |
|---|---:|---|---|---|---|
| Observations in the Run 15 June 6 rerun | 1,490,014 | observations | Run 15 June 6 cohort observations | `stage1/censuses.json` (sealed by F1) `/observations_total` | score free |
| Observations, train split | 1,038,974 | observations | Run 15 June 6 cohort observations, train | F1 `/stage1/population/train` | score free |
| Observations, validation split | 146,329 | observations | Run 15 June 6 cohort observations, validation | F1 `/stage1/population/val` | score free |
| Observations, test split | 304,711 | observations | Run 15 June 6 cohort observations, test | F1 `/stage1/population/test` | score free |
| Nuclear observations (the A4 and A2 denominator) | 1,488,282 | observations | nuclear observations (contig 1-22, X or Y) | F1 `/stage1/population/nuclear_denominator` | score free |
| Literal-MT observations, reported separately | 1,732 | observations | literal-MT observations | merged report: "The 1,732 literal-`MT` observations are reported separately." | score free |
| Literal-MT observations, train split | 1,171 | observations | literal-MT observations, train | F1 `/stage1/population/literal_MT/0` | score free |
| Literal-MT observations, validation split | 363 | observations | literal-MT observations, validation | F1 `/stage1/population/literal_MT/1` | score free |
| Literal-MT observations, test split | 198 | observations | literal-MT observations, test | F1 `/stage1/population/literal_MT/2` | score free |
| Literal-MT observations abstaining structurally (no MANE Select CDS on chrM) | 1,716 | observations | literal-MT observations, no_mane_cds_on_contig | F1 `/stage2/pre_value_support_census/states_by_split/train/01.no_mane_cds_on_contig + /stage2/pre_value_support_census/states_by_split/val/01.no_mane_cds_on_contig + /stage2/pre_value_support_census/states_by_split/test/01.no_mane_cds_on_contig` | score free |
| Literal-MT observations outside the single-nucleotide-variant scope | 16 | observations | literal-MT observations, outside_snv | `stage1/censuses.json` (sealed by F1) `/dispositions_by_split_and_contig/train/MT/outside_snv + /dispositions_by_split_and_contig/val/MT/outside_snv + /dispositions_by_split_and_contig/test/MT/outside_snv` | score free |
| Historically supported nuclear observations | 189,517 | observations | historically supported nuclear observations (arm 00 reached a publisher row) | F1 `/stage2/pre_value_support_census/a4/historically_supported_nuclear` | score free |
| Bound: one verified physical row supplies the selected value | 138,188 | observations | historically supported nuclear observations bound in arm 01 | F1 `/stage2/pre_value_support_census/a4/bound` | score free |
| Conclusive abstentions | 51,327 | observations | historically supported nuclear observations with a conclusive abstention in arm 01 | F1 `/stage2/pre_value_support_census/a4/conclusive_abstentions` | score free |
| Unresolved: the authority could not adjudicate | 2 | observations | historically supported nuclear observations left unresolved in arm 01 | F1 `/stage2/pre_value_support_census/a4/unresolved` | score free |
| Historically supported (train split) | 130,573 | observations | historically supported nuclear observations (arm 00 reached a publisher row), train | F1 `/stage2/pre_value_support_census/a4/by_split/train/n` | score free |
| Bound (train split) | 94,400 | observations | historically supported nuclear observations bound in arm 01, train | F1 `/stage2/pre_value_support_census/a4/by_split/train/bound` | score free |
| Conclusive (train split) | 36,171 | observations | historically supported nuclear observations with a conclusive abstention in arm 01, train | F1 `/stage2/pre_value_support_census/a4/by_split/train/conclusive_abstentions` | score free |
| Unresolved (train split) | 2 | observations | historically supported nuclear observations left unresolved in arm 01, train | F1 `/stage2/pre_value_support_census/a4/by_split/train/unresolved` | score free |
| Historically supported (validation split) | 17,284 | observations | historically supported nuclear observations (arm 00 reached a publisher row), validation | F1 `/stage2/pre_value_support_census/a4/by_split/val/n` | score free |
| Bound (validation split) | 12,014 | observations | historically supported nuclear observations bound in arm 01, validation | F1 `/stage2/pre_value_support_census/a4/by_split/val/bound` | score free |
| Conclusive (validation split) | 5,270 | observations | historically supported nuclear observations with a conclusive abstention in arm 01, validation | F1 `/stage2/pre_value_support_census/a4/by_split/val/conclusive_abstentions` | score free |
| Unresolved (validation split) | 0 | observations | historically supported nuclear observations left unresolved in arm 01, validation | F1 `/stage2/pre_value_support_census/a4/by_split/val/unresolved` | score free |
| Historically supported (test split) | 41,660 | observations | historically supported nuclear observations (arm 00 reached a publisher row), test | F1 `/stage2/pre_value_support_census/a4/by_split/test/n` | score free |
| Bound (test split) | 31,774 | observations | historically supported nuclear observations bound in arm 01, test | F1 `/stage2/pre_value_support_census/a4/by_split/test/bound` | score free |
| Conclusive (test split) | 9,886 | observations | historically supported nuclear observations with a conclusive abstention in arm 01, test | F1 `/stage2/pre_value_support_census/a4/by_split/test/conclusive_abstentions` | score free |
| Unresolved (test split) | 0 | observations | historically supported nuclear observations left unresolved in arm 01, test | F1 `/stage2/pre_value_support_census/a4/by_split/test/unresolved` | score free |
| Conclusive: no publisher row for the target transcript at the allele | 49,183 | observations | historically supported nuclear observations whose target transcript has no publisher row at the allele | F1 `/stage2/pre_value_support_census/a4/counts_by_disposition_and_reason/conclusive_abstention/no_source_row` | score free |
| Conclusive: the binding authority refused (crosswalk) | 1,070 | observations | historically supported nuclear observations with a conclusive abstention in arm 01, binding_refused | F1 `/stage2/pre_value_support_census/a4/counts_by_disposition_and_reason/conclusive_abstention/binding_refused` | score free |
| Conclusive: no MANE Select coding sequence at the allele | 1,007 | observations | historically supported nuclear observations with a conclusive abstention in arm 01, no_mane_cds | F1 `/stage2/pre_value_support_census/a4/counts_by_disposition_and_reason/conclusive_abstention/no_mane_cds` | score free |
| Conclusive: two or more MANE Select coding sequences at the allele | 67 | observations | historically supported nuclear observations with a conclusive abstention in arm 01, ambiguous_mane_cds | F1 `/stage2/pre_value_support_census/a4/counts_by_disposition_and_reason/conclusive_abstention/ambiguous_mane_cds` | score free |
| Unresolved: a seal refusal (no unique codon grid) | 2 | observations | historically supported nuclear observations left unresolved in arm 01, binding_refused | F1 `/stage2/pre_value_support_census/a4/counts_by_disposition_and_reason/unresolved/binding_refused` | score free |
| Support lost in arm 01 (conclusive abstentions and unresolved) | 51,329 | observations | historically supported nuclear observations that lose support in arm 01 | merged report: "the 51,329 observations that lose their value" | score free |
| Arm 01 binding refusals over the whole cohort | 1,072 | observations | Run 15 June 6 cohort observations, arm 01 binding_refused | F1 `/stage2/pre_value_support_census/states_by_split/train/01.binding_refused + /stage2/pre_value_support_census/states_by_split/val/01.binding_refused + /stage2/pre_value_support_census/states_by_split/test/01.binding_refused` | score free |
| Arm 01 refusals: crosswalk AM_VERSION_DIFFERS_NOT_EQUIVALENT | 1,065 | observations | Run 15 June 6 cohort observations, arm 01 binding_refused | `stage2/censuses.json` (sealed by F1) `/selected_reasons/01\|binding_refused\|crosswalk:AM_VERSION_DIFFERS_NOT_EQUIVALENT` | score free |
| Arm 01 refusals: crosswalk AM_VERSION_EQUAL_MOLECULE_CHANGED | 5 | observations | Run 15 June 6 cohort observations, arm 01 binding_refused | `stage2/censuses.json` (sealed by F1) `/selected_reasons/01\|binding_refused\|crosswalk:AM_VERSION_EQUAL_MOLECULE_CHANGED` | score free |
| Arm 01 refusals: seal (no unique codon grid) | 2 | observations | Run 15 June 6 cohort observations, arm 01 binding_refused | `stage2/censuses.json` (sealed by F1) `/selected_reasons/01\|binding_refused\|seal:no unique codon grid projects these bases onto this peptide (or the profile defers)` | score free |
| Alias control as F0 recorded it: the previously known count of values arm 10 changes against arm 00, train split | 618 | observations | Run 15 June 6 cohort observations, train, value changed in arm 10 against arm 00 | F0 `/controls/alias_changes_by_split/train` | prior known |
| Alias control as the score pass measured it: values arm 10 changes against arm 00, train split | 618 | observations | Run 15 June 6 cohort observations, train, value changed in arm 10 against arm 00 | merged report: "arm 10 changes 618 / 260 / 109 values against arm 00 (train / validation / test), the 987 F0 froze" | score pass |
| Arm 10 observations reaching a publisher row (state observed_max; no value read), train split | 131,191 | observations | Run 15 June 6 cohort observations, train, arm 10 observed_max | F1 `/stage2/pre_value_support_census/states_by_split/train/10.observed_max` | score free |
| Arm 00 observations reaching a publisher row (state observed_max; no value read), train split | 130,573 | observations | Run 15 June 6 cohort observations, train, arm 00 observed_max | F1 `/stage2/pre_value_support_census/states_by_split/train/00.observed_max` | score free |
| Observations in an ambiguity candidate set, train split | 58 | observations | nuclear observations in a MANE Select ambiguity candidate set, train | F1 `/stage2/pre_value_support_census/states_by_split/train/01.ambiguous_mane_cds` | score free |
| Alias control as F0 recorded it: the previously known count of values arm 10 changes against arm 00, validation split | 260 | observations | Run 15 June 6 cohort observations, validation, value changed in arm 10 against arm 00 | F0 `/controls/alias_changes_by_split/val` | prior known |
| Alias control as the score pass measured it: values arm 10 changes against arm 00, validation split | 260 | observations | Run 15 June 6 cohort observations, validation, value changed in arm 10 against arm 00 | merged report: "arm 10 changes 618 / 260 / 109 values against arm 00 (train / validation / test), the 987 F0 froze" | score pass |
| Arm 10 observations reaching a publisher row (state observed_max; no value read), validation split | 17,544 | observations | Run 15 June 6 cohort observations, validation, arm 10 observed_max | F1 `/stage2/pre_value_support_census/states_by_split/val/10.observed_max` | score free |
| Arm 00 observations reaching a publisher row (state observed_max; no value read), validation split | 17,284 | observations | Run 15 June 6 cohort observations, validation, arm 00 observed_max | F1 `/stage2/pre_value_support_census/states_by_split/val/00.observed_max` | score free |
| Observations in an ambiguity candidate set, validation split | 35 | observations | nuclear observations in a MANE Select ambiguity candidate set, validation | F1 `/stage2/pre_value_support_census/states_by_split/val/01.ambiguous_mane_cds` | score free |
| Alias control as F0 recorded it: the previously known count of values arm 10 changes against arm 00, test split | 109 | observations | Run 15 June 6 cohort observations, test, value changed in arm 10 against arm 00 | F0 `/controls/alias_changes_by_split/test` | prior known |
| Alias control as the score pass measured it: values arm 10 changes against arm 00, test split | 109 | observations | Run 15 June 6 cohort observations, test, value changed in arm 10 against arm 00 | merged report: "arm 10 changes 618 / 260 / 109 values against arm 00 (train / validation / test), the 987 F0 froze" | score pass |
| Arm 10 observations reaching a publisher row (state observed_max; no value read), test split | 41,769 | observations | Run 15 June 6 cohort observations, test, arm 10 observed_max | F1 `/stage2/pre_value_support_census/states_by_split/test/10.observed_max` | score free |
| Arm 00 observations reaching a publisher row (state observed_max; no value read), test split | 41,660 | observations | Run 15 June 6 cohort observations, test, arm 00 observed_max | F1 `/stage2/pre_value_support_census/states_by_split/test/00.observed_max` | score free |
| Observations in an ambiguity candidate set, test split | 184 | observations | nuclear observations in a MANE Select ambiguity candidate set, test | F1 `/stage2/pre_value_support_census/states_by_split/test/01.ambiguous_mane_cds` | score free |
| Observations in an ambiguity candidate set | 277 | observations | nuclear observations in a MANE Select ambiguity candidate set | `stage1/censuses.json` (sealed by F1) `/atlas/observations` | score free |
| Distinct ambiguity candidate sets | 15 | candidate sets | MANE Select ambiguity candidate sets | `stage1/censuses.json` (sealed by F1) `/atlas/distinct_candidate_sets` | score free |
| Observations in the largest candidate set (POLG with ENSG00000291307.1), all in test | 179 | observations | nuclear observations in a MANE Select ambiguity candidate set, test | `stage1/censuses.json` (sealed by F1) `/atlas/sets/0/observations/test` | score free |
| Publisher data rows in the canonical AlphaMissense product | 71,697,556 | publisher rows | AlphaMissense_hg38.tsv.gz data rows | F1 `/inputs/alphamissense/data_rows` | score free |
| Publisher rows at cohort keys (the only rows the score pass read) | 193,237 | publisher rows | AlphaMissense_hg38.tsv.gz data rows at a cohort key | `stage2/censuses.json` (sealed by F1) `/am/rows_at_cohort_keys` | score free |
| Upper bound of retention compatible with the evidence (bound or unresolved) | 138,190 | observations | historically supported nuclear observations (arm 00 reached a publisher row), bound or unresolved | merged report: "138,190 / 189,517]" | score free |
| Bound row is the unique historical maximizer | 136,877 | observations | historically supported nuclear observations bound in arm 01, bound row the unique historical maximizer | merged report: "the unique maximizer 136,877" | score pass |
| Bound row is one of tied historical maximizers | 1,277 | observations | historically supported nuclear observations bound in arm 01, bound row one of tied historical maximizers | merged report: "one of tied maximizers 1,277" | score pass |
| Bound row is a lower-scoring row | 34 | observations | historically supported nuclear observations bound in arm 01, bound row lower-scoring | merged report: "a lower-scoring row 34" | score pass |
| Bound value identical in binary32 to the historical value | 138,154 | observations | historically supported nuclear observations bound in arm 01, value identical in binary32 | merged report: "138,154 carry identical binary32 values" | score pass |
| Bound value lower than the historical value | 34 | observations | historically supported nuclear observations bound in arm 01, value lower | merged report: "34 a lower one (train 23, validation 2," | score pass |

| Ratio (2026-11-30 retrospective) | Numerator / denominator | Value |
|---|---|---:|
| Retention among historically supported nuclear observations | 138,188 bound / 189,517 supported | 72.916% |
| Retention upper bound (unresolved counted as bound) | 138,190 bound_or_unresolved / 189,517 supported | 72.917% |
| Qualified coverage across all nuclear observations | 138,188 bound / 1,488,282 nuclear | 9.285% |
| Absent target-transcript row among observations losing support | 49,183 reason_no_source_row / 51,329 lost | 95.819% |
| Lower selected value among bound observations | 34 lower_values / 138,188 bound | 0.0246% |
| Unresolved share of historical support | 2 unresolved / 189,517 supported | 0.00106% |
| Largest candidate set's share of test-split ambiguity | 179 largest_set / 184 ambiguous_test | 97.283% |
| Largest candidate set's share of all ambiguity | 179 largest_set / 277 ambiguous | 64.621% |
<!-- claims-table:end -->

## What this record does not establish

It does not establish pathogenicity, model performance, clinical validity, or that the selected rule is the right admission rule;
it publishes no score and no row-identified cohort data. Its retrospective parts -- this guide, the inventory, the ratios and the
closures -- are dated 2026-11-30 and are explanations of the frozen evidence, not part of it.

## Next

The owner's next scientific unit (rulings of 2026-11-29 and 2026-11-30) is a separately frozen, score-free study of the 49,183
historically supported nuclear observations whose target transcript has no publisher row at the allele. In order, for each
observation: can the target be related to the publisher's release under the declared identity rule (an unresolved mapping is its
own disposition); is that publisher-side transcript anywhere in the frozen product; does it have a row at this site; does a row
carry this exact alternate allele -- separating a transcript absent from the product, a site absent on a represented transcript, and
an alternate absent at a represented site, with an exact target row treated as a falsifier to reconcile, never a discovery. The
138,188 bound observations are the positive control (each must recover its named row); a comparison denominator is defined
immediately before the presence check, not by adding bound and absent cases; target consequence and the historical transcript's
context are kept as separate facts; and concentration is reported by observation, allele, transcript and locus.
