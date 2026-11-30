# MEASUREMENT 2026-11-29 -- the Run 15 AlphaMissense four-arm feature shadow comparison

Author: Monzia Moodie. Study GVC-SHADOW-RUN15-0606, package 1D, stage 1D-1c.2B, research only. Owner rulings of 2026-11-28
(amendments A1 and A2 and the freeze sequence; A3 records that revision 4 superseded revision 3) and e571209c (the timestamp
authority, the reporting classification dated as amendment A4, and the final execution order). This record reports a measurement of FEATURE CONSTRUCTION: how Run 15's AlphaMissense column would change if
each value had to come from one verified publisher row for one declared transcript. No model was fitted or refitted, no label,
threshold or prediction was read, no feature or source is admitted, and nothing in `src/` changes. Score use (research record aa.3)
stays closed, and Run 15 stays INVALIDATED_EVALUATION: model effects still need the four-arm refit.

## The four arms

Run 15 is the June 6 rerun: 1,490,014 observations (train 1,038,974, validation 146,329, test 304,711). Two factors, crossed:

| Arm | Contig spelling | Value rule |
|---|---|---|
| 00 | historical: a cohort observation spelled literally `MT` reaches no publisher row (the publisher spells `chrM`) | historical: the maximum over every publisher row at the allele, each rounded to binary32, else 0.5 |
| 10 | alias: `MT` also reaches `chrM` | historical |
| 01 | historical | selected: the sole GENCODE v50 MANE Select (Matched Annotation from NCBI and EMBL-EBI) coding sequence at the GRCh38 (Genome Reference Consortium human build 38) allele, and one publisher row bound to it by the existing binding authority, else a typed abstention |
| 11 | alias | selected |

The biological locus is decided before any arm-specific reachability: the same frozen planner (`locus_plan.py`, policy
`gvc.shadow.locus-mane-select-cds/3`) chooses the target in every arm, and no missense, source-presence, gene-label or
mapping filter may break a tie. A selected value is bound only through `SealedProduct.seal` and `bind` of the research package
`gvc_stage2b_aj` on the publisher's GENCODE v32 models, through the frozen transcript crosswalk (`partition_aj.tsv`, SHA-256
bd102f6c...); only the crosswalk states AM_VERSION_EXACT and AM_SEQUENCE_CERTIFIED_EQUIVALENT are admitted. A physical row is named
`<product SHA-256>:<custody ordinal + 1>`, the ordinal counted among the publisher file's non-comment lines.

The nuclear population is every observation whose contig resolves to 1-22, X or Y: 1,488,282 (Stage 1 measured no other spelling).
The 1,732 literal-`MT` observations are reported separately.

## 1. Nuclear evidence retention (A4)

Among the 189,517 nuclear observations that had historical support in arm 00, each is classified once, from the evidence the
binding authority recorded, before any score was opened:

| Disposition | Observations |
|---|---:|
| Bound: one verified physical row supplies the selected consequence and value | **138,188** |
| Conclusive abstention: the evidence establishes why the frozen rule abstains | **51,327** |
| Unresolved: the authority could not adjudicate | **2** |

Operational retention 138,188 / 189,517 = **0.72916**. Retention compatible with the evidence lies in [138,188 / 189,517,
138,190 / 189,517] = [0.72916, 0.72917]: a finite-population bound, with no sampling interpretation.

The conclusive abstentions, by reason:

| Reason | Observations | What establishes it |
|---|---:|---|
| `no_source_row` | 49,183 | the complete scan of the publisher product (71,697,556 data rows, 0 parse refusals) found no row for the target transcript at the allele |
| `binding_refused`, crosswalk AM_VERSION_DIFFERS_NOT_EQUIVALENT | 1,065 | the publisher's transcript version differs and is not sequence-equivalent |
| `binding_refused`, crosswalk AM_VERSION_EQUAL_MOLECULE_CHANGED | 5 | the version is equal and the molecule changed |
| `no_mane_cds` | 1,007 | the complete locus census finds no MANE Select coding sequence at the allele |
| `ambiguous_mane_cds` | 67 | the complete locus census finds two or more |

The two unresolved observations are one transcript's seal refusal: ENST00000434431.2 has a 659-nucleotide coding sequence (219 codons
plus 2 bases) with no stop feature and no `cds_end_NF` tag, so no unique codon grid exists. The refusal is correct; it is not a
demonstrated contradiction, so it is not counted as one.

By split:

| Split | Bound / supported | Retention | Conclusive | Unresolved |
|---|---:|---:|---:|---:|
| Train | 94,400 / 130,573 | 0.7230 | 36,171 | 2 |
| Validation | 12,014 / 17,284 | 0.6951 | 5,270 | 0 |
| Test | 31,774 / 41,660 | 0.7627 | 9,886 | 0 |

## 2. Physical identity of the bound rows

For each of the 138,188 bound observations, the bound publisher row against the historical maximizing rows at the same allele:
the unique maximizer 136,877; one of tied maximizers 1,277; a lower-scoring row 34; unresolved 0.

## 3. Within-support substitution

On the 138,188 jointly supported observations: 138,154 carry identical binary32 values, 34 a lower one (train 23, validation 2,
test 9) and none a higher one, so the paired empirical cumulative distribution function (ECDF) dominance holds at every threshold.
On the 34, the difference x00 - x01 has median 0.0270 and lies between 0.0004 and 0.4497 (13 below 0.01, 16 from 0.01 to below 0.1,
5 at 0.1 or more). The exact total reduction is 558,104,147 / 2^28 = 2.0791 on the score scale; the mean change over the 138,188 is
-1.5045e-05.

## 4. Historical default-encoding effects (A1, A2)

With absence encoded as 0.5, as historically, the summed change D(0.5) over the 1,488,282 nuclear observations splits into a
loss-of-support part of +8,137.6003 (the 51,329 observations that lose their value: the 51,327 conclusive abstentions and the 2
unresolved) and a within-support part of -2.0791, so D(0.5) / N = **+0.0054664**.

The derived sensitivity to the absence encoding c (A2; exact rational arithmetic; a representation-sensitivity interval, never an
imputed biological score):

| Quantity | Value |
|---|---|
| Support lost, by reason | `no_source_row` 49,183; `binding_refused` 1,072; `no_mane_cds` 1,007; `ambiguous_mane_cds` 67 |
| Slope of the mean change in c, \|L\| / N | 51,329 / 1,488,282 = 0.034489 |
| Mean change at c = 0 and at c = 1 | -0.011778 and +0.022711 |
| Zero crossing c* | 0.34150 |

The sign of the mean encoded change therefore depends on how absence is encoded; the selected arm never raises a supported value.

## 5. Locus ambiguity and the controls

**Locus ambiguity (A1.5).** 277 nuclear observations (train 58, validation 35, test 184) at 277 distinct alleles and 253 positions
fall in 15 complete candidate sets of two or more MANE Select coding sequences; 67 of them had a historical value. The largest set,
POLG with ENSG00000291307.1, holds 179 observations at 159 positions, all in the test split. The annotation-level denominator is the
6,438 nuclear bases covered by two or more distinct Select coding sequences, never the cohort.

**Controls, every one as frozen.**

- Historical replay: arm 00 reproduces all 1,490,014 stored values (residual 0); every stored value is exactly representable in
  binary32.
- Alias control: arm 10 changes 618 / 260 / 109 values against arm 00 (train / validation / test), the 987 F0 froze; literal-`MT`
  exposure 1,171 / 363 / 198.
- Mitochondrial ceiling: the pinned annotation has 13 chrM coding transcripts and 0 MANE Select coding sequences on chrM, and no
  literal-`MT` observation binds in either selected arm (1,716 `no_mane_cds_on_contig`, 16 `outside_snv`).
- Identity: arms 01 and 11 are byte-identical; the row-level interaction residual is 0 on every row (0 nonzero, absolute sum 0); the
  informative interaction is exactly 0, so the interaction is structural only (absence and the `MT` alias).
- The genuine publisher 0.5 among the stored values is supported in arm 00 and bound in arm 01.
- Reference: every single-nucleotide-variant observation's reference allele equals the pinned GRCh38 base (0 mismatches, 0 missing).

## 6. Chronology and anchors

| Event | Evidence |
|---|---|
| F0, the protocol freeze before Stage 1 (8,753 bytes, SHA-256 f38420b2f78d443f2bb994525128bcc27cac18240c6c35d59dee1131010adb0d) | FreeTSA RFC 3161 (Request for Comments 3161) token, genTime 2026-11-29T05:46:54Z, serial 0x0ACC6ECD, reply SHA-256 faa599090a26a4d4b775210c8a5007df55173f5f0610481865bf177dd0579ba7; GitHub issue #88 created 05:47:22Z with the full F0 digest |
| Stage 1 (score-free projection, locus plan, choice ledger) and Stage 2 (score-free publisher extract, crosswalk, binding, typed states, A4) | receipts 2885c613... and 09ebd677..., each re-read by an independent reader that passed (Stage 2: 0 disagreements) |
| F1, the freeze after Stages 1 and 2, before any score-bearing column was opened (17,509 bytes, SHA-256 73ad951ff4848741c717cbdbcb568e73029b352182ef9504432e473c19e38990; it commits the F0 digest and the verified F0 reply's digest) | FreeTSA token, genTime 2026-11-29T12:23:39Z, serial 0x0ACFA8EC, reply SHA-256 916b92efe63ceb1438b573d3750bd6519d183fac766d6bf999f5ae3b3003a2ce; issue #88 comment 7255786451 created 12:24:12Z, never edited |
| The score pass, run once (12:30:14Z to 12:51:57Z) | it verified F1 before its first score-bearing read, then read the stored column and only the 193,237 named publisher rows; receipt 84d0672d..., results 1f49c7b1...; an independent recheck found 0 replay mismatches and every count equal |

Each token was verified against its nonce-bearing request and against the exact manifest bytes, with OpenSSL and with a second
verifier that uses no OpenSSL timestamp code. A token shows that a digest existed by a time; it cannot show that nobody read scores
earlier. Known before F1, and recorded in it: the aggregates F0 lists as prior results, the score-free Stage-2 census above, and two
publisher rows printed while checking the file header (chr1:69094, OR4F5; no cohort observation there).

## 7. Inputs, custody and what this record does not establish

Inputs by SHA-256: the publisher's canonical product AlphaMissense_hg38.tsv.gz 0516cfd7... (642,961,469 bytes; Cheng et al.,
Science 2023, doi:10.1126/science.adg7492; release doi:10.5281/zenodo.10813168); the Run 15 metadata
meta_train / meta_val / meta_test.parquet d2c73394... / f385c6e3... / 43fe2694...; GENCODE v50 CHR annotation 83fba3e9...; MANE v1.5
summary d10ace27... and GRCh38 genomic annotation 71d4b3c8... (all 19,373 primary-contig transcripts identical in GENCODE v50); the
GRCh38 primary-assembly FASTA 1e74081a... with its index 1411003e.... The study's code (the revision-4 archive 4d7ada93..., the Stage
1, Stage 2 and score-pass readers and their tests) is research code outside the repository, pinned by F0 and F1.

The machine evidence -- both freezes and their tokens, every receipt, the sealed streams and the results -- is held in the owner's
custody and cited here by digest. It is not committed: the per-row streams carry publisher scores, whose redistribution awaits the
owner's decision under the source-rights policy, and the three stages' streams are about 760 MB compressed.

This record does not establish pathogenicity, model performance, clinical validity, or that the selected rule is the right
admission rule. It measures how often a historical AlphaMissense value can be defended by one physical publisher row for the
declared transcript (138,188 of 189,517, 72.92%), how often the frozen rule demonstrably excludes it (51,327, 27.08%; 49,183 of
them, 95.8%, have no publisher row for the target transcript), and how often the evidence is insufficient to decide (2).

## Addendum 2026-11-30 -- the evidence record

Under the owner ruling of 2026-11-29 the score-free part of the machine evidence is now committed verbatim:
`records/measurements/preregistered-studies/REC-61d096aaf39043cda3a450d1a5ee1251/` holds both freezes, both RFC 3161 requests and
replies, the approved root, the anchor captures, every stage receipt and census, and the frozen protocol, code and tests,
with a disposition for every object the freezes name. The per-row streams, the score-pass results, the 2026-11-19 MANE
acquisition record and the two GitHub creation responses stay in the owner's custody, and the upstream products are cited by
publisher reference; each is listed there with its SHA-256 and size. Section 7 is kept as merged;
it described the state before this addendum. How to check the chronology, the method and the counts:
[the reader guide](MEASUREMENT_2026-11-30_run15-shadow-evidence-family-reader-guide.md).
