# MEASUREMENT 2026-11-30 -- why 49,183 historically supported observations have no source row (study GVC-AM-NSR-CENSUS-1130)

Author: Monzia Moodie

Measured 2026-11-30, 17:03:06 to 17:33:07 UTC (Coordinated Universal Time), in the analysis sandbox. The study is the score-free
census frozen in C0 (SHA-256 (Secure Hash Algorithm, 256-bit) `85889cf5c860e14ee7d826071a6d457f9963c60f3354223bd0bc546c75faf466`).

C0 was anchored before any census outcome was derived:
- **Timestamp token.** An RFC 3161 (Request for Comments 3161) token from FreeTSA, at 16:46:43 UTC. The reply has SHA-256
  `77b55fe6d150244ce2a0959cb21e940db19cdb7d501f5b3805c043264abeb05a`.
- **GitHub comment.** Comment 7285226239 on issue #88, created at 16:47:15 UTC and never edited.

No AlphaMissense score was read: product columns 8 to 10 were never decoded. aa.3 (AlphaMissense score use) and scientific
fitting stay closed.

## 1. Result

**Status: `closed`.** Two independent implementations produced byte-identical records: 918,414 lines, SHA-256
`2783cc90db8141002f60d523e2939ea91bfad009c7b841ea04227f36130179cc`.
- **Implementation A** streams the data, using Stage 2's own crosswalk reader and its binding authority.
- **Implementation B** is written in SQL (Structured Query Language). It uses `EXISTS` predicates through `gzip | cut | mawk`
  and its own codon reader, and shares no code with A.

**Reconciliation:**
- Both SQL anti-joins are 0, on the full records and on the primary key.
- The set differences are 0 and agree with the anti-joins.
- The multiset screens are equal: 918,414 records, `f44c5e2a...`.

**Controls:**
- **Positive control:** all 138,188 bound observations show `exact_row_present`. Each one's exact row is its adjudicated physical
  row, and each consequence is `missense`.
- **Negative control:** all 731,043 negative-control observations have no product row at the allele.

**Hypotheses:**
- H1, no exact row present: 0, so it holds.
- H2, no counterpart absent from the product: 0, so it holds.
- H3, no missense allele absent: 0, so it holds.

Result file `result_20261130.json`: SHA-256 `2e5231ee96350aa9406e2a8951b534d48eab460e2997a095bcff67d8a39d7b93`.

### The flow (denominator-preserving)

| Step | Entrants | Excluded, as | Continue |
|---|---|---|---|
| Q1: a canonical crosswalk counterpart of the MANE Select target | 49,183 | 49,170 `no_counterpart` | 13 |
| Q2: the counterpart has rows in the product | 13 | 0 `transcript_absent_from_product` | 13 |
| Q3: the counterpart has rows at the site | 13 | 11 `site_absent_on_transcript` | 2 |
| Q4: the counterpart has the exact allele | 2 | 2 `allele_absent_at_site` | 0 |
| Located (would contradict Stage 2) | 0 | -- | -- |

MANE is Matched Annotation from NCBI (the National Center for Biotechnology Information) and EMBL-EBI (the European Molecular
Biology Laboratory's European Bioinformatics Institute).

### Disposition and reason

| Disposition, reason | Observations | Target transcripts (= genes) | Loci |
|---|---|---|---|
| `no_counterpart`, `same_gene_other_transcript` | 48,875 | 3,726 | 46,943 |
| `no_counterpart`, `other_gene_only` | 295 | 31 | 286 |
| `site_absent_on_transcript`, `outside_cds` | 7 | 2 | 7 |
| `site_absent_on_transcript`, `synonymous` | 3 | 2 | 3 |
| `site_absent_on_transcript`, `initiation_codon` | 1 | 1 | 1 |
| `allele_absent_at_site`, `synonymous` | 1 | 1 | 1 |
| `allele_absent_at_site`, `stop_gained` | 1 | 1 | 1 |
| **Total** | **49,183** | **3,761** | **47,242** |

- **Units.** Every observation is a distinct allele and a distinct transcript consequence, and every allele has one class.
  Two target genes have mixed classes:
  - ENSG00000125965 has both `no_counterpart` reasons;
  - ENSG00000146038 has the three classes of its four site and allele cases.
- **By split.**
  - train: 34,762 `no_counterpart`, 2 site, 1 allele;
  - validation: 5,064, 3 and 1;
  - test: 9,344, 6 and 0.
- **Version facts.**
  - For all 49,170 `no_counterpart` observations, the target's stable identifier appears in no version anywhere in the
    canonical crosswalk. This is not version drift: the publisher's canonical product does not carry the MANE Select
    transcript at all.
  - All 13 counterparts are single, 1 per observation:
    - 6 are `AM_VERSION_EXACT`;
    - 7 are `AM_VERSION_DIFFERS_NOT_EQUIVALENT`.

## 2. What it means (score-free)

1. **Transcript coverage explains the reason almost entirely.** 49,170 of 49,183 observations (0.99974) are transcript coverage:
   the AlphaMissense canonical product (one transcript per protein) does not include the MANE Select target. For 48,875 of
   them (0.99400 of the 49,170), the historical feature took its value from another transcript of the same gene. E1 holds at
   both the observation and the gene level: 3,726 genes against 31.
2. **295 observations borrowed across genes.** Their only product row at the allele lies on a transcript of a different gene.
   Each has exactly 1 such row. For these, the historical AlphaMissense feature described a different gene's protein, which
   is a wrong molecular attribution, not a missing value.
3. **The product's declared domain explains the rest.** No missense allele is absent where the counterpart exists (H3). The
   13 cases split into two groups (this split was observed, not preregistered):
   - All 6 on version-exact counterparts are non-missense on the counterpart's own model:
     - 4 synonymous;
     - 1 stop gained;
     - 1 initiation codon.
   - All 7 `outside_cds` cases sit on counterparts whose GENCODE v32 version differs from the v50 target:
     - 6 in ENST00000526538 (v32 .1 against v50 .2);
     - 1 in ENST00000343399 (.3 against .5).

     The v50 coding sequence covers sites that the v32 model the publisher scored does not.
4. **For the parent study.** Retention 0.72916 is a property of which transcript the publisher chose, not a loss in the binding
   procedure. A remedy would need another product or transcript set, for example the publisher's isoform product. That is a
   separate study, registered before its outcomes are examined, as the transfer census is in your ruling's delivery order 4.

## 3. Deviation C0-D1 (disclosed)

The frozen `reconcile.py` (SHA-256 3f5d03ff) ran its SQL anti-joins over an unindexed text column. Its time grows with the
square of the record count. I measured this on the real records: 1.92 s, 7.54 s and 30.78 s at 5,000, 10,000 and 20,000
records. That extrapolates to about 18 hours for 918,414 records.

I stopped the frozen run after 11 minutes; it had written nothing.

C0-D1 (`reconcile.py`, SHA-256 `5465c48e9ded71ae2c49cd835d771f6ffbc657c4be3c6a966baffaf9c8a61b26`) adds two index statements and
changes nothing else (the difference is four lines, two of them comments).

Equivalence was measured before use:
- On the three real record prefixes, compared with themselves, the C0-D1 output is byte-identical to the frozen output.
- On a mutated pair (records dropped, added, and with changed dispositions and reasons; 169 records differing; anti-joins
  168, 117, 112 and 61), the outputs are also byte-identical.
- The 17 census tests pass with C0-D1.

C0-D1 was made after both record files existed and after I had seen A's tally and that A's and B's files were
byte-identical. It is therefore a disclosed deviation, not a preregistered amendment. It cannot change the result: byte-identical
inputs give zero for every comparison the frozen script makes.

## 4. Times and resources (measured)

| Stage | Wall time | Note |
|---|---|---|
| A (streaming) | 4 min 06 s | 71,697,556 rows; 19,233 product transcripts; 10,937 products sealed, 0 refusals; 1,484,968 KiB resident at the last sample taken while it ran (not a peak measurement) |
| B (SQL) | 13 min 10 s | Reference database 555,495,424 bytes |
| Reconciliation (C0-D1) | 60 s | |

## 5. Objects

| Object | SHA-256 | Where |
|---|---|---|
| C0 | `85889cf5...` | Downloads, anchored |
| C0 anchor folder `GVC_C0_anchor_20261130T164637Z` (22 files) | receipt verified | Downloads |
| Records A = records B (283,131,840 bytes) | `2783cc90...` | sandbox; custody (hash-only), like Stage 2's per-row streams |
| `receipt_A.json` | `5dfbe8fc...` | delivered |
| `receipt_B.json` | `6fde21d1...` | delivered |
| `result_20261130.json` | `2e5231ee...` | delivered |
| `reconcile.py` (C0-D1) | `5465c48e...` | delivered |
| B's reference database | `3ad70d8a...` | sandbox; hash-only; deleted after delivery |
