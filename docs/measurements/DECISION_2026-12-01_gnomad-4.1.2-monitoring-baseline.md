# DECISION 2026-12-01 -- gnomAD 4.1.2 approved as the release-monitoring baseline; release/lr/ identified as a separate product

Author: Monzia Moodie. Owner rulings received 2026-12-01 at 02:52:25 UTC (decision file SHA-256
`4354bec089c20a2be19d822ace3118b758f0d73a9a3c586dcf781b03d725d476`, 35,981 bytes). This record is the evidence that the
successor approval record cites. It approves no acquisition, qualification or adoption of any gnomAD (Genome Aggregation
Database) product.

## Decision 1 -- the monitoring baseline (quoted from the ruling)

> Approve gnomAD release 4.1.2 for target `gnomad-public-releases`, scope `release_monitoring_baseline`. The September 28
> publisher notice resolves the scientific meaning of the observed release prefix sufficiently for monitoring review. The
> publisher identifies a correction to ranks and bins in the constraint TSV and Hail Table relative to 4.1.1. GVC's
> production constraint and frequency products retain their v4.1 identities. Issue #21 continues to govern qualification of
> the candidate constraint artifact against the production comparator. Issue #22 continues to govern selection and adoption
> for cohort v2. The unsupported `release/lr/` observation has a separate disposition.

(Quoted verbatim except one character: the ruling's U+2019 right single quotation mark in "GVC's" is written here as an ASCII
apostrophe, so that this record is ASCII.)

Grant time: 2026-12-01T02:52:25Z, the moment the decision file carrying this ruling reached the session (its upload time;
the owner's message was sent at 21:52 Eastern on 2026-11-30). The publisher's notice (2026-09-28), the first observation of
`release/4.1.2/` (2026-09-24 03:55 UTC) and this record's date are distinct events.

## What the decision rests on

- The publisher's changelog entry of 2026-09-28 (gnomAD news, "gnomAD v4.1.2"): a constraint-only update correcting a bug in
  the 4.1.1 gene-constraint metrics, in which transcripts with missing constraint values entered the ranking denominator and
  some upper bins were empty. Only rank and bin fields differ; the constraint values (LOEUF, the loss-of-function
  observed/expected upper bound fraction, included), variant frequencies and filtering status are unchanged FROM 4.1.1, as the
  publisher states. Read by Claude on 2026-12-01; no newer release (4.1.3, 4.2, 5.0) is listed there.
- The source monitor's verifier decision on issue #27 (comment 7290789252, 2026-11-30T20:21:40Z; run 46505055316, attempt 1,
  on main `764baeab`) records two review items, `newer release/4.1.2/` and `unsupported release/lr/`, with authenticated
  execution, complete observation and reconciled claims.
- No identified scientific consumer of the corrected fields: the constraint connector projects `pli_score`, `loeuf`,
  `gene_constraint_oe`, `syn_z` and `mis_z`; no rank, bin or decile field name occurs in `src`, `scripts` or `configs` on main
  `7a46bbd1`. (The TSV loader reads the whole table, so the statement is about consumers, not about bytes read.)
- A release witness reported by the owner's review (bounded, generation-pinned range reads of the two publisher objects;
  REPRODUCTION BY AN OWNER-RUN BLOCK IS PENDING and will be recorded separately): for A1BG, `ENST00000263100.8`,
  `lof.oe_ci.upper` is `1.2292e+00` in both releases while `lof.oe_ci.upper_bin_percentile` moves 56 -> 77,
  `..._bin_decile` 5 -> 7 and `..._bin_sextile` 3 -> 4; 113 columns, 17 matched rows, one changed row, three changed cells in
  the verified prefixes. Objects: 4.1.1 constraint TSV generation `1774396896252460`, 574,537,855 bytes; 4.1.2 generation
  `1790121676508985`, 574,538,527 bytes. A 17-row prefix cannot estimate the prevalence of changes.

## What does NOT change

- Production stays on v4.1: `sources.gnomad.version` remains `"v4.1 exomes"`; the constraint table
  `gnomad.v4.1.constraint_metrics.tsv`, the exome sites VCFs and the `release/4.1/` sync keep their identities, cache keys,
  thresholds and connector projection.
- The 4.1.1 approval record (`b4396470053b3beb7527032de67a197458165cf73700a836908e8e877b35c250`) stays in place, unedited;
  the successor supersedes it as the ACTIVE monitoring baseline only.
- "4.1.2 changes only ranks relative to 4.1.1" does not imply that production v4.1 could adopt 4.1.2 without qualification:
  4.1.1 itself changed constraint computation relative to v4.1. Issue #21 (artifact qualification against the production
  comparator, two comparisons: 4.1.1 -> 4.1.2 and v4.1 -> 4.1.2) and issue #22 (cohort-v2 adoption) stay open.

## Decision 2 -- release/lr/ (summarised from the ruling, which adopts it explicitly)

The owner recognises exactly `release/lr/` as a known, separately versioned product namespace: the gnomAD long-read (gnomAD-LR)
resource. Publisher evidence: object `release/lr/0.1/vcf/README.md`, generation `1792454490787994` (owner-reported), 15,513
bytes, SHA-256 `4d51dcca000dfc708b1fd28fdc84277f1e4c1e5f36fde4d1182976dbaa74bc66` (the bytes delivered with the ruling were
measured by Claude at this digest and size). Disposition: identified; its child releases (now `0.1`) are outside this
monitor's coverage. The raw observation stays in every capture and its disposition is reported; any OTHER unsupported name
keeps today's unsupported-name review. Recognising `lr` changes interpretation policy, so it is a separate, versioned semantics
change: historical runs keep their unsupported-name verdict under the semantics they were produced with.

## Acceptance (from the ruling)

| Capture interpreted under | Expected review items |
|---|---|
| baseline 4.1.1, historical grammar | `newer: release/4.1.2/` and `unsupported: release/lr/` |
| baseline 4.1.2, historical grammar | `unsupported: release/lr/` |
| baseline 4.1.2, exact LR namespace disposition | neither; `release/lr/` remains in the interpreted inventory |
| final policy, `release/4.1.3/` or an unfamiliar namespace added | both trigger review |
| final policy, a missing page | incomplete observation remains visible |

Issue #27 is closed only from an authenticated run whose reconciled review set is empty.
