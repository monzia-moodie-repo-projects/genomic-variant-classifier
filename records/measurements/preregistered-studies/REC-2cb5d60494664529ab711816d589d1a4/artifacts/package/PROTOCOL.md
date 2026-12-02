# GVC-AM-NSR-CENSUS-1130 -- protocol of the score-free census of the `no_source_row` observations

Author: Monzia Moodie

Frozen at C0, before any census outcome is derived. Owner rulings 3bebb5f6 (2026-11-30, section 5 and the delivery order) and
cdf14e1e (section 53) authorize it. aa.3 (AlphaMissense score use) and scientific fitting stay closed. Q-y1 stays open.

## 1. Question

Study GVC-SHADOW-RUN15-0606 bound one verified publisher row for 138,188 of 189,517 historically supported nuclear
observations. For 49,183 of the rest, Stage 2 reported `no_source_row`: the complete scan of the AlphaMissense canonical
product found no row at the allele whose publisher transcript crosswalks to the MANE Select coding-sequence target.

This census asks why. For each of those observations, it asks how far a path runs from the source allele towards a unique,
admissible molecular consequence on the target. The answer separates three things:
- a transcript-coverage limitation (the target has no publisher counterpart);
- a product-domain limitation (the counterpart exists, but the product does not list this allele, for example because the
  allele is not missense on that transcript);
- a publisher omission (the allele is missense on the counterpart's own model, yet absent).

## 2. Units and populations

A unit is one source observation, identified by (split, ordinal0, observation_id), as in F0. The populations are taken from
the Stage-2 outputs of run `stage2_20261129T083020Z`. Its receipt has SHA-256 09ebd677. The census pins each of these outputs
to the receipt's own digests, compressed and decompressed.

| Population | Definition | Frozen count |
|---|---|---|
| POP (studied) | `adjudication.jsonl.gz` records with disposition `conclusive_abstention` and reason `no_source_row` | 49,183 |
| PC (positive control) | `adjudication.jsonl.gz` records with disposition `bound` and reason `bound` | 138,188 |
| NC (negative control) | `evidence.jsonl.gz` records with no adjudication record, arm-01 state `no_source_row` and `rows_at_allele` 0 | 731,043 |

The NC count is 780,226 arm-01 `no_source_row` observations minus the 49,183 adjudicated ones (Stage-2 censuses). A count
that differs from this table stops the census before any record is written.

Both implementations also assert a Stage-2 invariant: an observation with `no_source_row` and rows at its allele is always
adjudicated.

## 3. The frozen question order

For a POP or PC unit with target T (GENCODE v50), allele (c, p, r, a) and the product's contig spelling (chrN), the census
asks four questions, in this order.

- **Q1 counterpart.** C is the set of canonical crosswalk publisher transcripts (`partition_aj.tsv`, file `canonical`) whose
  v50 image is exactly T, in any crosswalk state.
- **Q2 transcript.** T_in is the subset of C with at least one row anywhere in the product.
- **Q3 site.** S is the subset of T_in with a row at (chrN, p), for any reference or alternate base.
- **Q4 allele.** E is the subset of S with a row at (chrN, p, r, a).

### Disposition (decision table, first match)

| Condition | Disposition | Meaning |
|---|---|---|
| E is not empty | `exact_row_present` | contradicts Stage 2 (falsifier H1) |
| S is not empty | `allele_absent_at_site` | the counterpart lists this site, but not this allele |
| T_in is not empty | `site_absent_on_transcript` | the counterpart is in the product, but not at this site |
| C is not empty | `transcript_absent_from_product` | the crosswalk names a counterpart the product lacks (falsifier H2) |
| otherwise | `no_counterpart` | no canonical publisher transcript maps to T |

### Reason (typed, within the disposition)

- **`no_counterpart`**: the reason is the gene relation of the rows at the allele, compared on unversioned GENCODE v32
  gene_id against the target's gene:
  - `same_gene_other_transcript` if any of those rows lies on a transcript of the target's gene;
  - otherwise `gene_unresolved` if any such transcript has no gene in the v32 GTF;
  - otherwise `other_gene_only`;
  - `no_rows_at_allele` if there is no row at all. This contradicts Stage 2's arm-00 support.
- **`allele_absent_at_site` and `site_absent_on_transcript`**: the reason is the consequence class of the allele on each
  counterpart that the disposition names (S, or T_in respectively), using that counterpart's own GENCODE v32 model. If every
  such counterpart gives the same class, the reason is that class; otherwise it is `counterparts_disagree`. The classes are:
  - `missense`, `synonymous`, `stop_gained`;
  - `initiation_codon` (the first codon of a complete 5' end);
  - `stop_codon` (inside the annotated stop codon);
  - `terminal_or_partial_codon`;
  - `outside_cds`;
  - `ref_base_mismatch`;
  - `unsealable` (no verifiable model).
- **Other dispositions**: the reason is `-`.

Recorded facts per unit:
- `rows_at_allele` (rows at the allele on any transcript);
- the counterparts with their crosswalk states;
- the sizes of T_in and S;
- the exact rows, named `<product SHA-256>:<custody ordinal + 1>`;
- the consequence per counterpart;
- `stable_id_in_crosswalk` (the unversioned target identifier appears in the canonical crosswalk);
- the allele, the target transcript and the target gene.

The NC disposition is `no_rows_at_allele` or `rows_at_allele_present`, found by a scan of the product at the allele on any
transcript.

## 4. Two implementations, reconciled exactly

**A, `census_stream.py`.** A reuses the published Stage-2 producer (stage2.py, d7a52d4d):
- its crosswalk reader;
- its in-stream product hash;
- the one binding authority (`SealedProduct.consequence`).

A stop-codon position, which the sealed model leaves outside its coding geometry, is named from the v32 `stop_codon`
features.

**B, `census_sql.py`.** B shares no code with A, with stage2.py or with the authority:
- it reads the product only through `gzip -dc | cut -f1-4,7 | mawk`;
- it extracts every JSON field with SQLite's `json_extract`;
- it decides each question with an SQL `EXISTS` predicate;
- it computes consequences with its own GTF and coding-FASTA readers and the standard genetic code.

Neither implementation decodes product columns 8 to 10 (protein_variant, am_pathogenicity, am_class). A cuts each data row
at its first seven tabs. B's `cut` drops those columns.

**Reconciliation, `reconcile.py`.** The authority is the exact comparison of every canonical record, in both directions:
- as SQL anti-joins;
- as set differences, which must agree with the anti-joins;
- on the primary key (split, ordinal0, observation_id, population, disposition).

`record_multiset.py` is a screen only: an additive multiset hash over (identity, population:disposition, reason). Any
difference in the primary key leaves the census not closed. Other differences are listed with both values and are never
merged. Every summary is derived only from records on which A and B agree exactly.

## 5. Controls and stop rules

1. **PC.** Each of the 138,188 must satisfy all of the following:
   - its disposition is `exact_row_present`;
   - its exact rows are exactly [its adjudicated physical row];
   - the consequence on that counterpart is `missense`;
   - it is reconciled.
2. **NC.** Each of the 731,043 must be `no_rows_at_allele` and reconciled.
3. **Status.** The census is `closed` only if:
   - the primary reconciliation is exact;
   - both controls pass;
   - H1 holds.

   Otherwise it is `not_closed`. The result and every failing unit are still published. No summary is reported as a
   finding while the census is not closed.

## 6. Hypotheses and expectations (no p-values, no thresholds fitted to data)

- **H1:** `exact_row_present` = 0 in POP. An independent scan reproduces Stage 2's reason. Every case found is listed.
- **H2:** `transcript_absent_from_product` = 0. The crosswalk was built from the product's transcripts.
- **H3:** no POP unit has the reason `missense`. The canonical product lists every missense substitution on its own
  transcripts. Every case found is listed as a candidate publisher omission or model difference.
- **E1 (directional, reported regardless):** within `no_counterpart`, `same_gene_other_transcript` exceeds
  `other_gene_only`. The publisher's one canonical transcript per protein differs from the MANE Select target.
- **E2 (descriptive):** the split between transcript coverage (`no_counterpart`) and product domain (the site and allele
  dispositions).

## 7. Reports

The reports are:
1. **The flow.** It starts with 49,183 entrants. At each of Q1 to Q4 it gives:
   - the entrants;
   - the units excluded, with their typed disposition;
   - the units that continue.
2. **The disposition-by-reason table**, overall and by split.
3. **The crosswalk detail:**
   - the counterpart counts per unit;
   - the counterpart crosswalk states;
   - `stable_id_in_crosswalk` by disposition.
4. **Units of analysis.** The units are:
   - the observation;
   - the allele;
   - the locus;
   - the versioned transcript consequence (the target with the allele);
   - the target transcript;
   - the gene.

   For each unit the report gives the number of distinct units, the units with one class or with mixed classes, and the
   units by class. A protein-family unit is not available from these inputs, so it is declared unresolved rather than
   approximated.
5. **H1, H2, H3, E1 and E2**, each with its denominator.

## 8. Execution

The order of execution is:
1. C0 is anchored by an RFC 3161 token (Request for Comments 3161) from FreeTSA, verified against the request and the exact
   bytes, and by a dated comment on issue #88 holding the C0 digest and the token digest.
2. Only after that, A runs.
3. B runs.
4. `reconcile.py` runs.

Each run writes a new folder and refuses an existing one.

The environment is the analysis sandbox: Python 3.13.18, SQLite 3.53.1 and mawk.

The receipts record:
- the script digests;
- the record digests;
- `am_columns_8_10_decoded: false`.

The results enter the study record with a disposition for every object C0 names. A transfer census to another release or
cohort is a separate study, registered before its outcomes are examined (ruling 3bebb5f6, delivery order 4).

## 9. Known before C0 (disclosed)

- Counts from the Stage-2 censuses and the 2026-11-29 measurement: 49,183, 138,188, 780,226, and 189,517 historically
  supported nuclear observations.
- A throughput probe of B's product pipeline with no census unit loaded. It took 61 s, read 71,697,556 rows with 0
  malformed rows, and found 19,233 distinct transcript identifiers in the canonical product. No census outcome was
  computed.
- The synthetic fixture results in `tests/`, which use Stage 2's published fixture extended by 9 observations, 5 product
  rows and 1 crosswalk row.

## 10. Amendments

Amendments are numbered C0-A1, C0-A2, and so on, never delete earlier text, and are anchored the same way before any
outcome they affect is derived.
