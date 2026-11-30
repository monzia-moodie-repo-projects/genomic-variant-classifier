# Run 15 feature shadow comparison: amendments to PROTOCOL.md (study GVC-SHADOW-RUN15-0606)

Author: Monzia Moodie. PROTOCOL.md (SHA-256 f510fe5b...) stays as written; these amendments are numbered, dated and ordered, and a later
amendment never deletes an earlier one. Amendments made after F0 are dated secondary changes and keep the F0 registration.

## A1 (2026-11-28, owner ruling, Q1): the interaction is a row-level identity check; nuclear selection is the primary comparison

1. Measured before Stage 1 (gtf_census.json, chrm_control.json): the pinned GENCODE v50 CHR annotation (SHA-256 83fba3e9...) has
   13 chrM CDS transcripts (positive control) and 0 MANE_Select CDS on chrM (negative control). So no literal-MT observation can bind
   in either selected arm.
2. With x the four values under one historical numeric encoding (unsupported selected cells encoded as 0.5 for this comparison only)
   and m = 1 when the cohort spelling is literally MT: I = x11 - x10 - x01 + x00 = -m(x10 - x00). The residual R = I + m(x10 - x00)
   is computed for every observation. For the nullable scientific output the selected MT values are absent; a numeric interaction there
   is undefined, and the report says so.
3. Falsifiers, each fails the comparison: (a) any nonzero R, counted as the number of nonzero rows and the sum of |R| (a zero signed
   sum is not enough); (b) any bound literal-MT cell in either selected arm, even with R = 0; an otherwise eligible MT SNV must carry
   no_mane_cds_on_contig, and an observation that never reaches the locus lookup keeps its earlier disposition (outside_snv,
   assembly_out_of_scope); (c) off literal MT, the selected row, typed state and choice digest are equal across the alias settings.
4. Nuclear population: observations whose contig resolves positively to 1-22, X or Y under the declared dictionary. 1,490,014 - 1,732 =
   1,488,282 is the nuclear denominator ONLY after the Stage-1 spelling census proves that no other spelling is present.
5. Primary comparison: 01 against 00 on the nuclear population (11 against 10 is its redundant implementation check), reported as
   support loss by mutually exclusive primary refusal reason (a genuine observed 0.5 stays supported); within-support substitution
   (equal bytes, lower value, the distribution of x00 - x01; a higher selected value fails dominance); physical identity change where
   the historical maximizing rows can be reconstructed (unique maximizer, one of tied maximizers, lower-scoring row, unresolved);
   locus ambiguity over all eligible nuclear observations (observations, distinct alleles and positions, complete candidate sets, how
   many previously had an observed value; the 6,438 multi-context nuclear bases are the annotation-level denominator, never the
   cohort one); encoded historical impact split into loss-of-support encoding and within-support substitution.
6. Controls kept: alias-only changes 618 / 260 / 109 and literal-MT exposure 1,171 / 363 / 198 (train / validation / test); where the
   earlier keyed change ledger is available, the changed observation IDs are compared, not only the totals.

## A2 (2026-11-28, owner ruling): derived sensitivity to the absence encoding (secondary analysis)

For positively resolved nuclear observations: B retained support with a qualified selected row, L historical support lost, h the
historical observed maximum, s the qualified selected score, c a common absence encoding in both arms. D(c) = sum_B(s - h) +
sum_L(c - h) = D(0.5) + |L|(c - 0.5). Reported: sum_B(h - s); |L|/N (the slope of the mean change in c); D(0.5)/N; [D(0)/N, D(1)/N];
the zero crossing c* = 0.5 - D(0.5)/|L| when |L| > 0 and it lies in [0, 1]. On B the paired selected survival count never exceeds the
historical one at any threshold (paired ECDF dominance). Exact arithmetic (fractions of 2^-149 units). A representation-sensitivity
interval: no sampling or confidence interpretation, no imputed biological scores. Code: sensitivity.py (the owner's reference code).

## A3 (2026-11-28): revision 4 supersedes revision 3 (release check 3 failed on revision 3)

Revision 3 (SHA-256 3613c666..., 11 members verified against the owner's pins) passed checks 1, 2, 4 and 5 but failed check 3 through its
actual verifier: it ACCEPTED an in-scope literal-MT SNV labelled no_mane_cds in both selected arms, and a literal-MT row bound in arm 11
only (its fixture's base case). Revision 4 changes verify_pairs.py only in that it enforces the zero MT ceiling in both selected arms
(MT_ALLOWED = no_mane_cds_on_contig, outside_snv, assembly_out_of_scope) and counts and requires a zero residual; the planner's selector
and choice format are unchanged (policy gvc.shadow.locus-mane-select-cds/3). Its test fixture now encodes the measured MT ceiling. Added:
test_revision4.py (release checks through the verifier, a golden choice body and digest computed independently with sha256sum, and the
owner's interaction_oracle.py cross-checked against the verifier), chrm_control.py (independent of the planner), sensitivity.py and its
tests, and this file.

## Freeze sequence (owner ruling Q2)

F0, before Stage 1: PROTOCOL.md, these amendments, the revision-4 candidate and its release receipt, the input pins and schemas, the
state precedence, denominators, report shells, stop rules and the known prior results; anchored by an RFC 3161 token (the cryptographic
time evidence, verified against both the request and the exact bytes) and a new GitHub issue whose first body holds the full F0 digest
(the discoverable registration). F1, after Stage 1 and before any score-bearing column is opened: the F0 digest, the score-free choice
ledger, expected observation membership, crosswalk, population and contig censuses, exclusions and the score reader's configuration;
anchored by a second token and a new dated entry in the same issue. The score pass verifies F1 before its first score-bearing read and
records producer, run start, inputs, the first score-bearing access, completion status, outputs and every failed attempt. A timestamp
shows that a digest existed by a time; it cannot show that nobody read scores earlier, and the prior aggregates below were already known.

## Known prior results (disclosed at F0)

Run 15 June 6 rerun: 1,490,014 observations (1,038,974 / 146,329 / 304,711); every stored AlphaMissense value reproduced by the legacy
maximum-or-0.5 rule (0 differ); 1,300,498 stored 0.5, one a genuine publisher score; literal MT 1,732 (1,171 / 363 / 198); the alias
changes 987 (618 / 260 / 109); 117 rows on alleles with divergent candidate values (5 mitochondrial, 112 nuclear); no allele repeats
within or across splits; 190,504 cohort-hit keys agree between the index and the pinned publisher. Pilot census (199,959 missense SNV
rows): one covering MANE CDS of the cohort gene 195,197, of another gene 848, several 75, none 3,839. Annotation census (this study):
19,299 MANE_Select transcripts (19,229 coding, 70 noncoding), 74 MANE_Plus_Clinical coding, 0 MANE_Select CDS on chrM, 6,438 nuclear
bases covered by two or more distinct Select CDS.
