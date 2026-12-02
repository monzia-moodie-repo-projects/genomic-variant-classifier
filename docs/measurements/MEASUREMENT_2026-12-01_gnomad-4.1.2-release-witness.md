# MEASUREMENT 2026-12-01 -- gnomAD 4.1.1 -> 4.1.2 constraint TSV: the A1BG release witness, reproduced by an owner-run block

Author: Monzia Moodie. This records the reproduction that
`docs/measurements/DECISION_2026-12-01_gnomad-4.1.2-monitoring-baseline.md` (commit 9b706f99) left pending: "REPRODUCTION
BY AN OWNER-RUN BLOCK IS PENDING and will be recorded separately". It approves, qualifies and adopts nothing; issue #21
(qualification of the 4.1.2 constraint artifact) and issue #22 (cohort-v2 adoption) are unchanged.

## How it was measured

- Run on the owner's machine on 2026-12-01 at 07:47:51 UTC by the read-only block
  `OWNER_BLOCK_2026-12-01ay_W_gnomad-witness_readonly.ps1.txt` (SHA-256 415b7dd8...), which runs
  `gnomad_constraint_release_witness.py` (SHA-256 c2a3767818fec86938938138cb4e29273298af26c33e415763a81c6d793f7df4): the owner's
  reference code from the decision file of 2026-12-01 (4354bec0...), section 4, verbatim, plus a `main()` that prints one JSON
  (JavaScript Object Notation) document. Neither file is in this repository.
- Two bounded, generation-pinned range reads from the publisher's public bucket: the first 65,536 bytes of each constraint TSV
  (tab-separated values) object; each range, size and prefix SHA-256 verified; only complete BGZF (blocked GNU zip format)
  members decoded; keyed rows compared.
- The printed record: `GVC_gnomad412_witness_20261201T074751Z.json`, 1,002 bytes, SHA-256
  `4262f541985affbf3476e5b8786b21641636e158f8f46f677b6baa68d5d96976`; exit 0.

## Result (the record's fields)

| Field | 4.1.1 | 4.1.2 |
|---|---|---|
| Object generation | 1774396896252460 | 1790121676508985 |
| Object size (bytes) | 574,537,855 | 574,538,527 |
| SHA-256 of the 65,536-byte prefix | 165d0d5128ee4b3306c16f996d661f8bcf981ec1d7fceb32288fac93a0b7a3ed | 7e13bbc9baf136200963b86f1beb2d90c46b24d8ce01df09fe33e11dae372da0 |

- 113 columns; 17 rows matched by key in the two verified prefixes; 1 changed row.
- The changed row, key (`ENSG00000121410`, `ENST00000263100`, `ENST00000263100.8`) -- A1BG:
  `lof.oe_ci.upper_bin_decile` 5 -> 7, `lof.oe_ci.upper_bin_percentile` 56 -> 77, `lof.oe_ci.upper_bin_sextile` 3 -> 4.
- Changed fields over all matched rows: exactly those three, once each. `owner_expectation_holds`: true.

## What it shows, and what it does not

- It reproduces the owner's measurement exactly: in these rows only rank-bin fields changed. LOEUF (`lof.oe_ci.upper`, the
  loss-of-function observed/expected upper bound fraction) is not among the changed fields; the record lists changed fields
  only, so that is shown by its absence from the list, not by a separate entry.
- A 17-row prefix cannot estimate how many of the table's rows changed. The publisher's notice of 2026-09-28 is the basis for
  the scope of the change; this record is a witness to it, not a census.
