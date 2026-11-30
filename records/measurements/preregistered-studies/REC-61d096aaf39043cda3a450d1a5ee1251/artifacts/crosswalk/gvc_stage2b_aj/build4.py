"""Delivery ai (2026-11-25; delivery aj 2026-11-27): closure-gated rebuild of the Stage 2B AlphaMissense transcript
partition under policy/4. Delivery aj adds closure on the INDEPENDENTLY derived key universe: facts_independent derives
every key's disposition and its own comparable set from the raw bytes; publication requires the complete keyed relation
(82,332 keys) and the exact evaluated key set to agree with the builder, and the receipt records the digest of the key set
each fact calculator actually evaluated.
Derived from the delivery-ah builder (gvc_stage2b_ah/build.py 43985d20...). Changes (owner ruling of 2026-11-25): ordered
release roles (policy4.certify), aligned start_codon facts on every release model, an INDEPENDENT recomputation of all six
facts for every certified pair (facts_independent.py), and publication only after explicit closure. A run that does not close
writes OUT_DIR/DIAGNOSTICS_aj.json only and exits 2; a closed run writes partition_aj.tsv and the receipt partition_aj.json.
Author: Monzia Moodie. Read-only on inputs; exclusive create.

Usage: python3 -I -m gvc_stage2b_aj.build4 INPUTS_JSON OUT_DIR
INPUTS_JSON maps each role in PINS to a path; every file is hashed here and must equal its pin.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import sys
from collections import Counter

from . import policy4 as P
from .codec import KeySchema, verify_membership
from .facts_independent import COMPARABLE, REASON_TOKEN, recompute
from .sources import (RECODING_TAGS, read_gtf, read_pc_transcripts, read_scored, read_translations, sense_from_fasta,
                      sha_file)

logger = logging.getLogger(__name__)

GENOME_SHA256 = "1e74081a49ceb9739cc14c812fbb8b3db978eb80ba8e5350beb80d8ad8dfef3b"
PINS = {
    "v32_gtf": "da9dc827e9a111c9bde60c55f55b7d37ffebc4649fc01f0745a670240e939ed4",
    "v50_gtf": "83fba3e9b03f0b8c958f3595c6c350adc55f468abf8b0e47b6d5284cfe13a453",
    "v32_pc_transcripts": "34a37d17b102eb3769fe3ce7556c2f1e5d2b1560bbb39eea764f183cc8256b0f",
    "v50_pc_transcripts": "ed3bcd295a39e97f22a5f2b200d6c46c54ca95c3739b614c06ebde7575e316a1",
    "v32_translations": "cfc212cfa28022ec4a31e04e9b4377b04a6d1fc13343afb7fc9f651f82954704",
    "v50_translations": "5d6408c3a1c22d864c96a55367cf5b69f1031dea1fe2cd6d03e366ae3fc56a45",
    "canonical_list": "58c3f0883c0131a7abfec0bb8a1a46de37229900a46122f17f973f76915196b4",   # = cert_canonical_af.json list
    "isoform_list": "84705aaaba524f5c7f31553eb23b7b51241f01db6968f0ff8e70f3a4bfa1483b",     # = cert_isoform_af.json list
    "canonical_scored": "d8a4c740e87b6bf451cc120b46150161d471f407736f9994bf291721e750d14b",
    "isoform_scored": "02ccf8da535b50ce766138b28ba4d6cae51c7724b0c4a68a3fc827a78a9ee55f",
    "canonical_segments": "58c5597233a2beaabc50934d1198cd22c6da14a460fb3a8d1a77865a33d5d6f5",
    "isoform_segments": "475ae8e6ceb6cccd4a78dac4848911f8653ee50c62a2b3f7c97fc381deb8ea74",
    "canonical_witness_json": "fa173287243cf26d4de4d542859863c40143db658c01bb7b249a03f9ea56b51d",
    "canonical_witness_rows": "14769302e46ee63e3813e0f9becb477efb8b01f5e477ce3948e81f058dd7eba4",
    "isoform_witness_json": "201e27ba41e37c70adebfd7033661889808f044ab3ed502db0c0ab88393ed1f2",
    "isoform_witness_rows": "2af978fc60f211118c8f73c70d2d0bf209354732c260e12d943da2c854fa5143",
    "ag_partition_tsv": "d757c7cb628b604a85281945015f03e9100f738122fe16031148468d8c26b588",
}
MEMBER = KeySchema("gvc.ah.partition-member", 1, (("product", str), ("publisher_transcript", str)))
PAIR = KeySchema("gvc.aj.evaluated-pair", 1, (("product", str), ("publisher_transcript", str), ("gencode50_transcript", str)))
DISP = KeySchema("gvc.aj.key-disposition", 1, (("product", str), ("publisher_transcript", str), ("disposition", str),
                                                ("gencode50_transcript", str)))
ASSIGN = KeySchema("gvc.ah.partition-assignment", 1, (("product", str), ("publisher_transcript", str),
                                                         ("gencode50_transcript", str), ("state", str),
                                                         ("annotation_quality", str)))


def model(release: str, tid: str, t, fasta: dict, transl: dict, sense_rules: Counter):
    if not t.cds:
        return None
    segs = tuple((a, b) for a, b, _ in t.cds)
    m0 = P.ReleaseModel(release, tid, t.chrom, t.strand, segs, tuple(p for _, _, p in t.cds),
                        "cds_start_NF" in t.tags, "cds_end_NF" in t.tags,
                        frozenset(x for x in t.tags | t.feature_tags if x in RECODING_TAGS) |
                        (frozenset({"Selenocysteine"}) if t.selenocysteine else frozenset()), None, None)
    sense, rule = sense_from_fasta(fasta.get(tid), t, m0.coding_length)
    sense_rules[f"{release}|{rule}"] += 1
    prot = transl.get(tid)
    return P.ReleaseModel(release, tid, t.chrom, t.strand, segs, m0.phases, m0.start_nf, m0.end_nf, m0.exception_features,
                          None if sense is None else P.sha256_text(sense), None if prot is None else P.sha256_text(prot),
                          start_aligned(t))


def _positions(intervals, strand):
    out = []
    for a, b in intervals:
        out.extend(range(a, b + 1) if strand == "+" else range(b, a - 1, -1))
    return out


def start_aligned(t) -> bool:
    """An annotated start_codon feature (possibly split across exons) covers exactly the first three CDS bases."""
    if not t.start:
        return False
    return _positions(t.start, t.strand) == _positions([(a, b) for a, b, _ in t.cds], t.strand)[:3]


def main(inputs_json: str, out_dir: str) -> int:
    with open(inputs_json, encoding="utf-8") as fh:
        paths = json.load(fh)
    if set(paths) != set(PINS):
        raise SystemExit(f"NOT RUN: inputs must name exactly {sorted(PINS)}")
    got = {k: sha_file(v) for k, v in paths.items()}
    for k, want in PINS.items():
        if got[k] != want:
            raise SystemExit(f"NOT RUN: {k} is not the pinned bytes ({got[k]})")
    os.makedirs(out_dir, exist_ok=True)
    out_tsv, out_json = os.path.join(out_dir, "partition_aj.tsv"), os.path.join(out_dir, "partition_aj.json")
    out_diag = os.path.join(out_dir, "DIAGNOSTICS_aj.json")
    for p in (out_tsv, out_json, out_diag):
        if os.path.exists(p):
            raise SystemExit(f"NOT RUN: {p} exists")
    gtf = {"v32": read_gtf(paths["v32_gtf"]), "v50": read_gtf(paths["v50_gtf"])}
    lists = {}
    for product in ("canonical", "isoform"):
        with open(paths[f"{product}_list"], encoding="ascii") as fh:
            ids = [line.split("\t")[0].strip() for line in fh if line.strip()]
        if len(set(ids)) != len(ids):
            raise SystemExit(f"NOT RUN: duplicate publisher transcript in the {product} list")
        lists[product] = ids
    need32 = set(lists["canonical"]) | set(lists["isoform"])
    by_stable50: dict[str, list[str]] = {}
    for t in gtf["v50"]:
        by_stable50.setdefault(t.split(".")[0], []).append(t)
    counterpart = {}
    for p in need32:
        cands = [t for t in by_stable50.get(p.split(".")[0], []) if not t.endswith("_PAR_Y")]
        counterpart[p] = cands[0] if (len(cands) == 1 and p in gtf["v32"] and not p.endswith("_PAR_Y")) else None
    need50 = {t for t in counterpart.values() if t}
    fasta = {"v32": read_pc_transcripts(paths["v32_pc_transcripts"], need32),
             "v50": read_pc_transcripts(paths["v50_pc_transcripts"], need50)}
    transl = {"v32": read_translations(paths["v32_translations"]), "v50": read_translations(paths["v50_translations"])}
    witness = {}
    for product in ("canonical", "isoform"):
        with open(paths[f"{product}_witness_json"], encoding="ascii") as fh:
            manifest = json.load(fh)
        with open(paths[f"{product}_witness_rows"], "rb") as fh:
            rows = fh.read()
        witness[product] = P.GenomeWitness(manifest, rows, genome_sha256=GENOME_SHA256,
                                           segments_tsv_sha256=got[f"{product}_segments"])
    af_sense = {}
    for product in ("canonical", "isoform"):
        with open(paths[f"{product}_segments"], encoding="ascii") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                af_sense[(product, r["release"], r["transcript"])] = (r["cds_segments"], r["sense_cds_sha256"])
    sense_rules, facts_census, reasons_census, oracle_bad = Counter(), Counter(), Counter(), []
    builder_facts, pairs = {}, []
    af_check = Counter()
    assignments = []
    for product in ("canonical", "isoform"):
        scored = read_scored(paths[f"{product}_scored"])
        if set(scored) != set(lists[product]):
            raise SystemExit(f"NOT RUN: scored-protein membership differs from the {product} list")
        w = witness[product]
        for p in lists[product]:
            t = counterpart[p]
            g32 = gtf["v32"].get(p)
            pm = model("v32", p, g32, fasta["v32"], transl["v32"], sense_rules) if g32 is not None and \
                not p.endswith("_PAR_Y") else None
            g50 = gtf["v50"].get(t) if t else None
            tm = model("v50", t, g50, fasta["v50"], transl["v50"], sense_rules) if g50 is not None else None
            # A non-coding counterpart is an OBSERVED fact: the GENCODE 50 transcript exists and has no CDS feature, no
            # coding FASTA range and no translation. Any other missing target model is unresolved provenance.
            noncoding = t is not None and g50 is not None and tm is None and not g50.cds and \
                t not in fasta["v50"] and t not in transl["v50"]
            sc =P.ScoredEvidence.compare(scored[p], transl["v50"].get(t)) if tm is not None else None
            wp = w.fact(pm) if pm is not None and tm is not None else None
            wt = w.fact(tm) if tm is not None else None
            d = P.certify(pm, tm, target_noncoding=noncoding, scored=sc, witness_publisher=wp, witness_target=wt)
            for m in (pm, tm):
                if m is not None and tm is not None:
                    a = af_sense.get((product, m.release, m.transcript))
                    af_check["absent_from_af_segments" if a is None else
                             ("segments_equal" if a[0] == P.segment_string(m.segments) else "segments_DIFFER") + "|" +
                             ("sense_equal" if a[1] == m.fasta_sense_cds_sha256 else "sense_DIFFER")] += 1
            if pm is not None and tm is not None:
                fd = dict(d.facts)
                builder_facts[(product, p)] = tuple(fd[k].value for k in P.DIMENSIONS)
                pairs.append((product, p, t))
                o = P.oracle(fd, same_version=p == t, start_nf_any=pm.start_nf or tm.start_nf,
                             target_phases_ok=tm.phases == tm.expected_phases, phases_equal=pm.phases == tm.phases)
                if o != (d.label, d.annotation_quality):
                    oracle_bad.append((product, p, o, d.label, d.annotation_quality))
                facts_census["|".join(f"{k}={v.value}" for k, v in d.facts)] += 1
            for r in d.reasons:
                reasons_census[f"{product}|{d.label}|{r}"] += 1
            assignments.append((product, p, t or "-", d.label, d.annotation_quality or "-", ";".join(d.reasons)))
    universe, independent = recompute(paths)
    fact_mismatch = sorted(k for k in builder_facts if independent.get(k) != builder_facts[k])
    # Independent key universe: every key's disposition and counterpart, and the exact set of evaluated keys.
    unknown = sorted({a[5] for a in assignments if (a[0], a[1]) not in builder_facts and a[5] not in REASON_TOKEN})
    if unknown:
        raise SystemExit(f"NOT RUN: exclusion reasons outside the declared universe: {unknown}")
    builder_disp = {(a[0], a[1]): ((COMPARABLE if (a[0], a[1]) in builder_facts else REASON_TOKEN[a[5]]),
                                   None if a[2] == "-" else a[2]) for a in assignments}
    universe_mismatch = sorted(k for k in set(universe) | set(builder_disp) if universe.get(k) != builder_disp.get(k))
    ind_pairs = sorted(PAIR.encode(pr, p, t) for (pr, p), (d, t) in universe.items() if d == COMPARABLE)
    bld_pairs = sorted(PAIR.encode(pr, p, t) for pr, p, t in pairs)
    disp_keys = sorted(DISP.encode(pr, p, d, t or "-") for (pr, p), (d, t) in universe.items())
    key_digests = {"builder_evaluated_pairs": verify_membership(PAIR, bld_pairs, bld_pairs),
                   "independent_evaluated_pairs": verify_membership(PAIR, ind_pairs, ind_pairs),
                   "independent_universe": verify_membership(DISP, disp_keys, disp_keys)}
    universe_census = Counter(d for d, _ in universe.values())
    assignments.sort(key=lambda a: MEMBER.encode(a[0], a[1]))
    # Membership: expected from the publisher lists (independent of the builder loop), observed from the assignments.
    exp = sorted(MEMBER.encode(pr, x) for pr in ("canonical", "isoform") for x in lists[pr])
    obs = [MEMBER.encode(a[0], a[1]) for a in assignments]
    membership = verify_membership(MEMBER, exp, obs)
    # Per-key reconciliation with the issued ag partition (state and qualification).
    with open(paths["ag_partition_tsv"], encoding="ascii") as fh:
        ag = list(csv.DictReader(fh, delimiter="\t"))
    ag_keys = sorted(ASSIGN.encode(r["file"], r["publisher_transcript"], r["gencode50_transcript"], r["state"],
                                   r["annotation_quality"]) for r in ag)
    ah_keys = sorted(ASSIGN.encode(*a[:5]) for a in assignments)
    diff_ag = sorted(set(ag_keys) ^ set(ah_keys))
    try:
        reconciliation = verify_membership(ASSIGN, ag_keys, ah_keys)
    except Exception as exc:          # recorded, not hidden: the difference list follows
        reconciliation = {"refused": str(exc)}
    unused = {pr: len(set(witness[pr].rows) - witness[pr].used) for pr in witness}
    part = Counter(f"{a[0]}|{a[3]}|{a[4]}" for a in assignments)
    refused = sum(1 for a in assignments if a[3] == "REFUSED")
    closure = {"membership_closed": membership["members"] == len(exp),
               "reconciliation_identical": "refused" not in reconciliation and not diff_ag,
               "independent_facts_equal": not fact_mismatch and set(independent) == set(builder_facts),
               "independent_universe_equal": not universe_mismatch and ind_pairs == bld_pairs,
               "oracle_agrees": not oracle_bad, "witness_fully_used": not any(unused.values()), "no_refusals": refused == 0}
    if not all(closure.values()):
        diag = {"schema": "gvc.ai.partition-diagnostics/1", "author": "Monzia Moodie", "closure": closure,
                "policy_sha256": P.policy_digest(), "implementation": P.implementation_identity()["sha256"],
                "inputs_sha256": got, "n_differences_with_ag": len(diff_ag),
                "differences_with_ag": [k.decode("ascii") for k in diff_ag[:200]], "reconciliation_with_ag": reconciliation,
                "fact_mismatches": [[list(k), builder_facts[k], independent.get(k)] for k in fact_mismatch[:200]],
                "n_fact_mismatches": len(fact_mismatch), "oracle_disagreements": oracle_bad[:200],
                "universe_mismatches": [[list(k), builder_disp.get(k), universe.get(k)] for k in universe_mismatch[:200]],
                "n_universe_mismatches": len(universe_mismatch), "key_digests": key_digests,
                "witness_rows_unused": unused, "refused": refused, "partition": dict(sorted(part.items()))}
        with open(out_diag, "x", encoding="ascii") as fh:
            fh.write(json.dumps(diag, indent=1, sort_keys=True, default=str) + "\n")
        print(json.dumps({"closure": closure}, indent=1))
        return 2
    with open(out_tsv, "x", encoding="ascii", newline="\n") as fh:
        fh.write("file\tpublisher_transcript\tgencode50_transcript\tstate\tannotation_quality\treasons\n")
        for a in assignments:
            fh.write("\t".join(a) + "\n")
    doc = {"schema": "gvc.ai.policy4-partition-receipt/1", "author": "Monzia Moodie", "closure": closure,
           "independent_fact_vectors_compared": len(builder_facts), "key_digests": key_digests,
           "independent_universe": {"keys": len(universe), "dispositions": dict(sorted(universe_census.items())),
                                    "mismatches": len(universe_mismatch)},
           "policy": {"schema": P.SCHEMA, "sha256": P.policy_digest(), "predecessors": [list(x) for x in P.PREDECESSORS]},
           "implementation": P.implementation_identity(), "inputs_sha256": got, "genome_sha256": GENOME_SHA256,
           "partition": dict(sorted(part.items())), "membership": membership,
           "reconciliation_with_ag": reconciliation, "differences_with_ag": [k.decode("ascii") for k in diff_ag[:200]],
           "n_differences_with_ag": len(diff_ag), "oracle_disagreements": 0,
           "fact_patterns": dict(sorted(facts_census.items())), "reasons": dict(sorted(reasons_census.items())),
           "sense_rules": dict(sorted(sense_rules.items())), "af_segments_check": dict(sorted(af_check.items())),
           "witness_rows_unused": unused, "partition_tsv": os.path.basename(out_tsv), "partition_tsv_sha256": sha_file(out_tsv)}
    with open(out_json, "x", encoding="ascii") as fh:
        fh.write(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: doc[k] for k in ("closure", "independent_fact_vectors_compared", "partition", "membership",
                                          "reconciliation_with_ag", "n_differences_with_ag", "witness_rows_unused")}, indent=1))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.exit(main(*sys.argv[1:]))
