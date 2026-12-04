"""T1 report of study GVC-AM-NSR-TRANSFER-2612: every frozen estimand, computed from ONE allele ledger and the reconciled census
records. Author: Monzia Moodie.

Reporting order (ruling of 2026-12-03 12:57): (1) PRIMARY exact counts and fractions; (2) leave-one-target-out influence;
(3) uniform target resampling as a target-composition sensitivity range. Exact census results never receive a sampling
interval. Every rate is 'numerator/denominator' text (no float reaches the report); a zero denominator is null.
Sections:
  flow             per stratum and overall: all-input counts (planner states, reference verdicts, support) and the
                   parent-comparable nested flow S >= G >= N >= C with C/N, N/S, C/S, G/S, N/G and the product identity
  weighting (R5)   C/N and C/S by allele, equal target transcript and equal target gene (family: unevaluable pending a qualified
                   mapping, T0); bijection and within-target constancy checks
  exposure (R4)    strata x target category (C0 target set / elsewhere in the Run 15 chosen-target ledger / previously
                   unrepresented / no unique target / unresolved) in two views, margins by distinct union
  crosswalk        z_t derived from the pinned reverse crosswalk for every target of the union of November and December N; per-target
                   disagreement with each population's census dispositions; owner-form and three-term decomposition; target
                   composition with the declared reference level c = p_November
  sensitivity      concentration (sum n)^2/sum n^2; leave-one-target-out (exact, tie sets); exact binomial range for the 0/1
                   equal-target endpoint; Monte Carlo allele-weighted range (declared generator, seed, replicates); paired union
                   resampling for the November-December contrast
  membership       identification bounds for C/N in the primary stratum from possible historical members
  replay           split_replay alleles against the Run 15 Stage-1 plan and Stage-2 evidence, compared only after exact key
                   agreement; coverage (missing witness) and concordance (witnessed disagreement) separately
  attribution      cross-gene diagnostic (forced / known-possible / uncertainty-inclusive upper) beside the frozen reason
  hypotheses       H1 exact_row_present in N (contradiction), H2, H3 with its count of evaluable opportunities
Usage: python3 -I t1_report.py CONFIG_JSON OUT_JSON
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t1_estimands as E  # noqa: E402

# Exact rationals are reported in full: an equal-target mean over thousands of targets has a denominator up to the least
# common multiple of their allele counts, which can exceed Python's default 4,300-digit limit for int-to-text conversion.
sys.set_int_max_str_digits(0)

SCHEMA = "gvc.transfer.report/1"
STRATA = ("absent_from_both", "baseline_only", "split_replay", "split_only_reconcile")
RESAMPLING_SEED = 20261203
RESAMPLING_REPLICATES = 10000


class Refused(Exception):
    pass


def require(ok, msg):
    if not ok:
        raise Refused(msg)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def jsonable(x):
    if isinstance(x, Fraction):
        return E.as_text(x)
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, set):
        return sorted(jsonable(v) for v in x)
    return x


def gz_lines(path, pin_decompressed):
    h = hashlib.sha256()
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as fh:
        for raw in fh:
            h.update(raw)
            yield raw
    require(h.hexdigest() == pin_decompressed, f"{os.path.basename(path)} is not the pinned (decompressed) bytes")


def unversioned(x):
    return None if x is None else x.split(".", 1)[0]


def progress(label):
    """One progress line on standard error: the section finished and the process's peak resident memory."""
    import resource
    print(f"report: {label} (peak resident memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB)",
          file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------------------ loaders
class Members:
    """Membership of every December allele, columnar and indexed by the allele ordinal (the published order shared by
    membership.tsv and decisions.jsonl.gz): items() yields (ordinal, (stratum, possible_member)). About 4.5 million alleles
    at production scale: one byte per allele per field, no per-allele Python object."""

    def __init__(self):
        self.stratum, self.possible = bytearray(), bytearray()

    def append(self, stratum, possible):
        self.stratum.append(STRATA.index(stratum))
        self.possible.append(int(possible))

    def __len__(self):
        return len(self.stratum)

    def __getitem__(self, i):
        return STRATA[self.stratum[i]], bool(self.possible[i])

    def items(self):
        for i in range(len(self.stratum)):
            yield i, (STRATA[self.stratum[i]], bool(self.possible[i]))


class Decisions:
    """The decision fields the report reads, columnar (one byte or one int per allele per field, vocabularies for text);
    dec[i] is a light view whose [field] decodes one value. The replay fields are kept only for split_replay alleles."""
    FLAGS = ("support", "in_G", "in_N")

    def __init__(self):
        self.vocab = {f: [] for f in ("planner_state", "reference", "state", "gene", "transcript")}
        self.index = {f: {} for f in self.vocab}
        self.codes = {f: [] for f in ("planner_state", "reference", "state")}
        self.flags = {f: bytearray() for f in self.FLAGS}
        self.gene, self.transcript = [], []
        self.replay, self.shared = {}, {}

    def code(self, field, value):
        ix = self.index[field]
        if value not in ix:
            ix[value] = len(self.vocab[field])
            self.vocab[field].append(value)
        return ix[value]

    def append(self, d, keep_replay):
        for f in self.codes:
            self.codes[f].append(self.code(f, d[f]))
        for f in self.FLAGS:
            self.flags[f].append(int(d[f]))
        t = d["target"]
        self.gene.append(-1 if t is None else self.code("gene", t[0]))
        self.transcript.append(-1 if t is None else self.code("transcript", t[1]))
        if keep_replay:
            sel = d["selection"]
            sel = (sel["annotation_sha256"], sel["policy"], tuple(tuple(c) for c in sel["candidates"]))
            sel = self.shared.setdefault(sel, sel)
            self.replay[len(self.gene) - 1] = (d["genome_base"], sys.intern(d["reason"]), d["physical_row"], sel)

    def freeze(self):
        from array import array
        for f in self.codes:
            self.codes[f] = array("H", self.codes[f])
        self.gene, self.transcript = array("i", self.gene), array("i", self.transcript)

    def __len__(self):
        return len(self.gene)

    def __getitem__(self, i):
        return DecisionView(self, i)


class DecisionView:
    __slots__ = ("L", "i")
    REPLAY = {"genome_base": 0, "reason": 1, "physical_row": 2, "selection": 3}

    def __init__(self, L, i):
        self.L, self.i = L, i

    def __getitem__(self, name):
        L, i = self.L, self.i
        if name in L.codes:
            return L.vocab[name][L.codes[name][i]]
        if name in L.flags:
            return bool(L.flags[name][i])
        if name == "target":
            g, t = L.gene[i], L.transcript[i]
            return None if t < 0 else (L.vocab["gene"][g], L.vocab["transcript"][t])
        if name in self.REPLAY:
            r = L.replay.get(i)
            return None if r is None else r[self.REPLAY[name]]
        raise KeyError(name)


def load_ledgers(membership_path, decisions_path):
    """Membership and decisions, read TOGETHER line by line (same published order; strict: equal lengths, the same key on
    every line). Returns (Members, Decisions, keys of N by ordinal, keys of split_replay by ordinal)."""
    mem, dec, n_keys, replay_keys = Members(), Decisions(), {}, {}
    opener = gzip.open(decisions_path, "rt", encoding="ascii") if decisions_path.endswith(".gz") else \
        open(decisions_path, encoding="ascii")
    with open(membership_path, encoding="ascii") as mf, opener as df:
        head = mf.readline().rstrip("\n").split("\t")
        require(head[:8] == ["assembly", "contig", "pos", "ref", "alt", "in_B", "in_S", "stratum"]
                and head[10] == "possible_member", "membership header")
        for i, (ml, dl) in enumerate(zip(mf, df, strict=True)):
            f = ml.rstrip("\n").split("\t")
            key = ":".join(f[:5])
            d = json.loads(dl)
            require(d["key"] == key and d["ordinal"] == i, f"line {i}: membership names {key}, decisions name {d['key']}")
            mem.append(f[7], f[10] == "1")
            dec.append(d, keep_replay=f[7] == "split_replay")
            if d["in_N"]:
                n_keys[key] = i
            if f[7] == "split_replay":
                replay_keys[i] = key
    dec.freeze()
    return mem, dec, n_keys, replay_keys


def load_records(path, n_keys):
    """The census records of the N alleles only (keyed by ordinal): disposition, reason, target gene, allele_row_genes."""
    out = {}
    with open(path, encoding="ascii") as fh:
        for line in fh:
            r = json.loads(line)
            i = n_keys.get(r["observation_id"])
            if i is not None:
                require(r["population"] == "POP", f"{r['observation_id']} is in N but its census unit is {r['population']}")
                out[i] = {"disposition": sys.intern(r["disposition"]), "reason": sys.intern(r["reason"]),
                          "target_gene": r["target_gene"], "allele_row_genes": r["allele_row_genes"]}
    return out


def reverse_crosswalk(path):
    """Target (GENCODE v50) -> canonical publisher transcripts, every crosswalk state kept (9262298a: never drop early)."""
    rev = defaultdict(list)
    with open(path, encoding="ascii") as fh:
        require(fh.readline() == "file\tpublisher_transcript\tgencode50_transcript\tstate\tannotation_quality\treasons\n",
                "crosswalk header")
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            if f[0] == "canonical" and f[2] != "-":
                rev[f[2]].append(f[1])
    return rev


# ----------------------------------------------------------------------------------------------------------- sections
def flow_section(mem, dec, recs):
    out = {}
    for name in STRATA + ("all",):
        keys = [k for k, (st, _) in mem.items() if name == "all" or st == name]
        planner = Counter(dec[k]["planner_state"] for k in keys)
        ref = Counter(dec[k]["reference"] for k in keys if dec[k]["planner_state"] == "chosen_target")
        S = [k for k in keys if dec[k]["support"]]
        G = [k for k in S if dec[k]["in_G"]]
        N = [k for k in G if dec[k]["in_N"]]
        C = [k for k in N if recs[k]["disposition"] == "no_counterpart"]
        flow = E.CensusFlow(len(S), len(G), len(N), len(C))
        out[name] = {"all_input": {"alleles": len(keys), "planner_states": dict(sorted(planner.items())),
                                   "reference_verdicts_among_chosen": dict(sorted(ref.items())),
                                   "supported": len(S), "selected_states": dict(sorted(Counter(dec[k]["state"] for k in keys).items()))},
                     "parent_comparable": {"S": len(S), "G": len(G), "N": len(N), "C": len(C), "endpoints": flow.endpoints(),
                                           "other_gene_only_among_N": E.rate(sum(1 for k in N if recs[k]["reason"] == "other_gene_only"), len(N)),
                                           "other_gene_only_among_C": E.rate(sum(1 for k in C if recs[k]["reason"] == "other_gene_only"), len(C))}}
    return out


def weighting_section(mem, dec, recs):
    out = {}
    for name in STRATA + ("all",):
        keys = [k for k, (st, _) in mem.items() if name == "all" or st == name]
        N = [k for k in keys if dec[k]["in_N"]]
        S = [k for k in keys if dec[k]["support"]]
        ev = {k: recs[k]["disposition"] == "no_counterpart" if k in recs and dec[k]["in_N"] else False for k in S}
        tgt = {k: (dec[k]["target"][1] if dec[k]["target"] else None) for k in S}
        gene = {k: (unversioned(dec[k]["target"][0]) if dec[k]["target"] else None) for k in S}
        out[name] = {
            "C_over_N": {"transcript": E.grouped_rates((k, tgt[k], ev[k]) for k in N),
                         "gene": E.grouped_rates((k, gene[k], ev[k]) for k in N),
                         "family": "unevaluable: no qualified target-protein family mapping (T0)"},
            "C_over_S": {"transcript": E.grouped_rates((k, tgt[k], ev[k]) for k in S),
                         "gene": E.grouped_rates((k, gene[k], ev[k]) for k in S)},
            "bijection_on_N": E.bijection((tgt[k], gene[k]) for k in N),
            "constancy_on_N": E.within_target_constancy((tgt[k], ev[k]) for k in N)}
        for block in out[name]["C_over_N"], out[name]["C_over_S"]:
            for v in block.values():
                if isinstance(v, dict):
                    v.pop("per_group", None)
    return out


def exposure_section(mem, dec, recs, c0_targets, run15_targets, ledger_complete):
    """R4: categories per allele with a unique target; margins as distinct unions."""
    def category(k):
        d = dec[k]
        if d["planner_state"] != "chosen_target":
            return "no_unique_target:" + d["planner_state"]
        t = d["target"][1]
        if t in c0_targets:
            return "in_C0_target_set"
        if not ledger_complete:
            return "historical_exposure_unresolved"
        return "elsewhere_in_run15" if t in run15_targets else "previously_unrepresented"
    require(c0_targets <= run15_targets or not ledger_complete, "a C0 target is missing from the Run 15 chosen-target ledger")
    views = {"population_flow": {}, "within_no_source_row": {}}
    for name in STRATA:
        keys = [k for k, (st, _) in mem.items() if st == name]
        cells = defaultdict(lambda: {"alleles": set(), "targets": set(), "genes": set(), "S": 0, "G": 0, "N": 0, "C": 0})
        within = defaultdict(lambda: {"alleles": set(), "targets": set(), "genes": set()})
        for k in keys:
            d, cat = dec[k], category(k)
            c = cells[cat]
            c["alleles"].add(k)
            if d["target"]:
                c["targets"].add(d["target"][1])
                c["genes"].add(unversioned(d["target"][0]))
            c["S"] += d["support"]; c["G"] += d["in_G"]; c["N"] += d["in_N"]
            if d["in_N"]:
                r = recs[k]
                c["C"] += r["disposition"] == "no_counterpart"
                w = within[f"{cat}|{r['disposition']}|{r['reason']}"]
                w["alleles"].add(k); w["targets"].add(d["target"][1]); w["genes"].add(unversioned(d["target"][0]))

        def margins(table):
            return {"alleles": len(set().union(*(v["alleles"] for v in table.values()))) if table else 0,
                    "targets": len(set().union(*(v["targets"] for v in table.values()))) if table else 0,
                    "genes": len(set().union(*(v["genes"] for v in table.values()))) if table else 0}
        views["population_flow"][name] = {"cells": {c: {**{x: len(v[x]) for x in ("alleles", "targets", "genes")},
                                                        **{x: v[x] for x in ("S", "G", "N", "C")}}
                                                    for c, v in sorted(cells.items())}, "margins": margins(cells)}
        views["within_no_source_row"][name] = {"cells": {c: {x: len(v[x]) for x in ("alleles", "targets", "genes")}
                                                         for c, v in sorted(within.items())}, "margins": margins(within)}
    return views


def crosswalk_section(dec, recs, c0_pop, rev, stratum_keys):
    """Old = November POP (C0), new = December N in the named population. z_t from the reverse crosswalk, compared with BOTH
    populations' census dispositions."""
    old_n = Counter(r["target_transcript"] for r in c0_pop)
    new_keys = [k for k in stratum_keys if dec[k]["in_N"]]
    new_n = Counter(dec[k]["target"][1] for k in new_keys)
    union = sorted(set(old_n) | set(new_n))
    z = {t: int(not rev.get(t)) for t in union}
    census_old = defaultdict(set)
    for r in c0_pop:
        census_old[r["target_transcript"]].add(int(r["disposition"] == "no_counterpart"))
    census_new = defaultdict(set)
    for k in new_keys:
        census_new[dec[k]["target"][1]].add(int(recs[k]["disposition"] == "no_counterpart"))
    z_old = {t: (census_old[t].pop() if len(census_old[t]) == 1 else None) if t in census_old else z[t] for t in union}
    z_new = {t: (census_new[t].pop() if len(census_new[t]) == 1 else None) if t in census_new else z[t] for t in union}
    mixed = sorted(t for t in union if z_old[t] is None or z_new[t] is None)
    against_crosswalk = sorted(t for t in union if (z_old[t] is not None and z_old[t] != z[t])
                               or (z_new[t] is not None and z_new[t] != z[t]))
    out = {"targets_union": len(union), "mixed_within_target": mixed, "census_vs_reverse_crosswalk_disagreements": against_crosswalk}
    if not new_n or mixed:
        out["decomposition"] = None if not new_n else "not computed: a target is mixed within a population"
        return out
    out["decomposition"] = E.crosswalk_decomposition(dict(old_n), dict(new_n), z_old, z_new)
    zb = {t: bool(z[t]) for t in union}
    out["composition_reference_old_rate"] = {k: v for k, v in E.target_composition(dict(old_n), dict(new_n), zb).items()
                                             if k != "per_target"}
    return out


def sensitivity_section(dec, recs, keys, c0_pop):
    N = [k for k in keys if dec[k]["in_N"]]
    units = defaultdict(lambda: [0, 0])
    for k in N:
        t = dec[k]["target"][1]
        units[t][0] += recs[k]["disposition"] == "no_counterpart"
        units[t][1] += 1
    units = {t: tuple(v) for t, v in units.items()}
    if not units:
        return {"N": 0, "note": "zero no_source_row alleles: every sensitivity is undefined"}
    out = {"N": len(N), "targets": len(units),
           "effective_number_of_weighted_targets": E.effective_weighted_targets({t: n for t, (_, n) in units.items()}),
           "targets_contributing_events": sum(1 for e, _ in units.values() if e),
           "targets_contributing_non_events": sum(1 for e, n in units.values() if e < n),
           "largest_target_weight": max(Fraction(n, len(N)) for _, n in units.values()),
           "leave_one_target_out": E.leave_one_target_out(units)}
    binary = all(e in (0, n) for e, n in units.values())
    out["equal_target_exact_range"] = (E.exact_binary_equal_target_range(sum(1 for e, n in units.values() if e == n), len(units))
                                       if binary else "not 0/1 within target: Monte Carlo only")
    out["monte_carlo"] = E.monte_carlo_target_resampling(units, replicates=RESAMPLING_REPLICATES, seed=RESAMPLING_SEED)
    old = defaultdict(lambda: [0, 0])
    for r in c0_pop:
        old[r["target_transcript"]][0] += r["disposition"] == "no_counterpart"
        old[r["target_transcript"]][1] += 1
    out["paired_union_resampling_vs_november"] = E.paired_union_resampling(
        {t: tuple(v) for t, v in old.items()}, units, replicates=RESAMPLING_REPLICATES, seed=RESAMPLING_SEED + 1)
    return out


def membership_section(mem, dec, recs):
    a = b = c = d = 0
    for k, (st, possible) in mem.items():
        if st != "absent_from_both" or not dec[k]["in_N"]:
            continue
        event = recs[k]["disposition"] == "no_counterpart"
        if possible:
            c += event; d += not event
        else:
            a += event; b += not event
    lo, hi, empty = E.membership_bounds(a, b, c, d)
    return {"definite_events": a, "definite_others": b, "possible_events": c, "possible_others": d,
            "C_over_N_bounds": (lo, hi), "empty_population_feasible": empty,
            "rule": "possible member: same contig+position (+REF when single-base) AND same VariationID as a row of the B quarantine"}


NUCLEAR_ALIAS = {raw: c for c in [str(i) for i in range(1, 23)] + ["X", "Y"] for raw in (c, "chr" + c)}


DOMAIN = b"gvc.shadow.choice/1\x00"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def selection_tuple(p):
    """(annotation digest, policy, state, candidates) of a plan record or a decision's selection -- the replay comparand."""
    return (p["annotation_sha256"], p["policy"], p["state"], tuple(tuple(c) for c in p["candidates"]))


def witness_tuple(e):
    """(genome base, allele support, selected state, reason, physical row) of a Stage-2 evidence line, arm 11."""
    return (e["genome_base"], e["rows_at_allele"] > 0, e["cells"]["11"]["state"], e["cells"]["11"]["reason"],
            e["cells"]["11"]["physical_row"])


def historical_index(plan_lines, ledger_lines, manifest_lines, replay_keys):
    """The Run 15 chosen-target ledger and, for every replay key, its historical observations with their own selection
    records. The Stage-1 plan has ONE line per distinct planner row, the ledger and the manifest one line per observation in
    manifest order, so an observation reaches its plan record only through its ledger line (plan_line). Pass 1 walks the
    ledger and the manifest together (strict: equal lengths, same observation on every line) and rebuilds each key
    independently from the manifest fields; pass 2 streams the plan, recomputes the choice digest of every needed line, and
    checks that the plan record echoes the observation's own raw fields and carries the ledger's state and digest (403b48c9:
    verify each historical record against its own raw fields and digest)."""
    # pass 1: the observations each needed plan line must answer (memory: about 1.4 million replay observations at production
    # scale, so each is a small tuple keyed by its plan line, and pass 2 consumes them line by line)
    by_line, n, excluded = defaultdict(list), 0, 0
    for ll, ml in zip(ledger_lines, manifest_lines, strict=True):
        led, obs = json.loads(ll), json.loads(ml)
        require((led["split"], led["ordinal0"], led["observation_id"]) == (obs["split"], obs["ordinal0"], obs["observation_id"]),
                f"ledger line {n} and manifest line {n} name different observations")
        n += 1
        if led["state"] == "excluded":
            excluded += 1
            continue
        c = NUCLEAR_ALIAS.get(obs["chrom"])
        if c is None or not isinstance(obs["ref"], str) or not isinstance(obs["alt"], str) or not obs["ref"].isascii() \
                or not obs["alt"].isascii():
            continue
        k = f"GRCh38:{c}:{obs['pos']}:{obs['ref'].upper()}:{obs['alt'].upper()}"
        if k in replay_keys:
            by_line[led["plan_line"]].append((k, (obs["split"], obs["ordinal0"]), sys.intern(led["state"]),
                                              bytes.fromhex(led["choice_digest"]),
                                              ("GRCh38", obs["chrom"], obs["pos"], obs["ref"], obs["alt"])))
    # pass 2: stream the plan; every needed line is verified against its observations at once and nothing of it is kept
    # except its selection tuple, shared between equal selections
    run15_targets, hist, shared, m = set(), defaultdict(list), {}, 0
    for pl in plan_lines:
        p = json.loads(pl)
        if p["state"] == "chosen_target":
            run15_targets.add(p["candidates"][0][1])
        obs_list = by_line.pop(m, None)
        if obs_list is not None:
            body = {x: v for x, v in p.items() if x != "choice_digest"}
            require(hashlib.sha256(DOMAIN + canonical(body)).hexdigest() == p["choice_digest"], f"plan line {m} digest")
            sel = selection_tuple(p)
            sel = shared.setdefault(sel, sel)
            p_raw, p_int, p_digest = tuple(p["raw"]), type(p["raw"][2]) is int, bytes.fromhex(p["choice_digest"])
            for k, o, state, digest, raw in obs_list:
                require(p_raw == raw and p_int, f"{o}: plan line {m} does not echo the observation")
                require((p["state"], p_digest) == (state, digest), f"{o}: ledger and plan line {m} disagree")
                hist[k].append((o, sel))
        m += 1
    for line, obs_list in by_line.items():
        require(False, f"{obs_list[0][1]}: plan line {line} is beyond the plan ({m} lines)")
    return run15_targets, hist, {"observations": n, "excluded": excluded, "plan_lines": m}


def replay_section(mem, dec, hist, evidence):
    """split_replay keys compared with their Run 15 observations' own selection records and Stage-2 evidence, only after
    exact key agreement; missing witnesses (coverage) and witnessed disagreements (concordance) are counted separately."""
    keys = {k for k, (st, _) in mem.items() if st == "split_replay"}
    comp = Counter()
    disagreements = []
    for k in sorted(keys):
        d = dec[k]
        if k not in hist:
            comp["key_without_historical_observation"] += 1
            continue
        sels = {sel for _, sel in hist[k]}
        if len(sels) > 1:
            comp["historical_observations_disagree_on_selection"] += 1
            disagreements.append({"key": k, "field": "selection_among_history"})
            continue
        (ann, pol, state, cands), = sels
        comp["selection_compared"] += 1
        mine = d["selection"]
        if isinstance(mine, dict):                  # a decision line as written; the report's loader keeps a tuple
            mine = (mine["annotation_sha256"], mine["policy"], tuple(map(tuple, mine["candidates"])))
        if (ann, pol, state, cands) != (mine[0], mine[1], d["planner_state"], mine[2]):
            comp["selection_disagrees"] += 1
            disagreements.append({"key": k, "field": "selection"})
        ev = [evidence.get(o) for o, _ in hist[k]]
        ev = [e for e in ev if e is not None]
        if not ev:
            comp["no_stage2_witness"] += 1
            continue
        witnessed = set(ev)
        if len(witnessed) > 1:
            comp["historical_witnesses_disagree"] += 1
            disagreements.append({"key": k, "field": "stage2_among_history"})
            continue
        (base, support, st, reason, prow), = witnessed
        comp["stage2_compared"] += 1
        mine = (d["genome_base"], d["support"], d["state"], d["reason"], d["physical_row"])
        if mine != (base, support, st, reason, prow):
            comp["stage2_disagrees"] += 1
            disagreements.append({"key": k, "field": "stage2", "historical": [base, support, st, reason, prow],
                                  "december": list(mine)})
    return {"replay_keys": len(keys), "counts": dict(sorted(comp.items())), "disagreements": disagreements}


def attribution_section(mem, dec, recs):
    out = {}
    for name in STRATA + ("all",):
        keys = [k for k, (st, _) in mem.items() if (name == "all" or st == name) and dec[k]["in_N"]]
        t = Counter()
        for k in keys:
            r = recs[k]
            rows = r.get("allele_row_genes", [])
            if not rows:
                t["no_exact_allele_row"] += 1
                continue
            g = E.gene_attribution(unversioned(r["target_gene"]), rows)
            t["applicable"] += 1
            t["cross_gene_forced"] += g["cross_gene_forced"]
            t["known_other_candidate"] += g["known_other_candidate"]
            t["cross_gene_upper"] += g["cross_gene_upper"]
        out[name] = dict(sorted(t.items()))
    return out


def hypotheses_section(mem, dec, recs):
    out = {}
    for name in STRATA + ("all",):
        N = [recs[k] for k, (st, _) in mem.items() if (name == "all" or st == name) and dec[k]["in_N"]]
        evaluable = [r for r in N if r["disposition"] in ("allele_absent_at_site", "site_absent_on_transcript")]
        out[name] = {"H1_exact_row_present": sum(r["disposition"] == "exact_row_present" for r in N),
                     "H2_transcript_absent_from_product": sum(r["disposition"] == "transcript_absent_from_product" for r in N),
                     "H3_missense_absent": sum(r["reason"] == "missense" for r in N),
                     "H3_evaluable_opportunities": len(evaluable)}
    return out


def build(cfg):
    P, Q = cfg["paths"], cfg["pins"]
    for k in ("membership", "decisions", "records", "reconcile_result", "crosswalk"):
        require(sha_file(P[k]) == Q[k], f"{k} is not the pinned bytes")
    res = json.load(open(P["reconcile_result"], encoding="ascii"))
    require(res["inputs"]["records_A_sha256"] == Q["records"], "the reconciliation result names other records")
    mem, dec, n_keys, replay_key_of = load_ledgers(P["membership"], P["decisions"])
    progress("membership and decisions loaded")
    recs = load_records(P["records"], n_keys)
    require(len(recs) == len(n_keys), "an N allele has no census record")
    progress("records loaded")
    c0_pop = [r for r in (json.loads(l) for l in gz_lines(P["c0_records"], Q["c0_records"])) if r["population"] == "POP"]
    rev = reverse_crosswalk(P["crosswalk"])
    replay_keys = set(replay_key_of.values())
    run15_targets, hist, stage1 = historical_index(gz_lines(P["stage1_plan"], Q["stage1_plan"]),
                                                   gz_lines(P["stage1_ledger"], Q["stage1_ledger"]),
                                                   gz_lines(P["stage1_manifest"], Q["stage1_manifest"]), replay_keys)
    require(stage1["observations"] == Q["stage1_observations"], f"Stage-1 manifest has {stage1['observations']} lines")
    require(stage1["plan_lines"] == Q["stage1_plan_lines"], f"Stage-1 plan has {stage1['plan_lines']} lines")
    progress("Stage-1 history indexed")
    c0_targets = {r["target_transcript"] for r in c0_pop}
    wanted = {o for v in hist.values() for o, _ in v}
    evidence = {}
    for line in gz_lines(P["stage2_evidence"], Q["stage2_evidence"]):
        e = json.loads(line)
        if (e["split"], e["ordinal0"]) in wanted:
            evidence[(e["split"], e["ordinal0"])] = witness_tuple(e)
    report = {"schema": SCHEMA, "author": "Monzia Moodie", "reconciliation_status": res["status"],
              "findings_issued": res["status"] == "closed"}
    progress("inputs loaded")
    sections = (
        ("flow", lambda: flow_section(mem, dec, recs)),
        ("weighting", lambda: weighting_section(mem, dec, recs)),
        ("exposure", lambda: exposure_section(mem, dec, recs, c0_targets, run15_targets, ledger_complete=True)),
        ("crosswalk", lambda: {name: crosswalk_section(dec, recs, c0_pop, rev,
                                                       [k for k, (st, _) in mem.items() if name == "all" or st == name])
                               for name in ("absent_from_both", "all")}),
        ("sensitivity", lambda: {name: sensitivity_section(dec, recs, [k for k, (st, _) in mem.items()
                                                                       if name == "all" or st == name], c0_pop)
                                 for name in ("absent_from_both", "all")}),
        ("membership", lambda: membership_section(mem, dec, recs)),
        ("replay", lambda: {**replay_section({k: ("split_replay", False) for k in replay_keys},
                                             {k: dec[i] for i, k in replay_key_of.items()}, hist, evidence),
                            "stage1": stage1}),
        ("attribution", lambda: attribution_section(mem, dec, recs)),
        ("hypotheses", lambda: hypotheses_section(mem, dec, recs)))
    for name, make in sections:
        report[name] = jsonable(make())                 # serialised section by section (no second copy of the whole report)
        progress(name)
    report["inputs"] = {k: Q[k] for k in sorted(Q)}
    return jsonable(report)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    with open(sys.argv[1], encoding="ascii") as fh:
        config = json.load(fh)
    try:
        doc = build(config)
    except Refused as exc:
        raise SystemExit(f"REFUSED: {exc}")
    with open(sys.argv[2], "x", encoding="ascii") as fh:
        fh.write(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"findings_issued": doc["findings_issued"], "flow_all": doc["flow"]["all"]["parent_comparable"]},
                     indent=1))
