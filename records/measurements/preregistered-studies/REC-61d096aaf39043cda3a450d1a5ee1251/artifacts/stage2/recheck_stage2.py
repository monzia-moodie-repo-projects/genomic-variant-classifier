"""Independent recheck of a Stage-2 run (study GVC-SHADOW-RUN15-0606). Author: Monzia Moodie.

Shares no code with stage2.py or with the binding authority package. It re-derives, from the pinned raw inputs:
  * the AlphaMissense (AM) rows at cohort alleles, through `gzip -dc | cut -f1-8` (columns 9-10 never reach Python), with the
    custody ordinal counted independently, and compares them with am_extract.tsv.gz field by field;
  * the four arm states per observation (historical row sets by the literal-MT rule; the selected arms by the F0 precedence,
    the genome bases, and the crosswalk), and compares them with the four pre-score streams line by line;
  * for every selected cell with a single admitted publisher row, the codon consequence from its own GENCODE v32 GTF and
    coding-FASTA readers and the standard genetic code, and compares the expected binding status with Stage 2's receipt.
It also re-hashes every output named in the receipt (compressed and decompressed).
Usage: python3 -I recheck_stage2.py STAGE2_CONFIG_JSON STAGE2_OUT_DIR REPORT_JSON
"""
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict

BASES = "TCAG"
TABLE1 = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODE = {a + b + c: TABLE1[16 * i + 4 * j + k] for i, a in enumerate(BASES) for j, b in enumerate(BASES)
        for k, c in enumerate(BASES)}
COMP = str.maketrans("ACGT", "TGCA")
AMSPELL = {**{str(i): f"chr{i}" for i in range(1, 23)}, "X": "chrX", "Y": "chrY", "MT": "chrM"}
PRE = {"assembly_out_of_scope", "contig_out_of_scope", "outside_snv", "no_mane_cds_on_contig", "no_mane_cds",
       "ambiguous_mane_cds"}
NOT_SNV = {"assembly_out_of_scope", "contig_out_of_scope", "outside_snv"}


def die(msg):
    raise SystemExit(f"RECHECK FAILED: {msg}")


def sha_path(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def gz_lines(p):
    with gzip.open(p, "rb") as fh:
        for x in fh:
            yield x


def own_gtf(path, wanted):
    """transcript -> (chrom, strand, [CDS (a, b)] transcript order, cds_start_NF tag, cds_end_NF tag)."""
    acc = {}
    with gzip.open(path, "rt", encoding="ascii") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            c = line.split("\t")
            if c[2] not in ("CDS", "transcript"):
                continue
            a = c[8]
            k = a.index('transcript_id "') + 15
            tid = a[k:a.index('"', k)]
            if tid not in wanted:
                continue
            e = acc.setdefault(tid, [c[0], c[6], [], False, False])
            if c[2] == "transcript":
                e[3] = 'tag "cds_start_NF"' in a
                e[4] = 'tag "cds_end_NF"' in a
            else:
                e[2].append((int(c[3]), int(c[4])))
    for e in acc.values():
        e[2].sort(reverse=e[1] == "-")
    return acc


def own_fasta(path, wanted, field, cds):
    out, name, keep, buf, rng = {}, None, False, [], None
    with gzip.open(path, "rt", encoding="ascii") as fh:
        for line in fh:
            if line[0] == ">":
                if keep:
                    s = "".join(buf)
                    out[name] = s[rng[0] - 1:rng[1]] if cds else s
                h = line[1:].rstrip("\n").split("|")
                name = h[field]
                r = [x for x in h if x.startswith("CDS:")] if cds else []
                rng = tuple(map(int, r[0][4:].split("-"))) if len(r) == 1 else None
                keep = name in wanted and (rng is not None or not cds)
                buf = []
            elif keep:
                buf.append(line.strip())
    if keep:
        s = "".join(buf)
        out[name] = s[rng[0] - 1:rng[1]] if cds else s
    return out


def translates(model, sense, peptide):
    """A sealable nuclear model: complete 5' end, a whole number of codons unless the 3' end is flagged incomplete, no internal
    stop, and the released peptide equal to the standard-code translation (residue 1 may be rendered M)."""
    chrom, strand, segs, start_nf, end_nf = model
    if start_nf or chrom == "chrM" or (len(sense) % 3 and not end_nf):
        return False
    aa = "".join(CODE[sense[i:i + 3]] for i in range(0, len(sense) - len(sense) % 3, 3))
    if "*" in aa:
        return False
    return aa == peptide or (len(aa) == len(peptide) and peptide[0] == "M" and aa[1:] == peptide[1:])


def expected_bind(model, sense, peptide, pos, ref, alt, pv):
    chrom, strand, segs, start_nf, end_nf = model
    coords = [i for a, b in segs for i in (range(a, b + 1) if strand == "+" else range(b, a - 1, -1))]
    if pos not in coords:
        return "bind:OUTSIDE_CDS"
    i = coords.index(pos)
    gref = ref if strand == "+" else ref.translate(COMP)
    galt = alt if strand == "+" else alt.translate(COMP)
    if sense[i] != gref:
        return "bind:REF_BASE_MISMATCH"
    j, k = divmod(i, 3)
    if j >= len(peptide):
        return "bind:PARTIAL_CODON_OR_TERMINATOR"
    if j == 0:
        return "bind:INITIATION_CODON"
    codon = sense[3 * j:3 * j + 3]
    mut = codon[:k] + galt + codon[k + 1:]
    ra, aa = CODE[codon], CODE[mut]
    if aa in ("*", ra):
        return "bind:NOT_MISSENSE"
    pref, ppos, palt = pv[0], int(pv[1:-1]), pv[-1]
    if (pref, palt) != (ra, aa):
        return "bind:LETTER_MISMATCH"
    if ppos != j + 1:
        return "bind:RESIDUE_OFFSET"
    return "bound"


def main(cfg_path, out_dir, report):
    t0 = time.time()
    with open(cfg_path) as fh:
        cfg = json.load(fh)
    P, Q = cfg["paths"], cfg["pins"]
    with open(os.path.join(out_dir, "stage2_receipt.json")) as fh:
        rec = json.load(fh)
    findings = Counter()
    # 1. outputs re-hashed
    for k, v in rec["outputs"].items():
        p = os.path.join(out_dir, v["file"])
        if sha_path(p) != v["gz_sha256"]:
            die(f"{k} compressed digest")
        h = hashlib.sha256()
        n = 0
        for x in gz_lines(p):
            h.update(x)
            n += 1
        if h.hexdigest() != v["decompressed_sha256"] or n != v["lines"]:
            die(f"{k} decompressed digest or line count")
    if sha_path(os.path.join(out_dir, "censuses.json")) != rec["censuses_sha256"]:
        die("censuses digest")
    for k in ("choice_plan", "choice_ledger", "observation_manifest", "alphamissense", "crosswalk", "v32_gtf",
              "v32_pc_transcripts", "v32_translations"):
        if sha_path(P[k]) != Q[k]:
            die(f"input {k}")
    # 2. cohort from the manifest; states and targets from the plan
    obs = []
    with open(P["observation_manifest"], "rb") as fm, open(P["choice_plan"], "rb") as fp:
        for ml, pl in zip(fm, fp):
            m, p = json.loads(ml), json.loads(pl)
            if p["raw"] != ["GRCh38", m["chrom"], m["pos"], m["ref"], m["alt"]]:
                die("manifest and plan do not join")
            tx = p["candidates"][0][1] if p["state"] == "chosen_target" else None
            obs.append((m["split"], m["ordinal0"], m["observation_id"], m["chrom"], m["pos"], m["ref"], m["alt"], p["state"],
                        tx, p["choice_digest"]))
    keys = {f"{AMSPELL[o[3]]}\t{o[4]}\t{o[5]}\t{o[6]}" for o in obs if o[7] not in NOT_SNV}
    # 3. AM through gzip -dc | cut -f1-8
    proc = subprocess.Popen(f"gzip -dc '{P['alphamissense']}' | cut -f1-8", shell=True, stdout=subprocess.PIPE)
    rows = defaultdict(list)
    n = 0
    for raw in proc.stdout:
        if raw[:1] == b"#":
            continue
        s = raw.decode("ascii").rstrip("\n")
        f = s.split("\t")
        if len(f) != 8:
            die(f"cut row {n} has {len(f)} fields")
        k = "\t".join(f[:4])
        if k in keys:
            rows[k].append((n, f))
        n += 1
    if proc.wait() != 0 or n != Q["am_data_rows"]:
        die(f"AM pipeline rows {n}")
    ext = []
    for i, x in enumerate(gz_lines(os.path.join(out_dir, "am_extract.tsv.gz"))):
        if i:
            g = x.decode("ascii").rstrip("\n").split("\t")
            ext.append((int(g[0]), g[1:9], g[9]))
    mine = sorted((r for v in rows.values() for r in v), key=lambda r: r[0])
    if [(a, b) for a, b, _ in ext] != [(a, b) for a, b in mine]:
        die("am_extract differs from the independent pipeline")
    refusal = {a: c for a, _, c in ext}
    findings["am_rows_at_cohort_keys"] = len(mine)
    # 4. genome bases and crosswalk
    bases = {}
    gdir = P["genome_bases_dir"]
    for f in os.listdir(gdir):
        if f.startswith("bases_"):
            c = f[6:-4]
            with open(os.path.join(gdir, f)) as fh:
                next(fh)
                bases[c] = dict((int(a), b) for a, b in (ln.rstrip("\n").split("\t") for ln in fh))
    cw = {}
    with open(P["crosswalk"]) as fh:
        next(fh)
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            if f[0] == "canonical":
                cw[f[1]] = (None if f[2] == "-" else f[2], f[3])
    # 5. models for every admitted publisher transcript seen at a cohort allele
    pubs = {f[6] for v in rows.values() for _, f in v}
    gtf = own_gtf(P["v32_gtf"], pubs)
    fa = own_fasta(P["v32_pc_transcripts"], pubs, 0, True)
    tr = own_fasta(P["v32_translations"], pubs, 1, False)
    rid = lambda o: f"{Q['alphamissense']}:{o + 1}"
    streams = {a: gz_lines(os.path.join(out_dir, f"arm_{a}_prescore.jsonl.gz")) for a in ("00", "10", "01", "11")}
    ev = gz_lines(os.path.join(out_dir, "evidence.jsonl.gz"))
    bind_cmp = Counter()
    disagreements = []
    for o in obs:
        split, ordinal0, oid, chrom, pos, ref, alt, state, tx, digest = o
        allr = rows.get(f"{AMSPELL[chrom]}\t{pos}\t{ref}\t{alt}", []) if state not in NOT_SNV else []
        r00 = [r for r in allr if (r[1][0] == "MT") == (chrom == "MT")]
        exp = {"00": ("observed_max" if r00 else "default", None, None),
               "10": ("observed_max" if allr else "default", None, None)}
        reason = {}
        for arm, rr in (("01", r00), ("11", allr)):
            if state in PRE:
                st, prow, why = state, None, state
            else:
                b = bases[chrom].get(pos)
                if b not in ("A", "C", "G", "T"):
                    st, prow, why = "reference_missing", None, "reference_missing"
                elif b != ref:
                    st, prow, why = "reference_mismatch", None, "reference_mismatch"
                elif arm == "01" and chrom == "MT":
                    st, prow, why = "unreachable", None, "unreachable"
                else:
                    hits = [r for r in rr if cw[r[1][6]][0] == tx]
                    if not hits:
                        st, prow, why = "no_source_row", None, "no_source_row"
                    elif len(hits) > 1:
                        st, prow, why = "ambiguous_source_rows", None, "ambiguous_source_rows"
                    else:
                        (on, f), = hits
                        xs = cw[f[6]][1]
                        if xs not in ("AM_VERSION_EXACT", "AM_SEQUENCE_CERTIFIED_EQUIVALENT"):
                            st, prow, why = "binding_refused", None, "crosswalk:" + xs
                        elif refusal[on] != "-":
                            st, prow, why = "binding_refused", None, "row:"
                        else:
                            m = gtf.get(f[6])
                            L = sum(b - a + 1 for a, b in m[2]) if m else 0
                            sense = fa.get(f[6])
                            if not m or not m[2] or sense is None or len(sense) - L not in (0, 3) or f[6] not in tr \
                                    or not translates(m, sense[:L], tr[f[6]]):
                                st, prow, why = "binding_refused", None, "seal:"
                            else:
                                e = expected_bind(m, sense[:L], tr[f[6]], pos, ref, alt, f[7])
                                st = "bound" if e == "bound" else "binding_refused"
                                prow = rid(on) if e == "bound" else None
                                why = e
            exp[arm] = (st, prow, digest)
            reason[arm] = why
        got = {a: json.loads(next(streams[a])) for a in exp}
        for a in exp:
            g = got[a]
            if (g["split"], g["ordinal0"], g["observation_id"]) != (split, ordinal0, oid):
                die(f"stream {a} order at {oid}")
            if (g["state"], g["physical_row"], g["choice_digest"]) != exp[a] or g["bits"] is not None:
                disagreements.append({"observation_id": oid, "arm": a, "stage2": [g["state"], g["physical_row"]],
                                      "recheck": list(exp[a][:2]), "recheck_reason": reason.get(a)})
        if state == "chosen_target":
            e = json.loads(next(ev))
            if e["observation_id"] != oid:
                die("evidence order")
            for a in ("01", "11"):
                s2r = e["cells"][a]["reason"]
                mine_r = reason[a]
                same = s2r == mine_r or (mine_r.endswith(":") and s2r.startswith(mine_r)) or \
                    (mine_r == "bind:PARTIAL_CODON_OR_TERMINATOR" and s2r in ("bind:PARTIAL_CODON", "bind:TERMINATOR_CODON"))
                bind_cmp[f"{a}|{'agree' if same else 'DIFFER'}|{s2r if same else s2r + ' vs ' + mine_r}"] += 1
                if not same and a == "01":
                    disagreements.append({"observation_id": oid, "arm": a, "stage2_reason": s2r, "recheck_reason": mine_r})
    for a, s in streams.items():
        if next(s, None) is not None:
            die(f"stream {a} longer than the population")
    doc = {"schema": "gvc.shadow.stage2-recheck/1", "author": "Monzia Moodie", "stage2_out": os.path.basename(out_dir),
           "receipt_sha256": sha_path(os.path.join(out_dir, "stage2_receipt.json")),
           "script_sha256": sha_path(os.path.abspath(__file__)), "observations": len(obs), "findings": dict(findings),
           "reason_comparison": dict(sorted(bind_cmp.items())), "n_disagreements": len(disagreements),
           "disagreements": disagreements[:500], "seconds": round(time.time() - t0, 3),
           "passed": not disagreements}
    with open(report, "x") as fh:
        fh.write(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: doc[k] for k in ("passed", "n_disagreements", "observations", "findings", "seconds")}))
    return 0 if doc["passed"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    sys.exit(main(*sys.argv[1:]))
