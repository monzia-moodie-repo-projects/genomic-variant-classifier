"""Implementation B of study GVC-AM-NSR-CENSUS-1130: the independently expressed SQL reference. Author: Monzia Moodie.

B shares no code with census_stream.py (implementation A), with the Stage-2 producer stage2.py or with the binding
authority package. It
  * reads the AlphaMissense product only through `gzip -dc | cut -f1-4,7 | mawk`, so columns 8-10 never leave `cut`,
    counting the custody ordinal (0-based among non-'#' lines) in mawk;
  * extracts every JSON field inside SQLite (json_extract), loads the crosswalk and the GENCODE v32 records with its own
    readers, and decides each question of the frozen order with a SQL EXISTS predicate;
  * computes the codon consequence of an absent allele from its own GTF and coding-FASTA readers and the standard
    genetic code (the stop codon is part of the coding geometry, as in the sealed release models).
Usage: python3 -I census_sql.py CENSUS_CONFIG_JSON OUT_DIR
"""
import gzip
import hashlib
import itertools
import json
import os
import sqlite3
import subprocess
import sys
import time

SCHEMA = "gvc.census.nsr-record/1"
NT = "TCAG"
AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODE = {a + b + c: AA[16 * i + 4 * j + k] for i, a in enumerate(NT) for j, b in enumerate(NT) for k, c in enumerate(NT)}
COMP = str.maketrans("ACGT", "TGCA")
MAWK = r"""
BEGIN { printf "" > OL; printf "" > OT; printf "" > OK; while ((getline x < L) > 0) loc[x] = 1; while ((getline y < K) > 0) nk[y] = 1; n = 0; bad = 0 }
/^#/ { next }
{
  if (NF != 5) { bad++; next }
  tx[$5]++
  if (($1 "\t" $2) in loc) print n "\t" $0 > OL
  if (($1 "\t" $2 "\t" $3 "\t" $4) in nk) hit[$1 "\t" $2 "\t" $3 "\t" $4]++
  n++
}
END { for (t in tx) print t "\t" tx[t] > OT; for (h in hit) print h "\t" hit[h] > OK; print n "\t" bad > ON }
"""


def die(msg):
    raise SystemExit(f"REFUSED: {msg}")


def sha_path(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_json_lines(db, table, path, pin_gz, pin_raw, cols):
    """Insert one row per JSON line, every field extracted by SQLite's json_extract."""
    if sha_path(path) != pin_gz:
        die(f"{table}: compressed digest")
    h = hashlib.sha256()

    def lines():
        with gzip.open(path, "rb") as fh:
            for raw in fh:
                h.update(raw)
                yield (raw.decode("ascii"),)
    sel = ", ".join(f"json_extract(?1, '{p}')" for _, p in cols)
    db.execute(f"CREATE TABLE {table} ({', '.join(c for c, _ in cols)})")
    db.executemany(f"INSERT INTO {table} SELECT {sel}", lines())
    if h.hexdigest() != pin_raw:
        die(f"{table}: decompressed digest")


def read_models(gtf, pc, tr, wanted):
    """transcript -> (chrom, strand, CDS coordinates in transcript order, annotated stop-codon positions, start_NF,
    end_NF); the CDS sense from the coding FASTA's CDS range; the released peptide; gene_id of every GTF transcript."""
    segs, stops, meta, genes = {}, {}, {}, {}
    with gzip.open(gtf, "rt", encoding="ascii") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            c = line.split("\t")
            if c[2] not in ("transcript", "CDS", "stop_codon"):
                continue
            a = c[8]
            i = a.index('transcript_id "') + 15
            tid = a[i:a.index('"', i)]
            if c[2] == "transcript":
                j = a.index('gene_id "') + 9
                genes[tid] = a[j:a.index('"', j)]
                if tid in wanted:
                    meta[tid] = (c[0], c[6], 'tag "cds_start_NF"' in a, 'tag "cds_end_NF"' in a)
            elif tid in wanted:
                (segs if c[2] == "CDS" else stops).setdefault(tid, []).append((int(c[3]), int(c[4])))
    seq, pep = {}, {}
    for path, field, cds, out in ((pc, 0, True, seq), (tr, 1, False, pep)):
        name, keep, buf, rng = None, False, [], None
        with gzip.open(path, "rt", encoding="ascii") as fh:
            for line in itertools.chain(fh, [">"]):
                if line[0] == ">":
                    if keep:
                        s = "".join(buf)
                        out[name] = s[rng[0] - 1:rng[1]] if cds else s
                    h = line[1:].rstrip("\n").split("|")
                    name = h[field] if len(h) > field else None
                    r = [x for x in h if x.startswith("CDS:")] if cds else []
                    rng = tuple(map(int, r[0][4:].split("-"))) if len(r) == 1 else None
                    keep = name in wanted and (rng is not None or not cds)
                    buf = []
                elif keep:
                    buf.append(line.strip())
    models = {}
    for t in wanted:
        if t in meta and t in segs:
            chrom, strand, snf, enf = meta[t]
            iv = sorted(set(segs[t]), reverse=strand == "-")
            coords = [i for a, b in iv for i in (range(a, b + 1) if strand == "+" else range(b, a - 1, -1))]
            stop = {i for a, b in stops.get(t, []) for i in range(a, b + 1)}
            models[t] = (chrom, strand, coords, stop, snf, enf)
    return models, seq, pep, genes


def consequence(models, seq, pep, t, chrom, pos, ref, alt):
    m, sense, peptide = models.get(t), seq.get(t), pep.get(t)
    if m is None or sense is None or peptide is None:
        return "unsealable"
    mchrom, strand, coords, stop, snf, enf = m
    L = len(coords)
    if snf or mchrom != chrom or len(sense) - L not in (0, 3) or (L % 3 and not enf):
        return "unsealable"
    sense = sense[:L]
    if any(b not in "ACGT" for b in sense):
        return "unsealable"
    coding = "".join(CODE[sense[i:i + 3]] for i in range(0, L - L % 3, 3))
    if "*" in coding or not (coding == peptide or (peptide[:1] == "M" and coding[1:] == peptide[1:]
                                                   and len(coding) == len(peptide))):
        return "unsealable"
    if pos not in coords:
        return "stop_codon" if pos in stop else "outside_cds"
    i = coords.index(pos)
    gref, galt = (ref, alt) if strand == "+" else (ref.translate(COMP), alt.translate(COMP))
    if sense[i] != gref:
        return "ref_base_mismatch"
    j, k = divmod(i, 3)
    if j >= len(peptide):
        return "terminal_or_partial_codon"
    if j == 0:
        return "initiation_codon"
    codon = sense[3 * j:3 * j + 3]
    ra, aa = CODE[codon], CODE[codon[:k] + galt + codon[k + 1:]]
    return "stop_gained" if aa == "*" else "synonymous" if aa == ra else "missense"


def main(cfg_path, out_dir):
    t0 = time.time()
    with open(cfg_path, encoding="ascii") as fh:
        cfg = json.load(fh)
    P, Q = cfg["paths"], cfg["pins"]
    os.makedirs(out_dir)
    for k in ("alphamissense", "crosswalk", "v32_gtf", "v32_pc_transcripts", "v32_translations"):
        if sha_path(P[k]) != Q[k]:
            die(f"input {k}")
    if sha_path(P["stage2_receipt"]) != Q["stage2_receipt"]:
        die("stage2 receipt")
    with open(P["stage2_receipt"], encoding="ascii") as fh:
        rec2 = json.load(fh)
    if rec2["config"]["pins"]["alphamissense"] != Q["alphamissense"]:
        die("the census and Stage 2 name different products")
    for k in ("adjudication", "evidence"):
        if [rec2["outputs"][k]["gz_sha256"], rec2["outputs"][k]["decompressed_sha256"]] != [Q[f"{k}_gz"], Q[k]]:
            die(f"{k}: the pin is not Stage 2's receipt")
    db = sqlite3.connect(os.path.join(out_dir, "census_B.sqlite"))
    db.execute("PRAGMA journal_mode=OFF")
    s2 = P["stage2_out"]
    load_json_lines(db, "adj", os.path.join(s2, "adjudication.jsonl.gz"), Q["adjudication_gz"], Q["adjudication"],
                    [("split", "$.split"), ("oid", "$.observation_id"), ("disp", "$.disposition"), ("reason", "$.reason"),
                     ("prow", "$.physical_row")])
    load_json_lines(db, "ev", os.path.join(s2, "evidence.jsonl.gz"), Q["evidence_gz"], Q["evidence"],
                    [("split", "$.split"), ("ord0", "$.ordinal0"), ("oid", "$.observation_id"), ("st01", "$.cells.01.state"),
                     ("nrows", "$.rows_at_allele"), ("gene", "$.target[0]"), ("t50", "$.target[1]")])
    load_json_lines(db, "man", P["observation_manifest"], Q["observation_manifest_gz"], Q["observation_manifest"],
                    [("split", "$.split"), ("oid", "$.observation_id"), ("chrom", "$.chrom"), ("pos", "$.pos"),
                     ("ref", "$.ref"), ("alt", "$.alt")])
    for t in ("adj", "ev", "man"):
        db.execute(f"CREATE UNIQUE INDEX {t}_k ON {t}(split, oid)")      # one record per identity, or the load refuses
    db.execute("""CREATE TABLE units AS
        SELECT ev.split, ev.ord0, ev.oid, ev.gene, ev.t50, man.pos, man.ref, man.alt, 'chr' || man.chrom AS chrom,
               CASE WHEN adj.disp = 'conclusive_abstention' AND adj.reason = 'no_source_row' THEN 'POP'
                    WHEN adj.disp = 'bound' AND adj.reason = 'bound' THEN 'PC' ELSE 'NC' END AS pop,
               CASE WHEN adj.disp = 'bound' THEN adj.prow END AS prow
        FROM ev JOIN man ON man.split = ev.split AND man.oid = ev.oid
             LEFT JOIN adj ON adj.split = ev.split AND adj.oid = ev.oid
        WHERE (adj.disp = 'conclusive_abstention' AND adj.reason = 'no_source_row') OR (adj.disp = 'bound' AND adj.reason = 'bound')
           OR (adj.split IS NULL AND ev.st01 = 'no_source_row' AND ev.nrows = 0)""")
    if db.execute("""SELECT COUNT(*) FROM ev LEFT JOIN adj ON adj.split = ev.split AND adj.oid = ev.oid
                     WHERE adj.split IS NULL AND ev.st01 = 'no_source_row' AND ev.nrows > 0""").fetchone()[0]:
        die("a no_source_row observation with rows at the allele was not adjudicated (Stage-2 invariant)")
    db.execute("CREATE UNIQUE INDEX units_k ON units(split, oid)")
    got = dict(db.execute("SELECT pop, COUNT(*) FROM units GROUP BY pop"))
    if got != {"POP": Q["expected"]["POP"], "PC": Q["expected"]["PC"], "NC": Q["expected"]["NC"]}:
        die(f"unit counts {got}")
    if db.execute("SELECT COUNT(*) FROM units WHERE chrom NOT IN (" + ",".join(
            f"'chr{c}'" for c in [*map(str, range(1, 23)), "X", "Y"]) + ")").fetchone()[0]:
        die("a census unit outside the nuclear spellings")
    # the product, through gzip | cut | mawk (columns 8-10 never leave cut)
    paths = {k: os.path.join(out_dir, f"b_{k}.tsv") for k in ("loci", "nckeys", "at_loci", "tx", "nchits", "n")}
    with open(paths["loci"], "w", encoding="ascii", newline="\n") as fh:
        for c, p in db.execute("SELECT DISTINCT chrom, pos FROM units WHERE pop != 'NC'"):
            fh.write(f"{c}\t{p}\n")
    with open(paths["nckeys"], "w", encoding="ascii", newline="\n") as fh:
        for row in db.execute("SELECT DISTINCT chrom, pos, ref, alt FROM units WHERE pop = 'NC'"):
            fh.write("\t".join(map(str, row)) + "\n")
    before = sha_path(P["alphamissense"])
    cmd = (f"set -o pipefail; gzip -dc -- '{P['alphamissense']}' | cut -f1-4,7 | mawk -F '\\t' -v L='{paths['loci']}' "
           f"-v K='{paths['nckeys']}' -v OL='{paths['at_loci']}' -v OT='{paths['tx']}' -v OK='{paths['nchits']}' "
           f"-v ON='{paths['n']}' '{MAWK}'")
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    if r.returncode != 0 or sha_path(P["alphamissense"]) != before:      # unchanged while the pipeline read it
        die(f"product pipeline (exit {r.returncode}): {r.stderr[-400:]}")
    with open(paths["n"], encoding="ascii") as fh:
        n, bad = map(int, fh.read().split())
    if n != Q["am_data_rows"] or bad:
        die(f"product rows {n}, malformed {bad}")
    with gzip.open(P["alphamissense"], "rb") as fh:
        hdr = [fh.readline() for _ in range(4)]
    if hdr[-1] != b"#CHROM\tPOS\tREF\tALT\tgenome\tuniprot_id\ttranscript_id\tprotein_variant\tam_pathogenicity\tam_class\n":
        die("product column header")
    db.execute("CREATE TABLE loc (ord INTEGER, chrom TEXT, pos INTEGER, ref TEXT, alt TEXT, tx TEXT)")
    with open(paths["at_loci"], encoding="ascii") as fh:
        db.executemany("INSERT INTO loc VALUES (?, ?, ?, ?, ?, ?)",
                       ((int(o), c, int(p), rf, al, t) for o, c, p, rf, al, t in (x.rstrip("\n").split("\t") for x in fh)))
    db.execute("CREATE INDEX loc_k ON loc(chrom, pos, tx)")
    db.execute("CREATE TABLE ptx (tx TEXT PRIMARY KEY, n INTEGER)")
    with open(paths["tx"], encoding="ascii") as fh:
        db.executemany("INSERT INTO ptx VALUES (?, ?)", (x.rstrip("\n").split("\t") for x in fh))
    db.execute("CREATE TABLE nch (chrom TEXT, pos INTEGER, ref TEXT, alt TEXT, n INTEGER)")
    with open(paths["nchits"], encoding="ascii") as fh:
        db.executemany("INSERT INTO nch VALUES (?, ?, ?, ?, ?)", (x.rstrip("\n").split("\t") for x in fh))
    db.execute("CREATE INDEX nch_k ON nch(chrom, pos, ref, alt)")
    # crosswalk: canonical rows only
    db.execute("CREATE TABLE xw (ptx TEXT PRIMARY KEY, t50 TEXT, state TEXT)")
    with open(P["crosswalk"], encoding="ascii", newline="") as fh:
        if fh.readline() != "file\tpublisher_transcript\tgencode50_transcript\tstate\tannotation_quality\treasons\n":
            die("crosswalk header")
        db.executemany("INSERT INTO xw VALUES (?, ?, ?)",
                       ((f[1], None if f[2] == "-" else f[2], f[3]) for f in (x.rstrip("\n").split("\t") for x in fh)
                        if f[0] == "canonical"))
    db.execute("CREATE INDEX xw_t ON xw(t50)")
    db.execute("""CREATE TABLE sid AS SELECT DISTINCT substr(ptx, 1, instr(ptx || '.', '.') - 1) AS s FROM xw
                  UNION SELECT DISTINCT substr(t50, 1, instr(t50 || '.', '.') - 1) FROM xw WHERE t50 IS NOT NULL""")
    # the frozen question order, each question an EXISTS predicate
    db.execute("""CREATE TABLE cand AS SELECT u.split, u.oid, x.ptx, x.state,
        EXISTS (SELECT 1 FROM ptx WHERE ptx.tx = x.ptx) AS in_product,
        EXISTS (SELECT 1 FROM loc WHERE loc.chrom = u.chrom AND loc.pos = u.pos AND loc.tx = x.ptx) AS at_site,
        EXISTS (SELECT 1 FROM loc WHERE loc.chrom = u.chrom AND loc.pos = u.pos AND loc.tx = x.ptx
                AND loc.ref = u.ref AND loc.alt = u.alt) AS exact
        FROM units u JOIN xw x ON x.t50 = u.t50 WHERE u.pop != 'NC'""")
    db.execute("CREATE INDEX cand_k ON cand(split, oid)")
    db.execute("""CREATE TABLE cls AS SELECT u.*,
        CASE WHEN EXISTS (SELECT 1 FROM cand c WHERE c.split = u.split AND c.oid = u.oid AND c.exact) THEN 'exact_row_present'
             WHEN EXISTS (SELECT 1 FROM cand c WHERE c.split = u.split AND c.oid = u.oid AND c.at_site) THEN 'allele_absent_at_site'
             WHEN EXISTS (SELECT 1 FROM cand c WHERE c.split = u.split AND c.oid = u.oid AND c.in_product)
                  THEN 'site_absent_on_transcript'
             WHEN EXISTS (SELECT 1 FROM cand c WHERE c.split = u.split AND c.oid = u.oid) THEN 'transcript_absent_from_product'
             ELSE 'no_counterpart' END AS disp
        FROM units u WHERE u.pop != 'NC'""")
    # consequences for the transcripts each disposition names (PC: the transcript with the exact row)
    pairs = db.execute("""SELECT k.split, k.oid, c.ptx, k.chrom, k.pos, k.ref, k.alt FROM cls k JOIN cand c
        ON c.split = k.split AND c.oid = k.oid
        WHERE (k.pop = 'PC' AND c.exact) OR (k.disp = 'allele_absent_at_site' AND c.at_site)
           OR (k.disp = 'site_absent_on_transcript' AND c.in_product)""").fetchall()
    wanted = {p[2] for p in pairs} | {t for (t,) in db.execute("SELECT DISTINCT tx FROM loc")}
    models, seq, pep, genes = read_models(P["v32_gtf"], P["v32_pc_transcripts"], P["v32_translations"], wanted)
    db.execute("CREATE TABLE cons (split TEXT, oid TEXT, ptx TEXT, class TEXT)")
    db.executemany("INSERT INTO cons VALUES (?, ?, ?, ?)",
                   ((s, o, t, consequence(models, seq, pep, t, c, p, rf, al)) for s, o, t, c, p, rf, al in pairs))
    db.execute("CREATE INDEX cons_k ON cons(split, oid)")
    db.execute("CREATE TABLE gene (tx TEXT PRIMARY KEY, g TEXT)")
    db.executemany("INSERT INTO gene VALUES (?, ?)", ((t, g.split(".")[0]) for t, g in genes.items() if t in wanted))
    db.execute("""CREATE TABLE fin AS SELECT k.*,
        (SELECT COUNT(*) FROM loc WHERE loc.chrom = k.chrom AND loc.pos = k.pos AND loc.ref = k.ref AND loc.alt = k.alt) AS nall,
        CASE WHEN k.disp IN ('allele_absent_at_site', 'site_absent_on_transcript') THEN
                (SELECT CASE WHEN COUNT(DISTINCT class) = 1 THEN MIN(class) ELSE 'counterparts_disagree' END
                 FROM cons WHERE cons.split = k.split AND cons.oid = k.oid)
             WHEN k.disp = 'no_counterpart' THEN
                CASE WHEN NOT EXISTS (SELECT 1 FROM loc WHERE loc.chrom = k.chrom AND loc.pos = k.pos AND loc.ref = k.ref
                                      AND loc.alt = k.alt) THEN 'no_rows_at_allele'
                     WHEN EXISTS (SELECT 1 FROM loc JOIN gene ON gene.tx = loc.tx WHERE loc.chrom = k.chrom AND loc.pos = k.pos
                                  AND loc.ref = k.ref AND loc.alt = k.alt
                                  AND gene.g = substr(k.gene, 1, instr(k.gene || '.', '.') - 1)) THEN 'same_gene_other_transcript'
                     WHEN EXISTS (SELECT 1 FROM loc WHERE loc.chrom = k.chrom AND loc.pos = k.pos AND loc.ref = k.ref
                                  AND loc.alt = k.alt AND NOT EXISTS (SELECT 1 FROM gene WHERE gene.tx = loc.tx))
                          THEN 'gene_unresolved'
                     ELSE 'other_gene_only' END
             ELSE '-' END AS reason,
        EXISTS (SELECT 1 FROM sid WHERE sid.s = substr(k.t50, 1, instr(k.t50 || '.', '.') - 1)) AS stable
        FROM cls k""")
    release = Q["alphamissense"]
    out_path = os.path.join(out_dir, "records_B.jsonl")
    recs = []
    for (split, ord0, oid, gene, t50, pop, prow, disp, nall, reason, stable, c, p, rf, al) in db.execute(
            "SELECT split, ord0, oid, gene, t50, pop, prow, disp, nall, reason, stable, chrom, pos, ref, alt FROM fin"):
        cands = db.execute("SELECT ptx, state, in_product, at_site FROM cand WHERE split = ? AND oid = ? ORDER BY ptx",
                           (split, oid)).fetchall()
        exact = [f"{release}:{o + 1}" for (o,) in db.execute(
            """SELECT loc.ord FROM loc JOIN cand c ON c.ptx = loc.tx JOIN units u ON u.split = c.split AND u.oid = c.oid
               WHERE c.split = ? AND c.oid = ? AND c.exact AND loc.chrom = u.chrom AND loc.pos = u.pos AND loc.ref = u.ref
               AND loc.alt = u.alt ORDER BY loc.ord""", (split, oid))]
        cons = dict(db.execute("SELECT ptx, class FROM cons WHERE split = ? AND oid = ? ORDER BY ptx", (split, oid)))
        rec = {"schema": SCHEMA, "split": split, "ordinal0": ord0, "observation_id": oid, "population": pop,
               "allele": [c, p, rf, al], "disposition": disp, "reason": reason, "rows_at_allele": nall,
               "counterparts": [f"{t}|{s}" for t, s, _, _ in cands], "n_in_product": sum(c[2] for c in cands),
               "n_at_site": sum(c[3] for c in cands), "exact_rows": sorted(exact), "consequence": cons,
               "stable_id_in_crosswalk": bool(stable), "target_transcript": t50, "target_gene": gene}
        if pop == "PC":
            rec["adjudicated_row"] = prow
        recs.append(rec)
    for split, ord0, oid, c, p, rf, al in db.execute(
            "SELECT split, ord0, oid, chrom, pos, ref, alt FROM units WHERE pop = 'NC'"):
        k = db.execute("SELECT COALESCE(SUM(n), 0) FROM nch WHERE chrom = ? AND pos = ? AND ref = ? AND alt = ?",
                       (c, p, rf, al)).fetchone()[0]
        recs.append({"schema": SCHEMA, "split": split, "ordinal0": ord0, "observation_id": oid, "population": "NC",
                     "allele": [c, p, rf, al], "disposition": "no_rows_at_allele" if k == 0 else "rows_at_allele_present", "reason": "-",
                     "rows_at_allele": k})
    recs.sort(key=lambda r: (r["split"], r["observation_id"]))
    with open(out_path, "x", encoding="ascii", newline="\n") as fh:
        for r in recs:
            fh.write(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n")
    db.close()
    for k in ("at_loci", "nckeys", "loci"):
        os.remove(paths[k])
    receipt = {"schema": "gvc.census.nsr-receipt-B/1", "author": "Monzia Moodie", "records": "records_B.jsonl",
               "records_sha256": sha_path(out_path), "am_data_rows": n, "product_transcripts": len(open(paths["tx"]).readlines()),
               "script_sha256": sha_path(os.path.abspath(__file__)), "sqlite": sqlite3.sqlite_version,
               "python": sys.version.split()[0], "seconds": round(time.time() - t0, 3), "am_columns_8_10_decoded": False}
    with open(os.path.join(out_dir, "receipt_B.json"), "x", encoding="ascii") as fh:
        fh.write(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.exit(main(*sys.argv[1:]))
