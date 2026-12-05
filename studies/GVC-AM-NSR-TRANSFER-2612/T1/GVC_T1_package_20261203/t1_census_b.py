"""Implementation B of the T1 transfer census (study GVC-AM-NSR-TRANSFER-2612) on December allele units. Author: Monzia Moodie.

B shares no code with t1_census_a.py, census_stream.py, stage2.py or the binding authority. It reuses the PINNED C0
implementation B (census_sql.py, 1e86a370...) for its own GTF/coding-FASTA readers (read_models), its standard-genetic-code
consequence and its mawk program, reads the product only through `gzip -dc | cut -f1-4,7 | mawk`, builds the December units
inside SQLite with json_extract from t1_selected's decisions.jsonl, and decides each frozen question with an SQL EXISTS
predicate -- exactly the statements of C0's B, with the units table as the only change. It also derives allele_row_genes (the
unversioned v32 gene, or null, of each exact-allele product row in custody order) in SQL.
Usage: python3 -I t1_census_b.py CONFIG_JSON OUT_DIR
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

SCHEMA = "gvc.census.nsr-record/1"
NUCLEAR = [str(i) for i in range(1, 23)] + ["X", "Y"]


def die(msg):
    raise SystemExit(f"REFUSED: {msg}")


def sha_path(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main(cfg_path, out_dir):
    """Writes into OUT_DIR.partial and publishes OUT_DIR only when every check has passed; nothing of a refused or
    interrupted run survives."""
    final = os.path.abspath(out_dir)
    part = final + ".partial"
    if os.path.exists(final) or os.path.exists(part):
        die("output directory exists")
    try:
        code = _main(cfg_path, part)
    except BaseException:
        if os.path.isdir(part):
            shutil.rmtree(part)
        raise
    os.rename(part, final)
    return code


def _main(cfg_path, out_dir):
    t0 = time.time()
    with open(cfg_path, encoding="ascii") as fh:
        cfg = json.load(fh)
    P, Q = cfg["paths"], cfg["pins"]
    if sha_path(P["census_sql_py"]) != Q["census_sql_py"]:
        die("census_sql.py is not the pinned C0 implementation B")
    spec = importlib.util.spec_from_file_location("census_sql_pinned_t1", P["census_sql_py"])
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    os.makedirs(out_dir)
    for k in ("alphamissense", "crosswalk", "v32_gtf", "v32_pc_transcripts", "v32_translations", "decisions"):
        if sha_path(P[k]) != Q[k]:
            die(f"input {k}")
    db = sqlite3.connect(os.path.join(out_dir, "census_B.sqlite"))
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("CREATE TABLE dec (key, ord0, st, inN, nrows, gene, t50, prow)")
    with (gzip.open(P["decisions"], "rt", encoding="ascii") if P["decisions"].endswith(".gz")
          else open(P["decisions"], encoding="ascii")) as fh:
        db.executemany("""INSERT INTO dec SELECT json_extract(:j, '$.key'), json_extract(:j, '$.ordinal'),
                          json_extract(:j, '$.state'), json_extract(:j, '$.in_N'), json_extract(:j, '$.rows_at_allele'),
                          json_extract(:j, '$.target[0]'), json_extract(:j, '$.target[1]'),
                          json_extract(:j, '$.physical_row')""", ({"j": ln} for ln in fh))
    db.execute("CREATE UNIQUE INDEX dec_k ON dec(key)")
    if db.execute("SELECT COUNT(*) FROM dec WHERE st = 'no_source_row' AND nrows > 0 AND inN = 0").fetchone()[0]:
        die("a supported no_source_row allele outside N")
    # one INSERT with every column (the allele key 'GRCh38:<contig>:<pos>:<ref>:<alt>' split here): an UPDATE per unit keyed on
    # an unindexed column is quadratic -- measured: no progress in 100 minutes at about 3.3 million units
    db.execute("CREATE TABLE units (split TEXT, ord0 INTEGER, oid TEXT, gene TEXT, t50 TEXT, pop TEXT, prow TEXT, chrom TEXT, "
               "pos INTEGER, ref TEXT, alt TEXT)")

    def unit_rows():
        for ord0, oid, gene, t50, pop, prow in db.execute(
                """SELECT ord0, key, gene, t50,
                          CASE WHEN inN = 1 THEN 'POP' WHEN st = 'bound' THEN 'PC' ELSE 'NC' END,
                          CASE WHEN st = 'bound' THEN prow END
                   FROM dec WHERE inN = 1 OR st = 'bound' OR (st = 'no_source_row' AND nrows = 0)""").fetchall():
            a, c, p, r, x = oid.split(":")
            if a != "GRCh38" or c not in NUCLEAR:
                die(f"unit key {oid}")
            yield ("D", ord0, oid, gene, t50, pop, prow, f"chr{c}", int(p), r, x)
    db.executemany("INSERT INTO units VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", unit_rows())
    db.execute("CREATE UNIQUE INDEX units_k ON units(split, oid)")
    db.execute("DROP TABLE dec")                # about 4.5 million decisions; its pages are reused by the later tables (disk)
    paths = {k: os.path.join(out_dir, f"b_{k}.tsv") for k in ("loci", "nckeys", "at_loci", "tx", "nchits", "n")}
    with open(paths["loci"], "w", encoding="ascii", newline="\n") as fh:
        for c, p in db.execute("SELECT DISTINCT chrom, pos FROM units WHERE pop != 'NC'"):
            fh.write(f"{c}\t{p}\n")
    with open(paths["nckeys"], "w", encoding="ascii", newline="\n") as fh:
        for row in db.execute("SELECT DISTINCT chrom, pos, ref, alt FROM units WHERE pop = 'NC'"):
            fh.write("\t".join(map(str, row)) + "\n")
    for v in (P["alphamissense"], *paths.values()):
        if "'" in v:                      # the pipeline quotes each path in single quotes; such a path cannot be quoted
            die(f"a path contains a single quote: {v!r}")
    before = sha_path(P["alphamissense"])
    cmd = (f"set -o pipefail; gzip -dc -- '{P['alphamissense']}' | cut -f1-4,7 | mawk -F '\\t' -v L='{paths['loci']}' "
           f"-v K='{paths['nckeys']}' -v OL='{paths['at_loci']}' -v OT='{paths['tx']}' -v OK='{paths['nchits']}' "
           f"-v ON='{paths['n']}' '{B.MAWK}'")
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    if r.returncode != 0 or sha_path(P["alphamissense"]) != before:
        die(f"product pipeline (exit {r.returncode}): {r.stderr[-400:]}")
    with open(paths["n"], encoding="ascii") as fh:
        n, bad = map(int, fh.read().split())
    if n != Q["am_data_rows"] or bad:
        die(f"product rows {n}, malformed {bad}")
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
    # without this index every unit's stable-identifier probe scans the whole table (measured: the result table did not finish
    # in 16 minutes at about 2.4 million units); the probe's answer is unchanged
    db.execute("CREATE UNIQUE INDEX sid_s ON sid(s)")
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
    pairs = db.execute("""SELECT k.split, k.oid, c.ptx, k.chrom, k.pos, k.ref, k.alt FROM cls k JOIN cand c
        ON c.split = k.split AND c.oid = k.oid
        WHERE (k.pop = 'PC' AND c.exact) OR (k.disp = 'allele_absent_at_site' AND c.at_site)
           OR (k.disp = 'site_absent_on_transcript' AND c.in_product)""").fetchall()
    wanted = {p[2] for p in pairs} | {t for (t,) in db.execute("SELECT DISTINCT tx FROM loc")}
    models, seq, pep, genes = B.read_models(P["v32_gtf"], P["v32_pc_transcripts"], P["v32_translations"], wanted)
    db.execute("CREATE TABLE cons (split TEXT, oid TEXT, ptx TEXT, class TEXT)")
    db.executemany("INSERT INTO cons VALUES (?, ?, ?, ?)",
                   ((s, o, t, B.consequence(models, seq, pep, t, c, p, rf, al)) for s, o, t, c, p, rf, al in pairs))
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
    db.execute("CREATE UNIQUE INDEX fin_k ON fin(split, oid)")
    # records are written one at a time in (split, observation_id) order -- SQLite's binary collation orders these ASCII keys
    # exactly as Python's sort did -- never collected: about 3.3 million record dicts exhausted the workspace (measured)
    order = db.execute("SELECT split, oid, pop FROM units ORDER BY split, oid").fetchall()
    out_path = os.path.join(out_dir, "records_B.jsonl")
    with open(out_path, "x", encoding="ascii", newline="\n") as fh:
        for split, oid, kind in order:
            if kind == "NC":
                ord0, c, p, rf, al = db.execute("SELECT ord0, chrom, pos, ref, alt FROM units WHERE split = ? AND oid = ?",
                                                (split, oid)).fetchone()
                k = db.execute("SELECT COALESCE(SUM(n), 0) FROM nch WHERE chrom = ? AND pos = ? AND ref = ? AND alt = ?",
                               (c, p, rf, al)).fetchone()[0]
                rec = {"schema": SCHEMA, "split": split, "ordinal0": ord0, "observation_id": oid, "population": "NC",
                       "allele": [c, p, rf, al], "disposition": "no_rows_at_allele" if k == 0 else "rows_at_allele_present",
                       "reason": "-", "rows_at_allele": k}
            else:
                (split, ord0, oid, gene, t50, pop, prow, disp, nall, reason, stable, c, p, rf, al) = db.execute(
                    "SELECT split, ord0, oid, gene, t50, pop, prow, disp, nall, reason, stable, chrom, pos, ref, alt FROM fin "
                    "WHERE split = ? AND oid = ?", (split, oid)).fetchone()
                cands = db.execute("SELECT ptx, state, in_product, at_site FROM cand WHERE split = ? AND oid = ? ORDER BY ptx",
                                   (split, oid)).fetchall()
                exact = [f"{release}:{o + 1}" for (o,) in db.execute(
                    """SELECT loc.ord FROM loc JOIN cand c ON c.ptx = loc.tx JOIN units u ON u.split = c.split AND u.oid = c.oid
                       WHERE c.split = ? AND c.oid = ? AND c.exact AND loc.chrom = u.chrom AND loc.pos = u.pos AND loc.ref = u.ref
                       AND loc.alt = u.alt ORDER BY loc.ord""", (split, oid))]
                cons = dict(db.execute("SELECT ptx, class FROM cons WHERE split = ? AND oid = ? ORDER BY ptx", (split, oid)))
                row_genes = [g for (g,) in db.execute(
                    """SELECT gene.g FROM loc LEFT JOIN gene ON gene.tx = loc.tx WHERE loc.chrom = ? AND loc.pos = ? AND loc.ref = ?
                       AND loc.alt = ? ORDER BY loc.ord, loc.tx""", (c, p, rf, al))]
                rec = {"schema": SCHEMA, "split": split, "ordinal0": ord0, "observation_id": oid, "population": pop,
                       "allele": [c, p, rf, al], "disposition": disp, "reason": reason, "rows_at_allele": nall,
                       "counterparts": [f"{t}|{s}" for t, s, _, _ in cands], "n_in_product": sum(x[2] for x in cands),
                       "n_at_site": sum(x[3] for x in cands), "exact_rows": sorted(exact), "consequence": cons,
                       "stable_id_in_crosswalk": bool(stable), "target_transcript": t50, "target_gene": gene,
                       "allele_row_genes": row_genes}
                if pop == "PC":
                    rec["adjudicated_row"] = prow
            fh.write(json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n")
    del order
    db.close()
    for k in ("at_loci", "nckeys", "loci"):
        os.remove(paths[k])
    # the working database is recorded by digest and size, then removed (as C0's B was): it can be rebuilt from the inputs
    db_path = os.path.join(out_dir, "census_B.sqlite")
    db_record = {"sha256": sha_path(db_path), "bytes": os.path.getsize(db_path), "removed": True}
    os.remove(db_path)
    receipt = {"schema": "gvc.transfer.census-receipt-B/1", "author": "Monzia Moodie", "records": "records_B.jsonl",
               "records_sha256": sha_path(out_path), "am_data_rows": n, "census_sql_py": Q["census_sql_py"],
               "sqlite": sqlite3.sqlite_version, "python": sys.version.split()[0], "seconds": round(time.time() - t0, 3),
               "am_columns_8_10_decoded": False, "working_database": db_record}
    with open(os.path.join(out_dir, "receipt_B.json"), "x", encoding="ascii") as fh:
        fh.write(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.exit(main(*sys.argv[1:]))
