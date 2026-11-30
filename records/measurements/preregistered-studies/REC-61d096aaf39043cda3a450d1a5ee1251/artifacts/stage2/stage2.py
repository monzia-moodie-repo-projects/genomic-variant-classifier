"""Stage 2 of study GVC-SHADOW-RUN15-0606 (the Run 15 feature shadow comparison): the score-free arm ledger sealed in F1.
Author: Monzia Moodie. Delivery as (2026-11-29).

Everything that can be decided without a score is decided here; the later score pass only reads the stored historical column and
the values of rows named here. No score-bearing column is parsed: the AlphaMissense (AM) product's columns 9-10 are kept as one
undecoded remainder whose tab count is checked, and the Run 15 metadata is not opened at all.

Phases (each fail-loud; nothing is written unless every phase succeeds):
  A  Stage-1 plan + ledger: digests, line-by-line join (plan_line, state, choice digest), choice digests recomputed.
  B  GRCh38 reference bases at every SNV-eligible position (device receipts verified; one base per position).
  C  AM canonical score-free extract: the full product is streamed and hashed; custody ordinal = 0-based among non-'#' lines; every
     row at a cohort allele (AM spelling chrN / chrM) is kept with its 8 score-free fields and validated as an AMRow.
  D  Crosswalk partition_aj.tsv (canonical rows): publisher GENCODE v32 transcript P -> GENCODE v50 counterpart and state.
  E  Arms, in the F0 state precedence:
       00  historical legacy lookup: rows at the allele whose source spelling class (literal "MT" or not) equals the cohort's;
           observed_max if any, else default (values are read in the score pass).
       10  historical with the MT -> chrM alias: every row at the allele.
       01 / 11  selected (MANE Select CDS target T50 from the plan): plan pre-states; reference_missing; reference_mismatch;
           unreachable (arm 01 cannot spell chrM for a literal-MT cohort allele); no_source_row; ambiguous_source_rows;
           binding_refused (crosswalk state outside the admitted set, row refusal, seal refusal or a non-BOUND receipt); bound.
     A sealed product is built per needed P from the pinned v32 GTF, coding FASTA, translations and genome witness, and the ONE
     binding authority (gvc_stage2b_aj.context.SealedProduct.bind) decides every bound cell.
  F  A4 adjudication (classify + retention_report) of historically supported nuclear observations, with declared witnesses.
Outputs (gzip, mtime 0; SHA-256 recorded for the decompressed and the compressed bytes): population_prescore, four arm streams in
revision 4's ARM schema with bits null, candidates (historical row sets), evidence, adjudication, am_extract; censuses and receipt.

Usage: python3 -I stage2.py CONFIG_JSON OUT_PARENT_DIR
"""
from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict

STUDY = "GVC-SHADOW-RUN15-0606"
SCHEMA = "gvc.shadow.stage2-receipt/1"
DOMAIN = b"gvc.shadow.choice/1\x00"
POLICY = "gvc.shadow.locus-mane-select-cds/3"
V50 = "83fba3e9b03f0b8c958f3595c6c350adc55f468abf8b0e47b6d5284cfe13a453"
AM_HEADER = b"#CHROM\tPOS\tREF\tALT\tgenome\tuniprot_id\ttranscript_id\tprotein_variant\tam_pathogenicity\tam_class\n"
SPLITS = ("train", "val", "test")
BASES = frozenset("ACGT")
COHORT_TO_AM = {**{str(i): f"chr{i}" for i in range(1, 23)}, "X": "chrX", "Y": "chrY", "MT": "chrM"}
COHORT_TO_FASTA = {**{str(i): str(i) for i in range(1, 23)}, "X": "X", "Y": "Y", "MT": "MT"}
PRE_STATES = ("assembly_out_of_scope", "contig_out_of_scope", "outside_snv", "no_mane_cds_on_contig", "no_mane_cds",
              "ambiguous_mane_cds")
NOT_SNV = {"assembly_out_of_scope", "contig_out_of_scope", "outside_snv"}
PRECEDENCE = ["assembly_out_of_scope", "contig_out_of_scope", "outside_snv", "no_mane_cds_on_contig", "no_mane_cds",
              "ambiguous_mane_cds", "reference_missing", "reference_mismatch", "unreachable", "no_source_row",
              "ambiguous_source_rows", "binding_refused", "bound"]
ADMITTED = ("AM_VERSION_EXACT", "AM_SEQUENCE_CERTIFIED_EQUIVALENT")
CROSSWALK_STATES = {"AM_VERSION_EXACT", "AM_SEQUENCE_CERTIFIED_EQUIVALENT", "AM_INCOMPLETE_CDS_UNRESOLVED",
                    "AM_VERSION_EQUAL_MOLECULE_CHANGED", "AM_VERSION_DIFFERS_NOT_EQUIVALENT", "AM_COUNTERPART_NONCODING",
                    "AM_PROVENANCE_UNRESOLVED"}
# A4 witness for binding_refused: True only when the evidence DEMONSTRATES that the publisher row and the target molecule disagree.
CONTRADICTION = {
    "crosswalk:AM_VERSION_DIFFERS_NOT_EQUIVALENT": True,      # certified different molecule
    "crosswalk:AM_VERSION_EQUAL_MOLECULE_CHANGED": True,      # same version, different molecule
    "crosswalk:AM_PROVENANCE_UNRESOLVED": False,
    "crosswalk:AM_INCOMPLETE_CDS_UNRESOLVED": False,
    "bind:LETTER_MISMATCH": True, "bind:RESIDUE_OFFSET": True, "bind:REF_BASE_MISMATCH": True, "bind:NOT_MISSENSE": True,
    "bind:OUTSIDE_CDS": True, "bind:TERMINATOR_CODON": True,
    "bind:PARTIAL_CODON": False, "bind:INITIATION_CODON": False,
}
REFUSAL_PREFIX_UNRESOLVED = ("row:", "seal:")               # an unparseable row or an unsealable model demonstrates nothing
PRODUCTION_PINS = {
    "choice_plan": "067dfaa36df04111a0f291d3e54a78705816af2440e6062809fc353a8abef41f",
    "choice_ledger": "bee611733042067e021cf6735725082e6803460953e1c2dcc1e0034b6ff2c9e7",
    "observation_manifest": "88229ae7f9f999e699b58a7b3a10afbc91ba368e8694484e3dae44099827084a",
    "positions": "18d6cd2e4adbdbc0f4414c27c64322c9a1031014bbb3ff1f6547d08d27496bfb",
    "fasta": "1e74081a49ceb9739cc14c812fbb8b3db978eb80ba8e5350beb80d8ad8dfef3b",
    "fai": "1411003e3a78242551943185c3a4158920270c7564fae336200384e9e411e813",
    "genome_bases_script": "f09f04e3873fcf57e5e0f9ff2c57119e0432fd36d848bbad384b107faad8ac5b",
    "alphamissense": "0516cfd71c0767ac8f9c469252d429000e94e02c008b6e3a46d4b4646fcd3475",
    "crosswalk": "bd102f6c14d84567253c06f274cdfe3e9f8ee13222a97d7f56e142b0326a5dbe",
    "v32_gtf": "da9dc827e9a111c9bde60c55f55b7d37ffebc4649fc01f0745a670240e939ed4",
    "v32_pc_transcripts": "34a37d17b102eb3769fe3ce7556c2f1e5d2b1560bbb39eea764f183cc8256b0f",
    "v32_translations": "cfc212cfa28022ec4a31e04e9b4377b04a6d1fc13343afb7fc9f651f82954704",
    "canonical_segments": "58c5597233a2beaabc50934d1198cd22c6da14a460fb3a8d1a77865a33d5d6f5",
    "canonical_witness_json": "fa173287243cf26d4de4d542859863c40143db658c01bb7b249a03f9ea56b51d",
    "canonical_witness_rows": "14769302e46ee63e3813e0f9becb477efb8b01f5e477ce3948e81f058dd7eba4",
    "adjudication": "8656599ad3d4878a84c67e3c20280864e5d87643ac5051bb471da8a145b61bc7",
    "am_data_rows": 71697556,
    "observations": {"train": 1038974, "val": 146329, "test": 304711},
    "aj_modules": {
        "__init__.py": "146d400be3318e479067426544613814e5811b5a39a85e3456db2172dc793c83",
        "build4.py": "e5b74b8c371cb8daea8273760263fd3d1fdbf31f4f6c756779eb4f40864c96c3",
        "codec.py": "5baa6faa5234ef0b5b9a6804a21b1d2de169c293c02f27086e00e7f880e84180",
        "context.py": "9f244dafd2936fa073ff71bbfeb6edf426a0c032efc4b7872f1380a9834f0927",
        "coverage.py": "2844e56acc7d3fc1126ba7b7ef5e7a05c2a7ec324be3ae9a3c35da70a4bb0aa0",
        "facts_independent.py": "8d639ce2ed75912a2888bb15e26e8e3b820318809ecd8ffcc9022fe0e15faffc",
        "initiators.py": "1d90b5df6a51a0f3e02dd80bab74c538bffe79054399f72dc48e656bdf47ec4c",
        "isolation.py": "bdc92ba38f7d02b82c20c16c57953d69f9a1555fedfa0aa4e7f2e6cfb7bd11c9",
        "policy4.py": "90675a87f86acfd034c18394bcb056153bdccf4d784ddf65da682b1f54997c82",
        "sources.py": "966197f7efd25d6f17a92b552331002b8d4e642a1251b2b74dd253d30621f4a7",
        "translation.py": "a19851015b443e13f62f578b24e34591eab3add2e78519295294ddf0bbd3ba1b",
        "translator.py": "cc83a02f40ed4cbe125b7b8f56408600490a18fcc133fe670a71628e2f17757a",
    },
}


class Refused(Exception):
    """Stage 2 cannot proceed without guessing; nothing is published."""


def require(ok, message):
    if not ok:
        raise Refused(message)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def canonical(obj):
    def check(x):
        if isinstance(x, float):
            raise Refused("floats are not allowed in a choice record")
        if isinstance(x, dict):
            for k, v in x.items():
                require(isinstance(k, str), "non-string key")
                check(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                check(v)
    check(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def jline(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii") + b"\n"


class HashingReader:
    """A raw file reader that hashes every byte it returns (so a gzip stream is hashed as it is decompressed)."""

    def __init__(self, fh):
        self.fh, self.h, self.n = fh, hashlib.sha256(), 0

    def read(self, n=-1):
        b = self.fh.read(n)
        self.h.update(b)
        self.n += len(b)
        return b

    def drain(self):
        for b in iter(lambda: self.fh.read(1 << 22), b""):
            self.h.update(b)
            self.n += len(b)


class GzOut:
    """Exclusive-create gzip writer (mtime 0, level 6) that hashes the decompressed bytes."""

    def __init__(self, path):
        self.path = path
        self.raw = open(path, "xb")
        self.gz = gzip.GzipFile(filename="", mode="wb", fileobj=self.raw, compresslevel=6, mtime=0)
        self.h, self.n, self.lines = hashlib.sha256(), 0, 0

    def write(self, b):
        self.gz.write(b)
        self.h.update(b)
        self.n += len(b)
        self.lines += 1

    def close(self):
        self.gz.close()
        self.raw.close()
        return {"file": os.path.basename(self.path), "lines": self.lines, "decompressed_bytes": self.n,
                "decompressed_sha256": self.h.hexdigest(), "gz_bytes": os.path.getsize(self.path),
                "gz_sha256": sha_file(self.path)}


def load_modules(cfg):
    """Import the binding authority and A4 adjudication only after every module file equals its pin."""
    pkg = cfg["paths"]["aj_package_dir"]
    mods = cfg["pins"]["aj_modules"]
    got = {}
    for name, want in mods.items():
        got[name] = sha_file(os.path.join(pkg, "gvc_stage2b_aj", name))
        require(got[name] == want, f"aj module {name} is not the pinned bytes ({got[name]})")
    listed = sorted(f for f in os.listdir(os.path.join(pkg, "gvc_stage2b_aj")) if f.endswith(".py"))
    require(listed == sorted(mods), f"aj package members differ from the pins: {listed}")
    adj = cfg["paths"]["adjudication"]
    require(sha_file(adj) == cfg["pins"]["adjudication"], "adjudication.py is not the pinned bytes")
    sys.path.insert(0, pkg)
    sys.path.insert(0, os.path.dirname(adj))
    m = {k: importlib.import_module(f"gvc_stage2b_aj.{k}") for k in ("policy4", "context", "sources", "build4")}
    m["adjudication"] = importlib.import_module(os.path.splitext(os.path.basename(adj))[0])
    for k, mod in m.items():
        origin = os.path.realpath(mod.__file__)
        require(origin.startswith(os.path.realpath(pkg)) or origin == os.path.realpath(adj), f"{k} imported from {origin}")
    return m, got


# ----------------------------------------------------------------------------------------------------------- phase A
def phase_a(cfg):
    paths, pins = cfg["paths"], cfg["pins"]
    hp, hl = hashlib.sha256(), hashlib.sha256()
    obs = []
    per_split = Counter()
    with open(paths["choice_plan"], "rb") as fp, open(paths["choice_ledger"], "rb") as fl:
        for i, (pl, ll) in enumerate(zip(fp, fl)):
            hp.update(pl)
            hl.update(ll)
            p = json.loads(pl)
            q = json.loads(ll)
            require(set(p) == {"annotation_sha256", "candidates", "policy", "raw", "state", "choice_digest"}, "plan schema")
            require(set(q) == {"choice_digest", "observation_id", "ordinal0", "plan_line", "split", "state"}, "ledger schema")
            require(q["plan_line"] == i and q["state"] == p["state"] and q["choice_digest"] == p["choice_digest"],
                    f"ledger line {i} does not join its plan line")
            body = {k: p[k] for k in ("annotation_sha256", "candidates", "policy", "raw", "state")}
            require(hashlib.sha256(DOMAIN + canonical(body)).hexdigest() == p["choice_digest"], f"choice digest line {i}")
            require(p["annotation_sha256"] == V50 and p["policy"] == POLICY, "plan edition")
            split = q["split"]
            require(split in SPLITS and q["ordinal0"] == per_split[split], f"ordinal order line {i}")
            per_split[split] += 1
            assembly, chrom, pos, ref, alt = p["raw"]
            require(assembly == "GRCh38", "assembly must be the constant GRCh38")
            state = p["state"]
            require(state in PRE_STATES or state == "chosen_target", f"unknown plan state {state}")
            if state not in NOT_SNV:
                require(chrom in COHORT_TO_AM and ref in BASES and alt in BASES and ref != alt
                        and type(pos) is int and pos >= 1, f"SNV-eligible line {i} outside the measured spellings")
            target = None
            if state == "chosen_target":
                require(len(p["candidates"]) == 1, "a chosen target has exactly one candidate")
                target = tuple(p["candidates"][0])
            elif state == "ambiguous_mane_cds":
                require(len(p["candidates"]) >= 2, "ambiguity needs two or more candidates")
            else:
                require(p["candidates"] == [], f"{state} carries candidates")
            obs.append((split, q["ordinal0"], q["observation_id"], chrom, pos, ref, alt, state, target, p["choice_digest"]))
        require(fp.read(1) == b"" and fl.read(1) == b"", "plan and ledger differ in length")
    require(hp.hexdigest() == pins["choice_plan"], "choice plan is not the pinned bytes")
    require(hl.hexdigest() == pins["choice_ledger"], "choice ledger is not the pinned bytes")
    require(dict(per_split) == pins["observations"], f"population {dict(per_split)}")
    # the observation manifest joins row by row (identity and raw allele)
    hm = hashlib.sha256()
    last = -1
    with open(paths["observation_manifest"], "rb") as fm:
        for i, ml in enumerate(fm):
            hm.update(ml)
            r = json.loads(ml)
            o = obs[i]
            require((r["split"], r["ordinal0"], r["observation_id"], r["chrom"], r["pos"], r["ref"], r["alt"]) == o[:7],
                    f"manifest line {i} does not join")
            last = i
        require(last + 1 == len(obs), "manifest length")
    require(hm.hexdigest() == pins["observation_manifest"], "observation manifest is not the pinned bytes")
    return obs


# ----------------------------------------------------------------------------------------------------------- phase B
def phase_b(cfg, obs):
    paths, pins = cfg["paths"], cfg["pins"]
    require(sha_file(paths["positions"]) == pins["positions"], "positions file is not the pinned bytes")
    gdir = paths["genome_bases_dir"]
    receipts = sorted(f for f in os.listdir(gdir) if f.startswith("receipt_") and f.endswith(".json"))
    require(receipts, "no genome receipts")
    bases, facts = {}, {}
    for f in receipts:
        with open(os.path.join(gdir, f), encoding="ascii") as fh:
            r = json.load(fh)
        require(r["schema"] == "gvc.as.genome-bases-receipt/1" and r["script_sha256"] == pins["genome_bases_script"],
                f"{f}: producer")
        require(r["positions_sha256"] == pins["positions"] and r["fai_sha256"] == pins["fai"], f"{f}: inputs")
        require(r["fasta_stat_start"] == r["fasta_stat_end"], f"{f}: FASTA changed during the run")
        for c in r["contigs"]:
            name = c["contig"]
            require(name not in bases, f"contig {name} in two receipts")
            with open(os.path.join(gdir, c["output"]), "rb") as fh:
                b = fh.read()
            require(hashlib.sha256(b).hexdigest() == c["output_sha256"], f"bases_{name} is not the receipted bytes")
            lines = b.decode("ascii").split("\n")
            require(lines[0] == "pos\tbase" and lines[-1] == "", f"bases_{name} framing")
            d = {}
            for ln in lines[1:-1]:
                p, base = ln.split("\t")
                d[int(p)] = base
            require(len(d) == c["positions"], f"bases_{name} count")
            bases[name] = d
            facts[name] = {k: c[k] for k in ("fai", "header_line", "followed_by", "other_symbols", "beyond_end", "base_census")}
    hashes, ignored = [], []
    for f in sorted(os.listdir(gdir)):
        if f.startswith("hash_") and f.endswith(".json"):
            with open(os.path.join(gdir, f), encoding="ascii") as fh:
                h = json.load(fh)
            if h["script_sha256"] == pins["genome_bases_script"]:
                require(h["fasta_sha256"] == pins["fasta"] and h["fai_sha256"] == pins["fai"], f"{f}: genome digest")
                hashes.append({"file": f, "utc_end": h["utc_end"], "fasta_stat": h["fasta_stat_start"]})
            else:                                        # another producer version: recorded, not used
                ignored.append({"file": f, "script_sha256": h["script_sha256"], "fasta_sha256": h["fasta_sha256"]})
    require(len(hashes) >= 2, "the FASTA must be hashed before and after the base extraction by the pinned script")
    stats = {json.dumps(h["fasta_stat"], sort_keys=True) for h in hashes}
    with open(os.path.join(gdir, receipts[0]), encoding="ascii") as fh:
        stats.add(json.dumps(json.load(fh)["fasta_stat_start"], sort_keys=True))
    require(len(stats) == 1, "FASTA size or modification time differs between the hash runs and the extraction")
    # every SNV-eligible observation has exactly one base
    for o in obs:
        if o[7] not in NOT_SNV:
            require(o[4] in bases.get(COHORT_TO_FASTA[o[3]], {}), f"no genome base for {o[2]}")
    return bases, {"contigs": facts, "hash_runs": hashes, "ignored_hash_runs": ignored, "receipts": receipts}


# ----------------------------------------------------------------------------------------------------------- phase C
def phase_c(cfg, obs, M):
    pins = cfg["pins"]
    keys = set()
    for o in obs:
        if o[7] not in NOT_SNV:
            keys.add(b"\t".join((COHORT_TO_AM[o[3]].encode(), str(o[4]).encode(), o[5].encode(), o[6].encode())))
    AMRow = M["context"].AMRow
    Refusal = M["policy4"].Refusal
    rows = defaultdict(list)          # key -> [(ordinal, fields8 | None, parse_refusal | None)]
    chrom_census = Counter()
    n = 0
    header_lines = []
    with open(cfg["paths"]["alphamissense"], "rb") as raw:
        hr = HashingReader(raw)
        with gzip.GzipFile(fileobj=hr, mode="rb") as gz:
            line = gz.readline()
            while line.startswith(b"#"):
                header_lines.append(line)
                line = gz.readline()
            require(header_lines and header_lines[-1] == AM_HEADER, "AM column header differs")
            while line:
                require(line.endswith(b"\n") and line.count(b"\t") == 9 and not line.startswith(b"#"),
                        f"AM data row {n} framing")
                t1 = line.index(b"\t")
                t2 = line.index(b"\t", t1 + 1)
                t3 = line.index(b"\t", t2 + 1)
                t4 = line.index(b"\t", t3 + 1)
                chrom_census[line[:t1]] += 1
                if line[:t4] in keys:
                    f = line.split(b"\t", 8)          # f[8] = columns 9-10, never decoded or parsed
                    fields = [x.decode("ascii") for x in f[:8]]
                    try:
                        AMRow.parse("canonical", fields, release_sha256=pins["alphamissense"], ordinal=n)
                        rows[line[:t4]].append((n, fields, None))
                    except Refusal as exc:
                        rows[line[:t4]].append((n, fields, str(exc)))
                n += 1
                line = gz.readline()
        hr.drain()
    require(hr.h.hexdigest() == pins["alphamissense"], f"AM product is not the pinned bytes ({hr.h.hexdigest()})")
    require(n == pins["am_data_rows"], f"AM physical data rows {n}")
    census = {"data_rows": n, "header_lines": len(header_lines), "compressed_bytes": hr.n,
              "chrom_spellings": {k.decode("ascii"): v for k, v in sorted(chrom_census.items())},
              "cohort_keys": len(keys), "cohort_keys_with_rows": len(rows),
              "rows_at_cohort_keys": sum(len(v) for v in rows.values()),
              "row_parse_refusals": sum(1 for v in rows.values() for r in v if r[2] is not None)}
    require("MT" not in census["chrom_spellings"] and "M" not in census["chrom_spellings"],
            "the publisher spells a mitochondrial contig other than chrM; the historical rule would need re-derivation")
    return rows, census


# ----------------------------------------------------------------------------------------------------------- phase D
def phase_d(cfg):
    path = cfg["paths"]["crosswalk"]
    require(sha_file(path) == cfg["pins"]["crosswalk"], "crosswalk is not the pinned bytes")
    p2 = {}
    rev = defaultdict(list)
    with open(path, encoding="ascii", newline="") as fh:
        head = fh.readline()
        require(head == "file\tpublisher_transcript\tgencode50_transcript\tstate\tannotation_quality\treasons\n",
                "crosswalk header")
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            require(len(f) == 6, "crosswalk arity")
            if f[0] != "canonical":
                require(f[0] == "isoform", "crosswalk product")
                continue
            require(f[1] not in p2 and f[3] in CROSSWALK_STATES, f"crosswalk row {f[1]}")
            p2[f[1]] = (None if f[2] == "-" else f[2], f[3], f[4])
            if f[2] != "-":
                rev[f[2]].append(f[1])
    return p2, rev


# ----------------------------------------------------------------------------------------------------------- phase E
class Binder:
    """Seals one v32 publisher product per transcript (once) and binds rows through SealedProduct.bind."""

    def __init__(self, cfg, M, needed):
        paths, pins = cfg["paths"], cfg["pins"]
        for k in ("v32_gtf", "v32_pc_transcripts", "v32_translations", "canonical_segments", "canonical_witness_json",
                  "canonical_witness_rows"):
            require(sha_file(paths[k]) == pins[k], f"{k} is not the pinned bytes")
        S, P, C, B = M["sources"], M["policy4"], M["context"], M["build4"]
        self.M = M
        self.gtf = S.read_gtf(paths["v32_gtf"])
        self.fasta = S.read_pc_transcripts(paths["v32_pc_transcripts"], set(needed))
        self.transl = S.read_translations(paths["v32_translations"])
        with open(paths["canonical_witness_json"], encoding="ascii") as fh:
            manifest = json.load(fh)
        with open(paths["canonical_witness_rows"], "rb") as fh:
            wrows = fh.read()
        self.witness = P.GenomeWitness(manifest, wrows, genome_sha256=pins["fasta"],
                                       segments_tsv_sha256=pins["canonical_segments"])
        self.products, self.seal_refusals, self.sense_rules = {}, {}, Counter()

    def product(self, tx):
        if tx in self.products:
            return self.products[tx], None
        if tx in self.seal_refusals:
            return None, self.seal_refusals[tx]
        P, C, S, B = self.M["policy4"], self.M["context"], self.M["sources"], self.M["build4"]
        try:
            t = self.gtf.get(tx)
            if t is None or tx.endswith("_PAR_Y"):
                raise P.Refusal("no v32 transcript model")
            m = B.model("v32", tx, t, self.fasta, self.transl, self.sense_rules)
            if m is None:
                raise P.Refusal("v32 transcript has no CDS")
            sense, rule = S.sense_from_fasta(self.fasta.get(tx), t, m.coding_length)
            peptide = self.transl.get(tx)
            if sense is None or peptide is None:
                raise P.Refusal(f"sequence unavailable ({rule}; peptide {'present' if peptide else 'absent'})")
            sp = C.SealedProduct.seal(m, sense, peptide, self.witness, product="canonical")
        except P.Refusal as exc:
            self.seal_refusals[tx] = str(exc)
            return None, str(exc)
        self.products[tx] = sp
        return sp, None

    def bind(self, fields, ordinal, release):
        C = self.M["context"]
        row = C.AMRow.parse("canonical", fields, release_sha256=release, ordinal=ordinal)
        sp, why = self.product(row.transcript_id)
        if sp is None:
            return None, "seal:" + why
        b = sp.bind(row)
        if type(b) is not C.RowBinding or not b.names(row):
            raise Refused("internal: a receipt does not name its row")
        return b, None


def row_id(release, ordinal):
    return f"{release}:{ordinal + 1}"


def selected_cell(arm, o, base, reach_rows, p2, rev, binder, release):
    """One selected-arm decision in the F0 precedence. Returns (state, physical_row, reason, detail)."""
    split, ordinal0, oid, chrom, pos, ref, alt, state, target, digest = o
    if state != "chosen_target":
        return state, None, state, {}
    if base not in BASES:
        return "reference_missing", None, "reference_missing", {"genome_base": base}
    if base != ref:
        return "reference_mismatch", None, "reference_mismatch", {"genome_base": base}
    if arm == "01" and chrom == "MT":
        return "unreachable", None, "unreachable", {}
    t50 = target[1]
    hits = [r for r in reach_rows if p2.get(r[1][6], (None,))[0] == t50]
    detail = {"publisher_transcripts": sorted(rev.get(t50, [])), "target_rows": [row_id(release, r[0]) for r in hits]}
    if not hits:
        return "no_source_row", None, "no_source_row", detail
    if len(hits) > 1:
        return "ambiguous_source_rows", None, "ambiguous_source_rows", detail
    ordinal, fields, refusal = hits[0]
    ptx = fields[6]
    _, xstate, quality = p2[ptx]
    detail.update({"crosswalk_state": xstate, "annotation_quality": quality, "protein_variant": fields[7]})
    if xstate == "AM_COUNTERPART_NONCODING":
        raise Refused(f"{oid}: a non-coding counterpart cannot be a MANE Select CDS target")
    if xstate not in ADMITTED:
        return "binding_refused", None, "crosswalk:" + xstate, detail
    if refusal is not None:
        return "binding_refused", None, "row:" + refusal, detail
    b, why = binder.bind(fields, ordinal, release)
    if b is None:
        return "binding_refused", None, why, detail
    c = b.consequence
    detail.update({"bind_status": b.status.value, "delta": b.delta, "model": [b.model_release, b.model_transcript,
                                                                               b.model_protein_sha256],
                   "consequence": None if c is None else {"residue": c.residue, "ref_aa": c.ref_aa, "alt_aa": c.alt_aa,
                                                          "codon": [c.ref_codon, c.alt_codon],
                                                          "codon_genomic_positions": list(c.codon_genomic_positions)}})
    if b.status.value != "BOUND":
        return "binding_refused", None, "bind:" + b.status.value, detail
    return "bound", row_id(release, ordinal), "bound", detail


def witness_for(reason):
    w = {"locus_census_complete": True, "reachability_check_complete": True, "source_search_complete": True,
         "reference_check_complete": True}
    if reason in CONTRADICTION:
        w["contradiction_demonstrated"] = CONTRADICTION[reason]
    elif reason.startswith(REFUSAL_PREFIX_UNRESOLVED):
        w["contradiction_demonstrated"] = False
    return w


def run(cfg, out_parent):
    t0 = time.time()
    phases = {}
    start = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    final = os.path.join(out_parent, f"stage2_{start}")
    out = final + ".partial"                             # renamed to `final` only after every phase succeeded
    require(not os.path.exists(final), "output directory exists")
    os.makedirs(out)                                     # refuses an existing directory
    M, module_pins = load_modules(cfg)
    t = time.time()
    for k in PINNED_FILES:                               # every input equals its pin before any byte of it is parsed
        got = sha_file(cfg["paths"][k])
        require(got == cfg["pins"][k], f"{k} is not the pinned bytes ({got})")
    phases["0_input_pins"] = round(time.time() - t, 3)
    release = cfg["pins"]["alphamissense"]
    t = time.time(); obs = phase_a(cfg); phases["A_plan_ledger_manifest"] = round(time.time() - t, 3)
    t = time.time(); bases, genome = phase_b(cfg, obs); phases["B_genome"] = round(time.time() - t, 3)
    t = time.time(); rows, am_census = phase_c(cfg, obs, M); phases["C_am_extract"] = round(time.time() - t, 3)
    t = time.time(); p2, rev = phase_d(cfg); phases["D_crosswalk"] = round(time.time() - t, 3)
    for v in rows.values():
        for r in v:
            require(r[1][6] in p2, f"AM row transcript {r[1][6]} is not in the canonical crosswalk")
    t = time.time()
    needed = {r[1][6] for v in rows.values() for r in v}
    binder = Binder(cfg, M, needed)
    phases["E0_binder_inputs"] = round(time.time() - t, 3)
    t = time.time()
    streams = {k: GzOut(os.path.join(out, f"{k}.jsonl.gz")) for k in
               ("population_prescore", "arm_00_prescore", "arm_10_prescore", "arm_01_prescore", "arm_11_prescore",
                "candidates", "evidence", "adjudication")}
    census = {s: Counter() for s in SPLITS}
    ref_census = Counter()
    reasons = Counter()
    adj = M["adjudication"]
    decisions = {"01": [], "11": []}
    expected = set()
    bound_rows = set()
    for o in obs:
        split, ordinal0, oid, chrom, pos, ref, alt, state, target, digest = o
        ident = {"split": split, "ordinal0": ordinal0, "observation_id": oid}
        streams["population_prescore"].write(jline({**ident, "raw_chrom": chrom, "stored": None, "choice_digest": digest}))
        snv = state not in NOT_SNV
        allrows = rows.get(b"\t".join((COHORT_TO_AM[chrom].encode(), str(pos).encode(), ref.encode(), alt.encode())),
                           []) if snv else []
        literal = chrom == "MT"
        rows00 = [r for r in allrows if (r[1][0] == "MT") == literal]
        rows10 = allrows
        base = bases[COHORT_TO_FASTA[chrom]][pos] if snv else None
        if snv:
            ref_census[f"{state}|{'match' if base == ref else 'missing' if base not in BASES else 'mismatch'}"] += 1
        cells = {}
        for arm, rr in (("00", rows00), ("10", rows10)):
            st = "observed_max" if rr else "default"
            cells[arm] = (st, None, st, {})
            streams[f"arm_{arm}_prescore"].write(jline({**ident, "state": st, "bits": None, "physical_row": None,
                                                        "choice_digest": None}))
        if rows10:
            streams["candidates"].write(jline({**ident, "rows_00": [row_id(release, r[0]) for r in rows00],
                                               "rows_10": [row_id(release, r[0]) for r in rows10]}))
        for arm, rr in (("01", rows00), ("11", rows10)):
            cells[arm] = selected_cell(arm, o, base, rr, p2, rev, binder, release)
            st, prow, reason, _ = cells[arm]
            require(st in PRECEDENCE, f"state {st} outside the frozen precedence")
            if prow is not None:
                bound_rows.add(prow)
            streams[f"arm_{arm}_prescore"].write(jline({**ident, "state": st, "bits": None, "physical_row": prow,
                                                        "choice_digest": digest}))
        # revision 4 invariants that are decidable before values
        if not literal:
            require(cells["00"][0] == cells["10"][0] and cells["01"][:2] == cells["11"][:2], f"{oid}: alias spillover")
        else:
            require(cells["00"][0] == "default" and cells["01"][0] in ("no_mane_cds_on_contig", "outside_snv",
                                                                       "assembly_out_of_scope")
                    and cells["11"][0] in ("no_mane_cds_on_contig", "outside_snv", "assembly_out_of_scope"),
                    f"{oid}: literal MT exceeds its zero support ceiling")
        for a, b in (("00", "01"), ("10", "11")):
            if cells[b][0] == "bound":
                require(cells[a][0] == "observed_max", f"{oid}: bound without a reachable historical row")
        for arm in ARMS_ALL:
            census[split][f"{arm}.{cells[arm][0]}"] += 1
        for arm in ("01", "11"):
            reasons[f"{arm}|{cells[arm][0]}|{cells[arm][2]}"] += 1
        if state == "chosen_target":
            streams["evidence"].write(jline({**ident, "evidence_id": f"stage2:{split}:{ordinal0}", "target": list(target),
                                             "genome_base": base, "rows_at_allele": len(allrows),
                                             "transcripts_at_allele": sorted({r[1][6] for r in allrows}),
                                             "reachable": {"01": not literal, "11": True},
                                             "cells": {arm: {"state": cells[arm][0], "physical_row": cells[arm][1],
                                                             "reason": cells[arm][2], "detail": cells[arm][3]}
                                                       for arm in ("01", "11")}}))
        if cells["00"][0] == "observed_max" and not literal:
            key = (split, oid)
            expected.add(key)
            for arm in ("01", "11"):
                st, prow, reason, _ = cells[arm]
                d = adj.classify(key, st, f"stage2:{split}:{ordinal0}", prow, witness_for(reason))
                if st == "binding_refused":
                    require(reason in CONTRADICTION or reason.startswith(REFUSAL_PREFIX_UNRESOLVED),
                            f"binding refusal reason {reason} has no declared witness")
                decisions[arm].append(d)
                if arm == "01":
                    streams["adjudication"].write(jline({**ident, "evidence_id": d.evidence_id, "disposition": d.disposition,
                                                         "reason": reason, "physical_row": d.physical_row_id,
                                                         "witness": witness_for(reason)}))
    extracted = {row_id(release, r[0]) for v in rows.values() for r in v}
    require(bound_rows <= extracted, "a bound row is not a row of the verified extract")
    retention = {arm: adj.retention_report(expected, decisions[arm], physical_rows=extracted) for arm in ("01", "11")}
    require(retention["01"] == retention["11"], "arm 11 (the redundant implementation check) differs from arm 01")
    phases["E_arms"] = round(time.time() - t, 3)
    t = time.time()
    ex = GzOut(os.path.join(out, "am_extract.tsv.gz"))
    ex.write(b"ordinal\tCHROM\tPOS\tREF\tALT\tgenome\tuniprot_id\ttranscript_id\tprotein_variant\tparse_refusal\n")
    for r in sorted((r for v in rows.values() for r in v), key=lambda r: r[0]):
        ex.write(("\t".join([str(r[0]), *r[1], r[2] or "-"]) + "\n").encode("ascii"))
    outputs = {k: s.close() for k, s in streams.items()}
    outputs["am_extract"] = ex.close()
    phases["F_write"] = round(time.time() - t, 3)
    censuses = {"schema": "gvc.shadow.stage2-censuses/1", "author": "Monzia Moodie",
                "states_by_split": {s: dict(sorted(c.items())) for s, c in census.items()},
                "selected_reasons": dict(sorted(reasons.items())), "reference": dict(sorted(ref_census.items())),
                "am": am_census, "genome": genome,
                "binder": {"products_sealed": len(binder.products), "seal_refusals": len(binder.seal_refusals),
                           "seal_refusal_reasons": dict(Counter(binder.seal_refusals.values())),
                           "sense_rules": dict(sorted(binder.sense_rules.items())),
                           "witness_rows_used": len(binder.witness.used)},
                "adjudication_a4": retention["01"], "historically_supported_nuclear": len(expected)}
    cpath = os.path.join(out, "censuses.json")
    with open(cpath, "x", encoding="ascii") as fh:
        fh.write(json.dumps(censuses, indent=1, sort_keys=True) + "\n")
    receipt = {"schema": SCHEMA, "study": STUDY, "author": "Monzia Moodie",
               "f0_manifest_sha256": cfg["f0_manifest_sha256"], "f0_tsr_sha256": cfg["f0_tsr_sha256"],
               "stage1_receipt_sha256": cfg["stage1_receipt_sha256"],
               "run_start_utc": start, "run_end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "phases_seconds": phases, "total_seconds": round(time.time() - t0, 3),
               "producer": {"python": platform.python_version(), "platform": platform.platform(),
                            "script_sha256": sha_file(os.path.abspath(__file__))},
               "config": cfg, "production_pins": cfg["pins"] == PRODUCTION_PINS, "aj_modules_measured": module_pins,
               "state_precedence": PRECEDENCE, "admitted_crosswalk_states": list(ADMITTED),
               "contradiction_witness_rule": CONTRADICTION, "unresolved_refusal_prefixes": list(REFUSAL_PREFIX_UNRESOLVED),
               "physical_row_convention": "<AM product SHA-256>:<custody ordinal + 1>; custody ordinal = 0-based index among "
                                          "the product's non-'#' lines",
               "historical_rule": "00: rows at the allele whose publisher CHROM is literally 'MT' exactly when the cohort chrom "
                                  "is literally 'MT' (publisher spells chrM, so literal-MT cohort alleles reach none); 10: all rows "
                                  "at the allele; value = maximum over float32-rounded publisher scores, else 0.5 (score pass)",
               "score_bearing_reads": {"run15_metadata_columns_opened": [], "am_columns_9_10_decoded": False},
               "outputs": outputs, "censuses_sha256": sha_file(cpath)}
    with open(os.path.join(out, "stage2_receipt.json"), "x", encoding="ascii") as fh:
        fh.write(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    os.rename(out, final)
    return final, receipt, censuses


ARMS_ALL = ("00", "10", "01", "11")
PINNED_FILES = ("choice_plan", "choice_ledger", "observation_manifest", "positions", "alphamissense", "crosswalk", "v32_gtf",
                "v32_pc_transcripts", "v32_translations", "canonical_segments", "canonical_witness_json",
                "canonical_witness_rows")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as fh:
        config = json.load(fh)
    try:
        out_dir, rec, cen = run(config, sys.argv[2])
    except Refused as exc:
        raise SystemExit(f"REFUSED: {exc}")
    print(json.dumps({"out": out_dir, "total_seconds": rec["total_seconds"], "phases": rec["phases_seconds"],
                      "production_pins": rec["production_pins"]}, indent=1))
