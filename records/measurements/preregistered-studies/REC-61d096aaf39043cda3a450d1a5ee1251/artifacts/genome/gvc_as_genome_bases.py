"""Score-free GRCh38 reference bases at the cohort's SNV positions (study GVC-SHADOW-RUN15-0606, Stage 2; delivery as).
Author: Monzia Moodie.

Reads the pinned Ensembl GRCh38 primary-assembly FASTA through its .fai index, but VERIFIES every index entry it uses against
the FASTA bytes themselves: the header line that precedes the offset names the contig, every full line is exactly line_bases
bases plus one newline, the last line is followed by a newline and then by '>' or end of file, and the base count equals the
indexed length. For each requested position it writes the byte found (or '-' when the position lies beyond the contig end).
No interpretation is made here: the reference states (reference_missing / reference_mismatch) are decided downstream.

Usage:
  python3 -I gvc_as_genome_bases.py bases FASTA FAI POSITIONS OUT_DIR CONTIG[,CONTIG...]
  python3 -I gvc_as_genome_bases.py hash FASTA FAI OUT_JSON
Every output is created exclusively (an existing file is a refusal)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time

ALLOWED = [str(i) for i in range(1, 23)] + ["X", "Y", "MT"]


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def stat(path):
    s = os.stat(path)
    return {"bytes": s.st_size, "mtime_ns": s.st_mtime_ns}


def read_fai(path):
    """Returns (index, line_ending). The ending must be one style throughout: LF or CRLF (measured: the owner's .fai is CRLF)."""
    out, endings = {}, set()
    with open(path, "rb") as fh:
        for raw in fh:
            if raw.endswith(b"\r\n"):
                endings.add("CRLF")
                raw = raw[:-2]
            elif raw.endswith(b"\n"):
                endings.add("LF")
                raw = raw[:-1]
            else:
                raise SystemExit("REFUSED: .fai line without a line end")
            if len(endings) != 1 or b"\r" in raw:
                raise SystemExit("REFUSED: mixed or stray carriage returns in the .fai")
            f = raw.split(b"\t")
            if len(f) != 5:
                raise SystemExit(f"REFUSED: .fai line with {len(f)} fields")
            name = f[0].decode("ascii")
            vals = [int(x) for x in f[1:]]
            if any(str(v).encode() != x for v, x in zip(vals, f[1:])) or name in out:
                raise SystemExit(f"REFUSED: non-canonical or duplicate .fai entry {name}")
            out[name] = tuple(vals)
    if not out:
        raise SystemExit("REFUSED: empty .fai")
    return out, endings.pop()


def write_x(path, text):
    with open(path, "x", encoding="ascii", newline="\n") as fh:
        fh.write(text)


def bases(fasta, fai, positions, out_dir, contigs):
    t0 = time.time()
    me = sha_file(__file__)
    s0 = stat(fasta)
    index, fai_ending = read_fai(fai)
    wanted = contigs.split(",")
    if not wanted or any(c not in ALLOWED for c in wanted) or len(set(wanted)) != len(wanted):
        raise SystemExit("REFUSED: contigs must be distinct names from 1-22, X, Y, MT")
    need = {c: [] for c in wanted}
    with open(positions, "rb") as fh:
        pos_sha = hashlib.sha256()
        header = fh.readline()
        pos_sha.update(header)
        if header != b"contig\tpos\n":
            raise SystemExit("REFUSED: positions header")
        prev = {}
        for raw in fh:
            pos_sha.update(raw)
            c, p = raw.rstrip(b"\n").split(b"\t")
            c = c.decode("ascii")
            p_int = int(p)
            if str(p_int).encode() != p or p_int < 1 or c not in ALLOWED:
                raise SystemExit(f"REFUSED: position line {raw[:60]!r}")
            if c in prev and not prev[c] < p_int:
                raise SystemExit(f"REFUSED: positions for {c} not strictly increasing")
            prev[c] = p_int
            if c in need:
                need[c].append(p_int)
    os.makedirs(out_dir, exist_ok=True)
    receipts = []
    with open(fasta, "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        for c in wanted:
            tc = time.time()
            if c not in index:
                raise SystemExit(f"REFUSED: {c} not in the .fai")
            length, offset, lb, lw = index[c]
            if lw != lb + 1 or lb < 1 or length < 1:
                raise SystemExit(f"REFUSED: {c} line layout {lb}/{lw}")
            back = min(offset, 4096)
            fh.seek(offset - back)
            pre = fh.read(back)
            if not pre.endswith(b"\n"):
                raise SystemExit(f"REFUSED: {c} offset does not follow a line end")
            head_line = pre[:-1].rsplit(b"\n", 1)[-1]
            if not head_line.startswith(b">") or head_line[1:].split()[0].decode("ascii") != c:
                raise SystemExit(f"REFUSED: the header before {c}'s offset is {head_line[:80]!r}")
            full, rem = divmod(length, lb)
            nbytes = full * lw + (rem + 1 if rem else 0)
            fh.seek(offset)
            data = fh.read(nbytes)
            if len(data) != nbytes:
                raise SystemExit(f"REFUSED: {c} truncated")
            after = fh.read(1)
            if after not in (b">", b""):
                raise SystemExit(f"REFUSED: {c} is not followed by a header or end of file ({after!r})")
            nl_expected = full + (1 if rem else 0)
            if data.count(b"\n") != nl_expected or data[lb::lw].count(b"\n") != full or not data.endswith(b"\n"):
                raise SystemExit(f"REFUSED: {c} line structure differs from the index")
            alphabet = {chr(b): data.count(bytes([b])) for b in b"ACGTNacgtn"}
            other = length - sum(alphabet.values())
            out_lines = ["pos\tbase\n"]
            beyond = 0
            census = {}
            for p in need[c]:
                if p > length:
                    b = "-"
                    beyond += 1
                else:
                    i = (p - 1) // lb * lw + (p - 1) % lb
                    b = chr(data[i])
                census[b] = census.get(b, 0) + 1
                out_lines.append(f"{p}\t{b}\n")
            text = "".join(out_lines)
            path = os.path.join(out_dir, f"bases_{c}.tsv")
            write_x(path, text)
            receipts.append({"contig": c, "fai": {"length": length, "offset": offset, "line_bases": lb, "line_width": lw},
                             "header_line": head_line.decode("ascii"), "bytes_read": nbytes, "followed_by": after.decode("ascii") or "EOF",
                             "alphabet_counts": alphabet, "other_symbols": other, "positions": len(need[c]),
                             "beyond_end": beyond, "base_census": dict(sorted(census.items())),
                             "output": os.path.basename(path), "output_sha256": hashlib.sha256(text.encode("ascii")).hexdigest(),
                             "seconds": round(time.time() - tc, 3)})
            del data
    s1 = stat(fasta)
    if s0 != s1 or size != s0["bytes"]:
        raise SystemExit("REFUSED: the FASTA changed while it was read")
    doc = {"schema": "gvc.as.genome-bases-receipt/1", "author": "Monzia Moodie", "script_sha256": me,
           "python": platform.python_version(), "platform": platform.platform(), "fasta": os.path.basename(fasta),
           "fasta_stat_start": s0, "fasta_stat_end": s1, "fai_sha256": sha_file(fai), "fai_line_ending": fai_ending, "positions_sha256": pos_sha.hexdigest(),
           "contigs": receipts, "seconds": round(time.time() - t0, 3),
           "utc_end": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rpath = os.path.join(out_dir, "receipt_" + "_".join(wanted) + ".json")
    write_x(rpath, json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"receipt": rpath, "seconds": doc["seconds"],
                      "contigs": {r["contig"]: [r["positions"], r["beyond_end"], r["base_census"], r["seconds"]] for r in receipts}}))


def hash_run(fasta, fai, out_json):
    t0 = time.time()
    s0 = stat(fasta)
    doc = {"schema": "gvc.as.genome-hash-receipt/1", "author": "Monzia Moodie", "script_sha256": sha_file(__file__),
           "fasta": os.path.basename(fasta), "fasta_stat_start": s0, "fasta_sha256": sha_file(fasta),
           "fai_sha256": sha_file(fai), "fai_stat": stat(fai)}
    doc["fasta_stat_end"] = stat(fasta)
    if doc["fasta_stat_end"] != s0:
        raise SystemExit("REFUSED: the FASTA changed while it was hashed")
    doc["seconds"] = round(time.time() - t0, 3)
    doc["utc_end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_x(out_json, json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps(doc))


if __name__ == "__main__":
    if len(sys.argv) == 7 and sys.argv[1] == "bases":
        bases(*sys.argv[2:])
    elif len(sys.argv) == 5 and sys.argv[1] == "hash":
        hash_run(*sys.argv[2:])
    else:
        raise SystemExit(__doc__)
