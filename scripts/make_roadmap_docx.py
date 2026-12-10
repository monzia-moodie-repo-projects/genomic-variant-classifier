#!/usr/bin/env python3
"""
scripts/make_roadmap_docx.py
============================
An ON-DEMAND Word export of docs/ROADMAP.md, written OUTSIDE the repository, with its provenance beside it.

docs/ROADMAP.md is the only authoritative roadmap. The tracked docs/ROADMAP.docx was retired on 2026-12-09 (set cr; owner
ruling 8be995f2, CQ-04): it still rendered version 2 of 2026-06-09 while the Markdown had reached version 26
(ROADMAP-DOCX-STALE-1), although this script's earlier docstring promised that "the two never drift". The retirement covers the
generation contract too, so this script can no longer recreate a tracked copy:

    * the output path is REQUIRED (no default) and must lie OUTSIDE the repository;
    * the qualified renderer is pandoc (GitHub-flavoured Markdown reader). Without pandoc, or when pandoc fails, the export is
      REFUSED -- the script never switches renderers by itself;
    * --convenience-fallback asks explicitly for the python-docx rendering, whose fidelity is NOT established; the provenance
      says so, and a table row whose cell count differs from its header is refused rather than truncated;
    * a provenance record <output>.provenance.json is written beside the export: the source path, its SHA-256 and byte count,
      the repository commit and whether the source equals that commit's blob, the renderer and its version, the fidelity, the
      output's SHA-256 and byte count, and the time (UTC, Coordinated Universal Time).

Usage (from the repository root):
    python scripts/make_roadmap_docx.py --output C:\\Users\\me\\Downloads\\ROADMAP_v27.docx
    python scripts/make_roadmap_docx.py --output /tmp/ROADMAP.docx --source docs/ROADMAP.md --convenience-fallback

Author: Monzia Moodie
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
SCHEMA = "gvc.roadmap-export-provenance/1"
FIDELITY_QUALIFIED = "qualified_pandoc_gfm"
FIDELITY_CONVENIENCE = "convenience_python_docx_fidelity_not_established"


class ExportRefused(Exception):
    """The export was refused; nothing was written."""


def split_cells(row: str) -> list[str]:
    """One GitHub-flavoured Markdown table row -> its cells. A backslash-escaped pipe (\\|) is cell text, not a separator; the
    optional leading and trailing pipes are dropped."""
    text = row.strip()
    cells, cur, i = [], [], 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text) and text[i + 1] == "|":
            cur.append("|")
            i += 2
            continue
        if ch == "|":
            cells.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    cells.append("".join(cur))
    if text.startswith("|"):
        cells = cells[1:]
    if text.endswith("|") and not text.endswith("\\|"):
        cells = cells[:-1]
    return [c.strip() for c in cells]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _git(*args: str) -> str | None:
    try:
        p = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False)
    except OSError:
        return None
    return p.stdout.strip() if p.returncode == 0 else None


def _source_identity(md: Path) -> dict:
    commit = _git("rev-parse", "HEAD")
    rel = md.resolve().relative_to(REPO).as_posix() if _inside(md.resolve(), REPO) else None
    blob = _git("rev-parse", "HEAD:" + rel) if (commit and rel) else None
    # --no-filters (CR-18, set ct, 2026-12-10): the blob of the RAW bytes. Plain `git hash-object` applies the content filters
    # .gitattributes names (`*.md text eol=lf`), so a working copy rewritten with CRLF hashed to the committed blob and the record
    # said "equal" of different bytes (reproduced with Git 2.43.0 under this repository's .gitattributes, evaluation cs, R7).
    worktree_blob = _git("hash-object", "--no-filters", "--", str(md.resolve())) if blob else None
    return {"path": rel or str(md.resolve()), "sha256": _sha256(md), "bytes": md.stat().st_size, "commit": commit,
            "equals_commit_blob": (blob is not None and blob == worktree_blob)}


def _via_pandoc(md: Path, docx: Path) -> str:
    exe = shutil.which("pandoc")
    if exe is None:
        raise ExportRefused("pandoc is not on PATH; the qualified export needs it (or ask for --convenience-fallback explicitly)")
    version = subprocess.run([exe, "--version"], capture_output=True, text=True, check=False).stdout.splitlines()
    p = subprocess.run([exe, str(md), "-f", "gfm", "-o", str(docx)], capture_output=True, text=True, check=False)
    if p.returncode != 0:
        if docx.exists():
            docx.unlink()
        raise ExportRefused("pandoc failed (exit {}): {}; no other renderer is tried".format(p.returncode, p.stderr.strip()[:400]))
    return version[0] if version else "pandoc (version unreadable)"


def _via_python_docx(md: Path, docx: Path) -> str:
    try:
        import docx as python_docx
        from docx import Document
    except ImportError:
        raise ExportRefused("python-docx is not installed; the convenience fallback needs it") from None
    doc = Document()
    bold = re.compile(r"\*\*(.+?)\*\*")
    code_inline = re.compile(r"`([^`]+)`")
    cell_sep = re.compile(r"^:?-{1,}:?$")

    def clean(s: str) -> str:
        return code_inline.sub(r"\1", bold.sub(r"\1", s))

    def is_sep(row: str) -> bool:
        parts = [c for c in split_cells(row) if c != ""]
        return bool(parts) and all(cell_sep.match(c) for c in parts)

    lines = md.read_text(encoding="utf-8").splitlines()
    i, in_code, code_buf = 0, False, []

    def flush_code() -> None:
        if code_buf:
            doc.add_paragraph().add_run("\n".join(code_buf)).font.name = "Consolas"
            code_buf.clear()

    while i < len(lines):
        line = lines[i]
        st = line.strip()
        if st.startswith("```"):
            if in_code:
                flush_code()
            in_code = not in_code
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue
        if not st:
            i += 1
            continue
        if st.startswith("|") and i + 1 < len(lines) and is_sep(lines[i + 1]):
            header = split_cells(st)
            first = i + 1
            i += 2
            body = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = split_cells(lines[i])
                if len(cells) != len(header):
                    raise ExportRefused("{} line {}: {} cells under a {}-column header (table at line {}); nothing is truncated"
                                        .format(md, i + 1, len(cells), len(header), first))
                body.append(cells)
                i += 1
            t = doc.add_table(rows=1, cols=len(header))
            t.style = "Table Grid"
            for j, h in enumerate(header):
                t.rows[0].cells[j].paragraphs[0].add_run(clean(h)).bold = True
            for r in body:
                rc = t.add_row().cells
                for j, v in enumerate(r):
                    rc[j].text = clean(v)
            continue
        if st.startswith("### "):
            doc.add_heading(clean(st[4:].strip()), level=3)
        elif st.startswith("## "):
            doc.add_heading(clean(st[3:].strip()), level=2)
        elif st.startswith("# "):
            doc.add_heading(clean(st[2:].strip()), level=1)
        elif re.match(r"^[-*+]\s+", st):
            doc.add_paragraph(clean(st[2:].strip()), style="List Bullet")
        elif re.match(r"^\d+\.\s+", st):
            doc.add_paragraph(clean(re.sub(r"^\d+\.\s+", "", st)), style="List Number")
        else:
            doc.add_paragraph(clean(st))
        i += 1
    flush_code()
    doc.save(str(docx))
    return "python-docx " + getattr(python_docx, "__version__", "(version unreadable)")


def export(source: Path, output: Path, *, convenience_fallback: bool = False) -> dict:
    source, output = Path(source), Path(output)
    if not source.is_file():
        raise ExportRefused("source Markdown not found: {}".format(source))
    target = output.resolve()
    if _inside(target, REPO):
        raise ExportRefused("{} lies inside the repository ({}); the Word export is never written there (CQ-04)".format(target, REPO))
    if target.suffix.lower() != ".docx":
        raise ExportRefused("the output must end in .docx: {}".format(target))
    provenance_path = target.with_name(target.name + ".provenance.json")
    for p in (target, provenance_path):
        if p.exists():
            raise ExportRefused("{} exists; an export never overwrites (choose a new name)".format(p))
    target.parent.mkdir(parents=True, exist_ok=True)
    identity = _source_identity(source)
    if convenience_fallback:
        renderer, fidelity = _via_python_docx(source, target), FIDELITY_CONVENIENCE
    else:
        renderer, fidelity = _via_pandoc(source, target), FIDELITY_QUALIFIED
    record = {"schema": SCHEMA, "author": "Monzia Moodie", "source": identity, "renderer": renderer, "fidelity": fidelity,
              "output": {"path": str(target), "sha256": _sha256(target), "bytes": target.stat().st_size},
              "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    provenance_path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--output", required=True, type=Path, help="the .docx to write, OUTSIDE the repository; never overwritten")
    ap.add_argument("--source", type=Path, default=REPO / "docs" / "ROADMAP.md", help="the Markdown source (default: docs/ROADMAP.md)")
    ap.add_argument("--convenience-fallback", action="store_true",
                    help="render with python-docx instead of pandoc; the provenance records that fidelity is not established")
    args = ap.parse_args(argv)
    try:
        record = export(args.source, args.output, convenience_fallback=args.convenience_fallback)
    except ExportRefused as exc:
        print("REFUSED: {}".format(exc), file=sys.stderr)
        return 2
    print("Wrote {} ({} bytes, sha256 {}) with {} [{}]; provenance beside it".format(
        record["output"]["path"], record["output"]["bytes"], record["output"]["sha256"], record["renderer"], record["fidelity"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
