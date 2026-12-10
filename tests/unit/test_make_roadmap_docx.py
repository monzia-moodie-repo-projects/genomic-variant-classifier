"""The retired in-place ROADMAP Word export (owner ruling 8be995f2, CQ-04; set cr, 2026-12-09).

ROADMAP-DOCX-STALE-1: the tracked docs/ROADMAP.docx rendered version 2 of 2026-06-09 while docs/ROADMAP.md had reached version 26,
although the generator promised the two "never drift". The tracked file is removed and the generator can no longer recreate it: the
output is required and must lie outside the repository, pandoc is the only automatic renderer (a failure refuses; it never switches
renderers), the python-docx rendering needs an explicit flag and is labelled as of unestablished fidelity, a table row with the wrong
cell count refuses instead of being truncated, and a provenance record is written beside every export. pandoc is never executed here:
its executable is replaced by a stand-in, so the tests need neither pandoc nor python-docx.

Author: Monzia Moodie
"""
from __future__ import annotations

import importlib.util
import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("make_roadmap_docx", REPO / "scripts" / "make_roadmap_docx.py")
mrd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mrd)


def _fake_pandoc(monkeypatch, *, returncode=0, writes=True):
    """Replace pandoc: `--version` answers a fixed line; a conversion writes a small file (or fails)."""
    real_run = subprocess.run
    monkeypatch.setattr(mrd.shutil, "which", lambda name: "/opt/fake/pandoc" if name == "pandoc" else None)

    def run(argv, *a, **k):
        if argv and argv[0] == "/opt/fake/pandoc":
            if argv[1:] == ["--version"]:
                return subprocess.CompletedProcess(argv, 0, "pandoc 3.1.3\nmore\n", "")
            out = Path(argv[argv.index("-o") + 1])
            if writes:
                out.write_bytes(b"PK fake docx bytes")
            return subprocess.CompletedProcess(argv, returncode, "", "" if returncode == 0 else "boom")
        return real_run(argv, *a, **k)
    monkeypatch.setattr(mrd.subprocess, "run", run)


def test_the_tracked_word_copy_is_gone():
    assert not (REPO / "docs" / "ROADMAP.docx").exists()
    tracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--", "docs/ROADMAP.docx"], capture_output=True, text=True)
    assert tracked.returncode == 0 and tracked.stdout.strip() == ""


def test_the_output_is_required(capsys):
    with pytest.raises(SystemExit) as exc:
        mrd.main([])
    assert exc.value.code == 2 and "--output" in capsys.readouterr().err


def test_an_output_inside_the_repository_is_refused(monkeypatch):
    _fake_pandoc(monkeypatch)
    for target in (REPO / "docs" / "ROADMAP.docx", REPO / "anything.docx"):
        with pytest.raises(mrd.ExportRefused, match="inside the repository"):
            mrd.export(REPO / "docs" / "ROADMAP.md", target)
    assert not (REPO / "docs" / "ROADMAP.docx").exists() and not (REPO / "anything.docx").exists()


def test_without_pandoc_the_qualified_export_refuses_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(mrd.shutil, "which", lambda name: None)
    with pytest.raises(mrd.ExportRefused, match="pandoc is not on PATH"):
        mrd.export(REPO / "docs" / "ROADMAP.md", tmp_path / "r.docx")
    assert list(tmp_path.iterdir()) == []


def test_a_pandoc_failure_refuses_and_never_falls_back(tmp_path, monkeypatch):
    _fake_pandoc(monkeypatch, returncode=1)
    called = []
    monkeypatch.setattr(mrd, "_via_python_docx", lambda *a: called.append(a))
    with pytest.raises(mrd.ExportRefused, match="no other renderer is tried"):
        mrd.export(REPO / "docs" / "ROADMAP.md", tmp_path / "r.docx")
    assert called == [] and list(tmp_path.iterdir()) == []


def test_the_qualified_export_records_its_provenance(tmp_path, monkeypatch):
    _fake_pandoc(monkeypatch)
    out = tmp_path / "ROADMAP_export.docx"
    rec = mrd.export(REPO / "docs" / "ROADMAP.md", out)
    prov = json.loads((tmp_path / "ROADMAP_export.docx.provenance.json").read_text(encoding="utf-8"))
    assert prov == rec
    assert prov["schema"] == "gvc.roadmap-export-provenance/1" and prov["fidelity"] == "qualified_pandoc_gfm"
    assert prov["renderer"] == "pandoc 3.1.3" and prov["source"]["path"] == "docs/ROADMAP.md"
    assert prov["source"]["sha256"] == mrd._sha256(REPO / "docs" / "ROADMAP.md")
    assert prov["output"] == {"path": str(out.resolve()), "sha256": mrd._sha256(out), "bytes": out.stat().st_size}
    assert prov["source"]["equals_commit_blob"] in (True, False) and len(prov["source"]["commit"] or "x" * 40) == 40


def test_an_existing_output_is_never_overwritten(tmp_path, monkeypatch):
    _fake_pandoc(monkeypatch)
    out = tmp_path / "r.docx"
    out.write_bytes(b"keep")
    with pytest.raises(mrd.ExportRefused, match="never overwrites"):
        mrd.export(REPO / "docs" / "ROADMAP.md", out)
    assert out.read_bytes() == b"keep"


def test_the_convenience_fallback_is_explicit_and_labelled(tmp_path, monkeypatch):
    monkeypatch.setattr(mrd, "_via_python_docx", lambda md, docx: (docx.write_bytes(b"PK"), "python-docx 1.1.2")[1])
    rec = mrd.export(REPO / "docs" / "ROADMAP.md", tmp_path / "r.docx", convenience_fallback=True)
    assert rec["fidelity"] == "convenience_python_docx_fidelity_not_established" and rec["renderer"] == "python-docx 1.1.2"


@pytest.mark.parametrize("row, cells", [
    ("| a | b |", ["a", "b"]),
    ("| `x \\| y` | b |", ["`x | y`", "b"]),
    ("a | b", ["a", "b"]),
    ("| a | b \\|", ["a", "b |"]),
    ("|  |  |", ["", ""]),
])
def test_cells_honour_escaped_pipes(row, cells):
    assert mrd.split_cells(row) == cells


def test_a_row_with_the_wrong_cell_count_refuses_rather_than_truncating(tmp_path, monkeypatch):
    """python-docx is not in the locked environments, so a stand-in module records the calls; the refusal is in the parser."""
    import types
    from unittest import mock
    stub = types.ModuleType("docx")
    stub.Document = mock.MagicMock(name="Document")
    monkeypatch.setitem(sys.modules, "docx", stub)
    md = tmp_path / "t.md"
    md.write_text("| a | b |\n|---|---|\n| 1 | 2 |\n", encoding="utf-8")
    assert mrd._via_python_docx(md, tmp_path / "ok.docx").startswith("python-docx")
    md = tmp_path / "t.md"
    md.write_text("| a | b |\n|---|---|\n| 1 | 2 | 3 |\n", encoding="utf-8")
    with pytest.raises(mrd.ExportRefused, match="3 cells under a 2-column header"):
        mrd._via_python_docx(md, tmp_path / "t.docx")


def test_the_provenance_compares_the_raw_bytes_with_the_committed_blob(tmp_path, monkeypatch):
    """CR-18 (owner ruling of 2026-12-10, part 2; evaluation cs, R7): in a repository with this one's .gitattributes, a source
    rewritten with CRLF line endings is NOT the committed blob. Plain `git hash-object` normalised it back and recorded equal."""
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@invalid", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / ".gitattributes").write_bytes((REPO / ".gitattributes").read_bytes())
    md = repo / "docs" / "ROADMAP.md"
    md.write_bytes(b"# Roadmap\n\nline\n")
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "c"], check=True)
    monkeypatch.setattr(mrd, "REPO", repo)
    assert mrd._source_identity(md)["equals_commit_blob"] is True
    md.write_bytes(b"# Roadmap\r\n\r\nline\r\n")
    plain = subprocess.run(["git", "-C", str(repo), "hash-object", "--", str(md)], capture_output=True, text=True, check=True).stdout
    committed = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD:docs/ROADMAP.md"], capture_output=True, text=True,
                               check=True).stdout
    assert plain == committed                                     # the exposure: normalised, the CRLF copy hashes to the blob
    assert mrd._source_identity(md)["equals_commit_blob"] is False
