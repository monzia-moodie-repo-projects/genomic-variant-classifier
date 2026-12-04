"""Synthetic qualification of the optional R3 panel module. Author: Monzia Moodie."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import t1_adapter as A  # noqa: E402
import t1_panel as PNL  # noqa: E402
from test_t1_adapter import row, write_archive  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def month(tmp, name, rows):
    arc = tmp / f"variant_summary_{name}.txt.gz"
    s, n = write_archive(arc, rows)
    A.run(str(arc), s, n, str(tmp / f"ad_{name}"))
    return {"adapter_dir": str(tmp / f"ad_{name}"), "adapter_receipt_sha256": sha(tmp / f"ad_{name}" / "adapter_receipt.json"),
            "archive_basename": arc.name}, s


def test_panel_states_and_reappearance(tmp_path):
    a = row("1", "10", start="100", ref="A", alt="G")                    # present Jul, absent Aug, present Dec -> established
    b = row("2", "11", start="200", ref="C", alt="T")                    # first present Oct (missing Sep before it)
    c = row("3", "12", start="300", ref="G", alt="A")                    # December only
    c_conflict = row("4", "13", start="300", ref="G", alt="A", pvcf="301")   # Nov: c named only by a conflicting legacy triple
    ed = {}
    ed["2026-07"], _ = month(tmp_path, "2026-07", [a])
    ed["2026-08"], _ = month(tmp_path, "2026-08", [row("9", "90", start="900", ref="T", alt="C")])
    ed["2026-10"], _ = month(tmp_path, "2026-10", [b])
    ed["2026-11"], _ = month(tmp_path, "2026-11", [b, c_conflict])
    ed["2026-12"], dec = month(tmp_path, "2026-12", [a, b, c])
    cfg = {"months": ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"], "editions": ed,
           "adapter_py": A.__file__, "pins": {"adapter_py": sha(A.__file__), "december_archive": dec}}
    led = PNL.run(cfg, str(tmp_path / "panel"))
    rows = {l.split("\t")[0]: l.split("\t")[1:] for l in (tmp_path / "panel" / "panel.tsv").read_text().splitlines()[1:]}
    assert rows["GRCh38:1:100:A:G"] == ["+-?--+", "2026-07", "2026-07", "established"]
    assert rows["GRCh38:1:200:C:T"] == ["--?+++", "2026-10", "2026-09,2026-10", "ruled_out_on_panel"]
    assert rows["GRCh38:1:300:G:A"] == ["--?-?+", "2026-12", "2026-09,2026-11,2026-12", "possible"]
    assert led["population"] == 3 and led["editions"]["2026-09"] is None
    assert led["reappearance"] == {"established": 1, "possible": 1, "ruled_out_on_panel": 1}


def test_panel_refuses_a_terminal_edition_that_is_not_the_T1_archive_and_a_tampered_month(tmp_path):
    ed = {}
    ed["2026-11"], _ = month(tmp_path, "2026-11", [row("1", "10")])
    ed["2026-12"], dec = month(tmp_path, "2026-12", [row("1", "10")])
    cfg = {"months": ["2026-11", "2026-12"], "editions": ed, "adapter_py": A.__file__,
           "pins": {"adapter_py": sha(A.__file__), "december_archive": "0" * 64}}
    with pytest.raises(PNL.Refused, match="not the T1 archive"):
        PNL.run(cfg, str(tmp_path / "p1"))
    cfg["pins"]["december_archive"] = dec
    with open(Path(ed["2026-11"]["adapter_dir"]) / "alleles.tsv", "a") as fh:
        fh.write("GRCh38\t1\t5\tA\tC\t1\t9\t-\n")
    with pytest.raises(PNL.Refused, match="is not the receipted bytes"):
        PNL.run(cfg, str(tmp_path / "p2"))
    assert not (tmp_path / "p1").exists() and not (tmp_path / "p2").exists()
