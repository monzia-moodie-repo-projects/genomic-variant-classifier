"""Synthetic qualification of the T1 membership step (all four strata, whole-history S minus B, possible members).
Author: Monzia Moodie."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t1_adapter as A  # noqa: E402
import t1_membership as M  # noqa: E402
from test_t1_adapter import row, write_archive  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def table(path, cols, rows):
    pq.write_table(pa.table({c: [r[i] for r in rows] for i, c in enumerate(cols)}), path)


@pytest.fixture
def world(tmp_path):
    dec = [row("1", "10", start="100", ref="A", alt="G"),          # in B and S -> split_replay
           row("2", "11", start="200", ref="C", alt="T"),          # in B only -> baseline_only
           row("3", "12", start="300", ref="G", alt="A"),          # absent from both -> primary
           row("4", "13", start="400", ref="T", alt="C"),          # in S only -> reconcile
           row("5", "14", start="500", ref="A", alt="C"),          # absent, quarantined position with the same VariationID
           row("6", "15", start="600", ref="A", alt="C"),          # absent, quarantined position with ANOTHER VariationID
           row("7", "16", start="100", ref="A", alt="T")]          # second ALT at a split coordinate -> primary
    arc = tmp_path / "vs.gz"
    s, n = write_archive(arc, dec)
    A.run(str(arc), s, n, str(tmp_path / "adapter"))
    table(tmp_path / "b.parquet", ["chrom", "pos", "ref", "alt"],
          [("1", 100, "A", "G"), ("1", 200, "C", "T"), ("chr1", 900, "a", "g"), ("MT", 5, "A", "G"), ("1", 50, "AT", "A")])
    split_rows = {"train": [("v1", "1", 100, "A", "G"), ("v1b", "1", 100, "A", "G")],      # two observations, one key
                  "val": [("v2", "1", 400, "T", "C")],
                  "test": [("v3", "1", 950, "G", "C")]}                                       # split-only, not in December
    for k, rows in split_rows.items():
        table(tmp_path / f"meta_{k}.parquet", ["variant_id", "chrom", "pos", "ref", "alt"], rows)
    table(tmp_path / "q.parquet", ["chrom", "pos", "ref", "source_id"],
          [("1", 500, None, 14), ("1", 600, None, 999), ("1", 300, "C", 12)])               # REF differs at 300
    ad = tmp_path / "adapter"
    cfg = {"paths": {"alleles": str(ad / "alleles.tsv"), "source_ledger": str(ad / "source_ledger.tsv"),
                     "baseline": str(tmp_path / "b.parquet"), "structural": str(tmp_path / "q.parquet"),
                     **{f"meta_{k}": str(tmp_path / f"meta_{k}.parquet") for k in split_rows}},
           "pins": {"alleles": sha(ad / "alleles.tsv"), "source_ledger": sha(ad / "source_ledger.tsv"),
                    "baseline": sha(tmp_path / "b.parquet"), "structural": sha(tmp_path / "q.parquet"),
                    **{f"meta_{k}": sha(tmp_path / f"meta_{k}.parquet") for k in split_rows},
                    "rows": {k: len(v) for k, v in split_rows.items()}}}
    return cfg, tmp_path


def test_strata_whole_history_and_possible_members(world):
    cfg, tmp = world
    rec = M.run(cfg, str(tmp / "mem"))
    assert rec["strata"] == {"absent_from_both": 4, "baseline_only": 1, "split_replay": 1, "split_only_reconcile": 1}
    assert rec["s_minus_b_whole_history"] == 2                     # 1:400 (in December) and 1:950 (not in December)
    rows = {tuple(l.split("\t")[1:5]): l.split("\t") for l in (tmp / "mem" / "membership.tsv").read_text().splitlines()[1:]}
    assert rows[("1", "100", "A", "G")][7] == "split_replay" and rows[("1", "100", "A", "G")][8] == "2"
    assert rows[("1", "100", "A", "T")][7] == "absent_from_both"   # a different ALT at a known coordinate is its own key
    assert rows[("1", "500", "A", "C")][10] == "1"                 # same position AND same VariationID
    assert rows[("1", "600", "A", "C")][10] == "0"                 # same position, another VariationID: not possible
    assert rows[("1", "300", "G", "A")][10] == "0"                 # quarantined REF differs
    assert rec["historical_rows_not_keyed"] == {"B|contig_mt": 1, "B|not_snv": 1}
    assert rec["baseline_distinct_keys"] == 3                      # chr1/lower-case row normalizes to a key


def test_wrong_pin_refuses(world):
    cfg, tmp = world
    cfg["pins"]["baseline"] = "0" * 64
    with pytest.raises(M.Refused, match="pinned"):
        M.run(cfg, str(tmp / "mem"))
    assert not (tmp / "mem").exists() and not (tmp / "mem.partial").exists()


def test_adapter_and_ledger_must_agree(world):
    cfg, tmp = world
    p = Path(cfg["paths"]["alleles"])
    lines = p.read_text().splitlines(keepends=True)
    p.write_text("".join(lines[:-1]))                              # drop one allele: the ledger still names it
    cfg["pins"]["alleles"] = sha(p)
    with pytest.raises(M.Refused, match="names a key absent from the allele table"):
        M.run(cfg, str(tmp / "mem"))


def test_an_allele_without_any_ledger_row_is_refused(world):
    cfg, tmp = world
    p = Path(cfg["paths"]["alleles"])
    lines = p.read_text().splitlines(keepends=True)
    extra = "GRCh38\tY\t999999\tA\tC\t1\t999\t-\n"                # sorts last; no ledger row names it
    p.write_text("".join(lines + [extra]))
    cfg["pins"]["alleles"] = sha(p)
    with pytest.raises(M.Refused, match="different keys"):
        M.run(cfg, str(tmp / "out_extra"))
