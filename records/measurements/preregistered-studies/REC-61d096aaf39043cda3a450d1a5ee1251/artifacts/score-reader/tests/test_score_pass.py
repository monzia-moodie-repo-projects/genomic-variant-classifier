"""Tests for score_pass.py: the Stage-2 synthetic world, synthetic Run 15 metadata, an F1 manifest anchored by a LOCAL test
time-stamp authority (openssl ts; no network), then the score pass and its refusals. Author: Monzia Moodie."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/tmp/claude-0/s1x/as/stage2/tests")
import fixture  # noqa: E402

SCORE = os.path.join(HERE, "..", "score_pass.py")
REV4 = fixture.REV4
FREEZE_ANCHOR = "/tmp/claude-0/s1x/an/anchor/freeze_anchor.py"


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def q(*args, cwd):
    subprocess.run(["openssl", *args], cwd=cwd, check=True, capture_output=True)


def make_tsa(w):
    os.makedirs(w)
    q("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=TEST TSA ROOT", "-addext",
      "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign,cRLSign", "-keyout", "root.key",
      "-out", "root.pem", cwd=w)
    q("req", "-new", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=TEST TSA", "-keyout", "sign.key", "-out", "sign.csr", cwd=w)
    with open(os.path.join(w, "ext"), "w") as fh:
        fh.write("basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=critical,timeStamping\n")
    q("x509", "-req", "-in", "sign.csr", "-CA", "root.pem", "-CAkey", "root.key", "-CAcreateserial", "-days", "1", "-extfile",
      "ext", "-out", "sign.pem", cwd=w)
    with open(os.path.join(w, "serial"), "w") as fh:
        fh.write("01\n")
    with open(os.path.join(w, "tsa.conf"), "w") as fh:
        fh.write(f"[tsa]\ndefault_tsa=t\n[t]\nserial={w}/serial\nsigner_cert={w}/sign.pem\ncerts={w}/root.pem\n"
                 f"signer_key={w}/sign.key\nsigner_digest=sha256\ndefault_policy=1.2.3.4.5\ndigests=sha256\n"
                 "accuracy=secs:1\nordering=no\ntsa_name=yes\ness_cert_id_chain=no\n")


def stamp(w, data_path, name):
    d = sha(data_path)
    tsq, tsr = os.path.join(w, name + ".tsq"), os.path.join(w, name + ".tsr")
    q("ts", "-query", "-digest", d, "-sha256", "-cert", "-out", tsq, cwd=w)
    q("ts", "-reply", "-queryfile", tsq, "-config", "tsa.conf", "-out", tsr, cwd=w)
    return tsq, tsr


class ScorePass(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pyarrow as pa
        import pyarrow.parquet as pq
        cls.d = tempfile.mkdtemp(dir=HERE)
        cls.cfg2, cls.obs, cls.rows = fixture.build(os.path.join(cls.d, "w"))
        os.makedirs(os.path.join(cls.d, "s2"))
        r = subprocess.run([sys.executable, "-I", fixture.STAGE2, os.path.join(cls.d, "w", "config.json"),
                            os.path.join(cls.d, "s2")], capture_output=True, text=True, check=True)
        cls.s2 = json.loads(r.stdout)["out"]
        # synthetic Run 15 metadata: stored = the historical legacy maximum-or-0.5 as a double (binary32-exact)
        prod = cls.cfg2["pins"]["alphamissense"]
        score = {i: float(x.split("\t")[8]) for i, x in enumerate(cls.rows)}
        f32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]
        key_rows = {}
        for i, x in enumerate(cls.rows):
            f = x.split("\t")
            key_rows.setdefault((f[0], int(f[1]), f[2], f[3]), []).append((i, f[0]))
        spell = {**{str(i): f"chr{i}" for i in range(1, 23)}, "X": "chrX", "Y": "chrY", "MT": "chrM"}
        tables = {}
        for split, oid, c, p, ref, alt, st, hits in cls.obs:
            rr = key_rows.get((spell[c], p, ref, alt), []) if st != "outside_snv" else []
            rr = [i for i, ch in rr if (ch == "MT") == (c == "MT")]
            v = max(f32(score[i]) for i in rr) if rr else 0.5
            tables.setdefault(split, {"variant_id": [], "alphamissense_score": [], "pathogenicity": []})
            tables[split]["variant_id"].append(oid)
            tables[split]["alphamissense_score"].append(v)
            tables[split]["pathogenicity"].append(1)          # a label column that must never be read
        cls.meta = {}
        for split, t in tables.items():
            p = os.path.join(cls.d, f"meta_{split}.parquet")
            pq.write_table(pa.table(t), p)
            cls.meta[split] = p
        cls.tsa = os.path.join(cls.d, "tsa")
        make_tsa(cls.tsa)
        cls.config = cls.write_config(cls.meta)

    @classmethod
    def write_config(cls, meta, name="score_config.json"):
        P = {"stage2_dir": cls.s2, "alphamissense": cls.cfg2["paths"]["alphamissense"], "freeze_anchor": FREEZE_ANCHOR,
             "tsa_root": os.path.join(cls.tsa, "root.pem"), "verify_pairs": os.path.join(REV4, "verify_pairs.py"),
             "sensitivity": os.path.join(REV4, "sensitivity.py"), **{f"meta_{s}": p for s, p in meta.items()}}
        cls.root = os.path.join(cls.d, "data_root")
        os.makedirs(cls.root, exist_ok=True)
        layout = {}
        for k, p in P.items():                                    # the score pass sees only DATA_ROOT-relative names
            link = os.path.join(cls.root, name[:-5] + "_" + k + "_" + os.path.basename(p))
            if not os.path.lexists(link):
                os.symlink(p, link)
            layout[k] = os.path.basename(link)
        Q = {"stage2_receipt": sha(os.path.join(cls.s2, "stage2_receipt.json")),
             "alphamissense": cls.cfg2["pins"]["alphamissense"], "am_data_rows": cls.cfg2["pins"]["am_data_rows"],
             "freeze_anchor": sha(FREEZE_ANCHOR), "tsa_root": sha(os.path.join(cls.tsa, "root.pem")),
             "verify_pairs": sha(P["verify_pairs"]), "sensitivity": sha(P["sensitivity"]),
             "observations": cls.cfg2["pins"]["observations"], "alias_control": {"train": 0, "val": 1, "test": 0},
             "f0_manifest": "0" * 64, "f0_tsr": "1" * 64, **{f"meta_{s}": sha(p) for s, p in meta.items()}}
        path = os.path.join(cls.d, name)
        with open(path, "w") as fh:
            json.dump({"layout": layout, "pins": Q, "openssl": "openssl"}, fh, indent=1, sort_keys=True)
        return path

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d)

    def f1(self, config, name, **override):
        m = {"study": "GVC-SHADOW-RUN15-0606", "freeze": "F1",
             "score_reader": {"script_sha256": sha(SCORE), "config_sha256": sha(config)},
             "stage2": {"receipt_sha256": sha(os.path.join(self.s2, "stage2_receipt.json"))},
             "f0": {"manifest_sha256": "0" * 64, "tsr_sha256": "1" * 64}}
        for k, v in override.items():
            m[k] = v
        p = os.path.join(self.d, name + ".json")
        with open(p, "w") as fh:
            json.dump(m, fh)
        tsq, tsr = stamp(self.tsa, p, name)
        return p, tsq, tsr

    def run_pass(self, config, f1, tsq, tsr, out, f1_sha=None):
        return subprocess.run([sys.executable, "-I", SCORE, config, f1, f1_sha or sha(f1), tsq, sha(tsq), tsr, sha(tsr), self.root,
                               out],
                              capture_output=True, text=True)

    def events(self, out):
        with open(os.path.join(out, "attempts.jsonl")) as fh:
            return [json.loads(x)["event"] for x in fh]

    def test_completed_pass(self):
        f1, tsq, tsr = self.f1(self.config, "F1ok")
        out = os.path.join(self.d, "o_ok")
        r = self.run_pass(self.config, f1, tsq, tsr, out)
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(r.stdout)["out"]
        with open(os.path.join(d, "results.json")) as fh:
            res = json.load(fh)
        self.assertEqual(res["verify_pairs"]["train"]["01.bound"], 1)
        self.assertEqual(res["verify_pairs"]["val"]["00->10.bytes_changed"], 1)
        self.assertEqual(res["physical_identity_of_bound_rows_vs_historical_maximizers"],
                         {"lower_scoring_row": 1, "unique_maximizer": 1})
        self.assertTrue(res["a2_paired_ecdf_dominance"])
        self.assertEqual(self.events(out), ["start", "f1_verified", "first_score_bearing_access", "publisher_value_access",
                                            "verify_pairs", "completed"])

    def test_no_score_access_when_f1_fails(self):
        cases = {"wrong_digest": dict(f1_sha="0" * 64), "other_reader": "score_reader", "other_stage2": "stage2"}
        for tag, how in cases.items():
            if how == "score_reader":
                f1, tsq, tsr = self.f1(self.config, "F1r", score_reader={"script_sha256": "2" * 64,
                                                                         "config_sha256": sha(self.config)})
                kw = {}
            elif how == "stage2":
                f1, tsq, tsr = self.f1(self.config, "F1s", stage2={"receipt_sha256": "3" * 64})
                kw = {}
            else:
                f1, tsq, tsr = self.f1(self.config, "F1d")
                kw = how
            out = os.path.join(self.d, "o_" + tag)
            r = self.run_pass(self.config, f1, tsq, tsr, out, **kw)
            self.assertNotEqual(r.returncode, 0, tag)
            ev = self.events(out)
            self.assertEqual(ev, ["start", "failed"], tag)

    def test_reply_for_other_bytes_refused(self):
        f1, tsq, tsr = self.f1(self.config, "F1a")
        g1, gq, gr = self.f1(self.config, "F1b", extra="different bytes")
        out = os.path.join(self.d, "o_swap")
        r = self.run_pass(self.config, f1, gq, gr, out)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(self.events(out), ["start", "failed"])

    def test_untrusted_root_refused(self):
        other = os.path.join(self.d, "tsa2")
        make_tsa(other)
        f1, tsq, tsr = self.f1(self.config, "F1c")
        tsr2 = os.path.join(other, "x.tsr")
        q("ts", "-reply", "-queryfile", tsq, "-config", "tsa.conf", "-out", tsr2, cwd=other)
        out = os.path.join(self.d, "o_root")
        r = self.run_pass(self.config, f1, tsq, tsr2, out)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(self.events(out), ["start", "failed"])

    def test_stored_value_not_binary32_exact_withholds(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        t = pq.read_table(self.meta["train"]).to_pydict()
        t["alphamissense_score"][0] = t["alphamissense_score"][0] + 1e-12
        p = os.path.join(self.d, "meta_train_wide.parquet")
        pq.write_table(pa.table(t), p)
        cfgp = self.write_config({**self.meta, "train": p}, name="cfg_wide.json")
        f1, tsq, tsr = self.f1(cfgp, "F1w")
        out = os.path.join(self.d, "o_wide")
        r = self.run_pass(cfgp, f1, tsq, tsr, out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("is not binary32-exact", r.stderr)

    def test_absolute_layout_refused(self):
        with open(self.config) as fh:
            c = json.load(fh)
        c["layout"]["alphamissense"] = "/etc/passwd"
        p = os.path.join(self.d, "cfg_abs.json")
        with open(p, "w") as fh:
            json.dump(c, fh)
        f1, tsq, tsr = self.f1(p, "F1abs")
        out = os.path.join(self.d, "o_abs")
        r = self.run_pass(p, f1, tsq, tsr, out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("must be relative", r.stderr)

    def test_historical_replay_failure_is_refused(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        t = pq.read_table(self.meta["train"]).to_pydict()
        t["alphamissense_score"][0] = 0.25                       # o1 stored no longer equals the legacy maximum
        p = os.path.join(self.d, "meta_train_bad.parquet")
        pq.write_table(pa.table(t), p)
        cfgp = self.write_config({**self.meta, "train": p}, name="cfg_bad.json")
        f1, tsq, tsr = self.f1(cfgp, "F1h")
        out = os.path.join(self.d, "o_bad")
        r = self.run_pass(cfgp, f1, tsq, tsr, out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("historical bits differ", r.stderr)
        self.assertEqual(self.events(out)[-1], "failed")


if __name__ == "__main__":
    unittest.main()
