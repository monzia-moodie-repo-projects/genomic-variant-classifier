"""Tests for stage2.py on the synthetic world of fixture.py, ending with a simulated score pass checked by revision 4's own
verify_pairs.audit. Author: Monzia Moodie."""
from __future__ import annotations

import gzip
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fixture  # noqa: E402

sys.path.insert(0, fixture.REV4)
import verify_pairs  # noqa: E402

EXPECT_01 = {
    "o1": ("bound", "bound"), "o2": ("reference_mismatch", "reference_mismatch"),
    "o3": ("reference_missing", "reference_missing"), "o4": ("no_source_row", "no_source_row"),
    "o5": ("no_source_row", "no_source_row"), "o6": ("ambiguous_source_rows", "ambiguous_source_rows"),
    "o7": ("binding_refused", "crosswalk:AM_VERSION_DIFFERS_NOT_EQUIVALENT"),
    "o8": ("binding_refused", "bind:RESIDUE_OFFSET"), "o9": ("binding_refused", "bind:NOT_MISSENSE"),
    "o10": ("binding_refused", "bind:INITIATION_CODON"), "o11": ("bound", "bound"),
    "o12": ("no_mane_cds_on_contig", "no_mane_cds_on_contig"), "o13": ("outside_snv", "outside_snv"),
    "o14": ("no_mane_cds", "no_mane_cds"), "o15": ("ambiguous_mane_cds", "ambiguous_mane_cds"),
    "o16": ("binding_refused", "seal:sequence unavailable (trailing_annotated_stop; peptide absent)"), "o17": ("binding_refused", "crosswalk:AM_PROVENANCE_UNRESOLVED"),
    "o18": ("binding_refused", "row:"),
    "o20": ("binding_refused", "seal:no v32 transcript model"),
}
HIST = {"o1": ("observed_max", "observed_max"), "o4": ("default", "default"), "o12": ("default", "observed_max"),
        "o13": ("default", "default"), "o2": ("default", "default"), "o5": ("observed_max", "observed_max")}


def read_gz(path):
    with gzip.open(path, "rb") as fh:
        return [json.loads(x) for x in fh]


def run_stage2(cfg_path, out_parent):
    return subprocess.run([sys.executable, "-I", fixture.STAGE2, cfg_path, out_parent], capture_output=True, text=True)


class World(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(dir=HERE)
        cls.cfg, cls.obs, cls.rows = fixture.build(os.path.join(cls.d, "w"))
        cls.cfg_path = os.path.join(cls.d, "w", "config.json")
        os.makedirs(os.path.join(cls.d, "out"))
        r = run_stage2(cls.cfg_path, os.path.join(cls.d, "out"))
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.res = json.loads(r.stdout)
        cls.out = cls.res["out"]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d)

    def stream(self, name):
        return read_gz(os.path.join(self.out, name + ".jsonl.gz"))

    def tag(self, oid):
        return oid.rsplit(":", 1)[1]

    def test_states_and_reasons(self):
        a01, a11 = self.stream("arm_01_prescore"), self.stream("arm_11_prescore")
        ev = {self.tag(e["observation_id"]): e for e in self.stream("evidence")}
        for x, y in zip(a01, a11):
            t = self.tag(x["observation_id"])
            st, reason = EXPECT_01[t]
            self.assertEqual(x["state"], st, t)
            if t != "o12":
                self.assertEqual((x["state"], x["physical_row"]), (y["state"], y["physical_row"]), t)
            if t in ev:
                got = ev[t]["cells"]["01"]["reason"]
                self.assertTrue(got == reason or (reason.endswith(":") and got.startswith(reason)), (t, got))
            self.assertIsNone(x["bits"])
            self.assertEqual(x["physical_row"] is not None, st == "bound")

    def test_bound_rows_name_the_exact_physical_row(self):
        prod = self.cfg["pins"]["alphamissense"]
        a01 = {self.tag(x["observation_id"]): x for x in self.stream("arm_01_prescore")}
        self.assertEqual(a01["o1"]["physical_row"], f"{prod}:2")      # second data row (1-based), not the P7 row
        self.assertEqual(a01["o11"]["physical_row"], f"{prod}:11")

    def test_historical_arms(self):
        a00 = {self.tag(x["observation_id"]): x for x in self.stream("arm_00_prescore")}
        a10 = {self.tag(x["observation_id"]): x for x in self.stream("arm_10_prescore")}
        for t, (s0, s1) in HIST.items():
            self.assertEqual((a00[t]["state"], a10[t]["state"]), (s0, s1), t)
            self.assertIsNone(a00[t]["choice_digest"])
        cand = {self.tag(x["observation_id"]): x for x in self.stream("candidates")}
        prod = self.cfg["pins"]["alphamissense"]
        self.assertEqual(cand["o1"]["rows_00"], [f"{prod}:2", f"{prod}:3"])
        self.assertEqual(cand["o12"]["rows_00"], [])
        self.assertEqual(cand["o12"]["rows_10"], [f"{prod}:12"])
        self.assertNotIn("o4", cand)

    def test_adjudication(self):
        with open(os.path.join(self.out, "censuses.json")) as fh:
            c = json.load(fh)
        a = c["adjudication_a4"]
        self.assertEqual((a["historically_supported_nuclear"], a["bound"], a["conclusive_abstentions"], a["unresolved"]),
                         (13, 2, 6, 5))
        self.assertEqual(a["retention_lower"], "2/13")
        self.assertEqual(a["retention_upper"], "7/13")
        rows = {self.tag(x["observation_id"]): x for x in self.stream("adjudication")}
        self.assertEqual(rows["o7"]["disposition"], "conclusive_abstention")
        self.assertEqual(rows["o17"]["disposition"], "unresolved")
        self.assertEqual(rows["o10"]["disposition"], "unresolved")
        self.assertEqual(c["am"]["row_parse_refusals"], 1)
        self.assertEqual(c["binder"]["seal_refusals"], 2)

    def test_receipt_and_outputs(self):
        with open(os.path.join(self.out, "stage2_receipt.json")) as fh:
            r = json.load(fh)
        self.assertFalse(r["production_pins"])
        self.assertEqual(r["score_bearing_reads"], {"run15_metadata_columns_opened": [], "am_columns_9_10_decoded": False})
        import hashlib
        for k, v in r["outputs"].items():
            p = os.path.join(self.out, v["file"])
            with open(p, "rb") as fh:
                self.assertEqual(hashlib.sha256(fh.read()).hexdigest(), v["gz_sha256"], k)
            with gzip.open(p, "rb") as fh:
                self.assertEqual(hashlib.sha256(fh.read()).hexdigest(), v["decompressed_sha256"], k)
        self.assertFalse(os.path.exists(self.out + ".partial"))

    def test_precedence_vocabulary_equals_revision4(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("s2", fixture.STAGE2)
        s2 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(s2)
        self.assertEqual(set(s2.PRECEDENCE), verify_pairs.SELECTED)
        with open("/tmp/claude-0/s1x/ap/test/run.51we/Downloads/F0_GVC-SHADOW-RUN15-0606.json") as fh:
            f0 = json.load(fh)
        self.assertEqual(s2.PRECEDENCE, f0["state_precedence"])

    def test_simulated_score_pass_passes_revision4_verifier(self):
        prod = self.cfg["pins"]["alphamissense"]
        score = {f"{prod}:{i + 1}": float(r.split("\t")[8]) for i, r in enumerate(self.rows)}

        def hx(v):
            return struct.pack("<f", v).hex()

        def f32(v):
            return struct.unpack("<f", struct.pack("<f", v))[0]
        cand = {(x["split"], x["observation_id"]): x for x in self.stream("candidates")}
        pop = self.stream("population_prescore")
        arms = [self.stream(f"arm_{a}_prescore") for a in ("00", "10", "01", "11")]
        for i, o in enumerate(pop):
            k = (o["split"], o["observation_id"])
            for a, arm in zip(("00", "10", "01", "11"), arms):
                cell = arm[i]
                if cell["state"] == "observed_max":
                    cell["bits"] = hx(max(f32(score[r]) for r in cand[k]["rows_" + a]))
                elif cell["state"] == "bound":
                    cell["bits"] = hx(f32(score[cell["physical_row"]]))
            o["stored"] = arms[0][i]["bits"] or verify_pairs.HALF
        out = verify_pairs.audit(iter(pop), [iter(a) for a in arms], prod, self.cfg["pins"]["observations"],
                                 alias_control={"train": 0, "val": 1, "test": 0})
        self.assertEqual(out["train"]["01.bound"], 1)
        self.assertEqual(out["val"]["residual_nonzero"], 0)

    def test_refuses_tampered_inputs(self):
        cases = {k: f"{k} is not the pinned bytes" for k in ("alphamissense", "crosswalk", "choice_ledger", "choice_plan",
                                                                 "v32_translations", "canonical_witness_rows", "positions")}
        for key, msg in cases.items():
            d = tempfile.mkdtemp(dir=self.d)
            cfg = json.loads(json.dumps(self.cfg))
            src = cfg["paths"][key]
            dst = os.path.join(d, os.path.basename(src))
            shutil.copy(src, dst)
            with open(dst, "ab") as fh:
                fh.write(b"\n" if not dst.endswith(".gz") else b"")
            if dst.endswith(".gz"):
                with gzip.open(src, "rb") as fh:
                    data = fh.read()
                with gzip.GzipFile(dst, "wb", mtime=1) as fh:
                    fh.write(data)
            cfg["paths"][key] = dst
            cp = os.path.join(d, "cfg.json")
            with open(cp, "w") as fh:
                json.dump(cfg, fh)
            os.makedirs(os.path.join(d, "o"))
            r = run_stage2(cp, os.path.join(d, "o"))
            self.assertNotEqual(r.returncode, 0, key)
            self.assertIn(msg, r.stderr, key)
            self.assertEqual([x for x in os.listdir(os.path.join(d, "o")) if not x.endswith(".partial")], [], key)

    def test_refuses_modified_binding_authority(self):
        d = tempfile.mkdtemp(dir=self.d)
        shutil.copytree("/tmp/claude-0/s1x/aj/pkg/gvc_stage2b_aj", os.path.join(d, "gvc_stage2b_aj"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        with open(os.path.join(d, "gvc_stage2b_aj", "context.py"), "a") as fh:
            fh.write("\n# edited\n")
        cfg = json.loads(json.dumps(self.cfg))
        cfg["paths"]["aj_package_dir"] = d
        cp = os.path.join(d, "cfg.json")
        with open(cp, "w") as fh:
            json.dump(cfg, fh)
        os.makedirs(os.path.join(d, "o"))
        r = run_stage2(cp, os.path.join(d, "o"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("context.py is not the pinned bytes", r.stderr)


class Invariants(unittest.TestCase):
    def test_in_stream_digest_guards_the_extract(self):
        # phase C re-derives the AM digest from the bytes it actually decompressed (a change after the phase-0 pin check)
        import importlib.util
        d = tempfile.mkdtemp(dir=HERE)
        try:
            cfg, _, _ = fixture.build(os.path.join(d, "w"))
            spec = importlib.util.spec_from_file_location("s2_unit", fixture.STAGE2)
            s2 = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(s2)
            M, _ = s2.load_modules(cfg)
            obs = s2.phase_a(cfg)
            cfg["pins"]["alphamissense"] = "f" * 64
            with self.assertRaises(s2.Refused) as cm:
                s2.phase_c(cfg, obs, M)
            self.assertIn("AM product is not the pinned bytes", str(cm.exception))
        finally:
            shutil.rmtree(d)

    def test_literal_mt_chosen_target_refuses(self):
        # a literal-MT allele with a MANE CDS target would breach the measured zero support ceiling: Stage 2 refuses
        d = tempfile.mkdtemp(dir=HERE)
        try:
            extra = [("test", "o19", "MT", 10, "A", "G", "chosen_target", [("ENSG00000000008.1", fixture.P8, "+")])]
            fixture.build(os.path.join(d, "w"), extra=extra)
            os.makedirs(os.path.join(d, "o"))
            r = run_stage2(os.path.join(d, "w", "config.json"), os.path.join(d, "o"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("literal MT exceeds its zero support ceiling", r.stderr)
            self.assertEqual([x for x in os.listdir(os.path.join(d, "o")) if not x.endswith(".partial")], [])
        finally:
            shutil.rmtree(d)

    def test_counterpart_noncoding_target_is_an_execution_failure(self):
        d = tempfile.mkdtemp(dir=HERE)
        try:
            w = os.path.join(d, "w")
            cfg, _, _ = fixture.build(w)
            p = cfg["paths"]["crosswalk"]
            with open(p) as fh:
                text = fh.read().replace("AM_VERSION_DIFFERS_NOT_EQUIVALENT", "AM_COUNTERPART_NONCODING")
            with open(p, "w", newline="\n") as fh:
                fh.write(text)
            import hashlib
            cfg["pins"]["crosswalk"] = hashlib.sha256(text.encode()).hexdigest()
            with open(os.path.join(w, "config.json"), "w") as fh:
                json.dump(cfg, fh)
            os.makedirs(os.path.join(d, "o"))
            r = run_stage2(os.path.join(w, "config.json"), os.path.join(d, "o"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("non-coding counterpart cannot be a MANE Select CDS target", r.stderr)
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
