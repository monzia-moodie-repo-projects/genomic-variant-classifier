"""The independent recheck passes an untouched Stage-2 run and reports a state edited after the run (with the receipt updated
to match, so only the semantic comparison can see it). Author: Monzia Moodie."""
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fixture  # noqa: E402

RECHECK = os.path.join(HERE, "..", "recheck_stage2.py")


def sha_of(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


class Recheck(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(dir=HERE)
        fixture.build(os.path.join(self.d, "w"))
        self.cfg = os.path.join(self.d, "w", "config.json")
        os.makedirs(os.path.join(self.d, "o"))
        r = subprocess.run([sys.executable, "-I", fixture.STAGE2, self.cfg, os.path.join(self.d, "o")], capture_output=True,
                           text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.out = json.loads(r.stdout)["out"]

    def tearDown(self):
        shutil.rmtree(self.d)

    def recheck(self, name):
        return subprocess.run([sys.executable, "-I", RECHECK, self.cfg, self.out, os.path.join(self.d, name)],
                              capture_output=True, text=True)

    def test_untouched_run_passes(self):
        r = self.recheck("a.json")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(json.loads(r.stdout)["passed"])

    def test_edited_state_is_reported(self):
        p = os.path.join(self.out, "arm_01_prescore.jsonl.gz")
        with gzip.open(p, "rb") as fh:
            lines = fh.read().split(b"\n")
        x = json.loads(lines[0])
        self.assertEqual(x["state"], "bound")
        x["state"], x["physical_row"] = "no_source_row", None
        lines[0] = json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
        data = b"\n".join(lines)
        with gzip.GzipFile(p, "wb", mtime=0) as fh:
            fh.write(data)
        rp = os.path.join(self.out, "stage2_receipt.json")
        with open(rp) as fh:
            rec = json.load(fh)
        rec["outputs"]["arm_01_prescore"].update(
            {"decompressed_sha256": hashlib.sha256(data).hexdigest(), "gz_sha256": sha_of(p)})
        with open(rp, "w") as fh:
            json.dump(rec, fh)
        r = self.recheck("b.json")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        with open(os.path.join(self.d, "b.json")) as fh:
            rep = json.load(fh)
        self.assertEqual(rep["disagreements"][0]["stage2"], ["no_source_row", None])

    def test_edited_extract_is_refused(self):
        p = os.path.join(self.out, "am_extract.tsv.gz")
        with gzip.open(p, "rb") as fh:
            data = fh.read().replace(b"K2Q", b"K2R", 1)
        with gzip.GzipFile(p, "wb", mtime=0) as fh:
            fh.write(data)
        rp = os.path.join(self.out, "stage2_receipt.json")
        with open(rp) as fh:
            rec = json.load(fh)
        rec["outputs"]["am_extract"].update(
            {"decompressed_sha256": hashlib.sha256(data).hexdigest(), "gz_sha256": sha_of(p)})
        with open(rp, "w") as fh:
            json.dump(rec, fh)
        r = self.recheck("c.json")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("am_extract differs from the independent pipeline", r.stderr)


if __name__ == "__main__":
    unittest.main()
