"""Release receipt for a shadow-comparison candidate: verify archive and members, then run its tests (with the real GTF), its
mutation check and its chrM control from a FRESH unzip, and record every disposition. Author: Monzia Moodie."""
import hashlib, json, os, platform, re, subprocess, sys, tempfile, zipfile
from pathlib import Path
archive, gtf, gtf_pin = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sha = lambda b: hashlib.sha256(b).hexdigest()
root = Path(tempfile.mkdtemp())
with zipfile.ZipFile(archive) as z:
    members = {i.filename: sha(z.read(i)) for i in z.infolist() if not i.is_dir()}
    z.extractall(root)
pkg = root / sorted({m.split("/")[0] for m in members})[0]
env = dict(os.environ, GVC_V50_GTF=str(gtf))
def run(args, **kw):
    r = subprocess.run([sys.executable, "-I", "-W", "error", *args], cwd=pkg, capture_output=True, text=True, **kw)
    return r.returncode, r.stdout, r.stderr
code_t, _, err_t = run(["-m", "unittest", "discover", "-v"], env=env)
code_m, out_m, _ = run(["mutation_check.py"])
code_c, out_c, _ = run(["chrm_control.py", str(gtf), gtf_pin])
tests = re.findall(r"^(test_\w+) \(([\w.]+)\) \.\.\. (\w+)", err_t, re.M)
receipt = {
    "schema": "gvc.shadow.release-receipt/1", "archive": archive.name, "archive_sha256": sha(archive.read_bytes()),
    "members": members, "python": sys.version.split()[0], "platform": platform.platform(),
    "gtf_sha256": sha(gtf.read_bytes()), "gtf_pin_matches": sha(gtf.read_bytes()) == gtf_pin,
    "tests": {"exit_code": code_t, "summary": err_t.strip().splitlines()[-1], "ran": len(tests),
              "dispositions": {f"{c}.{n}": s for n, c, s in tests}},
    "real_gtf_test": {f"{c}.{n}": s for n, c, s in tests if n == "test_pinned_v50_has_no_mitochondrial_mane_select_cds"},
    "mutation_check": {"exit_code": code_m, "lines": out_m.strip().splitlines()},
    "chrm_control": {"exit_code": code_c, "result": json.loads(out_c) if code_c == 0 else out_c},
}
receipt["passed"] = code_t == 0 and code_m == 0 and code_c == 0 and receipt["gtf_pin_matches"] and all(
    v == "ok" for v in receipt["real_gtf_test"].values()) and len(receipt["real_gtf_test"]) == 1
print(json.dumps(receipt, indent=1, sort_keys=True))
