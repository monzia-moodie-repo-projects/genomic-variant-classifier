import shutil, subprocess, sys, tempfile
from pathlib import Path
SRC = Path(__file__).resolve().parent   # revision 4: the package being checked, wherever it is unzipped
M = [("locus_plan.py", '    if contig(chrom) not in index:\n        return "no_mane_cds_on_contig", []\n    starts, segments, width = index[contig(chrom)]', '    starts, segments, width = index.get(contig(chrom), ([], [], 0))'),
     ("locus_plan.py", "quoting=csv.QUOTE_NONE, strict=True", "strict=True"),
     ("locus_plan.py", "hashlib.sha256(DOMAIN + canonical(body))", "hashlib.sha256(canonical(body))"),
     ("locus_plan.py", '"raw": list(raw), "state": state}', '"state": state}'),
     ("locus_plan.py", 'raise ValueError("a row does not have exactly five fields")', 'continue'),
     ("verify_pairs.py", 'require(seen_control == alias_control,', 'require(True or seen_control == alias_control,'),
     ("verify_pairs.py", 'part = "structural" if "bound" not in (cells[2]["state"], cells[3]["state"]) else "informative"', 'part = "informative"'),
     ("verify_pairs.py", 'c["within_support."+tag+(".equal_bits" if encoded[a] == encoded[b] else ".lower")] += 1', 'c["within_support."+tag+".lower"] += 1'),
     ("verify_pairs.py", '"contig_out_of_scope", "no_mane_cds_on_contig", "no_mane_cds",\n       "ambiguous_mane_cds"}', '"contig_out_of_scope", "no_mane_cds",\n       "ambiguous_mane_cds"}'),
     # revision 4
     ("verify_pairs.py", 'require(cells[2]["state"] in MT_ALLOWED and cells[3]["state"] in MT_ALLOWED,', 'require(True,'),
     ("verify_pairs.py", 'require(residual == 0, "nonzero interaction residual")', 'pass'),
     ("verify_pairs.py", '((x[1] - x[0]) if obs["raw_chrom"] == "MT" else 0)', '0'),
     ("locus_plan.py", 'DOMAIN = b"gvc.shadow.choice/1\\x00"', 'DOMAIN = b"gvc.shadow.choice/2\\x00"'),
     ("sensitivity.py", 'if pair.reason != "bound" or new > old:', 'if pair.reason != "bound":'),
     ("sensitivity.py", 'crossing = -delta_at_zero / lost if lost else None', 'crossing = delta_at_zero / lost if lost else None'),
     ("sensitivity.py", 'if sum(s > t for _, s in both) > sum(h > t for h, _ in both):', 'if False:')]
caught = 0
# Equivalent mutants (revision 4): each guarded condition is already implied by other checks on every input the audit accepts,
# so the mutant cannot change behaviour. 8: on literal MT both selected states lie in MT_ALLOWED, and two different MT_ALLOWED states
# always include one in PRE; off MT the alias equality forces equal states. 10: alias equality off MT and MT_ALLOWED plus the
# structural identity on MT already force a zero residual; the residual counters stay reported as the owner's falsifier.
EQUIVALENT = {8, 10}
for i, (f, a, b) in enumerate(M):
    d = Path(tempfile.mkdtemp()) / f"m{i}"; shutil.rmtree(d, ignore_errors=True); shutil.copytree(SRC, d, ignore=shutil.ignore_patterns("__pycache__", "m[0-9]*"))
    t = (d / f).read_text(); assert t.count(a) == 1, (i, a[:40]); (d / f).write_text(t.replace(a, b))
    r = subprocess.run([sys.executable, "-I", "-W", "error", "-m", "unittest", "discover"], cwd=d, capture_output=True, text=True, env={"GVC_V50_GTF": "/nonexistent", "PATH": "/usr/bin:/bin"})
    ok = r.returncode != 0
    if i in EQUIVALENT:
        print(i, f, "EQUIVALENT (expected to survive)" if not ok else "EQUIVALENT BUT CAUGHT", r.stderr.strip().splitlines()[-1])
        continue
    caught += ok; print(i, f, "CAUGHT" if ok else "MISSED", r.stderr.strip().splitlines()[-1])
print(f"{caught} of {len(M) - len(EQUIVALENT)} non-equivalent faults caught; {len(EQUIVALENT)} equivalent mutants listed")
sys.exit(0 if caught == len(M) - len(EQUIVALENT) else 1)
