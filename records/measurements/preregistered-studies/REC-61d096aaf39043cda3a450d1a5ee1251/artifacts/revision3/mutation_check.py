import shutil, subprocess, sys
from pathlib import Path
SRC = Path("/tmp/claude-0/s1x/an/v3")
M = [("locus_plan.py", '    if contig(chrom) not in index:\n        return "no_mane_cds_on_contig", []\n    starts, segments, width = index[contig(chrom)]', '    starts, segments, width = index.get(contig(chrom), ([], [], 0))'),
     ("locus_plan.py", "quoting=csv.QUOTE_NONE, strict=True", "strict=True"),
     ("locus_plan.py", "hashlib.sha256(DOMAIN + canonical(body))", "hashlib.sha256(canonical(body))"),
     ("locus_plan.py", '"raw": list(raw), "state": state}', '"state": state}'),
     ("locus_plan.py", 'raise ValueError("a row does not have exactly five fields")', 'continue'),
     ("verify_pairs.py", 'require(seen_control == alias_control,', 'require(True or seen_control == alias_control,'),
     ("verify_pairs.py", 'part = "structural" if "bound" not in (cells[2]["state"], cells[3]["state"]) else "informative"', 'part = "informative"'),
     ("verify_pairs.py", 'c["within_support."+tag+(".equal_bits" if encoded[a] == encoded[b] else ".lower")] += 1', 'c["within_support."+tag+".lower"] += 1'),
     ("verify_pairs.py", '"contig_out_of_scope", "no_mane_cds_on_contig", "no_mane_cds",\n       "ambiguous_mane_cds"}', '"contig_out_of_scope", "no_mane_cds",\n       "ambiguous_mane_cds"}')]
caught = 0
for i, (f, a, b) in enumerate(M):
    d = Path(f"/tmp/claude-0/s1x/an/mut/m{i}"); shutil.rmtree(d, ignore_errors=True); shutil.copytree(SRC, d, ignore=shutil.ignore_patterns("__pycache__"))
    t = (d / f).read_text(); assert t.count(a) == 1, (i, a[:40]); (d / f).write_text(t.replace(a, b))
    r = subprocess.run([sys.executable, "-I", "-W", "error", "-m", "unittest", "discover"], cwd=d, capture_output=True, text=True, env={"GVC_V50_GTF": "/nonexistent", "PATH": "/usr/bin:/bin"})
    ok = r.returncode != 0; caught += ok; print(i, f, "CAUGHT" if ok else "MISSED", r.stderr.strip().splitlines()[-1])
print(f"{caught} of {len(M)} faults caught")
