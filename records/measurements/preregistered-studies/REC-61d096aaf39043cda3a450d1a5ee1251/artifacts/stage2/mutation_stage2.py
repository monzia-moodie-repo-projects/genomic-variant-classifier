"""Mutation check for stage2.py: each mutant must make tests/test_stage2.py fail. Author: Monzia Moodie."""
import json, subprocess, sys
src = open("stage2.py").read()
MUTANTS = [
    ("rows00 = [r for r in allrows if (r[1][0] == \"MT\") == literal]", "rows00 = list(allrows)"),
    ("    if base != ref:\n        return \"reference_mismatch\"", "    if False:\n        return \"reference_mismatch\""),
    ("    if base not in BASES:\n        return \"reference_missing\"", "    if False:\n        return \"reference_missing\""),
    ("hits = [r for r in reach_rows if p2.get(r[1][6], (None,))[0] == t50]", "hits = list(reach_rows)"),
    ("    if len(hits) > 1:\n", "    if len(hits) > 2:\n"),
    ("ADMITTED = (\"AM_VERSION_EXACT\", \"AM_SEQUENCE_CERTIFIED_EQUIVALENT\")",
     "ADMITTED = (\"AM_VERSION_EXACT\", \"AM_SEQUENCE_CERTIFIED_EQUIVALENT\", \"AM_PROVENANCE_UNRESOLVED\")"),
    ("\"crosswalk:AM_VERSION_DIFFERS_NOT_EQUIVALENT\": True,", "\"crosswalk:AM_VERSION_DIFFERS_NOT_EQUIVALENT\": False,"),
    ("\"bind:INITIATION_CODON\": False,", "\"bind:INITIATION_CODON\": True,"),
    ("return f\"{release}:{ordinal + 1}\"", "return f\"{release}:{ordinal}\""),
    ("    if b.status.value != \"BOUND\":\n", "    if b.status.value not in (\"BOUND\", \"RESIDUE_OFFSET\"):\n"),
    ("    if refusal is not None:\n        return \"binding_refused\"", "    if False:\n        return \"binding_refused\""),
    ("        if t is None or tx.endswith(\"_PAR_Y\"):", "        if False:"),
    ("            if sense is None or peptide is None:", "            if sense is None:"),
    ("    if arm == \"01\" and chrom == \"MT\":", "    if False:"),
    ("        if cells[\"00\"][0] == \"observed_max\" and not literal:", "        if cells[\"10\"][0] == \"observed_max\" and not literal:"),
    ("        got = sha_file(cfg[\"paths\"][k])\n        require(got == cfg[\"pins\"][k]", "        got = sha_file(cfg[\"paths\"][k])\n        require(True"),
    ("require(hr.h.hexdigest() == pins[\"alphamissense\"]", "require(True or hr.h.hexdigest() == pins[\"alphamissense\"]"),
    ("    if xstate == \"AM_COUNTERPART_NONCODING\":", "    if False:"),
    ("        require(got[name] == want,", "        require(True,"),
    ("            require(cells[\"00\"][0] == \"default\" and cells[\"01\"][0] in", "            require(True or cells[\"01\"][0] in"),
    ("os.rename(out, final)", "pass"),
    ("st = \"observed_max\" if rr else \"default\"", "st = \"observed_max\" if len(rr) > 1 else \"default\""),
]
res = {}
try:
    for old, new in MUTANTS:
        assert src.count(old) == 1, old
        open("stage2.py", "w").write(src.replace(old, new))
        r = subprocess.run([sys.executable, "-W", "error", "-m", "unittest", "test_stage2"], cwd="tests",
                           capture_output=True, text=True, timeout=600)
        res[old.strip()[:70]] = "caught" if r.returncode else "SURVIVED"
finally:
    open("stage2.py", "w").write(src)
print(json.dumps(res, indent=1))
print(sum(v == "caught" for v in res.values()), "/", len(res))
