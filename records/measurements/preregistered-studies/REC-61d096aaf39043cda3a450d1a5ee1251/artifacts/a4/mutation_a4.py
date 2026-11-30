"""Mutation check for A4: each mutant of adjudication.py must fail test_adjudication. Author: Monzia Moodie."""
import pathlib, shutil, subprocess, sys, tempfile
SRC = pathlib.Path(__file__).with_name("adjudication.py").read_text()
TEST = pathlib.Path(__file__).with_name("test_adjudication.py")
MUTANTS = [
    ("witness.get(WITNESS[state]) is True", "bool(witness.get(WITNESS[state]))"),
    ('NEVER_CONCLUSIVE = {"reference_missing"}', "NEVER_CONCLUSIVE = set()"),
    ('"retention_upper": rate(b + u, h)', '"retention_upper": rate(b + a, h)'),
    ('    "binding_refused": "contradiction_demonstrated",\n', '    "binding_refused": "source_search_complete",\n'),
    ('if physical_rows is not None and decision.physical_row_id not in physical_rows:', 'if False:'),
    ('if decision.key in seen:', 'if False:'),
    ('if seen != expected_keys:', 'if False:'),
    ('    if state in IMPOSSIBLE_NUCLEAR:\n', '    if False:\n'),
    ('    if physical_row_id is not None:\n        raise ExecutionFailure', '    if False:\n        raise ExecutionFailure'),
    ('if unknown:', 'if False:'),
    ('elif decision.disposition == "execution_failure":', 'elif False:'),
    ('if decision.key[0] not in by_split:\n            raise', 'if False:\n            raise'),
]
caught = 0
for i, (old, new) in enumerate(MUTANTS, 1):
    assert SRC.count(old) == 1, (i, old)
    with tempfile.TemporaryDirectory() as d:
        pathlib.Path(d, "adjudication.py").write_text(SRC.replace(old, new))
        shutil.copy(TEST, d)
        r = subprocess.run([sys.executable, "-W", "error", "-m", "unittest", "-q", "test_adjudication"], cwd=d,
                           capture_output=True)
        caught += r.returncode != 0
        print(i, "CAUGHT" if r.returncode else "SURVIVED", new[:60].replace("\n", " "))
print(f"{caught}/{len(MUTANTS)} caught"); sys.exit(caught != len(MUTANTS))
