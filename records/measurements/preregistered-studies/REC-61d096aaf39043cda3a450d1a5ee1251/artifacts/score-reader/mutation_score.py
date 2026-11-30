"""Mutation check for score_pass.py: each mutant must make tests/test_score_pass.py fail. Author: Monzia Moodie."""
import json, subprocess, sys
src = open("score_pass.py").read()
MUTANTS = [
    ('        f1m, f1v = verify_f1(cfg, f1, f1_sha, tsq, tsq_sha, tsr, tsr_sha, me, cfg_sha)\n', '        f1m, f1v = {}, {}\n'),
    ('    require(sr["script_sha256"] == me, "F1 does not name this score reader")', '    pass'),
    ('    require(m["stage2"]["receipt_sha256"] == cfg["pins"]["stage2_receipt"], "F1 does not name this Stage-2 receipt")', '    pass'),
    ('            require(struct.pack("<d", narrow) == struct.pack("<d", value), f"stored value at {vid} is not binary32-exact")', '            pass'),
    ('cand[k]["rows_" + ("00" if a == "00" else "10")]', 'cand[k]["rows_10"]'),
    ('    require(hashlib.sha256(data).hexdigest() == f1_sha.lower() and len(f1_sha) == 64, "F1 bytes differ from the given digest")', '    pass'),
    ('identity["unique_maximizer" if maxers == [br] else', 'identity["unique_maximizer" if True else'),
    ('                        need[n] = f32_hex(f32(v))', '                        need[n] = f32_hex(f32(v * 0.999))'),
]
res = {}
try:
    for old, new in MUTANTS:
        assert src.count(old) == 1, old
        open("score_pass.py", "w").write(src.replace(old, new))
        r = subprocess.run([sys.executable, "-W", "error", "-m", "unittest", "test_score_pass"], cwd="tests",
                           capture_output=True, text=True, timeout=900)
        res[old.strip()[:80]] = "caught" if r.returncode else "SURVIVED"
finally:
    open("score_pass.py", "w").write(src)
print(json.dumps(res, indent=1)); print(sum(v == "caught" for v in res.values()), "/", len(res))
