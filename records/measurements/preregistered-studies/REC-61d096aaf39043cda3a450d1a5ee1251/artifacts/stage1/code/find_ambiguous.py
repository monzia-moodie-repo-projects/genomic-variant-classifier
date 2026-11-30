"""Find one GRCh38 position covered by two distinct MANE_Select CDS (for the Stage-1 test), using revision 4's own index builder."""
import gzip, sys, importlib.util
spec = importlib.util.spec_from_file_location("lp", sys.argv[1]); lp = importlib.util.module_from_spec(spec); spec.loader.exec_module(lp)
with gzip.open(sys.argv[2], "rt", encoding="utf-8") as f:
    idx = lp.build_index(f)
starts, segs, width = idx["1"]
for lo, hi, g, tx, st in segs:
    for pos in (lo, hi):
        s, hits = lp.decide(idx, "GRCh38", "1", pos, "A", "C")
        if s == "ambiguous_mane_cds":
            print("1", pos, hits); sys.exit(0)
