"""Consumer-side isolation check (owner ruling of 2026-11-25): prove that no fitting, serving, admission or claims module can
acquire a research result by importing it. Scans Python sources under a tree with the AST (no code is executed) and lists
every import of a research package, with the file and line. Author: Monzia Moodie.
Usage: python3 -I -m gvc_stage2b_aj.isolation SRC_ROOT [ALLOWED_DIR ...]"""
from __future__ import annotations

import ast
import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

RESEARCH_PACKAGES = ("gvc_stage2b_ah", "gvc_stage2b_ai", "gvc_stage2b_aj")


def research_importers(src_root: str | Path, allowed: tuple[str, ...] = ()) -> list[dict]:
    root = Path(src_root).resolve()
    found = []
    for f in sorted(root.rglob("*.py")):
        rel = f.relative_to(root).as_posix()
        if any(rel == a or rel.startswith(a.rstrip("/") + "/") for a in allowed):
            continue
        try:
            tree = ast.parse(f.read_bytes(), filename=str(f))
        except SyntaxError as exc:
            found.append({"file": rel, "line": exc.lineno, "import": "UNPARSEABLE"})
            continue
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            for n in names:
                if n.split(".")[0] in RESEARCH_PACKAGES or any(p in n.split(".") for p in RESEARCH_PACKAGES):
                    found.append({"file": rel, "line": node.lineno, "import": n})
    return found


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    hits = research_importers(sys.argv[1], tuple(sys.argv[2:]))
    print(json.dumps({"root": sys.argv[1], "research_importers": hits}, indent=1))
    sys.exit(1 if hits else 0)
