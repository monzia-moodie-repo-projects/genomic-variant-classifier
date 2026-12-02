"""The C2 comment renderer AS PUBLISHED from 2026-10-01 to 2026-12-02 ("v1"), frozen for replaying historical deliveries.

Owner decision 2026-12-02: keep historical implementations addressable, and replay a historical comment under the renderer that
produced it -- never under whatever renderer is current. This is the body of c2_protocol.render_comment at commit f1708612 (main
4f8030a9, tree 7602b6bf), copied without change except that it is a module of its own. Its fidelity is not asserted by this
file: it is established by the data -- tests/unit/test_c2_qualification_record.py replays every archived qualification delivery
through it BYTE FOR BYTE, and the eleven structured comments on issue #27 replayed byte for byte under the same text
(measured 2026-12-02). Identities (decision_material, delivery_id) are the versioned "gvc.decision/v1" / "gvc.delivery/v1"
definitions and are taken from the protocol.

Author: Monzia Moodie
"""
from __future__ import annotations

import json

from genomic_variant_classifier.source_monitor import c2_protocol as c2


def render_comment_v1(p, destination):
    key = c2.delivery_id(p, destination)
    s = p["subject"]
    # Indented JSON treats all finding strings as data, including Markdown, @mentions
    # and fake hidden markers. Escaping prevents raw "<!--" even inside data strings.
    material = json.dumps(c2.decision_material(p), ensure_ascii=True, sort_keys=True, indent=2)
    material = material.replace("<", "\\u003c").replace(">", "\\u003e").replace("@", "\\u0040")
    body = (
        "Source-monitor verifier decision\n\n"
        f"Run: https://github.com/{s['repository']}/actions/runs/{s['run_id']}"
        f"/attempts/{s['attempt']}\n\n"
        "These are the verifier's results about this run. Freshness is assessed at "
        "verification; this comment is not a live health indicator. Review items "
        "remain visible when observation or reconciliation failed. No automatic closure.\n\n"
        + "**Review items**\n\n"
        + ("\n".join("    " + json.dumps(item, ensure_ascii=True, sort_keys=True)
                    .replace("<", "\\u003c").replace(">", "\\u003e").replace("@", "\\u0040")
                    for item in p["decision"]["reviews"]) or "No bound review items in this decision.")
        + "\n\n<details><summary>Full decision and provenance</summary>\n\n"
        + "\n".join("    " + line for line in material.splitlines())
        + "\n\n</details>"
        + f"\n\n<!-- gvc:c2:v1:{key} -->\n"
    )
    c2.require(len(body.encode("utf-8")) <= 48000, "comment.too_large")
    return body
