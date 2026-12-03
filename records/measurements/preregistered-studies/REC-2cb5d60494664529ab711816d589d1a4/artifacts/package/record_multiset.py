"""Order-independent, streaming digest of a multiset of census records (Author: Monzia Moodie).

D(S) = sum over records r in S of SHA-256(canonical(r)) mod 2^256 (the additive multiset hash of Clarke et al., 2003;
the same construction as LtHash at one lane). Equal multisets give equal digests in any order and in constant memory;
records are canonical JSON so the streaming census and the SQL reference cannot differ by formatting. It is a SCREEN,
not the authority: the authority remains the exact record comparison (both anti-joins empty), as the owner ruled."""
from __future__ import annotations

import hashlib
import json
from typing import Iterable

MOD = 1 << 256
FIELDS = ("observation_id", "disposition", "reason")


def canonical(record: dict) -> bytes:
    if set(record) != set(FIELDS) or any(type(record[k]) is not str or not record[k].strip() for k in FIELDS):
        raise ValueError(f"a census record is exactly {FIELDS}, each a nonblank str: {record!r}")
    return json.dumps({k: record[k] for k in FIELDS}, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def multiset_digest(records: Iterable[dict]) -> tuple[int, str]:
    total, n, seen = 0, 0, set()
    for r in records:
        b = canonical(r)
        if r["observation_id"] in seen:
            raise ValueError(f"observation {r['observation_id']!r} emitted twice: one record per source observation")
        seen.add(r["observation_id"])
        total = (total + int.from_bytes(hashlib.sha256(b).digest(), "big")) % MOD
        n += 1
    return n, f"{total:064x}"


def exact_difference(left: Iterable[dict], right: Iterable[dict]) -> tuple[list[bytes], list[bytes]]:
    a = {canonical(r) for r in left}; b = {canonical(r) for r in right}
    return sorted(a - b), sorted(b - a)
