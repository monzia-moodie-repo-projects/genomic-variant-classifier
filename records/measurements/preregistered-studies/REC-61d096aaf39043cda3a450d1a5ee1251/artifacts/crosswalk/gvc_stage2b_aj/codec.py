"""Schema-bound, type-preserving, injective membership keys (delivery ah, 2026-11-25; owner ruling repair 2).

policy/2's `membership_key` joined `str()` forms with tabs, so ("row", 1) and ("row", "1") produced the same bytes, and a
carriage return, a NUL or an empty key could enter (owner probe of 2026-11-25, reproduced in delivery ah). Here every ledger
declares a frozen schema (name, version, ordered typed fields); a key is the canonical JSON array
[schema_id, v1, ..., vn], whose encoding preserves the type of every value (1 -> `1`, "1" -> `"1"`). Decoding re-encodes and
refuses any byte string that is not the canonical encoding, so opaque or hand-made bytes cannot be smuggled into a stream.
The same bytes are used for sorting, equality and digesting. Author: Monzia Moodie.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from typing import Iterable

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[\x21-\x7e]+\Z")          # printable ASCII without space; no tab, CR, LF, NUL


class CodecRefusal(ValueError):
    """A key or stream cannot be interpreted without guessing."""


@dataclass(frozen=True, slots=True)
class KeySchema:
    name: str
    version: int
    fields: tuple[tuple[str, type], ...]

    def __post_init__(self):
        if type(self.name) is not str or _TOKEN.fullmatch(self.name) is None:
            raise CodecRefusal("schema name must be a printable ASCII token")
        if type(self.version) is not int or self.version < 1:
            raise CodecRefusal("schema version must be a positive int")
        if type(self.fields) is not tuple or not self.fields:
            raise CodecRefusal("a schema needs at least one field")
        names = [f[0] for f in self.fields]
        if len(set(names)) != len(names) or any(t not in (int, str) for _, t in self.fields):
            raise CodecRefusal("field names must be unique and each field must be int or str")

    @property
    def schema_id(self) -> str:
        return f"{self.name}/{self.version}"

    def encode(self, *values) -> bytes:
        if len(values) != len(self.fields):
            raise CodecRefusal(f"{self.schema_id}: arity {len(values)} != {len(self.fields)}")
        for (fname, ftype), v in zip(self.fields, values):
            if ftype is int:
                if type(v) is not int or v < 0:        # bool is refused: type(True) is bool, not int
                    raise CodecRefusal(f"{self.schema_id}.{fname}: non-negative int required, got {v!r}")
            elif type(v) is not str or _TOKEN.fullmatch(v) is None:
                raise CodecRefusal(f"{self.schema_id}.{fname}: printable ASCII token required, got {v!r}")
        return json.dumps([self.schema_id, *values], ensure_ascii=True, separators=(",", ":")).encode("ascii")

    def decode(self, key: bytes) -> tuple:
        if type(key) is not bytes:
            raise CodecRefusal("keys are bytes")
        try:
            value = json.loads(key.decode("ascii"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CodecRefusal("undecodable key") from exc
        if type(value) is not list or not value or value[0] != self.schema_id:
            raise CodecRefusal(f"key does not belong to {self.schema_id}")
        values = tuple(value[1:])
        if self.encode(*values) != key:
            raise CodecRefusal("non-canonical key bytes")
        return values


def verify_membership(schema: KeySchema, expected: Iterable[bytes], observed: Iterable[bytes]) -> dict:
    """Exact two-sided membership of two strictly increasing canonical key streams, O(1) memory. Every key on BOTH sides is
    decoded and re-encoded under `schema`; a duplicate, an unsorted key, a substitution, a type change or a length
    difference on either side is a refusal. Returns the member count and a digest of the agreed key sequence."""
    if type(schema) is not KeySchema:
        raise CodecRefusal("typed schema required")
    end = object()
    ex, ob = iter(expected), iter(observed)
    h = hashlib.sha256(b"gvc.ah.membership/1\0" + schema.schema_id.encode("ascii") + b"\0")
    prev = None
    n = 0
    while True:
        x, y = next(ex, end), next(ob, end)
        if x is end and y is end:
            return {"schema": schema.schema_id, "members": n, "digest": h.hexdigest()}
        if x is end or y is end:
            raise CodecRefusal(f"membership differs after {n} common keys: one stream ended")
        schema.decode(x)
        schema.decode(y)
        if x != y:
            raise CodecRefusal(f"membership differs at key {n}: expected {x[:96]!r}, observed {y[:96]!r}")
        if prev is not None and not prev < x:
            raise CodecRefusal(f"stream not strictly increasing at key {n} (unsorted or duplicated)")
        h.update(x + b"\n")
        prev, n = x, n + 1
