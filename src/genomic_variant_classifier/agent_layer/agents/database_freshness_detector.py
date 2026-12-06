"""
database_freshness_detector.py -- Monzia Moodie

Registry-driven upstream + local freshness detection. Pure logic (no BaseAgent / no SharedState) so it is
unit-testable with a mocked probe. Iterates monitoring.registry: for each PROBEABLE source it checks the
upstream for change vs a prior fingerprint; for EVERY source it checks local-asset presence/size and flags
known cruft (.OOMbak / .STALE_ / .pre_reviewstatus.bak / 78col.bak). Network calls degrade gracefully and
NEVER raise -- a failed probe yields status 'unreachable', not an exception (matches the agent-layer
convention of graceful external-I/O degradation).

A FIRST OBSERVATION IS NOT A CHANGE (AMS-M2, 2026-12-05). With no prior fingerprint there is nothing to compare
the observation with, so the detector reports 'first_observation', never 'changed'. MEASURED at 674a58bc: the
scheduled job runs on a hosted runner that starts with no state, so every probeable source was reported
'changed' ("first observation") every week -- `changes_detected` counted the sources that answered, not the
sources that changed. An unreachable result keeps the probe exception's type (`error_type`), so a reporting
boundary can name the observed condition instead of re-deriving it from prose.
"""
from __future__ import annotations

import ftplib
import hashlib
import json
import posixpath
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from genomic_variant_classifier.monitoring import registry as R

# upstream statuses
UNCHANGED = "unchanged"
CHANGED = "changed"
FIRST_OBSERVATION = "first_observation"   # observed, with no prior fingerprint to compare against
UNREACHABLE = "unreachable"
MANUAL_SKIP = "manual_skip"
# local statuses
PRESENT = "present"
MISSING = "missing"
CRUFT = "cruft"

_CRUFT_MARKERS = (".OOMbak", ".STALE_", ".pre_reviewstatus.bak", "78col.bak")


@dataclass
class UpstreamResult:
    key: str
    status: str
    previous: str | None
    current: str | None
    detail: str
    error_type: str | None = None   # the probe exception's class name, when the probe raised
    http_status: int | None = None  # the status the server ANSWERED with, when the probe raised urllib's HTTPError

    def as_dict(self) -> dict:
        return {"key": self.key, "status": self.status, "previous": self.previous, "current": self.current,
                "detail": self.detail, "error_type": self.error_type, "http_status": self.http_status}


@dataclass
class LocalResult:
    key: str
    path: str | None
    status: str
    size_bytes: int | None
    detail: str


def release_fingerprint(source: R.Source, names) -> tuple[str | None, str]:
    """The newest RELEASE file in a listing: the base name whose `release` group (source.release_pattern) is greatest.

    THE NEWEST NAME IS NOT THE NEWEST RELEASE (2026-12-05). The fingerprint was sorted(*.vcf.gz)[-1]. MEASURED in NCBI's
    vcf_GRCh38 listing: clinvar.vcf.gz, clinvar_20261129.vcf.gz, clinvar_20261129_papu.vcf.gz, clinvar_papu.vcf.gz -- the
    undated clinvar_papu.vcf.gz sorts last ('p' after '2'), so the fingerprint was that one name every week and no release
    could ever change it. No match, or two names sharing the greatest release, is no fingerprint (never a guess)."""
    if not source.release_pattern:
        raise ValueError("{}: an FTP_LISTING source declares no release_pattern".format(source.key))
    pattern = re.compile(source.release_pattern, re.ASCII)
    bases = [posixpath.basename(n) for n in names]
    releases = sorted((m.group("release"), b) for b in bases for m in [pattern.fullmatch(b)] if m is not None)
    detail = "{} name(s) listed; {} release file(s)".format(len(bases), len(releases))
    if not releases:
        return (None, detail)
    if len(releases) > 1 and releases[-1][0] == releases[-2][0]:
        return (None, detail + "; the newest release {!r} is named twice".format(releases[-1][0]))
    return (releases[-1][1], detail + "; newest {}".format(releases[-1][1]))


def _default_probe(source: R.Source) -> tuple[str | None, str]:
    """Return (fingerprint, detail) for a source's upstream. Raises on network failure (caller catches)."""
    method, url = source.check, source.upstream_url
    if method is R.Check.FTP_LISTING:
        rest = url[len("ftp://"):] if url.startswith("ftp://") else url
        host, _, path = rest.partition("/")
        with ftplib.FTP(host, timeout=20) as ftp:
            ftp.login()
            names = ftp.nlst("/" + path)
        return release_fingerprint(source, names)
    if method is R.Check.HTTP_ETAG:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=20) as resp:
            fp = resp.headers.get("ETag") or resp.headers.get("Last-Modified") or str(resp.status)
        return (fp, "etag/last-modified")
    if method is R.Check.HTTP_HASH:
        with urllib.request.urlopen(url, timeout=20) as resp:
            body = resp.read()
        return (hashlib.md5(body).hexdigest(), f"{len(body)} bytes")
    if method is R.Check.GITHUB_RELEASE:
        with urllib.request.urlopen(url, timeout=20) as resp:
            data = json.loads(resp.read())
        return (data.get("tag_name"), "github tag")
    return (None, "no automated probe")


def check_upstream(source: R.Source, last_seen: str | None, *, probe=_default_probe) -> UpstreamResult:
    if source.check is R.Check.MANUAL or not source.upstream_url:
        return UpstreamResult(source.key, MANUAL_SKIP, last_seen, None, "manual source -- no automated probe")
    try:
        current, detail = probe(source)
    except Exception as exc:  # graceful: a probe failure is 'unreachable', never raised
        # An HTTPError is a response: the server answered with a status (2026-12-05, AlphaFold 404 and LOVD 400). It keeps
        # that status so the reporting boundary can name it instead of calling the server unreachable.
        status = exc.code if isinstance(exc, urllib.error.HTTPError) and type(exc.code) is int else None
        return UpstreamResult(source.key, UNREACHABLE, last_seen, None, f"{type(exc).__name__}: {exc}",
                              error_type=type(exc).__name__, http_status=status)
    if current is None:
        return UpstreamResult(source.key, UNREACHABLE, last_seen, None, detail)
    if last_seen is None:
        return UpstreamResult(source.key, FIRST_OBSERVATION, None, current, f"first observation ({detail})")
    if str(current) != str(last_seen):
        return UpstreamResult(source.key, CHANGED, last_seen, current, f"changed ({detail})")
    return UpstreamResult(source.key, UNCHANGED, last_seen, current, detail)


def check_local(source: R.Source, *, root: str = ".") -> LocalResult:
    if not source.local_path:
        status = MISSING if source.verdict is R.Verdict.ACTIVE else PRESENT
        return LocalResult(source.key, None, status, None, "no local_path declared")
    p = Path(root) / source.local_path
    if not p.exists():
        return LocalResult(source.key, source.local_path, MISSING, None, "absent on disk")
    if p.is_file():
        size = p.stat().st_size
        parent = p.parent
    else:
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        parent = p
    cruft = [f.name for f in parent.glob("*") if any(m in f.name for m in _CRUFT_MARKERS)]
    if cruft:
        return LocalResult(source.key, source.local_path, CRUFT, size, f"present; cruft alongside: {sorted(cruft)[:3]}")
    return LocalResult(source.key, source.local_path, PRESENT, size, "present")


def scan(state_freshness: dict, *, root: str = ".", probe=_default_probe) -> dict:
    """Full registry scan. state_freshness = prior {key: {'last_seen': ...}}. Returns a report dict.

    'changes' holds only CHANGED results; 'first_observations' the results that had no prior fingerprint."""
    upstream, local, changes, first = [], [], [], []
    for s in R.all_sources():
        prev = (state_freshness.get(s.key) or {}).get("last_seen")
        ur = check_upstream(s, prev, probe=probe)
        upstream.append(ur)
        if ur.status == CHANGED:
            changes.append(ur)
        elif ur.status == FIRST_OBSERVATION:
            first.append(ur)
        local.append(check_local(s, root=root))
    return {"upstream": upstream, "local": local, "changes": changes, "first_observations": first}
