"""test_database_freshness_detector.py -- Monzia Moodie

Unit tests for the registry-driven freshness detector. Network is mocked via the injectable `probe` so the
tests are hermetic. Covers: changed / unchanged / first-observation / unreachable / manual_skip upstream
classification, and present / missing / cruft local classification, plus a full scan over the real registry.
"""
import pytest

from genomic_variant_classifier.monitoring import registry as R
from genomic_variant_classifier.agent_layer.agents import database_freshness_detector as D


def _src(key="alphamissense"):
    return R.by_key(key)  # a real HTTP_ETAG (probeable) source


def test_upstream_manual_skip():
    s = R.by_key("dbnsfp")  # MANUAL
    r = D.check_upstream(s, last_seen="x")
    assert r.status == D.MANUAL_SKIP and r.current is None


def test_upstream_first_observation_is_not_a_change():
    # AMS-M2: with no prior fingerprint there is nothing to compare with. This test used to require CHANGED.
    r = D.check_upstream(_src(), last_seen=None, probe=lambda s: ("etag-1", "ok"))
    assert r.status == D.FIRST_OBSERVATION and r.current == "etag-1" and r.previous is None


def test_upstream_unchanged():
    r = D.check_upstream(_src(), last_seen="etag-1", probe=lambda s: ("etag-1", "ok"))
    assert r.status == D.UNCHANGED


def test_upstream_changed():
    r = D.check_upstream(_src(), last_seen="etag-1", probe=lambda s: ("etag-2", "ok"))
    assert r.status == D.CHANGED and r.previous == "etag-1" and r.current == "etag-2"


def test_upstream_unreachable_on_probe_exception():
    def boom(s):
        raise OSError("network down")
    r = D.check_upstream(_src(), last_seen="etag-1", probe=boom)
    assert r.status == D.UNREACHABLE and "OSError" in r.detail  # never raises
    assert r.error_type == "OSError"                             # AMS-M2: the observed condition is kept


def test_upstream_unreachable_on_none_fingerprint():
    r = D.check_upstream(_src(), last_seen="x", probe=lambda s: (None, "empty"))
    assert r.status == D.UNREACHABLE


def test_local_missing(tmp_path):
    r = D.check_local(R.by_key("spliceai"), root=str(tmp_path))
    assert r.status == D.MISSING


def test_local_present(tmp_path):
    s = R.by_key("spliceai")
    p = tmp_path / s.local_path
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x" * 10)
    r = D.check_local(s, root=str(tmp_path))
    assert r.status == D.PRESENT and r.size_bytes == 10


def test_local_cruft_detected(tmp_path):
    s = R.by_key("dbnsfp")
    p = tmp_path / s.local_path
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x")
    (p.parent / "dbnsfp_full_index.parquet.OOMbak").write_bytes(b"stale")  # the real cruft we found
    r = D.check_local(s, root=str(tmp_path))
    assert r.status == D.CRUFT and "OOMbak" in r.detail


def test_scan_over_real_registry_no_network():
    # mock every probe so no real network; with no prior state every probeable source is a FIRST OBSERVATION,
    # and none is a change (AMS-M2: this test used to require that all of them were 'changed')
    rep = D.scan({}, root="/nonexistent", probe=lambda s: ("fp", "mock"))
    assert len(rep["upstream"]) == len(R.all_sources())
    probeable_keys = {s.key for s in R.probeable()}
    assert rep["changes"] == []
    assert {u.key for u in rep["first_observations"]} == probeable_keys
    manual = [u for u in rep["upstream"] if u.status == D.MANUAL_SKIP]
    assert len(manual) == len(R.all_sources()) - len(probeable_keys)


# -- 2026-12-05: each probe must observe what it claims ------------------------------------------------------------
# The fixtures replace ONLY the network object (ftplib.FTP, urllib.request.urlopen); every test runs the real _default_probe
# and check_upstream, so no fixture can bypass the code that selects the fingerprint.

#: MEASURED 2026-12-05T18:03:45Z: https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/ (listing SHA-256 5f96a9b1...), the
#: .vcf.gz names as ftplib's nlst returned them in the owner's observation (full paths).
_D = "/pub/clinvar/vcf_GRCh38/"
CLINVAR_20261205 = [_D + n for n in ("archive_1.0", "archive_2.0", "weekly", "clinvar.vcf.error.txt", "clinvar.vcf.gz",
                                     "clinvar.vcf.gz.md5", "clinvar.vcf.gz.tbi", "clinvar_20261129.vcf.error.txt",
                                     "clinvar_20261129.vcf.gz", "clinvar_20261129.vcf.gz.md5", "clinvar_20261129.vcf.gz.tbi",
                                     "clinvar_20261129_papu.vcf.gz", "clinvar_20261129_papu.vcf.gz.md5",
                                     "clinvar_20261129_papu.vcf.gz.tbi", "clinvar_papu.vcf.gz", "clinvar_papu.vcf.gz.md5",
                                     "clinvar_papu.vcf.gz.tbi")]
#: The same folder one weekly release later (the dated files replaced; the undated names stay).
CLINVAR_NEXT_WEEK = [n.replace("20261129", "20261206") for n in CLINVAR_20261205]


def _fake_ftp(monkeypatch, names):
    class FakeFTP:
        def __init__(self, host, timeout=None):
            assert host == "ftp.ncbi.nlm.nih.gov"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def login(self):
            return "230"

        def nlst(self, path):
            assert path == _D
            return list(names)
    monkeypatch.setattr(D.ftplib, "FTP", FakeFTP)


def test_clinvar_fingerprint_is_the_newest_dated_release_not_the_newest_name(monkeypatch):
    """THE INVERTED WITNESS. The old selection, sorted(*.vcf.gz)[-1], gives the undated clinvar_papu.vcf.gz here."""
    assert sorted(n for n in CLINVAR_20261205 if n.endswith(".vcf.gz"))[-1] == _D + "clinvar_papu.vcf.gz"
    _fake_ftp(monkeypatch, CLINVAR_20261205)
    fp, detail = D._default_probe(R.by_key("clinvar"))
    assert fp == "clinvar_20261129.vcf.gz" and "1 release file(s)" in detail


def test_a_weekly_clinvar_release_is_a_change(monkeypatch):
    """THE INVERTED WITNESS. Under the old selection both weeks gave clinvar_papu.vcf.gz: 'unchanged' forever."""
    _fake_ftp(monkeypatch, CLINVAR_NEXT_WEEK)
    r = D.check_upstream(R.by_key("clinvar"), last_seen="clinvar_20261129.vcf.gz")
    assert r.status == D.CHANGED and r.current == "clinvar_20261206.vcf.gz"


def test_a_listing_without_a_release_file_has_no_fingerprint(monkeypatch):
    _fake_ftp(monkeypatch, [_D + "clinvar.vcf.gz", _D + "clinvar_papu.vcf.gz"])
    r = D.check_upstream(R.by_key("clinvar"), last_seen="clinvar_20261129.vcf.gz")
    assert r.status == D.UNREACHABLE and r.error_type is None and "0 release file(s)" in r.detail


def test_two_names_for_the_newest_release_are_no_fingerprint():
    s = R.by_key("clinvar")
    fp, detail = D.release_fingerprint(s, ["/a/clinvar_20261129.vcf.gz", "/b/clinvar_20261129.vcf.gz"])
    assert fp is None and "named twice" in detail


@pytest.mark.parametrize("name", ["clinvar_2026112.vcf.gz", "clinvar_20261129.vcf.gz.tbi", "xclinvar_20261129.vcf.gz",
                                  "clinvar_20261129_papu.vcf.gz", "clinvar_\uff12\uff10\uff12\uff16\uff11\uff11\uff12\uff19.vcf.gz"])
def test_only_an_exact_ascii_release_name_matches(name):
    assert D.release_fingerprint(R.by_key("clinvar"), [name])[0] is None


def test_an_answered_http_error_keeps_its_status(monkeypatch):
    """2026-12-05: AlphaFold answered 404 and LOVD 400. The status is a response, kept as a number."""
    import io
    import urllib.error

    def answered(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b""))
    monkeypatch.setattr(D.urllib.request, "urlopen", answered)
    r = D.check_upstream(R.by_key("alphamissense"), last_seen="x")
    assert (r.status, r.error_type, r.http_status) == (D.UNREACHABLE, "HTTPError", 404)
    assert r.as_dict()["http_status"] == 404


def test_a_transport_failure_has_no_http_status():
    def boom(s):
        raise OSError("network down")
    assert D.check_upstream(_src(), last_seen="x", probe=boom).http_status is None
