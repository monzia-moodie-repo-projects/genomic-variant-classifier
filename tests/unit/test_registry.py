"""test_registry.py -- Monzia Moodie

Integrity tests for monitoring/registry.py (the data-source single-source-of-truth). These enforce the
invariants that keep it honest: keys unique+lowercase; a probe is configured iff a real URL exists (no
fabricated URLs -- the no-guessing rule); an ACTIVE source has a local asset; critical_assets() is exactly
the ACTIVE local paths and all are repo-relative.
"""
from genomic_variant_classifier.monitoring import registry as R


def test_keys_unique_and_lowercase():
    keys = [s.key for s in R.all_sources()]
    assert len(keys) == len(set(keys)), "duplicate registry keys"
    assert all(k == k.lower() and k.strip() == k for k in keys)


def test_corpus_is_comprehensive():
    # the registry must span the whole corpus, not the old 4-source hardcoded set
    assert len(R.all_sources()) >= 20
    must_have = {"clinvar", "dbnsfp", "spliceai", "alphamissense", "gnomad",
                 "gnomad_constraint", "lovd", "string", "uniprot", "finngen", "dbsnp"}
    assert must_have.issubset({s.key for s in R.all_sources()})


def test_probe_invariant_no_fabricated_urls():
    # check == MANUAL  <=>  upstream_url is None  (a MANUAL source must NOT carry a guessed URL)
    for s in R.all_sources():
        if s.check is R.Check.MANUAL:
            assert s.upstream_url is None, f"{s.key}: MANUAL but has a URL"
        else:
            assert s.upstream_url, f"{s.key}: {s.check} but no URL"


def test_probeable_are_exactly_non_manual_with_url():
    pr = R.probeable()
    assert pr, "expected at least one probeable source"
    assert all(s.check is not R.Check.MANUAL and s.upstream_url for s in pr)
    assert "clinvar" in {s.key for s in pr} and "alphamissense" in {s.key for s in pr}


def test_active_sources_have_local_assets():
    for s in R.by_verdict(R.Verdict.ACTIVE):
        assert s.local_path, f"{s.key}: ACTIVE but no local_path"


def test_critical_assets_are_active_local_paths_repo_relative():
    ca = R.critical_assets()
    assert ca == [s.local_path for s in R.by_verdict(R.Verdict.ACTIVE) if s.local_path]
    for p in ca:
        assert p.startswith("data"), f"{p}: not repo-relative"
        assert "\\" not in p and not p.startswith("/"), f"{p}: must use forward slashes / be relative"


def test_by_key_roundtrip_and_keyerror():
    assert R.by_key("clinvar").name == "ClinVar"
    try:
        R.by_key("no_such_source")
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError")


def test_enum_membership_valid():
    for s in R.all_sources():
        assert isinstance(s.category, R.Category)
        assert isinstance(s.verdict, R.Verdict)
        assert isinstance(s.check, R.Check)


def test_known_stale_items_are_flagged_in_notes():
    # the audit found these; the registry must record them so they aren't silently forgotten
    assert "v4.0" in R.by_key("gnomad").notes and "STALE" in R.by_key("gnomad").notes
    assert "TYPO" in R.by_key("finngen").notes and "R12" in R.by_key("finngen").notes
    assert "DUP" in R.by_key("spliceai").notes


# -- 2026-12-05: a probe observes its OWN source's release ----------------------------------------------------------

def test_a_release_pattern_exactly_where_a_listing_is_probed():
    import re
    for s in R.all_sources():
        if s.check is R.Check.FTP_LISTING:
            assert s.release_pattern, f"{s.key}: an FTP listing needs a release_pattern"
            assert "release" in re.compile(s.release_pattern).groupindex, f"{s.key}: no named group 'release'"
        else:
            assert s.release_pattern is None, f"{s.key}: release_pattern without an FTP listing"


def test_no_two_probed_sources_observe_the_same_object():
    """THE INVERTED WITNESS. Until 2026-12-05 gnomad_constraint probed gnomad's exome chr1 index: one object, two sources."""
    urls = [s.upstream_url for s in R.probeable()]
    assert len(urls) == len(set(urls)), sorted(u for u in urls if urls.count(u) > 1)


def test_the_probed_sources_are_the_ones_observed_to_answer():
    """Owner observations 2026-12-05 17:59Z: AlphaFold 404, LOVD 400 (twice each); gnomad_constraint probed another
    source's object. A probe that cannot answer would make every scheduled run exit 2 whatever the baseline holds."""
    assert [s.key for s in R.probeable()] == ["clinvar", "alphamissense", "gnomad", "esm2"]
    for key in ("alphafold", "lovd", "gnomad_constraint"):
        s = R.by_key(key)
        assert s.check is R.Check.MANUAL and s.upstream_url is None and "2026-12-05" in s.notes
