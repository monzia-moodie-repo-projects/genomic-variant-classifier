"""The set-ax repair of the analysis contract's independence relationships, through the contract and the claims authority
(owner rulings 410b9765 and 3bebb5f6, 2026-11-30). Each test inverts a registered defect's witness, which this repair removed
together with its registration. Author: Monzia Moodie."""
from __future__ import annotations

import inspect
import json

import pytest

from genomic_variant_classifier.inference import analysis_contract as ac
from genomic_variant_classifier.inference.exact_confirmation import InferenceError
from genomic_variant_classifier.information_sources import claims as cl

H = "a" * 64
SCOPE = {"model": "m1", "fit": "f1", "population": "p1", "split": "s1", "endpoint": "e1", "regime": "r1"}
P = ac.Relationship.PARTICIPANT_OVERLAP
R = ac.Relationship.EVIDENCE_REUSE_IN_ASCERTAINMENT
O = ac.Overlap


def _draft(independence, names=("burden", "trans")):
    inputs = tuple(ac.InputSource(n, "r1", f"{i:064x}", 10, "def", "p") for i, n in enumerate(names, start=1))
    return ac.DraftContract(
        analysis_id="witness", unresolved=(), target=ac.Target("asthma", "UKB EUR", "H", "independent recovery"),
        inputs=inputs, families=ac.Families(("G1",), (("G1", ("E1",)),), "unscored"),
        execution=ac.Execution("c" * 40, "pkg", "env", "backend"),
        evaluation=ac.Evaluation(20, "dandelion", "burden", "rank", "ref", "assay", ()),
        independence=independence, exposure_failure_policy=ac.ExposureFailurePolicy())


def _code(call):
    with pytest.raises(InferenceError) as exc:
        call()
    return exc.value.code


def _i(left, right, rel=P, state=O.DOCUMENTED_DISJOINT, basis=("cohort lists",)):
    return ac.Independence(left, right, rel, state, basis)


# CONTRACT-RELATIONSHIP-UNDECLARED-PARTY-1 ---------------------------------------------------------------------------
def test_an_undeclared_party_fails_at_the_contract_boundary():
    assert _code(lambda: _draft((_i("ghostA", "ghostB"),)).seal()) == "independence_undeclared_party"
    assert _code(lambda: _draft((_i("burden", "ghost"),)).seal()) == "independence_undeclared_party"


# CONTRACT-RELATIONSHIP-DUPLICATE-1 ----------------------------------------------------------------------------------
def test_an_exact_duplicate_fails_and_so_does_the_same_symmetric_pair_reversed():
    assert _code(lambda: _draft((_i("burden", "trans"), _i("burden", "trans"))).seal()) == "independence_duplicate"
    assert _code(lambda: _draft((_i("burden", "trans"), _i("trans", "burden"))).seal()) == "independence_duplicate"


def test_several_citations_for_one_assertion_remain_representable():
    sealed = _draft((_i("burden", "trans", basis=("cohort lists", "consortium statement")),)).seal()
    assert sealed.independence[0].basis == ("cohort lists", "consortium statement")
    for bad in ((), ("x", "x"), ("x", " "), "a bare string"):
        with pytest.raises(InferenceError):
            _i("burden", "trans", basis=bad)


def test_a_directed_relationship_keeps_both_directions_apart():
    sealed = _draft((_i("burden", "trans", R), _i("trans", "burden", R))).seal()
    assert len(sealed.independence) == 2 and R.directed and not P.directed


# CONTRACT-RELATIONSHIP-CONFLICT-1 -----------------------------------------------------------------------------------
def test_a_contradictory_assertion_fails():
    both = (_i("burden", "trans", state=O.DOCUMENTED_DISJOINT), _i("trans", "burden", state=O.DOCUMENTED_OVERLAP))
    assert _code(lambda: _draft(both).seal()) == "independence_conflict"


def test_an_honest_unresolved_relationship_remains_in_a_sealed_descriptive_contract():
    assert _draft((_i("burden", "trans", state=O.UNRESOLVED),)).seal().independence[0].state is O.UNRESOLVED


# CONTRACT-INDEPENDENCE-BOOLEAN-AUTHORITY-1 --------------------------------------------------------------------------
def test_the_contract_boolean_is_retired():
    for cls in (ac.DraftContract, ac.SealedContract):
        assert "independence_claimed" not in inspect.signature(cls).parameters
    with pytest.raises(TypeError):
        _draft(()).__class__(analysis_id="x", unresolved=(), independence_claimed=True)
    doc = json.loads(_draft((_i("burden", "trans"),)).seal().render())
    assert doc["schema_version"] == 2 and "independence_claimed" not in doc


def _assess(contract, parties, rel=P, scope=SCOPE):
    payload = cl.upstream_independence_payload(contract, scope)
    ev = cl.Evidence("upstream", scope, payload, "registry")
    pin = cl.TrustedPin("upstream", "registry", ev.content_sha256, scope)
    rule = cl.upstream_independence_rule(parties, rel, "ax-1", contract_id=contract.contract_id)
    authority = cl.ClaimsAuthority(pins={("upstream", ev.content_sha256): pin}, rules={"upstream": rule})
    out = authority.assess(cl.ClaimKind.INDEPENDENT_CLINICAL_EVIDENCE, cl.Tier.EXPLORATORY, cl.Experiment(**SCOPE),
                           {"upstream": ev})
    assert out["publish_supported"] is False                                 # the other required facts are not evaluated
    return out["facts"]["upstream"]["status"]


def test_one_disjoint_record_for_an_incomplete_multi_input_claim_withholds_the_claim():
    contract = _draft((_i("burden", "trans"),), names=("burden", "trans", "third")).seal()
    assert contract.independence[0].state is O.DOCUMENTED_DISJOINT          # the descriptive record remains
    assert _assess(contract, ("burden", "trans")) == "supported"
    assert _assess(contract, ("burden", "trans", "third")) == "unknown"      # C is not covered: withheld


def test_every_pair_disjoint_supports_and_any_documented_overlap_violates():
    names = ("burden", "trans", "third")
    full = _draft((_i("burden", "trans"), _i("burden", "third"), _i("third", "trans")), names=names).seal()
    assert _assess(full, names) == "supported"
    bad = _draft((_i("burden", "trans"), _i("burden", "third"), _i("third", "trans", state=O.DOCUMENTED_OVERLAP)),
                 names=names).seal()
    assert _assess(bad, names) == "violated"


def test_a_directed_claim_needs_both_directions():
    one = _draft((_i("burden", "trans", R),)).seal()
    both = _draft((_i("burden", "trans", R), _i("trans", "burden", R))).seal()
    assert _assess(one, ("burden", "trans"), R) == "unknown" and _assess(both, ("burden", "trans"), R) == "supported"
    assert _assess(both, ("burden", "trans"), P) == "unknown"                # another relationship is no evidence


def test_a_payload_for_another_scope_supports_nothing():
    contract = _draft((_i("burden", "trans"),)).seal()
    rule = cl.upstream_independence_rule(("burden", "trans"), P, "ax-1", contract_id=contract.contract_id)
    other = dict(SCOPE, population="p2")
    assert rule.evaluate(cl.upstream_independence_payload(contract, other), SCOPE) is cl.EvidenceStatus.UNKNOWN
    assert rule.evaluate(b"not json", SCOPE) is cl.EvidenceStatus.UNKNOWN


def test_the_rule_and_the_payload_refuse_malformed_requests():
    with pytest.raises(ValueError):
        cl.upstream_independence_rule(("burden",), P, "v", contract_id=H)
    with pytest.raises(ValueError):
        cl.upstream_independence_rule(("a", "a"), P, "v", contract_id=H)
    with pytest.raises(TypeError):
        cl.upstream_independence_rule(("a", "b"), "participant_overlap", "v", contract_id=H)
    with pytest.raises(TypeError):
        cl.upstream_independence_payload(_draft(()), SCOPE)
    with pytest.raises(ValueError):
        cl.upstream_independence_payload(_draft(()).seal(), {"model": "m1"})
