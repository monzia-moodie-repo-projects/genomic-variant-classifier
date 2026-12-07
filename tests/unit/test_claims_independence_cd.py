"""The set-cd repair of the claims authority's upstream independence rule (CLAIMS-INDEPENDENCE-ORDER-1; owner rulings of
2026-12-06 on evaluations ce and cg). Each test inverts a witness measured on main 42b30a91 against the version-1 rule:
the last of two conflicting records won (overlap-then-disjoint supported, disjoint-then-overlap violated), a duplicate
scope key and a missing field were accepted or raised KeyError, a record that was a list or a relationships value that was
a string raised, and the contract's identity was never compared. Author: Monzia Moodie."""
from __future__ import annotations

import itertools
import json

import pytest

from genomic_variant_classifier.inference import analysis_contract as ac
from genomic_variant_classifier.information_sources import claims as cl

SCOPE = {"model": "m1", "fit": "f1", "population": "p1", "split": "s1", "endpoint": "e1", "regime": "r1"}
P = ac.Relationship.PARTICIPANT_OVERLAP
R = ac.Relationship.EVIDENCE_REUSE_IN_ASCERTAINMENT
O = ac.Overlap
U = cl.EvidenceStatus.UNKNOWN


def _contract(independence=(), names=("burden", "trans", "third")):
    inputs = tuple(ac.InputSource(n, "r1", f"{i:064x}", 10, "def", "p") for i, n in enumerate(names, start=1))
    return ac.DraftContract(
        analysis_id="cd", unresolved=(), target=ac.Target("asthma", "UKB EUR", "H", "independent recovery"),
        inputs=inputs, families=ac.Families(("G1",), (("G1", ("E1",)),), "unscored"),
        execution=ac.Execution("c" * 40, "pkg", "env", "backend"),
        evaluation=ac.Evaluation(20, "dandelion", "burden", "rank", "ref", "assay", ()),
        independence=independence, exposure_failure_policy=ac.ExposureFailurePolicy()).seal()


def _i(left, right, rel=P, state=O.DOCUMENTED_DISJOINT):
    return ac.Independence(left, right, rel, state, ("cohort lists",))


def _doc(contract):
    return json.loads(cl.upstream_independence_payload(contract, SCOPE))


def _bytes(doc):
    return cl._render_upstream(doc)


def _rule(contract, parties=("burden", "trans"), rel=P):
    return cl.upstream_independence_rule(parties, rel, "cd-1", contract_id=contract.contract_id)


def test_the_payload_is_schema_version_2_and_names_the_declared_inputs():
    c = _contract((_i("burden", "trans"),))
    doc = _doc(c)
    assert doc["schema"] == "gvc.upstream-independence/2" and doc["inputs"] == ["burden", "third", "trans"]
    assert doc["contract_id"] == c.contract_id
    assert _rule(c).evaluate(cl.upstream_independence_payload(c, SCOPE), SCOPE) is cl.EvidenceStatus.SUPPORTED


def test_conflicting_records_are_unknown_in_every_order():
    c = _contract((_i("burden", "trans"),))
    doc = _doc(c)
    overlap = dict(doc["relationships"][0], state="documented_overlap")
    for order in itertools.permutations([doc["relationships"][0], overlap]):
        d = dict(doc, relationships=list(order))
        # one (relationship, left, right) twice: refused by the strictly increasing record order in either order
        assert _rule(c).evaluate(_bytes(d), SCOPE) is U


def test_the_same_symmetric_pair_written_both_ways_is_unknown_whichever_state_comes_first():
    c = _contract((_i("burden", "trans"),))
    doc = _doc(c)
    first = doc["relationships"][0]
    for a, b in itertools.permutations(["documented_disjoint", "documented_overlap"]):
        d = dict(doc, relationships=[dict(first, state=a), dict(first, left="trans", right="burden", state=b)])
        assert cl._parse_upstream(_bytes(d)) == d                            # canonical: reaches the duplicate-pair check
        assert _rule(c).evaluate(_bytes(d), SCOPE) is U


def test_one_document_has_one_byte_string_so_any_other_record_order_is_unknown():
    names = ("burden", "trans", "third")
    c = _contract((_i("burden", "trans"), _i("burden", "third"), _i("third", "trans", state=O.DOCUMENTED_OVERLAP)), names)
    doc = _doc(c)
    rule = _rule(c, names)
    assert rule.evaluate(_bytes(doc), SCOPE) is cl.EvidenceStatus.VIOLATED
    for order in itertools.permutations(doc["relationships"]):
        d = dict(doc, relationships=list(order))
        got = rule.evaluate(_bytes(d), SCOPE)
        assert got is (cl.EvidenceStatus.VIOLATED if list(order) == doc["relationships"] else U)


def test_the_contract_identity_is_bound():
    c = _contract((_i("burden", "trans"),))
    other = _contract((_i("burden", "trans"),), names=("burden", "trans", "fourth"))
    assert _rule(other).evaluate(cl.upstream_independence_payload(c, SCOPE), SCOPE) is U
    with pytest.raises(ValueError):
        cl.upstream_independence_rule(("burden", "trans"), P, "v", contract_id="A" * 64)
    with pytest.raises(TypeError):
        cl.upstream_independence_rule(("burden", "trans"), P, "v")          # contract_id is required


def test_an_undeclared_party_supports_nothing():
    c = _contract((_i("burden", "trans"),))
    assert _rule(c, ("burden", "ghost")).evaluate(cl.upstream_independence_payload(c, SCOPE), SCOPE) is U


@pytest.mark.parametrize("mutate", [
    lambda d: d["relationships"][0].pop("left"),                          # version 1 raised KeyError
    lambda d: d["relationships"].__setitem__(0, list(d["relationships"][0].values())),
    lambda d: d.__setitem__("relationships", "documented_disjoint"),
    lambda d: d["relationships"][0].__setitem__("basis", []),
    lambda d: d["relationships"][0].__setitem__("state", "disjointish"),
    lambda d: d["relationships"][0].__setitem__("right", "ghost"),
    lambda d: d.__setitem__("inputs", ["trans", "burden", "third"]),
    lambda d: d.__setitem__("schema", "gvc.upstream-independence/1"),
    lambda d: d.__setitem__("extra", "x"),
    lambda d: d["scope"].__setitem__("model", " "),
])
def test_malformed_records_are_unknown_never_an_exception(mutate):
    c = _contract((_i("burden", "trans"),))
    d = _doc(c)
    mutate(d)
    assert _rule(c).evaluate(_bytes(d), SCOPE) is U


def test_duplicate_keys_numbers_constants_and_noncanonical_bytes_are_unknown():
    c = _contract((_i("burden", "trans"),))
    good = cl.upstream_independence_payload(c, SCOPE)
    rule = _rule(c)
    text = good.decode("ascii")
    dup_scope = text.replace('"scope":{', '"scope":{"model":"m1",', 1)
    assert rule.evaluate(dup_scope.encode(), SCOPE) is U                      # a duplicate scope key (version 1 accepted it)
    assert rule.evaluate(text.replace('"fit":"f1"', '"fit":1').encode(), SCOPE) is U
    assert rule.evaluate(text.replace('"fit":"f1"', '"fit":NaN').encode(), SCOPE) is U
    assert rule.evaluate(json.dumps(json.loads(good), indent=1).encode(), SCOPE) is U
    assert rule.evaluate(good.rstrip(b"\n"), SCOPE) is U
    assert rule.evaluate(b"\xff", SCOPE) is U and rule.evaluate(b"[]", SCOPE) is U


def test_a_directed_relationship_reads_only_its_own_direction():
    c = _contract((_i("burden", "trans", R),))
    assert _rule(c, rel=R).evaluate(cl.upstream_independence_payload(c, SCOPE), SCOPE) is U
    both = _contract((_i("burden", "trans", R), _i("trans", "burden", R)))
    assert _rule(both, rel=R).evaluate(cl.upstream_independence_payload(both, SCOPE), SCOPE) is cl.EvidenceStatus.SUPPORTED
