"""Set cd: the repair of CONFORMAL-CALIBRATION-UNIT-MISMATCH-1 (owner rulings 0f7f6db1, section 30, and 9e4b64f3, sections
20 to 31). Each test is one of the ruling's closure criteria (section 31) or an inverted form of a witness executed on
main 42b30a91: the row-ranked rank 181 of 200 (registered witness of set cd), the summary reader that accepted a
minimal asserted-bound document and the group coverage that dropped a missing group (the owner's witness module
witness_repository_3.py, executed in the sandbox: both reproduced on main). The kernel is cross-checked against an
exact oracle written here, independently of the module under test. Author: Monzia Moodie."""
from __future__ import annotations

import json
import math
import random
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from genomic_variant_classifier.conformal import calibrate as CAL
from genomic_variant_classifier.conformal import coverage as COV
from genomic_variant_classifier.conformal import group_calibration as GC
from genomic_variant_classifier.evaluation.prediction_artifacts import load_completed_split_predictions
import tests.unit._run_artifact_support as SUPPORT

F = Fraction


def _frame(spec, classes=(0, 1)):
    """spec: one list per group of (label, score) pairs."""
    s, y, g, m = [], [], [], []
    for gi, rows in enumerate(spec):
        for j, (lab, sc) in enumerate(rows):
            s.append(float(sc)), y.append(lab), g.append(f"g{gi}"), m.append(f"r{gi}:{j}")
    return GC.GroupFrame.build(np.array(s), np.array(y, dtype=np.int64), np.array(g, dtype=object),
                               np.array(m, dtype=object), classes)


def _oracle_weighted(atoms, alpha):
    """Independent exact oracle: atoms (score, weight); one unit of mass at +inf; smallest score reaching the mass."""
    total = sum((w for _, w in atoms), F(0))
    target = (total + 1) * (1 - alpha)
    if target > total:
        return None
    acc = F(0)
    for score in sorted({s for s, _ in atoms}):
        acc += sum((w for s, w in atoms if s == score), F(0))
        if acc >= target:
            return score
    raise AssertionError("mass did not reconcile")


# ------------------------------------------------------------------------------------------ the original witness
def test_two_genes_of_one_hundred_repeated_scores_are_two_calibration_units():
    fr = _frame([[(0, 0.1)] * 100, [(1, 0.2)] * 100])
    sel = GC.select_members(fr, seed=9)
    for method, kw in ((GC.HCP, {}), (GC.MAX, {}), (GC.FRACTION, {"beta": "0.1"}), (GC.RANDOM_MEMBER, {"selection": sel})):
        t = GC.calibrate_groups(fr, method=method, alpha="0.1", **kw)
        assert t.state == "always_include" and t.value is None and t.target_mass == F(27, 10)
        assert t.finite_mass == 2 and t.calibration_groups == 2
        assert (t.rank is None) == (method == GC.HCP)
        if t.rank is not None:
            assert t.rank == 3                                          # rank 3 of 2 group scores: universal


def test_repeating_a_member_inside_a_group_adds_no_calibration_mass():
    one = GC.calibrate_groups(_frame([[(0, 0.3)]] * 9), method=GC.HCP, alpha="0.1")
    many = GC.calibrate_groups(_frame([[(0, 0.3)] * 50] * 9), method=GC.HCP, alpha="0.1")
    assert one.finite_mass == many.finite_mass == 9 and one.value == many.value == 0.3


def test_the_row_rank_is_reproduced_only_as_a_historical_replay():
    names = np.array([f"GENE{i}" for i in range(100)])
    mask = CAL._gene_disjoint_mask(names, 0.5, 42)
    g1, g2 = names[mask][:2]
    g3 = names[~mask][0]
    genes = np.repeat([g1, g2, g3], 100)
    y = np.tile([0, 1], 150).astype(np.int64)
    s = np.repeat([0.1, 0.2, 0.8], 100)
    P = np.column_stack([np.where(y == 0, 1 - s, s), np.where(y == 1, 1 - s, s)])
    out = CAL._procedure(P, y, genes, None, None, CAL.CalibrationMethod(alpha=0.1, cal_frac=0.5, seed=42))
    assert (out["split"]["n_cal"], out["split"]["rank"]) == (200, 181)    # the historical semantics, preserved
    obs = np.array([f"o{i}" for i in range(300)], dtype=object)
    contract = CAL.CalibrationContract("gene_symbol", "source_observation", "new_group_uniform_member",
                                       GC.HCP, None, None, None, None)
    g = CAL._group_procedure(P, y, genes.astype(object), obs, CAL.CalibrationMethod(alpha=0.1, cal_frac=0.5, seed=42),
                             contract)
    th = g["group_conformal"]["threshold"]
    assert th["state"] == "always_include" and th["calibration_groups"] == 2 and th["rank"] is None
    assert th["target_mass_exact"] == "27/10" and th["finite_mass_exact"] == "2/1"
    assert g["group_conformal"]["evaluation"]["coverage_profile"]["group_all"]["value"] == 1.0


# ------------------------------------------------------------------------------------------ kernel correctness
def test_the_weighted_kernel_matches_an_independent_exact_oracle():
    rng = random.Random(20261206)
    for _ in range(400):
        spec = [[(rng.randrange(2), F(rng.randrange(21), 20)) for _ in range(rng.randrange(1, 9))]
                for _ in range(rng.randrange(1, 16))]
        a = rng.choice(["0.1", "0.2", "0.25", "0.4"])
        fr = _frame(spec)
        got = GC.calibrate_groups(fr, method=GC.HCP, alpha=a).value
        want = _oracle_weighted([(sc, F(1, len(rows))) for rows in spec for _, sc in rows], F(a))
        assert got == (None if want is None else float(want))
        for k in (0, 1):
            cb = GC.calibrate_groups(fr, method=GC.CLASS_BEARING, alpha=a, class_id=k).value
            cm = GC.calibrate_groups(fr, method=GC.CLASS_MEMBER_CAP, alpha=a, class_id=k).value
            wb = _oracle_weighted([(sc, F(1, sum(l == k for l, _ in rows))) for rows in spec for l, sc in rows
                                   if l == k], F(a))
            wm = _oracle_weighted([(sc, F(1, len(rows))) for rows in spec for l, sc in rows if l == k], F(a))
            assert cb == (None if wb is None else float(wb)) and cm == (None if wm is None else float(wm))


def test_hcp_is_never_wider_than_the_maximum_and_beta_zero_is_the_maximum():
    rng = random.Random(98)
    for _ in range(300):
        fr = _frame([[(rng.randrange(2), F(rng.randrange(11), 10)) for _ in range(rng.randrange(1, 10))]
                     for _ in range(12)])
        h = GC.calibrate_groups(fr, method=GC.HCP, alpha="0.2")
        m = GC.calibrate_groups(fr, method=GC.MAX, alpha="0.2")
        f0 = GC.calibrate_groups(fr, method=GC.FRACTION, alpha="0.2", beta="0")
        assert f0.value == m.value and f0.rank == m.rank
        assert m.value is None or (h.value is not None and h.value <= m.value)


def test_exact_finite_exchangeable_worlds_satisfy_every_guarantee():
    """A fixed multiset of four groups; each held out in turn (group exchangeability). Exact averages over the orbit."""
    kinds = (((0, F(0)),), ((1, F(1)),), ((0, F(1, 2)), (1, F(1))), ((1, F(0)), (1, F(1)), (0, F(1, 2))))
    alpha, beta = "0.4", "0.3"
    a, b = F(alpha), F(beta)
    for chosen in product(kinds, repeat=4):
        spec = [list(c) for c in chosen]
        member = joint = fraction = cls_err = cls_mass = bearing_err = F(0)
        bearing = 0
        for i in range(4):
            cal = _frame(spec[:i] + spec[i + 1:])
            test = spec[i]
            n = len(test)
            q = {m: GC.calibrate_groups(cal, method=m, alpha=alpha, **({"beta": beta} if m == GC.FRACTION else {}))
                 for m in (GC.HCP, GC.MAX, GC.FRACTION)}
            miss = {m: F(sum(not t.includes([float(s)])[0] for _, s in test), n) for m, t in q.items()}
            member += miss[GC.HCP]
            joint += int(miss[GC.MAX] > 0)
            fraction += int(miss[GC.FRACTION] > b)
            qc = GC.calibrate_groups(cal, method=GC.CLASS_MEMBER_CAP, alpha=alpha, class_id=1)
            ones = [s for l, s in test if l == 1]
            cls_mass += F(len(ones), n)
            cls_err += F(sum(not qc.includes([float(s)])[0] for s in ones), n)
            if ones:
                bearing += 1
                qb = GC.calibrate_groups(cal, method=GC.CLASS_BEARING, alpha=alpha, class_id=1)
                bearing_err += F(sum(not qb.includes([float(s)])[0] for s in ones), len(ones))
        assert member / 4 <= a and joint / 4 <= a and fraction / 4 <= a
        assert cls_err <= a * cls_mass and bearing_err <= a * bearing


def test_the_class_targets_are_different_estimands_counterexample_of_section_14():
    spec = [[(1, F(1, 10))] + [(0, F(0))] * 99 for _ in range(10)] + [[(1, F(9, 10))] * 100]
    bearing_miss = member_miss = mass = cap_miss = F(0)
    for i in range(11):
        cal = _frame(spec[:i] + spec[i + 1:])
        q = GC.calibrate_groups(cal, method=GC.CLASS_BEARING, alpha="0.1", class_id=1)
        qc = GC.calibrate_groups(cal, method=GC.CLASS_MEMBER_CAP, alpha="0.1", class_id=1)
        ones = [s for l, s in spec[i] if l == 1]
        miss = sum(not q.includes([float(s)])[0] for s in ones)
        bearing_miss += F(miss, len(ones))
        member_miss += F(miss, len(spec[i]))
        mass += F(len(ones), len(spec[i]))
        cap_miss += F(sum(not qc.includes([float(s)])[0] for s in ones), len(spec[i]))
    assert bearing_miss / 11 == F(1, 11)                       # class-bearing target: 10/11 coverage
    assert member_miss / mass == F(10, 11)                     # member-conditional target: 1/11 coverage
    assert cap_miss == 0                                       # the cap method serves the member-conditional target


def test_an_absent_class_is_universal_not_a_finite_threshold():
    fr = _frame([[(0, 0.5)]] * 9)
    for method, kw in ((GC.CLASS_BEARING, {}), (GC.CLASS_MEMBER_CAP, {}),
                       (GC.RANDOM_MEMBER_CLASS, {"selection": GC.select_members(fr, seed=1)})):
        t = GC.calibrate_groups(fr, method=method, alpha="0.1", class_id=1, **kw)
        assert t.contributing_groups == 0 and t.state == "always_include" and t.value is None
    assert GC.calibrate_groups(fr, method=GC.MAX, alpha="0.1").value == 0.5          # rank 9 of 9


def test_the_random_member_selection_is_recorded_replayable_and_outcome_independent():
    fr = _frame([[(0, 0.1), (1, 0.9), (0, 0.4)], [(1, 0.2), (0, 0.6)]])
    a, b = GC.select_members(fr, seed=8), GC.select_members(fr, seed=8)
    assert a == b and a.sha256 == b.sha256
    reordered = GC.GroupFrame.build(fr.scores[::-1].copy(), fr.labels[::-1].copy(), fr.groups[::-1].copy(),
                                    fr.members[::-1].copy(), (0, 1))
    assert GC.select_members(reordered, seed=8).pairs == a.pairs                     # row order does not matter
    rescored = GC.GroupFrame.build(1.0 - fr.scores, 1 - fr.labels, fr.groups.copy(), fr.members.copy(), (0, 1))
    assert GC.select_members(rescored, seed=8).pairs == a.pairs                      # labels and scores are not read
    t = GC.calibrate_groups(fr, method=GC.RANDOM_MEMBER, alpha="0.4", selection=a)
    assert t.selection_sha256 == a.sha256 and t.rank == math.ceil(3 * F(6, 10))
    other = GC.select_members(_frame([[(0, 0.1)]]), seed=8)
    with pytest.raises(ValueError, match="roster"):
        GC.calibrate_groups(fr, method=GC.RANDOM_MEMBER, alpha="0.4", selection=other)


def test_identity_and_input_refusals():
    with pytest.raises(ValueError, match="group identity"):
        GC.GroupFrame.build(np.array([0.1, 0.2]), np.array([0, 1]), np.array(["g", None], dtype=object),
                            np.array(["a", "b"], dtype=object), (0, 1))
    with pytest.raises(ValueError, match="unique"):
        GC.GroupFrame.build(np.array([0.1, 0.2]), np.array([0, 1]), np.array(["g1", "g2"], dtype=object),
                            np.array(["a", "a"], dtype=object), (0, 1))                 # one member in two groups
    with pytest.raises(ValueError, match="finite"):
        GC.GroupFrame.build(np.array([0.1, np.nan]), np.array([0, 1]), np.array(["g1", "g2"], dtype=object),
                            np.array(["a", "b"], dtype=object), (0, 1))
    fr = _frame([[(0, 0.1)]] * 3)
    for kw in ({"method": "group-max"}, {"method": GC.FRACTION}, {"method": GC.MAX, "beta": "0.1"},
               {"method": GC.CLASS_BEARING}, {"method": GC.MAX, "class_id": 1}, {"method": GC.RANDOM_MEMBER},
               {"method": GC.FRACTION, "beta": 0.1}, {"method": GC.FRACTION, "beta": "0.1234567"}):
        with pytest.raises(ValueError):
            GC.calibrate_groups(fr, alpha="0.1", **kw)
    with pytest.raises((TypeError, ValueError)):
        GC.calibrate_groups(fr, method=GC.MAX, alpha=Fraction(1, 10))                 # not a declared alpha origin


def test_a_threshold_is_immutable_and_internally_consistent():
    from dataclasses import FrozenInstanceError, replace
    t = GC.calibrate_groups(_frame([[(0, 0.2)]] * 9), method=GC.MAX, alpha="0.1")
    with pytest.raises(FrozenInstanceError):
        t.value = 0.0
    for change in ({"state": "always_include", "value": None}, {"rank": 8}, {"target_mass": F(1)},
                   {"sampling_target": "new_group_uniform_member"}):
        with pytest.raises(ValueError):
            replace(t, **change)


def test_coverage_profile_reports_four_estimands_and_refuses_a_missing_group():
    covered = np.array([True] * 9 + [False] + [False])
    groups = np.array(["A"] * 10 + ["B"], dtype=object)
    prof = GC.coverage_profile(covered, groups, beta="0.1")
    assert prof["row_weighted"]["exact"] == "9/11" and prof["group_member"]["exact"] == "9/20"
    assert prof["group_all"]["exact"] == "0/1"
    assert prof["group_fraction"]["exact"] == "1/2"
    with pytest.raises(ValueError, match="missing"):
        GC.coverage_profile(covered, np.array(["A"] * 10 + [None], dtype=object))


def test_owner_witness_group_coverage_no_longer_drops_a_missing_group():
    sets = np.array([[True, False], [False, True]])
    with pytest.raises(ValueError, match="no group identity"):
        COV.group_coverage_disjoint(sets, np.array([0, 0]), np.array(["qualified-group", None], dtype=object), "all")
    with pytest.raises(ValueError, match="no group identity"):
        COV.group_coverage_disjoint(sets, np.array([0, 0]), np.array(["qualified-group", float("nan")], dtype=object))


def test_the_training_conditional_rank_is_the_binomial_quantile():
    assert GC.training_conditional_rank(29, "0.1", "0.05") == 29          # 1 - 0.9 ** 29 = 0.953 >= 0.95
    assert GC.training_conditional_rank(28, "0.1", "0.05") is None        # 1 - 0.9 ** 28 = 0.948 < 0.95
    assert GC.training_conditional_rank(100, "0.1", "0.05") == 96
    assert math.ceil(101 * 0.9) == 91                                     # the marginal rank, for comparison


def test_the_binomial_rank_needs_iid_scores_not_exchangeability_alone():
    """Owner ruling 04a8a30e, sections 19 to 22 (a negative control): the binomial rank is calibration-conditional only
    for iid scores. In the finite exchangeable world of 1,001 distinct strata split uniformly 1,000 to one, the target's
    conditional coverage is 0 or 1, and the rank 916 covers it with probability 916/1001 < 0.95, counted here by
    enumerating every split; the finite frame needs the hypergeometric rank 951."""
    G, eps, dlt = 1000, F(1, 10), F(1, 20)
    k = GC.training_conditional_rank(G, "0.1", "0.05")
    assert k == 916
    iid = sum((F(math.comb(G, j)) * (1 - eps) ** j * eps ** (G - j) for j in range(k)), F(0))
    assert iid >= 1 - dlt                                                   # iid: P(Bin(1000, 0.9) <= 915) >= 0.95

    covered = [0] * (G + 1)                                                 # covered[r]: splits covered at rank r
    for target in range(1, G + 2):                                          # every split: the held-out stratum
        calibration = [r for r in range(1, G + 2) if r != target]
        for rank in range(1, G + 1):
            covered[rank] += target <= calibration[rank - 1]                # covered iff target <= T_(rank)
    assert F(covered[k], G + 1) == F(916, 1001) < 1 - dlt
    frame_rank = next(r for r in range(1, G + 1) if F(covered[r], G + 1) >= 1 - dlt)
    assert frame_rank == 951


# --------------------------------------------------------------------------------- the completed-run entry point
@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return SUPPORT.completed_run(tmp_path_factory.mktemp("cd_group") / "run" / "full", seed=5, n_val=400)


def _contract(method=GC.HCP, **kw):
    base = dict(grouping="gene_symbol", member_identity="source_observation",
                sampling_target=GC.METHOD_TARGET[method], method=method, beta=None, selection_seed=None,
                class_method=None, class_target=None)
    base.update(kw)
    return CAL.CalibrationContract(**base)


def _genes(run, role="val"):
    f = load_completed_split_predictions(run, role).frame
    return dict(zip(f.source_observation_id, f.gene_symbol))


def test_a_new_calibration_needs_a_contract_and_a_joined_group_manifest(run):
    with pytest.raises(CAL.CalibrationRefused) as exc:
        CAL.calibrate_completed_run(run, role="val", purpose="method_development")
    assert exc.value.code == "calibration_contract_required"
    with pytest.raises(CAL.CalibrationRefused) as exc:
        CAL.calibrate_completed_run(run, role="val", purpose="method_development", contract=_contract())
    assert exc.value.code == "group_manifest_required"
    with pytest.raises(CAL.CalibrationRefused) as exc:
        CAL.calibrate_completed_run(run, role="val", purpose="historical_replay", replay_of="x", contract=_contract())
    assert exc.value.code == "argument_not_applicable"
    for bad in (dict(sampling_target="new_group_all_members"), dict(method=GC.CLASS_BEARING),
                dict(grouping="gene"), dict(member_identity="variant"), dict(beta="0.1"),
                dict(method=GC.FRACTION, sampling_target="new_group_member_fraction"),
                dict(method=GC.RANDOM_MEMBER, sampling_target="new_group_uniform_member"),
                dict(selection_seed=3), dict(class_method=GC.CLASS_BEARING),
                dict(class_method=GC.CLASS_BEARING, class_target="new_group_uniform_member_given_class")):
        with pytest.raises(CAL.CalibrationRefused) as exc:
            CAL.CalibrationContract(**{**dict(grouping="gene_symbol", member_identity="source_observation",
                                              sampling_target="new_group_uniform_member", method=GC.HCP, beta=None,
                                              selection_seed=None, class_method=None, class_target=None), **bad})
        assert exc.value.code == "invalid_contract", bad


@pytest.mark.parametrize("method, extra", [
    (GC.HCP, {}), (GC.MAX, {}), (GC.FRACTION, {"beta": "0.1"}), (GC.RANDOM_MEMBER, {"selection_seed": 7}),
    (GC.HCP, {"class_method": GC.CLASS_BEARING, "class_target": GC.METHOD_TARGET[GC.CLASS_BEARING]}),
    (GC.HCP, {"class_method": GC.CLASS_MEMBER_CAP, "class_target": GC.METHOD_TARGET[GC.CLASS_MEMBER_CAP]}),
    (GC.HCP, {"class_method": GC.RANDOM_MEMBER_CLASS, "class_target": GC.METHOD_TARGET[GC.RANDOM_MEMBER_CLASS],
              "selection_seed": 3}),
])
def test_the_group_procedure_on_a_completed_run(run, method, extra):
    res = CAL.calibrate_completed_run(run, role="val", purpose="method_development", contract=_contract(method, **extra),
                                      groups=_genes(run))
    doc = res.to_dict()
    assert doc["procedure"] == "group" and doc["contract"]["method"] == method and "split_conformal" not in doc
    th = doc["group_conformal"]["threshold"]
    assert th["method"] == method and th["sampling_target"] == GC.METHOD_TARGET[method]
    assert (th["rank"] is None) == (method == GC.HCP)
    frame = load_completed_split_predictions(run, "val").frame
    genes = frame.gene_symbol.to_numpy(dtype=object)
    cal = CAL._gene_disjoint_mask(genes, 0.5, 42)
    assert th["calibration_groups"] == len(set(genes[cal])) and doc["rows"]["n_cal"] == int(cal.sum())
    # coverage is recomputed here from the issued sets of the recorded threshold
    p = frame.selected_score.to_numpy()
    y = frame.label.to_numpy().astype(np.int64)
    P = np.column_stack([1 - p, p])[~cal]
    q = th["threshold"]
    sets = np.ones(P.shape, dtype=bool) if q is None else (1.0 - P) <= q
    covered = sets[np.arange(len(P)), y[~cal]]
    assert doc["group_conformal"]["evaluation"]["coverage_profile"] == GC.coverage_profile(
        covered, genes[~cal], beta=extra.get("beta"))
    for r in doc["class_conformal"]["per_class"]:
        assert (r["calibrated_target"] is None) == ("class_method" not in extra)
    md = CAL.render_calibration_markdown(doc)
    assert "## Group threshold" in md and "Group-member (mean within-group covered fraction)" in md
    if method == GC.HCP:
        assert "rank none" in md and "Rank (of)" not in md                    # no fabricated row rank


def test_a_result_is_immutable_and_its_accessors_are_copies(run):
    res = CAL.calibrate_completed_run(run, role="val", purpose="method_development", contract=_contract(),
                                      groups=_genes(run))
    with pytest.raises(AttributeError, match="immutable"):
        res.group_conformal = {}
    section = res.group_conformal
    section["threshold"]["threshold"] = -1.0
    assert res.group_conformal["threshold"]["threshold"] != -1.0
    with pytest.raises(CAL.CalibrationRefused):
        res.q_hat_lac


def test_publication_is_complete_verified_and_not_overwritten(run, tmp_path):
    res = CAL.calibrate_completed_run(run, role="val", purpose="method_development", contract=_contract(),
                                      groups=_genes(run))
    out = tmp_path / "pub"
    j, m = CAL.write_calibration_result(res, out)
    assert sorted(p.name for p in out.iterdir()) == sorted([CAL.SUMMARY_JSON, CAL.REPORT_MD, CAL.COMPLETION_JSON])
    assert CAL.read_calibration_summary(j) == res.to_dict()
    with pytest.raises(CAL.CalibrationRefused) as exc:
        CAL.write_calibration_result(res, out)
    assert exc.value.code == "publication_exists"
    edited = json.loads(j.read_text(encoding="utf-8"))
    edited["group_conformal"]["threshold"]["threshold"] = 0.99
    j.write_text(json.dumps(edited, indent=2), encoding="utf-8")
    with pytest.raises(CAL.CalibrationRefused) as exc:
        CAL.read_calibration_summary(j)
    assert exc.value.code == "publication_mismatch"


def test_owner_witness_a_minimal_asserted_bound_document_is_refused(tmp_path):
    d = {"schema": CAL.SCIENTIFIC_SCHEMA, "substrate": {"bound": True}, "use": {"purpose": "final_heldout_claim"}}
    p = tmp_path / CAL.SUMMARY_JSON
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(CAL.CalibrationRefused) as exc:
        CAL.read_calibration_summary(p)
    assert exc.value.code == "publication_incomplete"
    (tmp_path / CAL.REPORT_MD).write_text("x", encoding="utf-8")
    import hashlib
    files = {n: {"sha256": hashlib.sha256((tmp_path / n).read_bytes()).hexdigest()}
             for n in (CAL.SUMMARY_JSON, CAL.REPORT_MD)}
    (tmp_path / CAL.COMPLETION_JSON).write_text(json.dumps({"schema": CAL.COMPLETION_SCHEMA, "files": files,
                                                            "record_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(CAL.CalibrationRefused) as exc:                  # a forged manifest does not help
        CAL.read_calibration_summary(p)
    assert exc.value.code == "record_digest_mismatch"


def test_the_command_runs_a_declared_group_calibration(run, tmp_path, monkeypatch, capsys):
    import sys
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    sys.modules.pop("run_conformal_calibration", None)
    import run_conformal_calibration as R
    manifest = tmp_path / "groups.json"
    manifest.write_text(json.dumps(_genes(run)), encoding="utf-8")
    out = tmp_path / "out"
    argv = ["--run-dir", str(run), "--role", "val", "--purpose", "method_development", "--grouping", "gene_symbol",
            "--member-identity", "source_observation", "--sampling-target", "new_group_all_members",
            "--group-method", GC.MAX, "--group-manifest", str(manifest), "--outdir", str(out)]
    assert R.main(argv) == 0
    doc = CAL.read_calibration_summary(out / CAL.SUMMARY_JSON)
    assert doc["group_conformal"]["threshold"]["method"] == GC.MAX
    assert "Group calibration (group-max-v1, target new_group_all_members)" in capsys.readouterr().out
    refused = ["--run-dir", str(run), "--role", "val", "--purpose", "method_development", "--outdir", str(tmp_path / "o3")]
    assert R.main(refused) == 2 and not (tmp_path / "o3").exists()                 # no contract: refused
