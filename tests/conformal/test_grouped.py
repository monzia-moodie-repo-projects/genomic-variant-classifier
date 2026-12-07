"""Tests for grouped (gene-set) conformal: group-level coverage of the assignment region, for every aggregation rule.

Set cd: a prediction group must be a NEW group (calibration identities are refused at prediction), so the test groups
carry identities disjoint from the calibration groups; the common-class `predict_group_set` is replaced by
`predict_region` (tests/unit/test_grouped_conformal_cd.py inverts the boundary defect)."""
import numpy as np
import pytest

from genomic_variant_classifier.conformal import grouped as G


def _grouped(n_groups, per_group, seed, first_id=0):
    rng = np.random.default_rng(seed)
    P_list, y_list, g_list = [], [], []
    for gi in range(n_groups):
        logits = rng.normal(size=(per_group, 2))
        Pg = np.exp(logits); Pg /= Pg.sum(1, keepdims=True)
        yg = np.array([rng.choice(2, p=Pg[i]) for i in range(per_group)])
        P_list.append(Pg); y_list.append(yg); g_list.append(np.full(per_group, first_id + gi))
    return np.vstack(P_list), np.concatenate(y_list), np.concatenate(g_list)


def test_group_coverage_at_target_all_aggregators():
    for agg in G.RULES:
        covs = []
        for seed in range(60):
            Pc, yc, gc = _grouped(400, 5, seed)
            Pt, yt, gt = _grouped(400, 5, seed + 5000, first_id=10_000)
            m = G.GroupedConformalClassifier(alpha=0.1, score="aps", group_agg=agg, seed=seed).fit(Pc, yc, gc)
            covs.append(m.group_coverage(Pt, yt, gt))
        assert abs(np.mean(covs) - 0.90) < 0.02, f"{agg}: {np.mean(covs)}"


def test_predict_region_determinism():
    Pc, yc, gc = _grouped(100, 5, 1)
    Pt, yt, gt = _grouped(100, 5, 2, first_id=1_000)
    a = G.GroupedConformalClassifier(seed=7).fit(Pc, yc, gc).predict_region(Pt, gt)
    b = G.GroupedConformalClassifier(seed=7).fit(Pc, yc, gc).predict_region(Pt, gt)
    assert list(a) == list(b)
    assert all(np.array_equal(a[k].member_sets(), b[k].member_sets()) and a[k].count_set() == b[k].count_set()
               for k in a)


def test_unknown_aggregator_raises():
    Pc, yc, gc = _grouped(10, 5, 1)
    with pytest.raises(ValueError):
        G.GroupedConformalClassifier(group_agg="nonsense").fit(Pc, yc, gc)
