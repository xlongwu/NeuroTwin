"""Stratified subject selection and site-weighted descriptive aggregation."""
import importlib

import pandas as pd
import pytest

sampling = importlib.import_module("analysis.分站点信号分解")


def candidates():
    return [{"队列": group, "版本": "V1", "被试": f"{site}-{group}-{i:03d}", "ROI序号从1起": 1}
            for site, group, n in [("S1", "HC", 10), ("S1", "MDD", 8), ("S2", "HC", 2)]
            for i in range(n)]


def test_sample_covers_all_observed_site_cohort_strata_without_padding():
    selected, coverage = sampling.site_sample(candidates(), 3, 2024)
    assert len(selected) == 8
    assert selected.groupby(["站点", "队列"]).size().to_dict() == {("S1", "HC"): 3, ("S1", "MDD"): 3, ("S2", "HC"): 2}
    assert not selected.duplicated(["队列", "被试"]).any()
    missing = coverage[(coverage["站点"] == "S2") & (coverage["队列"] == "MDD")].iloc[0]
    assert missing["训练人数"] == missing["抽样人数"] == 0


def test_selection_is_reproducible_independent_of_input_order():
    selected, _ = sampling.site_sample(candidates(), 3, 2024)
    reversed_input, _ = sampling.site_sample(list(reversed(candidates())), 3, 2024)
    pd.testing.assert_frame_equal(selected, reversed_input)
    changed_seed, _ = sampling.site_sample(candidates(), 3, 2025)
    assert set(selected["被试"]) != set(changed_seed["被试"])


def test_site_weighting_first_balances_available_cohorts_then_sites():
    rows = []
    for site, group, n, value in [("S1", "HC", 10, 1.), ("S1", "MDD", 2, 3.), ("S2", "HC", 2, 10.)]:
        for i in range(n):
            rows.append({"站点": site, "队列": group, "版本": "V1", "被试": f"{site}-{group}-{i}",
                         "算法": "example", **{name: value for name in sampling.METRIC_COLUMNS}})
    within, overall = sampling.site_aggregates(pd.DataFrame(rows))
    assert len(within) == 3
    assert sorted(within["被试数"]) == [2, 2, 10]
    # S1: (1+3)/2=2; S2: 10; sites equally weighted -> 6.
    assert overall.iloc[0]["原生相对重构误差_站点mean"] == pytest.approx(6.)
    assert overall.iloc[0]["原生相对重构误差_站点count"] == 2
    assert overall.iloc[0]["原生相对重构误差_被试mean"] == pytest.approx(36/14)


def test_duplicate_candidates_are_rejected():
    original = candidates()
    with pytest.raises(ValueError, match="duplicate"):
        sampling.site_sample(original+[original[0]], 3, 2024)


def test_absent_component_has_zero_energy_but_no_fabricated_frequency(tmp_path):
    (tmp_path/"表格").mkdir()
    manifest = pd.DataFrame([{"站点": site, "队列": "HC", "版本": "V1", "被试": sid}
                             for site, sid in [("S1", "a"), ("S1", "b"), ("S2", "c")]])
    quality = pd.DataFrame({"队列": ["HC"]*3, "被试": ["a", "b", "c"], "有效ROI数": [2, 2, 1]})
    rows = []
    for sid, roi, label, energy, freq in [("a", 1, "mode1", .5, .1), ("a", 2, "mode1", .5, .1),
                                         ("b", 1, "mode1", .2, .1), ("b", 2, "mode1", .4, .2),
                                         ("b", 1, "mode2", .3, .2), ("c", 1, "mode1", .6, .3)]:
        base = manifest[manifest["被试"] == sid].iloc[0].to_dict()
        rows.append({**base, "算法": "example", "成分": label, "ROI序号从1起": roi,
                     "方差比": energy, "能量比": energy, "频谱质心Hz": freq,
                     "频谱均方根带宽Hz": .01, "一阶自相关": .5})
    pd.DataFrame(rows).to_csv(tmp_path/"表格/逐脑区成分指标.csv", index=False)
    within = sampling.component_aggregates(tmp_path, manifest, quality)
    site1 = within[(within["站点"] == "S1") & (within["成分"] == "mode2")].iloc[0]
    assert site1["能量比"] == pytest.approx(.075)
    assert site1["频谱质心Hz"] == pytest.approx(.2)
    overall = pd.read_csv(tmp_path/"表格/分算法成分汇总.csv")
    mode2 = overall[overall["成分"] == "mode2"].iloc[0]
    assert mode2["能量比_站点mean"] == pytest.approx(.0375)
    assert mode2["频谱质心Hz_站点mean"] == pytest.approx(.2)
