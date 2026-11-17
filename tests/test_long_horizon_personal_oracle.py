import numpy as np
import pytest
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

from analysis.long_horizon_personal_oracle import (
    last_anchor_indices, personal_predict, score, target_disjoint, verdict,
)


def test_target_exclusion_matches_actual_interval_intersection_at_every_boundary():
    anchor = 150
    cuts = np.arange(63, 301)
    expected = np.array([set(range(t-63, t+33)).isdisjoint(range(anchor+1, anchor+33)) for t in cuts])
    np.testing.assert_array_equal(target_disjoint(cuts, np.array([anchor])), expected)
    boundaries = np.array([anchor-32, anchor-31, anchor+95, anchor+96])
    np.testing.assert_array_equal(target_disjoint(boundaries, np.array([anchor])), [True, False, False, True])


@pytest.mark.parametrize('length,count', [(140, 13), (230, 103), (476, 349)])
def test_last_anchor_zero_based_and_one_based_windows_agree(length, count):
    anchor_zero = length-33
    cuts = np.arange(63, length-32)
    kept = cuts[target_disjoint(cuts, np.array([anchor_zero]))]
    assert len(kept) == count == length-127
    np.testing.assert_array_equal(kept+1, np.arange(64, length-63))
    assert anchor_zero+1 == length-32


def test_eight_anchors_still_cover_entire_scan_with_correct_rule():
    anchors = np.round(np.linspace(63, 476-33, 8)).astype(int)
    assert not target_disjoint(np.arange(63, 476-32), anchors).any()


def test_validation_purge_is_only_against_validation_targets():
    retained = np.arange(63, 166)  # T=230的103个窗
    validation = retained[int(.8*len(retained)):]
    train = retained[:int(.8*len(retained))]
    kept = train[target_disjoint(train, validation)]
    assert len(kept) == 51
    for t in kept:
        assert set(range(t-63, t+33)).isdisjoint(range(validation[0]+1, validation[-1]+33))
    # 拟合标签接触验证历史是允许的；接触验证目标才被排除。
    assert kept[-1]+32 == validation[0]


@pytest.mark.parametrize('length,source', [(140, '既有训练划分群体lambda'), (230, '自身末20%非评价窗口')])
def test_evaluation_targets_do_not_influence_prediction_or_lambda(length, source):
    series = lfilter([1], [1, -1.2, .3], np.random.default_rng(2024).normal(size=(2, length)))
    anchor = length-33
    altered = series.copy()
    altered[:, anchor+1:] = np.random.default_rng(8).normal(100, 10, (2, 32))
    with threadpool_limits(limits=1):
        first, info = personal_predict(series, anchor, .1)
        second, info2 = personal_predict(altered, anchor, .1)
    assert info == info2
    assert info['lambda来源'] == source
    assert info['保留窗口数'] == length-127
    if length == 140:
        assert info['lambda拟合窗数'] == 0 and info['lambda'] == .1
    for name in first:
        assert first[name].shape == (1, 2, 32)
        assert np.isfinite(first[name]).all()
        np.testing.assert_array_equal(first[name], second[name])


def test_cache_selection_uses_max_cutoff_not_position_and_scores_identical_subjects():
    rng = np.random.default_rng(0)
    data = {'subjects': np.array(['b', 'a', 'b', 'a']), 'cutoff': np.array([90, 130, 120, 70]),
            'target': rng.normal(size=(4, 2, 32)).astype('float32'), 'mask': np.ones((4, 32))}
    np.testing.assert_array_equal(last_anchor_indices(data), [1, 2])
    selected = {key: value[last_anchor_indices(data)] for key, value in data.items()}
    pred = selected['target'].copy()
    tables = {'同锚点分阶段指标': [], '同锚点逐时距指标': []}
    result, individual = score('perfect', pred, selected, np.array([True, False]), 'HC', 'subset', tables)
    assert result['H17_32']['mean'] == pytest.approx(1, abs=2e-7)
    assert result['H17_32']['n_subjects'] == 1
    assert individual.shape == (1,)


def test_oracle_and_gap_are_based_on_same_cohort_means():
    values = {'被试内岭回归': .4, '类比top5': .2, 'P0': .3, '概率分段保真排序中位数': .3,
              '概率分段保真真中位数通道': .3, '历史纯概率排序中位数': .32}
    result = verdict({key: {'H17_32': {'mean': value}} for key, value in values.items()})
    assert result['O'] == .4 and result['O不小于0.35']
    assert result['O减M'] == pytest.approx(.08)
    assert not result['间隙不小于0.15']
