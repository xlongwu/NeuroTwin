"""合成过程、泄漏边界及正式评价兼容性的轻量验证。"""
import numpy as np
import pytest
import torch
from scipy.linalg import solve_discrete_lyapunov
from scipy.signal import lfilter

from analysis.long_horizon_ceiling import (
    FILTERS, adjudicate, autocovariance, candidate_cutoffs, exclude_evaluation,
    filter_signal, raw_regression, ridge_predict, ridge_stats, solve_ridge,
    temporal_roi, windows, within_subject, yule_walker,
)
from analysis import next_point_eval as npe
from train.forecast_metrics import H32_STAGE_LABELS, h32_stage_metrics


def ar2_reference(a=1.2, b=-.3, horizon=8):
    transition = np.array([[a, b], [1, 0]])
    covariance = solve_discrete_lyapunov(transition, np.diag([1., 0.]))
    impulse = lfilter([1], [1, -a, -b], np.r_[1., np.zeros(horizon-1)])
    return covariance, np.sqrt(np.maximum(0, 1-np.cumsum(impulse**2)/covariance[0, 0]))


def test_yw_and_multioutput_ridge_recover_known_ar2():
    rng = np.random.default_rng(2024)
    covariance, expected = ar2_reference()
    series = lfilter([1], [1, -1.2, .3], rng.normal(size=65000))[1000:][None]
    estimate = yule_walker(autocovariance(series), order=64, horizon=8)
    np.testing.assert_allclose(estimate['coef'][0, :2], [1.2, -.3], atol=.025)
    np.testing.assert_allclose(estimate['pcc'][0], expected, atol=.035)
    x, y = windows(series, np.arange(1, 42000), k=2, h=8)
    fitted = solve_ridge(ridge_stats(x, y), .1)
    xv, yv = windows(series, np.arange(43000, 63000), k=2, h=8)
    pred = ridge_predict(xv, fitted)[0]
    actual = np.array([np.corrcoef(pred[:, h], yv[0, :, h])[0, 1] for h in range(8)])
    np.testing.assert_allclose(actual, expected, atol=.035)
    np.testing.assert_allclose(fitted[0][0, :, 0], [-.3, 1.2], atol=.025)
    assert covariance[0, 0] > 0


def test_exclusion_includes_radius_boundary_and_removes_overlap():
    anchors = np.array([150])
    cuts = np.array([53, 54, 86, 150, 182, 246, 247])
    np.testing.assert_array_equal(exclude_evaluation(cuts, anchors), [True, False, False, False, False, False, True])
    for cutoff in cuts[exclude_evaluation(cuts, anchors)]:
        candidate = set(range(cutoff-63, cutoff+33))
        evaluated = set(range(150-63, 150+33))
        assert candidate.isdisjoint(evaluated)


@pytest.mark.parametrize('length', [140, 230, 476])
def test_official_eight_anchors_leave_no_within_subject_oracle(length):
    anchors = np.round(np.linspace(63, length-33, 8)).astype(int)
    cuts = candidate_cutoffs(length)
    assert not exclude_evaluation(cuts, anchors).any()
    series = np.random.default_rng(0).normal(size=(2, length))
    predictions, info = within_subject(series, anchors)
    assert not predictions
    assert info['状态'] == '不可估计'
    assert info['保留窗口数'] == 0
    assert info['总窗口数'] == info['排除窗口数']


def test_within_subject_success_uses_only_permitted_windows():
    series = np.random.default_rng(3).normal(size=(2, 1600))
    predictions, info = within_subject(series, np.array([200]))
    assert info['状态'] == '可估计'
    assert info['lambda'] in (.1, 1., 10., 100.)
    assert info['验证隔离剔除数'] > 0
    assert set(predictions) == {'被试内岭回归', '类比top1', '类比top5'}
    assert all(p.shape == (1, 2, 32) and np.isfinite(p).all() for p in predictions.values())
    changed = series.copy()
    changed[:, 200-63:200+33] += 10
    # 类比预测所取后续不与评价TR重叠；改变评价输入会改变邻居，故只验证窗口选择。
    cuts = candidate_cutoffs(changed.shape[-1])
    kept = cuts[exclude_evaluation(cuts, np.array([200]))]
    original_windows = windows(series, kept)
    changed_windows = windows(changed, kept)
    for before, after in zip(original_windows, changed_windows):
        np.testing.assert_array_equal(before, after)


def test_fft_filter_has_unit_passband_gain_zero_phase_and_same_action():
    time = np.arange(32)
    low = np.cos(2*np.pi*2*time/32 + .37)
    high = .5*np.cos(2*np.pi*12*time/32 + .61)
    signal = (low+high)[None, None, :].astype('float32')
    for variant in FILTERS[1:4]:
        filtered = filter_signal(signal, variant)
        np.testing.assert_allclose(filtered[0, 0], low, atol=2e-7)
        np.testing.assert_array_equal(filtered, filter_signal(signal.copy(), variant))
    impulse = np.zeros((1, 1, 32), dtype='float32')
    impulse[..., 16] = 1
    for variant in FILTERS[1:]:
        assert filter_signal(impulse, variant)[0, 0].argmax() == 16


def evaluation_sample():
    rng = np.random.default_rng(2024)
    pred = rng.normal(size=(6, 3, 32)).astype('float32')
    data = {'target': rng.normal(size=pred.shape).astype('float32'),
            'mask': np.ones((6, 32), dtype='float32'),
            'anchor': rng.normal(size=(6, 3)).astype('float32'),
            'subjects': np.array(['a', 'a', 'a', 'b', 'c', 'c'])}
    return pred, data


def test_temporal_roi_matches_official_and_missing_is_not_zero():
    pred, data = evaluation_sample()
    pred[0, 0] = 0
    data['target'][1, 1] = 1
    roi = temporal_roi(pred, data['target'], data['mask'])
    official = h32_stage_metrics(torch.tensor(pred), torch.tensor(data['target']),
                                torch.tensor(data['mask']), torch.tensor(data['anchor']))
    np.testing.assert_allclose(np.nanmean(roi, 1), official['temporal_pcc'][:, 3].numpy(), atol=0)
    assert roi[0, 0] == 0
    assert np.isnan(roi[1, 1])
    pred[2] = np.nan
    assert np.isnan(temporal_roi(pred, data['target'], data['mask'])[2]).all()


def test_raw_registered_json_regression_and_deliberate_mismatch():
    pred, data = evaluation_sample()
    stage = h32_stage_metrics(torch.tensor(pred), torch.tensor(data['target']),
                              torch.tensor(data['mask']), torch.tensor(data['anchor']), include_local=True)
    registered = {'trajectory_metrics': npe.aggregate_columns(
        {'temporal_pcc': stage['temporal_pcc'].numpy()}, data['subjects'], H32_STAGE_LABELS),
        'horizon_metrics': npe.aggregate_columns(npe.per_task_next_state(pred, data['target'], data['mask']),
                                                 data['subjects'], [f'H{h}' for h in range(1, 33)])}
    check = raw_regression(pred, data, registered, 'trajectory_metrics')
    assert check['通过'] and check['逐位完全相等']
    registered['trajectory_metrics']['temporal_pcc']['H17_32']['mean'] += .001
    with pytest.raises(ValueError, match='原始口径回归失败'):
        raw_regression(pred, data, registered, 'trajectory_metrics')


def test_missing_subject_oracles_cannot_trigger_low_ceiling_decision():
    verdict = adjudicate({'测试人数': 231, '被试内岭回归有效人数': 0, '类比top5有效人数': 0})
    assert verdict['O'] is None
    assert verdict['数据边界'] == '不可判定'


def test_official_cache_unsorted_is_separate_and_hook_is_removed(tmp_path, monkeypatch):
    from analysis import official_inference as oi
    class FakeModel(torch.nn.Module):
        def forward(self, x):
            return x.sort(-1).values, {'quantiles_unsorted': x}
    model = FakeModel()
    unsorted = torch.tensor([[[[3., 1., 2.]]]])
    monkeypatch.setattr(oi, 'checked_loader', lambda *args: (None, None, None))
    def infer(model, loader, device):
        pred, _ = model(unsorted)
        return {'pred': pred.numpy()}
    monkeypatch.setattr(oi.npe, 'run_inference', infer)
    identity = {'模型': 'toy', '队列': 'HC'}
    plain = oi.cached_inference(model, None, {}, identity, 'test', 'cpu', tmp_path)
    captured = oi.cached_inference(model, None, {}, identity, 'test', 'cpu', tmp_path, include_unsorted=True)
    assert 'unsorted' not in plain
    np.testing.assert_array_equal(captured['unsorted'], unsorted.numpy())
    assert not model._forward_hooks
    monkeypatch.setattr(oi.npe, 'run_inference', lambda *args: pytest.fail('应复用缓存'))
    cached = oi.cached_inference(model, None, {}, identity, 'test', 'cpu', tmp_path, include_unsorted=True)
    np.testing.assert_array_equal(cached['unsorted'], unsorted.numpy())
