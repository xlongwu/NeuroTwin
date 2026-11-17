import numpy as np
import pytest

from analysis.short_interval_calibration import fit_h1_scale, h1_coverage, scale_h1


def sample():
    pred = np.zeros((10, 1, 32, 3), dtype=np.float64)
    pred[..., 0], pred[..., 2] = -4., 4.
    target = np.ones((10, 1, 32), dtype=np.float64)
    target[:, 0, 0] = np.arange(1, 11) / 10
    return dict(pred=pred, target=target, mask=np.ones((10, 32)),
                subjects=np.array([str(i) for i in range(10)]))


def test_validation_fit_reaches_nominal_and_preserves_other_outputs():
    data = sample()
    scale = fit_h1_scale(data)
    assert scale == pytest.approx(0.2, abs=1e-8)
    assert h1_coverage(**data, scale=scale) == pytest.approx(0.8)
    changed = scale_h1(data['pred'], scale)
    np.testing.assert_array_equal(changed[..., 1], data['pred'][..., 1])
    np.testing.assert_array_equal(changed[:, :, 1:], data['pred'][:, :, 1:])
    assert np.all(changed[..., 0] <= changed[..., 1])
    assert np.all(changed[..., 1] <= changed[..., 2])


def test_coverage_weights_subjects_equally_and_ignores_invalid_anchor():
    data = sample()
    indices = np.array([0, 0, 0, 9, 9])
    repeated = {key: values[indices] for key, values in data.items()}
    repeated['mask'][-1, 0] = 0
    assert h1_coverage(**repeated, scale=0.05) == pytest.approx(0.5)


def test_asymmetric_scaling_keeps_original_median():
    data = sample()['pred']
    data[..., 0], data[..., 1], data[..., 2] = -1, 1, 5
    changed = scale_h1(data, 0.5)
    np.testing.assert_array_equal(changed[:, 0, 0], np.tile([0, 1, 3], (10, 1)))


@pytest.mark.parametrize('scale', [-1, np.nan, np.inf])
def test_invalid_scale_raises(scale):
    with pytest.raises(ValueError, match='有限非负'):
        scale_h1(sample()['pred'], scale)


def test_zero_width_cannot_cover_nonzero_targets():
    data = sample()
    data['pred'].fill(0)
    with pytest.raises(ValueError, match='零宽'):
        fit_h1_scale(data)


def test_unsorted_input_raises():
    data = sample()
    data['pred'][..., 0] = 5
    with pytest.raises(ValueError, match='已排序'):
        fit_h1_scale(data)
