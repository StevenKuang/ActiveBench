import numpy as np
from activebench.eval.retrain import geometry_metrics


def test_empty_geometry_has_global_completeness_and_accuracy():
    result = geometry_metrics(np.empty((0, 3)), np.array([[0., 0, 0]]), np.array([[0., 1, 0]]), taus=(.1, .2))
    assert result['completeness@0.10'] == 0
    assert result['completeness@0.20'] == 0
    assert result['accuracy']['frac_within@0.10'] == 0


def test_nonfinite_depth_is_missing_and_fixed_support_preserved():
    from activebench.eval.retrain import fixed_depth_metrics, _aggregate_appearance
    result = fixed_depth_metrics(np.array([np.inf, np.nan, 0., 2.]), np.ones(4), 10.)
    assert result['render_coverage'] == .25
    assert result['depth_mae_fixed'] == 7.75
    assert result['depth_mae_zerofill'] == 1
    assert all(np.isfinite(v) for v in result.values())
    assert _aggregate_appearance({'x': {'depth_mae': [np.nan]}})['all']['depth_mae'] is None
