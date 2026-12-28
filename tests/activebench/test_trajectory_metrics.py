import numpy as np
import pytest
from activebench.eval.trajectory import trajectory_metrics
from activebench.eval.native_final import generic_trajectory


def poses(xs):
    result = np.repeat(np.eye(4)[None], len(xs), axis=0)
    result[:, 0, 3] = xs
    return result


def test_scale_error_is_retained_and_gauge_removed():
    result = trajectory_metrics(poses([9, 11, 13]), poses([0, 1, 2]),
                                times=[0, 1, 2], reference_times=[0, 1, 2, 3])
    assert result['alignment']['scale'] == 1
    assert result['translation_rmse_m'] == pytest.approx(np.sqrt(5/3))
    assert result['rpe_translation_rmse_m'] == pytest.approx(1)
    assert result['source_coverage_fraction'] == .75


def test_rotation_and_single_camera_rpe():
    est = poses([0, 0])
    est[1, :3, :3] = np.diag([-1, -1, 1])
    result = trajectory_metrics(est, poses([0, 0]))
    assert result['rotation_max_deg'] == pytest.approx(180)
    assert result['rpe_rotation_rmse_deg'] == pytest.approx(180)
    assert trajectory_metrics(poses([0]), poses([1]))['rpe_translation_rmse_m'] is None


@pytest.mark.parametrize('bad', [np.diag([2., 2, 2, 1]), np.diag([-1., 1, 1, 1]), np.full((4, 4), np.nan)])
def test_invalid_se3(bad):
    with pytest.raises(ValueError, match='SE3'):
        trajectory_metrics(bad[None], poses([0]))


def test_absent_provider_is_unavailable(tmp_path):
    assert generic_trajectory(tmp_path, {}) == dict(status='unavailable', reason='no_estimated_trajectory_provider')


def test_descriptor_hash_must_match(tmp_path):
    path = tmp_path/'trajectory.json'
    path.write_text('{}')
    with pytest.raises(ValueError, match='hash'):
        generic_trajectory(tmp_path, {'estimated_trajectory': {'path': str(path), 'sha256': 'wrong'}})


def test_generic_exact_association_and_gauge_binding(tmp_path):
    import json
    from activebench.configuration import file_digest
    estimated = {'schema': 'activebench_estimated_trajectory_v1', 'units': 'meters',
                 'convention': 'opencv_c2w', 'estimator_instance_id': 'worker:1',
                 'estimator_gauge_generation': 2,
                 'frames': [{'source_id': 'rgb:1', 'source_index': 1, 'time': 1.,
                             'c2w_cv': np.eye(4).tolist()}]}
    path = tmp_path/'estimated.json'
    path.write_text(json.dumps(estimated))
    catalog = {'evaluator_only': True, 'frames': [{'source_id': 'rgb:1', 'source_index': 1,
        'time': 1., 'transform_matrix': np.diag([1., -1, -1, 1]).tolist()}]}
    (tmp_path/'transforms_sensors.json').write_text(json.dumps(catalog))
    metadata = {'estimated_trajectory': {'path': 'estimated.json', 'sha256': file_digest(path)},
                'estimator_instance_id': 'worker:1', 'estimator_gauge_generation': 2}
    assert generic_trajectory(tmp_path, metadata)['translation_rmse_m'] == 0
    metadata['estimator_gauge_generation'] = 3
    with pytest.raises(ValueError, match='gauge'):
        generic_trajectory(tmp_path, metadata)
    metadata['estimator_gauge_generation'] = 2
    catalog['frames'][0]['time'] = 2.
    (tmp_path/'transforms_sensors.json').write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match='identity/time'):
        generic_trajectory(tmp_path, metadata)
