"""Evaluator-only metric SE(3) trajectories; no fitting of scale or interpolation."""
import numpy as np


def validate_poses(value):
    poses = np.asarray(value, dtype=float)
    if (poses.ndim != 3 or poses.shape[1:] != (4, 4) or not len(poses)
            or not np.isfinite(poses).all()
            or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(poses[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3], np.eye(3), atol=1e-6, rtol=0)
            or not np.allclose(np.linalg.det(poses[:, :3, :3]), 1., atol=1e-6, rtol=0)):
        raise ValueError('trajectory needs nonempty finite rigid SE3 poses')
    return poses


def _angles(rotations):
    return np.degrees(np.arccos(np.clip((np.trace(rotations, axis1=1, axis2=2)-1)/2, -1, 1)))


def trajectory_metrics(estimated, reference, *, times=None, reference_times=None, scope='exported_source_cameras'):
    estimated, reference = validate_poses(estimated), validate_poses(reference)
    if estimated.shape != reference.shape:
        raise ValueError('trajectory poses must match exactly')
    transform = reference[0] @ np.linalg.inv(estimated[0])
    aligned = transform[None] @ estimated
    translations = np.linalg.norm(aligned[:, :3, 3]-reference[:, :3, 3], axis=1)
    rotations = _angles(reference[:, :3, :3].transpose(0, 2, 1) @ aligned[:, :3, :3])
    def rmse(values):
        return float(np.sqrt(np.mean(values**2))) if len(values) else None
    relative_est = np.linalg.inv(estimated[:-1]) @ estimated[1:]
    relative_ref = np.linalg.inv(reference[:-1]) @ reference[1:]
    delta = np.linalg.inv(relative_ref) @ relative_est
    result = dict(schema='activebench_trajectory_metrics_v1', status='completed', scope=scope,
        alignment=dict(method='SE3_first_camera', scale=1., evaluation_only=True,
                       transform_native_to_world=transform.tolist()),
        translation_rmse_m=rmse(translations), translation_max_m=float(translations.max()),
        rotation_rmse_deg=rmse(rotations), rotation_max_deg=float(rotations.max()),
        rpe_translation_rmse_m=rmse(np.linalg.norm(delta[:, :3, 3], axis=1)),
        rpe_rotation_rmse_deg=rmse(_angles(delta[:, :3, :3])),
        rpe_scope='consecutive_exported_source_pairs', num_rpe_pairs=len(delta), num_poses=len(estimated))
    if times is not None:
        times = np.asarray(times, dtype=float)
        refs = np.asarray(reference_times if reference_times is not None else times, dtype=float)
        if (times.shape != (len(estimated),) or refs.ndim != 1 or len(refs) < len(times)
                or not np.isfinite(times).all() or not np.isfinite(refs).all()
                or np.any(np.diff(times) <= 0) or np.any(np.diff(refs) <= 0)):
            raise ValueError('trajectory times must be finite strictly increasing')
        result.update(num_reference_poses=len(refs), source_coverage_fraction=len(times)/len(refs),
            matched_time_span_s=float(times[-1]-times[0]), reference_time_span_s=float(refs[-1]-refs[0]))
    return result
