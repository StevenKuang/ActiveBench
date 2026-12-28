"""Score existing final native maps against cube and regional clean targets.

RAUM publication authentication and earliest-camera rigid gauge alignment
were qualified in the 2026-10-25 native-final-and-common experiment and are
maintained here without importing any experiment. The estimator receives no
reference cameras. No training, optimization, model rewriting or model copying.

`evaluate_refined` (`--refined-dir`) scores a post-deadline refinement of the
RAUM terminal model (raum.refinement) with the same alignment, as a
separately labelled measurement (additional_training true, online_credit false,
its own output names); it never replaces the evaluation of the online model.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def _json(path):
    return json.loads(Path(path).read_text())


def _owned(episode, value):
    path = Path(value).resolve(strict=True)
    if not path.is_relative_to(Path(episode).resolve(strict=True)):
        raise ValueError('native evaluation input escaped its episode')
    return path


SHARED_MEMORY_ARCHIVE = Path('method/native_client/native/shared-memory-archive.json')


def _publication_resolver(episode):
    """Resolve RAUM publication paths, including its shared-memory handoff.

    With content_audit_policy shared_memory_v1 the publications live under /dev/shm during the run and are archived
    into the episode at its end (shared-memory-archive.json). The export then names the live root: an absolute
    manifest path below .../joint_state/ and surface paths relative to that root. Both map into the archive inside
    the episode; the bytes are authenticated by sha256 exactly as for on-disk publications. Without an archive
    record every path resolves as before."""
    record_path = Path(episode) / SHARED_MEMORY_ARCHIVE
    if not record_path.is_file():
        return lambda value: _owned(episode, value)
    archive = _owned(episode, _json(record_path)['archive'])

    def resolve(value):
        path = Path(value)
        if not path.is_absolute():
            return _owned(episode, archive / path)
        if path.is_relative_to('/dev/shm'):
            parts = path.parts
            roots = [index for index, part in enumerate(parts) if part == 'joint_state']
            if not roots or roots[-1] == len(parts) - 1:
                raise ValueError('shared-memory publication path outside a joint_state root: %s' % value)
            return _owned(episode, archive.joinpath(*parts[roots[-1] + 1:]))
        return _owned(episode, value)
    return resolve


def _reauthenticate_archive(episode, terminal):
    """Independent re-authentication of a shared_memory_v1 terminal model from the episode's archive.

    The method's own audit produced the run's native_publication_authentication; its package declares it
    (activebench.method_packages, capability ``terminal_archive_authenticator`` of the agent ``raum``). Replayed
    here on the archive (all manifests and components, the final surface), it must verify the export again with
    the same revision, manifest digest and Gaussian count."""
    from activebench.method_packages import capability
    _authenticate = capability('raum', 'terminal_archive_authenticator')
    if _authenticate is None:
        raise ModuleNotFoundError('re-authenticating a shared-memory archive needs the method package that wrote '
                                  'it; no installed method package declares terminal_archive_authenticator')
    audit = _authenticate(Path(episode))
    replay = audit.get('terminal_export', {})
    if (audit.get('content_audit_policy') != 'shared_memory_v1' or replay.get('verified') is not True
            or any(replay.get(key) != terminal.get(key)
                   for key in ('source_revision', 'source_manifest_sha256', 'gaussian_count'))):
        raise ValueError('shared-memory archive does not re-authenticate the terminal model')
    return audit


def raum_alignment(episode, final, persistence):
    """Authenticate saved operands and fix the earliest exported camera gauge."""
    from scipy.spatial.transform import Rotation
    from activebench.configuration import file_digest
    from activebench.eval.raum_backend import align_metric_trajectory

    episode = Path(episode).resolve(strict=True)
    auth = persistence.get('native_publication_authentication', {})
    terminal = auth.get('terminal_export', {})
    if (persistence.get('complete') is not True or terminal.get('verified') is not True
            or final.get('status') != 'exported'
            or final.get('reused_existing_terminal_export') is not True):
        raise ValueError('RAUM has no authenticated terminal model')
    directory = _owned(episode, final['directory'])
    model = _owned(episode, directory / final['artifact'])
    export_path = _owned(episode, directory / final['method_receipt'])
    report = _json(export_path)
    source = report['source']
    publication = source['publication']
    published = _publication_resolver(episode)
    manifest_path = published(publication['manifest_path'])
    if (file_digest(manifest_path) != publication['manifest_sha256']
            or publication['revision'] != terminal['source_revision']
            or publication['manifest_sha256'] != terminal['source_manifest_sha256']):
        raise ValueError('terminal model publication authentication mismatch')
    manifest = _json(manifest_path)
    descriptor = source['descriptor']
    if (manifest.get('gaussian_surface') != descriptor
            or manifest.get('estimator_world_gauge') != 'native_estimated_world_no_GT_orientation'
            or source.get('estimator_instance_id') != manifest.get('estimator_instance_id')
            or source.get('estimator_gauge_generation') != manifest.get('estimator_gauge_generation')
            or report.get('final_optimization') is not False
            or report.get('finite_gaussians') is not True):
        raise ValueError('terminal model gauge/source mismatch')
    original = published(descriptor['path'])
    if file_digest(original) != descriptor['sha256']:
        raise ValueError('native source surface changed')
    refs = descriptor['metadata']
    ids, indices, times = refs['source_ids'], refs['source_indices'], refs['source_times_s']
    if (not ids or not len(ids) == len(indices) == len(times)
            or len(set(ids)) != len(ids) or len(set(indices)) != len(indices)
            or not np.isfinite(times).all()):
        raise ValueError('invalid exported source camera inventory')
    if (episode / SHARED_MEMORY_ARCHIVE).is_file():
        # shared_memory_v1 stores the published surface as a manifest + blocks: the method's own audited reader
        # replays the archived journal and compares every exported array with the published final surface.
        _reauthenticate_archive(episode, terminal)
        with np.load(model, allow_pickle=False) as saved:
            poses = saved['source_poses_w2c'].copy()
            count = len(saved['centers'])
    else:
        with np.load(original, allow_pickle=False) as raw, np.load(model, allow_pickle=False) as saved:
            if set(saved.files) != set(raw.files) | {'quats_wxyz'}:
                raise ValueError('terminal model fields differ from authenticated surface')
            for key in raw.files:
                if not np.array_equal(raw[key], saved[key]):
                    raise ValueError('terminal model changed: ' + key)
            if not np.array_equal(saved['quats_wxyz'], raw['rotations']):
                raise ValueError('terminal Gaussian rotations differ')
            poses = saved['source_poses_w2c'].copy()
            count = len(saved['centers'])
    if count != terminal['gaussian_count'] or count != final['gaussian_count']:
        raise ValueError('terminal Gaussian count mismatch')
    if (poses.shape != (len(ids), 7) or not np.isfinite(poses).all()
            or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1., atol=1e-4, rtol=0)):
        raise ValueError('invalid saved source camera table')
    sensor_path = episode / 'transforms_sensors.json'
    catalog = _json(sensor_path)
    if catalog.get('evaluator_only') is not True:
        raise ValueError('alignment requires the evaluator-only captured sensor catalog')
    by_id = {}
    for frame in catalog['frames']:
        if frame['source_id'] in by_id:
            raise ValueError('duplicate evaluator camera source identity')
        by_id[frame['source_id']] = frame
    estimated, reference = [], []
    order = sorted(range(len(ids)), key=lambda i: (times[i], indices[i]))
    gl_cv = np.diag([1., -1., -1., 1.])
    for i in order:
        frame = by_id.get(ids[i])
        if (frame is None or frame.get('source_index') != indices[i]
                or frame.get('time') != times[i]):
            raise ValueError('exported source has no exact evaluator camera identity/time match')
        w2c = np.eye(4)
        w2c[:3, :3] = Rotation.from_quat(poses[i, 3:]).as_matrix()
        w2c[:3, 3] = poses[i, :3]
        estimated.append(np.linalg.inv(w2c))
        camera = np.asarray(frame['transform_matrix'], dtype=float) @ gl_cv
        if (camera.shape != (4, 4) or not np.isfinite(camera).all()
                or not np.allclose(camera[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
                or not np.allclose(camera[:3, :3].T @ camera[:3, :3], np.eye(3), atol=1e-6, rtol=0)
                or not np.isclose(np.linalg.det(camera[:3, :3]), 1., atol=1e-6, rtol=0)):
            raise ValueError('invalid evaluator camera SE3')
        reference.append(camera)
    transform, alignment = align_metric_trajectory(estimated, reference)
    from activebench.eval.trajectory import trajectory_metrics
    metrics = trajectory_metrics(estimated, reference, times=[times[i] for i in order],
        reference_times=sorted(frame['time'] for frame in catalog['frames']))
    alignment['trajectory_metrics'] = metrics
    first = order[0]
    alignment.update(anchor_source_id=ids[first], anchor_source_index=indices[first],
        anchor_time_s=times[first], reference_catalog=str(sensor_path),
        reference_catalog_sha256=file_digest(sensor_path),
        source_manifest_sha256=publication['manifest_sha256'],
        estimator_instance_id=source['estimator_instance_id'],
        estimator_gauge_generation=source['estimator_gauge_generation'],
        scale_fitted=False, trajectory_warped=False, estimator_received_evaluator_data=False)
    metadata = dict(schema_version=1, kind='gaussians', artifact=str(model),
        sha256=file_digest(model), primitives=count, source='method_native', method='raum',
        additional_training=False, coordinate_frame='native_estimated_world_no_GT_orientation',
        num_training_views=len(ids), alignment=alignment,
        color_limitation='existing shared surface stores clipped RGB, without original raw SH0',
        terminal_export_receipt=str(export_path), terminal_export_sha256=file_digest(export_path))
    return model, transform, metadata


def generic_trajectory(episode, metadata):
    """Read an optional method-owned receipt; evaluator poses never leave here."""
    from activebench.configuration import file_digest
    from activebench.eval.trajectory import trajectory_metrics
    descriptor = metadata.get('estimated_trajectory')
    if descriptor is None:
        return dict(status='unavailable', reason='no_estimated_trajectory_provider')
    candidate = Path(descriptor['path'])
    path = _owned(episode, candidate if candidate.is_absolute() else Path(episode)/candidate)
    if file_digest(path) != descriptor['sha256']:
        raise ValueError('estimated trajectory hash mismatch')
    data = _json(path)
    if (data.get('schema') != 'activebench_estimated_trajectory_v1'
            or data.get('convention') != 'opencv_c2w' or data.get('units') != 'meters'
            or not data.get('estimator_instance_id') or data.get('estimator_gauge_generation') is None):
        raise ValueError('estimated trajectory convention or gauge missing')
    for key in ('estimator_instance_id', 'estimator_gauge_generation'):
        if metadata.get(key) != data[key]:
            raise ValueError('estimated trajectory does not bind the native model gauge')
    catalog = _json(Path(episode)/'transforms_sensors.json')
    if catalog.get('evaluator_only') is not True:
        raise ValueError('trajectory requires evaluator-only sensor catalog')
    frames = data['frames']
    if not frames:
        raise ValueError('estimated trajectory is empty')
    for field in ('source_id', 'source_index'):
        if len({frame[field] for frame in frames}) != len(frames):
            raise ValueError('duplicate estimated trajectory source identity')
    by_id = {frame['source_id']: frame for frame in catalog['frames']}
    if len(by_id) != len(catalog['frames']):
        raise ValueError('duplicate evaluator trajectory source identity')
    frames = sorted(frames, key=lambda frame: (frame['time'], frame['source_index']))
    reference = []
    for frame in frames:
        ref = by_id.get(frame['source_id'])
        if ref is None or any(frame[key] != ref[key] for key in ('source_index', 'time')):
            raise ValueError('estimated trajectory source identity/time mismatch')
        reference.append(np.asarray(ref['transform_matrix']) @ np.diag([1., -1., -1., 1.]))
    result = trajectory_metrics([frame['c2w_cv'] for frame in frames], reference,
        times=[frame['time'] for frame in frames],
        reference_times=sorted(frame['time'] for frame in catalog['frames']),
        scope=data.get('scope', 'exported_source_cameras'))
    result.update(source_path=str(path), source_sha256=descriptor['sha256'],
        estimator_instance_id=data['estimator_instance_id'],
        estimator_gauge_generation=data['estimator_gauge_generation'])
    return result


def evaluate(cell_dir, surface_samples, cube_set, regional_set=None, *, require_lpips=False):
    """Score the same authenticated model in two separate sets, with no fitting."""
    from activebench.configuration import file_digest, write_json
    from activebench.eval.retrain import RetrainConfig, run_retrain_eval
    from activebench.native import validate_native
    cell = Path(cell_dir)
    status = _json(cell / 'status.json')
    episode = cell / 'episode'
    if status.get('acquisition') != 'completed' or status.get('comparable') is False:
        raise ValueError('native evaluation requires a completed comparable acquisition')
    final = status.get('native_final_reconstruction', {})
    if final.get('status') != 'exported':
        raise ValueError('no final native Gaussian appearance model; no fallback')
    transform = None
    if final.get('provider') == 'raum_existing_terminal_export':
        model, transform, metadata = raum_alignment(episode, final, status['terminal_persistence'])
    else:
        native = _owned(episode, final['directory'])
        if (native != (episode / 'reconstructions' / 'native').resolve()
                or file_digest(native / 'native.json') != final['native_sha256']
                or file_digest(native / final['artifact']) != final['sha256']):
            raise ValueError('native final export changed')
        metadata = validate_native(native)
        if metadata.get('kind') != 'gaussians' or metadata.get('additional_training') is not False:
            raise ValueError('native final model is not an unchanged Gaussian appearance model')
        model = _owned(episode, native / final['artifact'])
    try:
        trajectory = (metadata['alignment']['trajectory_metrics'] if transform is not None
                      else generic_trajectory(episode, metadata))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        trajectory = dict(status='invalid', reason=type(exc).__name__ + ': ' + str(exc))
    before = file_digest(model)
    sets = [('cube', Path(cube_set), 'native-final-evaluation')]
    if regional_set is not None:
        sets.append(('regional', Path(regional_set), 'native-final-regional'))
    for _, _, name in sets:
        if (episode/'reconstructions'/name).exists():
            raise ValueError('native evaluation output exists; preserve the previous attempt: ' + name)
    output = dict(schema='activebench_native_final_evaluation_v1', complete=False, additional_training=False,
                  online_credit=False, model=str(model), model_sha256=before, evaluations={})
    for label, target, name in sets:
        result = run_retrain_eval(episode, Path(surface_samples), config=RetrainConfig(
            backend='native', run_name=name, train_iterations=0, eval_only=True,
            require_lpips=require_lpips, save_renders=True), eval_set_dir=target,
            native_model_path=model, native_model_metadata=metadata, model_to_world=transform)
        appearance = result['appearance_per_stratum']['all']
        score = appearance['psnr']
        if score is None or not np.isfinite(score):
            raise ValueError('native final PSNR is unavailable/nonfinite: ' + label)
        evaluation = episode/'reconstructions'/name/'eval.json'
        output['evaluations'][label] = dict(psnr=score, ssim=appearance.get('ssim'), lpips=appearance.get('lpips'),
            path=str(evaluation), sha256=file_digest(evaluation),
            eval_set=str(target), eval_set_sha256=file_digest(target/'transforms_eval_shared.json'))
        shared = evaluation.parent / 'eval_shared.json'
        if shared.is_file():
            output['evaluations'][label].update(shared_path=str(shared), shared_sha256=file_digest(shared))
        elif label == 'regional':
            raise ValueError('native regional class summary is missing')
        if file_digest(model) != before:
            raise ValueError('native model changed during evaluation')
    trajectory_path = episode/'reconstructions'/'native-final-evaluation'/'trajectory.json'
    write_json(trajectory_path, trajectory)
    output['trajectory'] = dict(status=trajectory['status'], path=str(trajectory_path),
                              sha256=file_digest(trajectory_path))
    if trajectory.get('reason'):
        output['trajectory']['reason'] = trajectory['reason']
    output['complete'] = True
    return output


REFINEMENT_SCHEMA = 'raum_post_deadline_refinement_v1'


def evaluate_refined(cell_dir, refined_dir, surface_samples, cube_set, regional_set=None, *, require_lpips=False):
    """Score a post-deadline refinement of the authenticated RAUM terminal model: a separately labelled measurement.

    The refinement (raum.refinement) must bind the authenticated terminal export by sha256 and declare
    itself as trained after the acquisition. The result carries additional_training=True and online_credit=False,
    is written under its own names and never replaces the native-final evaluation of the online model.
    """
    from activebench.configuration import file_digest
    from activebench.eval.retrain import RetrainConfig, run_retrain_eval
    cell = Path(cell_dir)
    status = _json(cell / 'status.json')
    episode = cell / 'episode'
    if status.get('acquisition') != 'completed' or status.get('comparable') is False:
        raise ValueError('native evaluation requires a completed comparable acquisition')
    final = status.get('native_final_reconstruction', {})
    if final.get('status') != 'exported' or final.get('provider') != 'raum_existing_terminal_export':
        raise ValueError('post-deadline refinement is defined for the authenticated RAUM terminal export')
    original, transform, metadata = raum_alignment(episode, final, status['terminal_persistence'])
    refined_dir = Path(refined_dir).resolve(strict=True)
    receipt_path, model = refined_dir / 'refinement.json', refined_dir / 'gaussians.npz'
    receipt = _json(receipt_path)
    with np.load(model, allow_pickle=False) as saved:
        count = len(saved['centers'])
        poses_unchanged = 'source_poses_w2c' in saved.files
        if poses_unchanged:
            with np.load(original, allow_pickle=False) as first:
                poses_unchanged = np.array_equal(saved['source_poses_w2c'], first['source_poses_w2c'])
    if (receipt.get('schema') != REFINEMENT_SCHEMA or receipt.get('post_deadline') is not True
            or receipt.get('additional_training') is not True or receipt.get('online_credit') is not False
            or receipt.get('input', {}).get('gaussians_sha256') != file_digest(original)
            or receipt.get('output', {}).get('sha256') != file_digest(model)
            or receipt.get('output', {}).get('gaussian_count') != count or not poses_unchanged):
        raise ValueError('refinement receipt does not bind the authenticated terminal model and its output')
    declaration = dict(schema=REFINEMENT_SCHEMA, post_deadline=True, online_credit=False,
                       receipt=str(receipt_path), receipt_sha256=file_digest(receipt_path),
                       input_sha256=file_digest(original), steps=receipt['settings']['steps'],
                       train_wall_s=receipt['timing']['train_wall_s'],
                       dynamic_suppression=receipt.get('dynamic_suppression', {}).get('enabled'))
    record = dict(metadata, artifact=str(model), sha256=file_digest(model), primitives=count,
                  additional_training=True, post_deadline_refinement=declaration)
    record.pop('color_limitation', None)   # the refinement stores its raw sh0 band
    before = file_digest(model)
    sets = [('cube', Path(cube_set), 'native-refined-evaluation')]
    if regional_set is not None:
        sets.append(('regional', Path(regional_set), 'native-refined-regional'))
    for _, _, name in sets:
        if (episode/'reconstructions'/name).exists():
            raise ValueError('refined evaluation output exists; preserve the previous attempt: ' + name)
    output = dict(schema='activebench_native_refined_evaluation_v1', complete=False, additional_training=True,
                  online_credit=False, label='post_deadline_refinement', model=str(model), model_sha256=before,
                  terminal_model=str(original), terminal_model_sha256=file_digest(original),
                  refinement=declaration, evaluations={})
    for label, target, name in sets:
        result = run_retrain_eval(episode, Path(surface_samples), config=RetrainConfig(
            backend='native', run_name=name, train_iterations=0, eval_only=True,
            require_lpips=require_lpips, save_renders=True), eval_set_dir=target,
            native_model_path=model, native_model_metadata=record, model_to_world=transform)
        appearance = result['appearance_per_stratum']['all']
        score = appearance['psnr']
        if score is None or not np.isfinite(score):
            raise ValueError('refined native PSNR is unavailable/nonfinite: ' + label)
        evaluation = episode/'reconstructions'/name/'eval.json'
        output['evaluations'][label] = dict(psnr=score, ssim=appearance.get('ssim'), lpips=appearance.get('lpips'),
            path=str(evaluation), sha256=file_digest(evaluation),
            eval_set=str(target), eval_set_sha256=file_digest(target/'transforms_eval_shared.json'))
        if file_digest(model) != before:
            raise ValueError('refined model changed during evaluation')
    output['complete'] = True
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cell-dir', type=Path, required=True)
    parser.add_argument('--surface-samples', type=Path, required=True)
    parser.add_argument('--cube-set', type=Path, required=True)
    parser.add_argument('--regional-set', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--require-lpips', action='store_true')
    parser.add_argument('--refined-dir', type=Path,
                        help='score this post-deadline refinement (the method\'s own refinement) instead, as a '
                             'separately labelled measurement')
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('output exists; preserve previous evidence')
    from activebench.configuration import write_json
    try:
        if args.refined_dir is not None:
            output = evaluate_refined(args.cell_dir, args.refined_dir, args.surface_samples, args.cube_set,
                                      args.regional_set, require_lpips=args.require_lpips)
        else:
            output = evaluate(args.cell_dir, args.surface_samples, args.cube_set, args.regional_set,
                              require_lpips=args.require_lpips)
    except Exception as exc:
        write_json(args.output, dict(complete=False, additional_training=args.refined_dir is not None,
                                    failure=type(exc).__name__ + ': ' + str(exc)))
        raise
    write_json(args.output, output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

