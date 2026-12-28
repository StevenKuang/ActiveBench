"""Small evaluator-only campaign metrics, reusing immutable episode artifacts."""
import json
import math
from pathlib import Path

POLICY = 'activebench_metrics_v1'
METRIC_FIELDS = (
    'metrics_status', 'metrics_error',
    'coverage_status', 'coverage_observed_frac', 'coverage_well_observed_frac', 'coverage_reference_type',
    'collision_proposals_status', 'collision_tested_actions', 'collision_static_actions',
    'collision_dynamic_actions', 'collision_both_actions', 'collision_unknown_actions',
    'collision_rejected_actions', 'collision_operational_refusal_actions',
    'dynamic_view_status', 'dynamic_frame_count', 'dynamic_frame_fraction_gt_05',
    'dynamic_frame_fraction_gt_10', 'dynamic_frame_fraction_gt_20', 'dynamic_primary_threshold',
    'dynamic_primary_fraction', 'dynamic_decision_primary_fraction',
    'geometry_depth_status', 'native_depth_mae_fixed', 'native_depth_render_coverage',
    'trajectory_status', 'trajectory_ate_rmse_m', 'trajectory_rotation_rmse_deg',
    'trajectory_rpe_translation_rmse_m', 'trajectory_rpe_rotation_rmse_deg',
    'trajectory_source_coverage_fraction', 'benchmark_metrics')


def metric_policy(primary_threshold=.10):
    if (isinstance(primary_threshold, bool) or not isinstance(primary_threshold, (int, float))
            or not math.isfinite(primary_threshold) or not 0 < primary_threshold < 1):
        raise ValueError('dynamic frame threshold must be finite and between zero and one')
    return dict(schema=POLICY, dynamic_primary_threshold=float(primary_threshold),
                dynamic_thresholds=sorted({.05, .10, .20, float(primary_threshold)}),
                comparison='strictly_greater', coverage_population='recorded_trajectory_stream')


def validate_policy(value):
    if not isinstance(value, dict) or value != metric_policy(value.get('dynamic_primary_threshold')):
        raise ValueError('unknown or inconsistent benchmark metric policy')
    return value


def _state(status, reason=None, **values):
    return dict(status=status, **({'reason': reason} if reason else {}), **values)


def _read(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError('metric input must be a JSON object')
    return value


def _finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def frame_exposure(fractions, policy):
    """Count each exposure once; thresholds are strict, not rounded percentages."""
    fractions = list(fractions)
    if not fractions:
        return _state('unavailable', 'no_frames', num_frames=0)
    if any(not _finite(value) or not 0 <= value <= 1 for value in fractions):
        raise ValueError('distractor pixel fractions must be finite in [0,1]')
    thresholds = [dict(threshold=t, num_frames=sum(value > t for value in fractions),
                       fraction=sum(value > t for value in fractions)/len(fractions))
                  for t in policy['dynamic_thresholds']]
    primary = next(row for row in thresholds if row['threshold'] == policy['dynamic_primary_threshold'])
    return _state('completed', num_frames=len(fractions), thresholds=thresholds, primary=dict(primary))


def _dynamic_view(manifest, policy):
    rows = manifest.get('sensor_publications')
    if not isinstance(rows, list) or not rows:
        return _state('unavailable', 'no_sensor_exposure_log')
    rows = [row for row in rows if row.get('eligible_online') is not False]
    indices = [row['index'] for row in rows]
    if any(type(i) is not int or i < 0 for i in indices) or len(set(indices)) != len(indices):
        raise ValueError('duplicate sensor exposure identities')
    by_index = dict(zip(indices, rows))
    captured = frame_exposure([row['distractor_pixel_fraction'] for row in rows], policy)
    captures = manifest.get('captures', [])
    selected = {row['sensor_sequence'] for row in captures if 'sensor_sequence' in row}
    if not selected <= set(by_index):
        raise ValueError('decision anchor is absent from sensor exposure log')
    decision = frame_exposure([by_index[i]['distractor_pixel_fraction'] for i in sorted(selected)], policy)
    ack_count = manifest.get('runtime', {}).get('method_acknowledged_sensor_count')
    acknowledged = _state('unavailable', 'no_streaming_input_acknowledgment')
    if type(ack_count) is int and ack_count >= 0:
        acknowledged = frame_exposure([row['distractor_pixel_fraction'] for row in rows
                                       if row['index'] < ack_count], policy)
    contract = manifest.get('input_contract')
    rgb = contract.get('rgb') if isinstance(contract, dict) else None
    return _state(captured['status'], primary_threshold=policy['dynamic_primary_threshold'],
        captured=captured, decision_anchors=decision, acknowledged_inputs=acknowledged,
        method_receives_rgb=(rgb == 'simulator' if rgb in ('simulator', 'withheld') else None),
        population='eligible_actual_sensor_exposures',
        interpretation='pixel exposure and input delivery; not algorithmic attention or consumption')


def _collisions(manifest):
    record = manifest.get('collision_proposals')
    if not isinstance(record, dict) or record.get('available') is not True:
        return _state('unavailable', 'proposal_preflight_not_enabled',
                      execution_contacts=manifest.get('collision_execution'))
    if record.get('schema') != 'activebench_collision_proposals_v1':
        raise ValueError('unknown collision proposal schema')
    fields = ('tested_proposals', 'static_collision_actions', 'dynamic_collision_actions',
              'both_collision_actions', 'any_collision_actions', 'unknown_or_outside_actions')
    values = {key: record.get(key) for key in fields}
    if any(type(value) is not int or value < 0 for value in values.values()):
        raise ValueError('invalid collision proposal counts')
    total = values['tested_proposals']
    if (any(value > total for value in values.values())
            or values['both_collision_actions'] > min(values['static_collision_actions'], values['dynamic_collision_actions'])):
        raise ValueError('inconsistent collision proposal counts')
    proposals = record.get('proposals', [])
    if len({p['command_id'] for p in proposals}) != len(proposals) or len(proposals) != total:
        raise ValueError('collision proposals must have unique command identities')
    if any(type(p.get(flag)) is not bool for p in proposals
           for flag in ('static_collision', 'dynamic_collision', 'unknown_or_outside')):
        raise ValueError('collision proposal flags must be booleans')
    expected = dict(tested_proposals=len(proposals),
        static_collision_actions=sum(p['static_collision'] for p in proposals),
        dynamic_collision_actions=sum(p['dynamic_collision'] for p in proposals),
        both_collision_actions=sum(p['static_collision'] and p['dynamic_collision'] for p in proposals),
        any_collision_actions=sum(p['static_collision'] or p['dynamic_collision'] for p in proposals),
        unknown_or_outside_actions=sum(p['unknown_or_outside'] for p in proposals))
    if values != expected:
        raise ValueError('collision counts disagree with proposal ledger')
    optional = {}
    for key, count in (
            ('rejected_actions', sum(bool(p['static_collision'] or p['dynamic_collision']
                                         or p['unknown_or_outside'] or p.get('operational_refusal')
                                         or p.get('reanchor_blocked')) for p in proposals)),
            ('operational_refusal_actions', sum(bool(p.get('operational_refusal')) for p in proposals)),
            ('reanchor_blocked_actions', sum(bool(p.get('reanchor_blocked')) for p in proposals))):
        if key in record:
            if type(record[key]) is not int or record[key] != count:
                raise ValueError('collision refusal counts disagree with proposal ledger')
            optional[key] = count
    return _state('completed', **values, **optional, policy=record.get('policy'),
                  static_dynamic_counts_overlap=True,
                  execution_contacts=manifest.get('collision_execution'))


def _coverage(episode, surface_path, scene_path, coverage_path):
    from dataclasses import asdict
    from activebench.configuration import file_digest
    from activebench.eval.coverage import coverage_from_frames, FrameObservation, reference_provenance, CoverageParams
    from activebench.eval.dataset import training_transforms_path
    from activebench.eval.surface_samples import SurfaceSamples
    from activebench.common.camera import CameraIntrinsics
    if surface_path is None or not Path(surface_path).is_file():
        return _state('unavailable', 'no_frozen_reference_surface')
    metadata = dict(reference_path=str(surface_path), scene_path=scene_path)
    samples = SurfaceSamples.load(surface_path)
    reference = reference_provenance(samples.points, metadata)
    population_root = Path(episode)
    transforms = training_transforms_path(population_root)
    transforms_hash = file_digest(transforms)
    value = None
    if coverage_path and Path(coverage_path).is_file():
        cached = _read(coverage_path)
        existing_hash = cached.get('reference', {}).get('sha256')
        if existing_hash is not None and existing_hash != reference['sha256']:
            raise ValueError('coverage reference differs from the frozen surface')
        if existing_hash is not None:
            if (cached.get('policy') != 'reference_surface_observation_coverage'
                    or cached.get('params') != asdict(CoverageParams())
                    or cached.get('overall', {}).get('num_points') != len(samples.points)):
                raise ValueError('coverage policy or denominator differs from the frozen reference')
            if cached.get('frame_source', {}).get('transforms_sha256') == transforms_hash:
                value = dict(cached, reference=reference)
        # Missing hashes and downsampled common-backend populations cannot
        # authenticate full recorded-trajectory coverage. Recompute that stream.
    # Future report reuse is separate from the common backend's sampled cache.
    # The key binds the exact recorded population and full reference/parameters.
    import hashlib
    cache_identity = dict(schema='activebench_full_recorded_coverage_cache_v1',
        policy='reference_surface_observation_coverage', params=asdict(CoverageParams()),
        transforms_sha256=transforms_hash, reference_sha256=reference['sha256'],
        reference_num_points=len(samples.points))
    cache_key = hashlib.sha256(json.dumps(cache_identity, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    sidecar = population_root/('coverage-full-recorded-v1-'+cache_key+'.json')
    if value is None and sidecar.is_file():
        try:
            cached = _read(sidecar)
            if (cached.get('policy') == cache_identity['policy']
                    and cached.get('params') == cache_identity['params']
                    and cached.get('reference', {}).get('sha256') == reference['sha256']
                    and cached.get('overall', {}).get('num_points') == len(samples.points)
                    and cached.get('frame_source', {}).get('transforms_sha256') == transforms_hash
                    and all(_finite(cached['overall'].get(k)) and 0 <= cached['overall'][k] <= 1
                            for k in ('observed_frac', 'well_observed_frac'))):
                json.dumps(cached, allow_nan=False)
                value = dict(cached, reference=reference)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            # Preserve malformed evidence and compute normally; never overwrite.
            pass
    computed = value is None
    if value is None:
        import numpy as np
        payload = _read(transforms)
        intrinsics = CameraIntrinsics(width=int(payload['w']), height=int(payload['h']),
            fx=float(payload['fl_x']), fy=float(payload['fl_y']), cx=float(payload['cx']), cy=float(payload['cy']))
        def frames():
            from PIL import Image
            for frame in payload['frames']:
                path = population_root/frame['depth_path']
                depth = (np.load(path, allow_pickle=False) if path.suffix == '.npy'
                         else np.asarray(Image.open(path), dtype=float)/1000.)
                yield FrameObservation(np.asarray(frame['transform_matrix'], dtype=float), depth)
        value = coverage_from_frames(frames(), samples.points, samples.normals, intrinsics)
        value['reference'] = reference
        value['frame_source'] = dict(transforms_path=str(transforms), transforms_sha256=transforms_hash,
                                    num_frames=len(payload['frames']))
    for key in ('observed_frac', 'well_observed_frac'):
        if not _finite(value['overall'].get(key)) or not 0 <= value['overall'][key] <= 1:
            raise ValueError('invalid coverage fraction')
    payload_json = json.dumps(value, allow_nan=False)
    if computed:
        try:
            # Exclusive creation preserves existing/invalid cache evidence.
            # Persistence is optional: failure cannot invalidate correct metrics.
            with sidecar.open('x') as stream:
                stream.write(payload_json+'\n')
        except OSError:
            pass
    return _state('completed', **{k: v for k, v in value.items() if k != 'status'},
                  frame_population='recorded_trajectory_stream')


def _authenticated(path, digest, episode):
    from activebench.configuration import file_digest
    path = Path(path)
    if not path.is_absolute():
        path = Path(episode)/path
    if not path.resolve().is_relative_to(Path(episode).resolve()) or file_digest(path) != digest:
        raise ValueError('geometry metric artifact changed or escaped episode')
    value = _read(path)
    json.dumps(value, allow_nan=False)
    return value


def _geometry(episode, status, manifest):
    contract = manifest.get('input_contract', {})
    def applicability(kind, missing):
        if contract.get(kind) == 'gt':
            return _state('not_applicable', 'method_receives_GT_'+kind)
        return _state('unavailable', missing if contract.get(kind) == 'withheld' else 'unknown_input_privileges')
    depth = applicability('depth', 'no_native_depth_evaluation')
    pose = applicability('pose', 'no_estimated_trajectory_provider')
    if contract.get('depth') != 'withheld' and contract.get('pose') != 'withheld':
        return depth, pose
    output = status.get('native_evaluation_result') or {}
    if (status.get('native_final_evaluation') != 'completed'
            or status.get('native_evaluation_cleanup_qualified') is not True
            or output.get('complete') is not True or output.get('additional_training') is not False):
        return depth, pose
    if contract.get('depth') == 'withheld':
        record = output.get('evaluations', {}).get('cube', {})
        if record.get('path'):
            try:
                value = _authenticated(record['path'], record.get('sha256'), episode)
                appearance = value.get('appearance_per_stratum', {}).get('all', {})
                fixed, coverage = appearance.get('depth_mae_fixed'), appearance.get('render_coverage')
                if not (_finite(fixed) and _finite(coverage) and fixed >= 0 and 0 <= coverage <= 1):
                    raise ValueError('invalid or missing fixed-support native depth result')
                depth = _state('completed', depth_mae_fixed_m=fixed, render_coverage=coverage,
                    depth_mae_rendered_m=appearance.get('depth_mae'), reference='clean_held_out_cube_GT_depth',
                    source='unchanged_native_model', eval_path=record['path'], eval_sha256=record['sha256'])
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
                depth = _state('invalid', str(error))
    if contract.get('pose') == 'withheld':
        record = output.get('trajectory', {})
        if record.get('path'):
            try:
                pose = _authenticated(record['path'], record.get('sha256'), episode)
                if pose.get('status') not in ('completed', 'unavailable', 'invalid'):
                    raise ValueError('unknown trajectory metric status')
                if pose.get('status') == 'completed':
                    names = ('translation_rmse_m', 'rotation_rmse_deg', 'source_coverage_fraction')
                    if (any(not _finite(pose.get(name)) or pose[name] < 0 for name in names)
                            or pose['source_coverage_fraction'] > 1
                            or any(pose.get(name) is not None and (not _finite(pose[name]) or pose[name] < 0)
                                   for name in ('rpe_translation_rmse_m', 'rpe_rotation_rmse_deg'))):
                        raise ValueError('invalid trajectory result')
                    if pose.get('alignment', {}).get('scale') != 1.:
                        raise ValueError('trajectory primary metric must preserve metric scale')
                pose = dict(pose, artifact_path=record['path'], artifact_sha256=record['sha256'])
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
                pose = _state('invalid', str(error))
    return depth, pose


def attitude_enforcement_mode(manifest):
    """Execution metadata only; a method's embodiment acknowledgment is not proof of enforcement."""
    runtime = manifest.get('runtime') if isinstance(manifest, dict) else None
    if not isinstance(runtime, dict):
        return 'unknown'
    receipt = runtime.get('embodiment_receipt')
    limits = receipt.get('limits') if isinstance(receipt, dict) else None
    acknowledged = limits.get('motion_dynamics_model') if isinstance(limits, dict) else None
    executed = runtime.get('motion_dynamics')
    historical = ('jerk_limited_bspline_v1', 'jerk_limited_bspline_v2', 'jerk_limited_bspline_v3')
    declared = runtime.get('pitch_enforcement')
    if executed is None and isinstance(declared, dict) and declared.get('declared') == 'saturate_v1':
        return 'target_saturation_v1'   # constant-rate executor with pitch_enforcement saturate_v1
    if executed is None:
        # Preserve historical constant-rate / v1 / v2 / v3 diagnostics. A v4 acknowledgment alone cannot establish
        # that the platform actually ran v4, and an unknown model must not acquire a known enforcement label.
        return 'warn_only' if acknowledged is None or acknowledged in historical else 'unknown'
    declaration = executed.get('declaration') if isinstance(executed, dict) else None
    model = declaration.get('model') if isinstance(declaration, dict) else None
    if acknowledged is not None and acknowledged != model:
        return 'unknown'
    if model == 'jerk_limited_bspline_v4':
        return 'target_saturation_hard_bounds_v1'
    return 'warn_only' if model in historical else 'unknown'


def attitude_compliance(episode, manifest):
    """Optional evaluator-only mechanical pitch diagnostic, never qualification."""
    limits = ((manifest.get('runtime') or {}).get('embodiment_receipt') or {}).get('limits')
    if not isinstance(limits, dict) or not {'min_pitch_rad','max_pitch_rad'} & set(limits):
        return None
    result = dict(schema='activebench_attitude_compliance_v1',status='unavailable',
        enforcement_mode=attitude_enforcement_mode(manifest),declared_pitch_range_rad=None,
        population='all_frames_in_original_transforms_stream',
        frame_count=None,validated_frame_count=0,invalid_frame_count=0,
        min_pitch_rad=None,max_pitch_rad=None,outside_count=None,outside_fraction=None,
        warning_events_status='unavailable',warning_event_count=None,warning_waypoint_count=None,
        warning_scope='command-waypoint warnings; not actual-frame violations',
        pitch_definition='atan2(-OpenGL_R[1,2],OpenGL_R[1,1]); verified roll-free Ry(yaw)Rx(pitch)',
        evaluation_only=True)
    try:
        low,high=limits['min_pitch_rad'],limits['max_pitch_rad']
        if (type(low) not in (int,float) or type(high) not in (int,float)
                or not math.isfinite(low) or not math.isfinite(high)
                or not -math.pi/2 <= low < high <= math.pi/2):
            raise ValueError('invalid declared pitch range')
        result['declared_pitch_range_rad']=[float(low),float(high)]
    except (KeyError,ValueError) as e:
        return dict(result,status='invalid',reason=str(e))
    episode=Path(episode)
    try:
        count=waypoints=0
        with (episode/'runtime-events.jsonl').open() as stream:
            for line in stream:
                event=json.loads(line)
                if event.get('type')=='attitude_limit_exceeded':
                    rows=event.get('waypoints')
                    if not isinstance(rows,list):raise ValueError('malformed attitude warning event')
                    count+=1;waypoints+=len(rows)
        result.update(warning_events_status='completed',warning_event_count=count,warning_waypoint_count=waypoints)
    except FileNotFoundError:
        result['warning_events_reason']='runtime_event_log_missing'
    except (OSError,ValueError,TypeError,AttributeError) as e:
        result.update(warning_events_status='invalid',warning_events_reason=str(e))
    try:
        frames=_read(episode/'transforms_stream.json').get('frames')
        if not isinstance(frames,list):raise ValueError('recorded stream frames must be a list')
        result['frame_count']=len(frames)
        if not frames:return dict(result,reason='recorded_stream_empty')
    except FileNotFoundError:
        return dict(result,reason='recorded_stream_missing')
    except (OSError,ValueError,TypeError) as e:
        return dict(result,status='invalid',reason=str(e))
    import numpy as np
    from activebench.common.transforms import yaw_pitch_to_rotation
    pitches=[];bad=[]
    for index,frame in enumerate(frames):
        try:
            matrix=np.asarray(frame['transform_matrix'],dtype=float)
            if (matrix.shape!=(4,4) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix[3],[0,0,0,1],atol=1e-8,rtol=0)):
                raise ValueError('invalid finite SE3 pose')
            rotation=matrix[:3,:3]
            if (not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-6,rtol=0)
                    or not np.isclose(np.linalg.det(rotation),1.,atol=1e-6,rtol=0)):
                raise ValueError('nonrigid pose')
            pitch=math.atan2(-rotation[1,2],rotation[1,1])
            yaw=math.atan2(-rotation[2,0],rotation[0,0])
            if not np.allclose(rotation,yaw_pitch_to_rotation(yaw,pitch),atol=1e-6,rtol=0):
                raise ValueError('pose is not roll-free 5DoF')
            pitches.append(pitch)
        except (KeyError,ValueError,TypeError,IndexError) as e:
            bad.append(dict(frame_index=index,reason=str(e)))
    result.update(validated_frame_count=len(pitches),invalid_frame_count=len(bad))
    if bad:return dict(result,status='invalid',reason='invalid_or_nonrollfree_recorded_poses',invalid_examples=bad[:3])
    # Match the runtime's 1e-6rad warning tolerance, without conflating populations.
    outside=sum(p<low-1e-6 or p>high+1e-6 for p in pitches)
    result.update(status='completed',min_pitch_rad=min(pitches),max_pitch_rad=max(pitches),
                  outside_count=outside,outside_fraction=outside/len(frames))
    return result


def collect_episode_metrics(episode, status, policy, *, surface_path=None, scene_path=None, coverage_path=None):
    validate_policy(policy)
    episode = Path(episode)
    names = ('coverage', 'collisions', 'dynamic_view', 'depth', 'trajectory')
    result = dict(schema='activebench_episode_metrics_v1', status='completed', input_contract={},
                  acquisition_scope='partial_or_disqualified')
    result.update({name: _state('unavailable', 'no_episode_manifest') for name in names})
    try:
        manifest = _read(episode/'manifest.json')
    except FileNotFoundError:
        result['status'] = 'unavailable'
        return result
    except (OSError, ValueError) as error:
        return dict(result, status='invalid', error=str(error))
    result['input_contract'] = manifest.get('input_contract', {})
    try:
        attitude=attitude_compliance(episode,manifest)
    except (OSError,ValueError,TypeError,KeyError,AttributeError) as error:
        attitude=_state('invalid',str(error),enforcement_mode=attitude_enforcement_mode(manifest),evaluation_only=True)
    if attitude is not None:
        result['attitude_compliance']=attitude
    qualified = (status.get('acquisition') == 'completed' and status.get('qualification') == 'qualified'
                 and status.get('comparable') is True and not status.get('failure') and not manifest.get('failure'))
    result['acquisition_scope'] = 'qualified' if qualified else 'partial_or_disqualified'
    errors = []
    for name, operation in [('collisions', lambda: _collisions(manifest)),
                            ('dynamic_view', lambda: _dynamic_view(manifest, policy))]:
        try:
            result[name] = operation()
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            result[name] = _state('invalid', str(error)); errors.append(name+': '+str(error))
    if qualified:
        try:
            result['coverage'] = _coverage(episode, surface_path, scene_path, coverage_path)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            result['coverage'] = _state('invalid', str(error)); errors.append('coverage: '+str(error))
        try:
            result['depth'], result['trajectory'] = _geometry(episode, status, manifest)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            result['depth'] = result['trajectory'] = _state('invalid', str(error))
    else:
        for name in ('coverage', 'depth', 'trajectory'):
            result[name] = _state('blocked_acquisition', 'acquisition_not_qualified')
    for name in ('depth', 'trajectory'):
        if result[name]['status'] == 'invalid':
            errors.append(name+': '+result[name].get('reason', 'invalid geometry result'))
    if errors:
        result.update(status='invalid', error='; '.join(errors))
    return result


def flatten_metrics(result):
    row = dict.fromkeys(METRIC_FIELDS)
    row.update(metrics_status=result['status'], metrics_error=result.get('error'), benchmark_metrics=result)
    coverage, collision, dynamics, depth, pose = (result[key] for key in ('coverage', 'collisions', 'dynamic_view', 'depth', 'trajectory'))
    row.update(coverage_status=coverage['status'], collision_proposals_status=collision['status'],
        dynamic_view_status=dynamics['status'], geometry_depth_status=depth['status'], trajectory_status=pose['status'])
    if coverage['status'] == 'completed':
        row.update(coverage_observed_frac=coverage['overall']['observed_frac'],
            coverage_well_observed_frac=coverage['overall']['well_observed_frac'], coverage_reference_type=coverage['reference']['type'])
    if collision['status'] == 'completed':
        for field, source in [('collision_tested_actions','tested_proposals'), ('collision_static_actions','static_collision_actions'),
                              ('collision_dynamic_actions','dynamic_collision_actions'), ('collision_both_actions','both_collision_actions'),
                              ('collision_unknown_actions','unknown_or_outside_actions'),
                              ('collision_rejected_actions','rejected_actions'),
                              ('collision_operational_refusal_actions','operational_refusal_actions')]:
            row[field] = collision.get(source)
    if dynamics['status'] == 'completed':
        captured = dynamics['captured']
        row.update(dynamic_frame_count=captured['num_frames'], dynamic_primary_threshold=dynamics['primary_threshold'],
                   dynamic_primary_fraction=captured['primary']['fraction'])
        for threshold, suffix in ((.05,'05'), (.10,'10'), (.20,'20')):
            row['dynamic_frame_fraction_gt_'+suffix] = next(x['fraction'] for x in captured['thresholds'] if x['threshold'] == threshold)
        row['dynamic_decision_primary_fraction'] = dynamics['decision_anchors'].get('primary', {}).get('fraction')
    if depth['status'] == 'completed':
        row.update(native_depth_mae_fixed=depth['depth_mae_fixed_m'], native_depth_render_coverage=depth['render_coverage'])
    if pose['status'] == 'completed':
        for field, source in [('trajectory_ate_rmse_m','translation_rmse_m'), ('trajectory_rotation_rmse_deg','rotation_rmse_deg'),
                              ('trajectory_rpe_translation_rmse_m','rpe_translation_rmse_m'),
                              ('trajectory_rpe_rotation_rmse_deg','rpe_rotation_rmse_deg'),
                              ('trajectory_source_coverage_fraction','source_coverage_fraction')]:
            row[field] = pose.get(source)
    return row


def report_markdown(result):
    """One compact row per frozen cell; full counts/provenance remain in JSON."""
    def value(row, key, digits=3):
        number = row.get(key)
        return f'{number:.{digits}f}' if _finite(number) else '—'
    lines = ['# ActiveBench campaign metrics', '',
        f"Frozen denominator: {result['denominator']}. Missing and failed cells remain included.", '',
        '| Scene / condition / seed | Method | Acquisition | Cube PSNR common / native | Sev / cln common | Sev / cln native | Coverage | Static / dynamic proposals | Dynamic frames > primary | Native depth MAE | Pose ATE |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in result['rows']:
        identity = f"{row['scene']} / {row['condition']} / {row['seed']}"
        labels = [identity, row['method'], row['acquisition'], value(row,'psnr')+' / '+value(row,'native_cube_psnr'),
            value(row,'regional_severe_psnr')+' / '+value(row,'regional_clean_psnr'),
            value(row,'native_regional_severe_psnr')+' / '+value(row,'native_regional_clean_psnr'), value(row,'coverage_observed_frac'),
            value(row,'collision_static_actions',0)+' / '+value(row,'collision_dynamic_actions',0),
            value(row,'dynamic_primary_fraction'), value(row,'native_depth_mae_fixed'), value(row,'trajectory_ate_rmse_m')]
        lines.append('| '+' | '.join(str(x).replace('|','\\|').replace('\n',' ') for x in labels)+' |')
    lines += ['', 'Coverage is a fraction of frozen rendered reference points; mesh and GS surrogate domains stay separate.',
        'Collision columns count proposed actions, with overlapping static/dynamic counts; execution contacts are separate.',
        'Dynamic exposure uses strict thresholds and is not a measure of algorithmic attention. The frozen policy gives the primary threshold.',
        'Native depth/trajectory metrics apply only to the corresponding withheld inputs. Pose alignment fits no scale.',
        'Common offline appearance and final native maps are separate from deadline-available online reconstruction.', '',
        'Per-cell status, reasons, sample counts and source provenance are in results.json and results.csv.', '']
    return '\n'.join(lines)
