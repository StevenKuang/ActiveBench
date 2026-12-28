"""Failure-inclusive operational result tables for frozen overnight campaigns."""
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path

FIELDS = ('scene', 'condition', 'seed', 'method', 'acquisition', 'offline_reconstruction',
          'failure', 'unsupported_reason', 'block_reason', 'qualification', 'comparable',
          'actual_acquisition_wall_s', 'path_length_m', 'train_wall_time_s',
          'num_train_views', 'num_gaussians', 'psnr', 'ssim', 'lpips', 'depth_mae',
          'completeness_up_0_05', 'completeness_down_0_05', 'completeness_side_0_05',
          'accuracy_median', 'unavailable_metrics', 'eval_path', 'eval_error', 'status_error')
REGIONAL_FIELDS = ('regional_psnr', 'regional_severe_psnr', 'regional_clean_psnr',
                   'regional_eval_path', 'regional_shared_path', 'regional_eval_error')
NATIVE_FIELDS = ('native_final_evaluation', 'native_evaluation_failure', 'native_cube_psnr',
                 'native_regional_psnr', 'native_regional_severe_psnr', 'native_regional_clean_psnr',
                 'native_cube_eval_path', 'native_regional_eval_path', 'native_eval_error')

METRICS = ('train_wall_time_s', 'num_train_views', 'num_gaussians', 'psnr', 'ssim',
           'lpips', 'depth_mae', 'completeness_up_0_05', 'completeness_down_0_05',
           'completeness_side_0_05', 'accuracy_median')


def _number(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('metric must be a finite number or null')
    return value


def _object(value):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError('evaluation section must be a JSON object')
    return value


def _metrics(evaluation, backend):
    evaluation = _object(evaluation)
    if 'appearance_per_stratum' not in evaluation or 'geometry' not in evaluation:
        raise ValueError('evaluation is missing appearance or geometry sections')
    config = _object(evaluation.get('config'))
    if config.get('backend', backend) != backend:
        raise ValueError('evaluation backend differs from the frozen common backend')
    if evaluation.get('failure'):
        raise ValueError('evaluation records a failure')
    appearance = _object(_object(evaluation.get('appearance_per_stratum')).get('all'))
    geometry = _object(evaluation.get('geometry'))
    bins = _object(geometry.get('bins'))
    values = {'train_wall_time_s': _object(evaluation.get('resource_usage')).get('train_wall_time_s'),
              'num_train_views': evaluation.get('num_train_views'),
              'num_gaussians': evaluation.get('num_gaussians'),
              'accuracy_median': _object(geometry.get('accuracy')).get('median')}
    values.update({key: appearance.get(key) for key in ('psnr', 'ssim', 'lpips', 'depth_mae')})
    for orientation in ('up', 'down', 'side'):
        values['completeness_' + orientation + '_0_05'] = _object(bins.get(orientation)).get('completeness@0.05')
    unavailable = []
    converted = {}
    structural = {'train_wall_time_s', 'num_train_views', 'num_gaussians'}
    for key, value in values.items():
        if key not in structural and (value is None or (
                not isinstance(value, bool) and isinstance(value, (int, float)) and not math.isfinite(value))):
            converted[key] = None
            unavailable.append(key)
        else:
            converted[key] = _number(value)
    converted['unavailable_metrics'] = ','.join(unavailable) or None
    return converted


def _error(exc):
    return type(exc).__name__ + ': ' + str(exc)


def _class_metrics(payload, condition):
    payload = _object(payload)
    if payload.get('failure'):
        raise ValueError('regional class summary records a failure')
    classes = _object(_object(payload.get('class_psnr')).get(condition))
    values = {}
    for label in ('severe', 'clean'):
        entry = _object(classes.get(label))
        if entry:
            count = entry.get('n')
            if type(count) is not int or count < 1:
                raise ValueError('regional class count must be a positive integer')
        values[label] = _number(entry.get('psnr'))
    # Missing classes are explicit sampling shortfalls, never fabricated zero scores.
    return values


def _authenticated_evaluation(record, expected, backend):
    from activebench.configuration import file_digest
    record = _object(record)
    if not isinstance(record.get('path'), str) or Path(record['path']).absolute() != expected.absolute():
        raise ValueError('native evaluation path differs from the canonical output')
    if not isinstance(record.get('sha256'), str) or file_digest(expected) != record['sha256']:
        raise ValueError('native evaluation hash mismatch')
    values = _metrics(json.loads(expected.read_text()), backend)
    if values['psnr'] != _number(record.get('psnr')):
        raise ValueError('native evaluation PSNR differs from its completion receipt')
    return values


def _common_regional(row, status, canonical, backend, condition, eligible):
    evaluation, shared = canonical/'eval.json', canonical/'eval_shared.json'
    row.update(regional_eval_path=str(evaluation), regional_shared_path=str(shared))
    if not eligible:
        return
    if status.get('offline_regional_reconstruction') != 'completed':
        row['regional_eval_error'] = 'regional evaluation is not completed'
        return
    if status.get('offline_regional_cleanup_qualified') is not True:
        row['regional_eval_error'] = 'regional evaluation cleanup is not qualified'
        return
    try:
        row['regional_psnr'] = _metrics(json.loads(evaluation.read_text()), backend)['psnr']
    except (OSError, ValueError, TypeError) as exc:
        row['regional_eval_error'] = _error(exc)
        return
    try:
        values = _class_metrics(json.loads(shared.read_text()), condition)
        row.update(regional_severe_psnr=values['severe'], regional_clean_psnr=values['clean'])
    except (OSError, ValueError, TypeError) as exc:
        row['regional_eval_error'] = _error(exc)


def _native_results(row, status, episode, condition, eligible, regional):
    cube = episode/'reconstructions/native-final-evaluation/eval.json'
    region = episode/'reconstructions/native-final-regional/eval.json'
    row.update(native_final_evaluation=status.get('native_final_evaluation', 'not_started'),
               native_evaluation_failure=status.get('native_evaluation_failure') or status.get('native_evaluation_process_error'),
               native_cube_eval_path=str(cube), native_regional_eval_path=str(region) if regional else None)
    if not eligible or row['native_final_evaluation'] != 'completed':
        return
    if status.get('native_evaluation_cleanup_qualified') is not True:
        row['native_eval_error'] = 'native evaluation cleanup is not qualified'
        return
    output = status.get('native_evaluation_result')
    errors = []
    try:
        output = _object(output)
        if output.get('complete') is not True or output.get('additional_training') is not False:
            raise ValueError('native evaluation lacks an unchanged completed-model receipt')
        evaluations = _object(output.get('evaluations'))
    except (ValueError, TypeError) as exc:
        row['native_eval_error'] = _error(exc)
        return
    for label, expected, field in [('cube',cube,'native_cube_psnr')] + (
            [('regional',region,'native_regional_psnr')] if regional else []):
        try:
            values = _authenticated_evaluation(evaluations.get(label), expected, 'native')
            row[field] = values['psnr']
        except (OSError, ValueError, TypeError) as exc:
            errors.append(label + ': ' + _error(exc))
            continue
        if label == 'regional':
            try:
                from activebench.configuration import file_digest
                record = _object(evaluations.get(label))
                shared = expected.with_name('eval_shared.json')
                if (not isinstance(record.get('shared_path'), str)
                        or Path(record['shared_path']).absolute() != shared.absolute()):
                    raise ValueError('native regional class path differs from the canonical output')
                if (not isinstance(record.get('shared_sha256'), str)
                        or file_digest(shared) != record['shared_sha256']):
                    raise ValueError('native regional class summary hash mismatch')
                classes = _class_metrics(json.loads(shared.read_text()), condition)
                row.update(native_regional_severe_psnr=classes['severe'],
                           native_regional_clean_psnr=classes['clean'])
            except (OSError, ValueError, TypeError) as exc:
                errors.append('regional classes: ' + _error(exc))
    row['native_eval_error'] = '; '.join(errors) or None


def _write_once(path, content):
    try:
        with path.open('xb') as stream:
            stream.write(content)
    except FileExistsError:
        if path.read_bytes() != content:
            raise ValueError('different results already exist; refusing overwrite: ' + str(path))


def interrupted_report_dir(output_dir, status_paths):
    """Preserve an abort snapshot without occupying a resumed run's final report."""
    from activebench.configuration import digest, file_digest
    identity = digest([file_digest(path) for path in status_paths])
    return Path(output_dir)/('interrupted-'+identity[:16])


def write_results(root, recipe, *, campaign_root=None, output_dir=None):
    """Write every frozen cell; only qualified completed cells expose scores.

    Historical callers read ``root/runs`` and write into ``root``. Explicit
    roots support the public direct campaign layout without changing the cell
    status, model or result formats.
    """
    root = Path(root).expanduser().absolute()
    campaign_root = (root / 'runs' if campaign_root is None
                     else Path(campaign_root).expanduser().absolute())
    output_dir = (root if output_dir is None
                  else Path(output_dir).expanduser().absolute())
    roster = recipe['roster']
    denominator = recipe.get('denominator', len(roster))
    if denominator != len(roster) or len({item['key'] for item in roster}) != denominator:
        raise ValueError('frozen denominator does not match the unique roster')
    backend = recipe['offline_backend']
    collision_reporting = bool(recipe.get('collision_protocol'))
    fields = FIELDS + ('collision_geometry_group', 'collision_geometry_model') if collision_reporting else FIELDS
    regional_reporting = bool(recipe.get('regional_evaluation'))
    native_reporting = bool(recipe.get('native_final_evaluation'))
    if regional_reporting:
        fields += REGIONAL_FIELDS
    if native_reporting:
        fields += NATIVE_FIELDS
    metric_policy = recipe.get('benchmark_metrics')
    if metric_policy:
        from activebench.eval.benchmark_metrics import (
            METRIC_FIELDS, collect_episode_metrics, flatten_metrics, report_markdown)
        fields += METRIC_FIELDS
    rows, evaluated_paths = [], []
    counts, offline_counts = Counter(), Counter()
    for item in roster:
        scene, condition, seed_token, method = item['key'].rsplit('__', 3)
        if not seed_token.startswith('s'):
            raise ValueError('invalid roster seed: ' + item['key'])
        row = dict.fromkeys(fields)
        if collision_reporting:
            catalog = recipe.get('collision_static_scene_identities')
            metadata = catalog.get(scene, {}) if isinstance(catalog, dict) else {}
            metadata = metadata if isinstance(metadata, dict) else {}
            group = metadata.get('report_group')
            row['collision_geometry_group'] = group if group in ('mesh', 'gs_surrogate') else 'unclassified'
            model = metadata.get('geometry_model')
            row['collision_geometry_model'] = model if isinstance(model, str) and model.strip() else 'unclassified'
        row.update(scene=scene, condition=condition, seed=int(seed_token[1:]), method=method)
        status_path = campaign_root/'cells'/item['key']/'status.json'
        status = {}
        if status_path.exists():
            try:
                status = _object(json.loads(status_path.read_text()))
            except (OSError, ValueError) as exc:
                row['status_error'] = type(exc).__name__ + ': ' + str(exc)
        unsupported = item.get('unsupported_reason')
        row.update(acquisition=status.get('acquisition', 'unsupported_not_started' if unsupported else 'not_started'),
                   offline_reconstruction=status.get('offline_reconstruction', 'not_started'),
                   failure=status.get('failure') or status.get('offline_failure'),
                   unsupported_reason=unsupported or status.get('unsupported_reason') or status.get('reason'),
                   block_reason=status.get('block_reason'), qualification=status.get('qualification'),
                   comparable=status.get('comparable'))
        try:
            clock = _object(status.get('clock'))
            for name in ('actual_acquisition_wall_s', 'path_length_m'):
                row[name] = _number(clock.get(name))
        except ValueError as exc:
            row['status_error'] = type(exc).__name__ + ': ' + str(exc)
        scene_cell = '__'.join((scene, condition, seed_token))
        eval_path = campaign_root/'offline'/scene_cell/method/'reconstructions'/('common-'+backend)/'eval.json'
        row['eval_path'] = str(eval_path)
        eligible = (row['acquisition'] == 'completed' and row['offline_reconstruction'] == 'completed'
                    and row['qualification'] == 'qualified' and row['comparable'] is True
                    and not row['status_error'] and not row['failure'] and not unsupported)
        if eligible:
            try:
                values = _metrics(json.loads(eval_path.read_text()), backend)
                row.update(values)
                evaluated_paths.append(str(eval_path))
            except (OSError, ValueError) as exc:
                # No partial successful metrics escape a malformed evaluation.
                row.update({key: None for key in METRICS})
                row['eval_error'] = type(exc).__name__ + ': ' + str(exc)
        if regional_reporting:
            _common_regional(row, status, eval_path.parent.with_name('common-'+backend+'-regional'),
                             backend, condition, eligible)
        if native_reporting:
            native_eligible = (row['acquisition'] == 'completed' and row['qualification'] == 'qualified'
                and row['comparable'] is True and not row['status_error'] and not status.get('failure')
                and not unsupported)
            _native_results(row, status, campaign_root/'cells'/item['key']/'episode', condition,
                            native_eligible, regional_reporting)
        if metric_policy:
            episode = campaign_root/'cells'/item['key']/'episode'
            surface = (Path(recipe['assets_dir'])/'surface'/(scene+'.npz')
                       if recipe.get('assets_dir') else None)
            config = recipe.get('scene_configs', {}).get(scene, {})
            scene_path = config.get('habitat', {}).get('scene_path') if isinstance(config, dict) else None
            if scene_path is None:
                manifest_path = episode/'manifest.json'
                try:
                    manifest = _object(json.loads(manifest_path.read_text()))
                    scene_info = manifest.get('scene', {})
                    scene_path = (scene_info.get('scene_path') if isinstance(scene_info, dict) else None)
                    scene_path = scene_path or _object(manifest.get('habitat')).get('scene_path')
                except (OSError, ValueError, TypeError):
                    pass
            sections = collect_episode_metrics(episode, status, metric_policy,
                surface_path=surface, scene_path=scene_path,
                coverage_path=campaign_root/'offline'/scene_cell/method/'coverage.json')
            row.update(flatten_metrics(sections))
            row['benchmark_metrics'] = sections
        counts[row['acquisition']] += 1
        offline_counts[row['offline_reconstruction']] += 1
        rows.append(row)
    result = dict(schema='activebench_campaign_results_v1', denominator=denominator,
                  recipe_identity=recipe.get('identity'), offline_backend=backend,
                  acquisition_counts=dict(counts), offline_counts=dict(offline_counts),
                  eval_error_count=sum(bool(row['eval_error']) for row in rows),
                  available_primary_count=sum(row['psnr'] is not None for row in rows), rows=rows)
    if collision_reporting:
        grouped = {}
        for group in sorted({row['collision_geometry_group'] for row in rows}):
            members = [row for row in rows if row['collision_geometry_group'] == group]
            acq = Counter(row['acquisition'] for row in members)
            offline = Counter(row['offline_reconstruction'] for row in members)
            grouped[group] = dict(denominator=len(members), completed=acq['completed'],
                failed=acq['failed'], unsupported=acq['unsupported_not_started'],
                blocked=sum(count for state,count in acq.items() if state.startswith('blocked')),
                acquisition_counts=dict(acq), offline_counts=dict(offline),
                comparable_count=sum(row['comparable'] is True for row in members),
                eval_error_count=sum(bool(row['eval_error']) for row in members),
                available_primary_count=sum(row['psnr'] is not None for row in members))
        result['collision_geometry_groups'] = grouped
    if regional_reporting:
        result.update(regional_eval_error_count=sum(bool(row['regional_eval_error']) for row in rows),
            available_regional_count=sum(row['regional_psnr'] is not None for row in rows),
            available_regional_severe_count=sum(row['regional_severe_psnr'] is not None for row in rows),
            available_regional_clean_count=sum(row['regional_clean_psnr'] is not None for row in rows))
    if native_reporting:
        result.update(native_evaluation_counts=dict(Counter(row['native_final_evaluation'] for row in rows)),
            native_eval_error_count=sum(bool(row['native_eval_error']) for row in rows),
            available_native_cube_count=sum(row['native_cube_psnr'] is not None for row in rows),
            available_native_regional_count=sum(row['native_regional_psnr'] is not None for row in rows),
            available_native_regional_severe_count=sum(row['native_regional_severe_psnr'] is not None for row in rows),
            available_native_regional_clean_count=sum(row['native_regional_clean_psnr'] is not None for row in rows))
    if metric_policy:
        group_counts = {}
        for row in rows:
            for group in ('coverage', 'collisions', 'dynamic_view', 'depth', 'trajectory'):
                section = row['benchmark_metrics'].get(group)
                if isinstance(section, dict) and isinstance(section.get('status'), str):
                    group_counts.setdefault(group, Counter())[section['status']] += 1
        result['benchmark_metrics_policy'] = metric_policy
        result['benchmark_metrics_group_counts'] = {
            group: dict(denominator=denominator, status_counts=dict(counts))
            for group, counts in sorted(group_counts.items())}
    json_content = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    csv_rows = ({key: json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
                 if metric_policy and isinstance(value, (dict, list)) else value
                 for key, value in row.items()} for row in rows)
    writer.writerows(csv_rows)
    contents = {output_dir/'results.json':json_content, output_dir/'results.csv':output.getvalue().encode()}
    if metric_policy:
        contents[output_dir/'results.md'] = report_markdown(result).encode()
    # Validate every destination before writing any, including partial resumes.
    for path, content in contents.items():
        if path.exists() and path.read_bytes() != content:
            raise ValueError('different results already exist; refusing overwrite: '+str(path))
    output_dir.mkdir(parents=True, exist_ok=True)
    for path, content in contents.items():
        _write_once(path, content)
    summary = dict(denominator=denominator, acquisition_counts=dict(counts), offline_counts=dict(offline_counts),
                eval_error_count=result['eval_error_count'], available_primary_count=result['available_primary_count'],
                eval_files=evaluated_paths, results_json=str(output_dir/'results.json'), results_csv=str(output_dir/'results.csv'))
    if metric_policy:
        summary['report_markdown'] = str(output_dir/'results.md')
        summary['benchmark_metrics_group_counts'] = result['benchmark_metrics_group_counts']
    if collision_reporting:
        summary['collision_geometry_groups'] = result['collision_geometry_groups']
    if regional_reporting:
        for key in ('regional_eval_error_count', 'available_regional_count',
                    'available_regional_severe_count', 'available_regional_clean_count'):
            summary[key] = result[key]
        summary['regional_eval_files'] = [row['regional_eval_path'] for row in rows if row['regional_psnr'] is not None]
    if native_reporting:
        for key in ('native_evaluation_counts', 'native_eval_error_count', 'available_native_cube_count',
                    'available_native_regional_count', 'available_native_regional_severe_count',
                    'available_native_regional_clean_count'):
            summary[key] = result[key]
        summary['native_eval_files'] = [row[key] for row in rows
            for key, metric in (('native_cube_eval_path', 'native_cube_psnr'),
                                ('native_regional_eval_path', 'native_regional_psnr')) if row[metric] is not None]
    return summary
