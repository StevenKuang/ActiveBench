"""One terminal export of an existing Gaussian model, without extra training.

This is deliberately separate from strict acquisition-deadline snapshots. A
blocking operation may finish during teardown, and copying its current model
does not recover the model that existed at the acquisition deadline.
"""
import json
from pathlib import Path
import time

from activebench.native_deadline import (
    LIMIT, _arrays, _hash, _json, _path, _primitive_model, _time,
)


SCHEMA = 'native_final_gaussian_export_v1'


def _reject_constant(value):
    raise ValueError('non-finite JSON constant: ' + value)


def _operation(value, *, interrupted=False):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError('operation timing must be an object or null')
    # Round-trip both copies caller-owned input and rejects NaN/opaque objects.
    result = json.loads(json.dumps(value, allow_nan=False))
    end_name = 'interrupted_monotonic_s' if interrupted else 'completed_monotonic_s'
    start = result.get('started_monotonic_s')
    end = result.get(end_name)
    if start is not None and not _time(start):
        raise ValueError('invalid operation start timestamp')
    if end is not None and not _time(end):
        raise ValueError('invalid operation completion timestamp')
    if start is not None and end is not None and end < start:
        raise ValueError('operation completion precedes its start')
    return result


def export_final_gaussians(agent, directory, *, method_name,
                           acquisition_deadline_monotonic_s,
                           last_completed_operation=None,
                           interrupted_operation=None, clock=time.monotonic):
    """Invoke only the existing exporter, once, on the method's owning thread.

    The caller owns terminal-call idempotence and process time bounds. This
    helper refuses an existing output directory, preserving previous successes
    and failures. Unsupported/non-Gaussian providers create no map directory.
    Unknown deadline/operation times are retained as unknown, never inferred.
    """
    result = dict(schema=SCHEMA, status='unavailable',
                  method_name=method_name if isinstance(method_name, str) else None,
                  export_attempted=False, state_scope='state_at_owner_shutdown',
                  additional_training=False, online_credit=False,
                  acquisition_credit=False,
                  acquisition_deadline_monotonic_s=None,
                  last_completed_operation=None, interrupted_operation=None,
                  operation_completed_after_deadline=None,
                  model_computation_completed_before_deadline=None)
    target = None
    owned_target = False
    try:
        if not isinstance(method_name, str) or not method_name:
            raise ValueError('method name must be a nonempty string')
        deadline = acquisition_deadline_monotonic_s
        if deadline is not None and not _time(deadline):
            raise ValueError('invalid acquisition deadline')
        result['acquisition_deadline_monotonic_s'] = deadline
        completed = _operation(last_completed_operation)
        interrupted = _operation(interrupted_operation, interrupted=True)
        result.update(last_completed_operation=completed,
                      interrupted_operation=interrupted)
        completion = None if completed is None else completed.get('completed_monotonic_s')
        if deadline is not None and completion is not None:
            late = completion >= deadline
            result['operation_completed_after_deadline'] = late
            result['model_computation_completed_before_deadline'] = (
                not late and interrupted is None)

        info = agent.info()
        kind = info.get('native_reconstruction') if isinstance(info, dict) else info.native_reconstruction
        if kind != 'gaussians':
            return dict(result, reason='method has no native Gaussian appearance model')
        exporter = getattr(agent, 'export_reconstruction', None)
        if not callable(exporter):
            return dict(result, reason='native Gaussian exporter unavailable')

        target = Path(directory).absolute()
        if any(part.is_symlink() for part in (target, *target.parents)):
            raise ValueError('symlink terminal export path')
        begin = clock()
        if not _time(begin):
            raise ValueError('invalid export start timestamp')
        for operation, end_name in ((completed, 'completed_monotonic_s'),
                                    (interrupted, 'interrupted_monotonic_s')):
            if operation is not None:
                for name in ('started_monotonic_s', end_name):
                    value = operation.get(name)
                    if value is not None and value > begin:
                        raise ValueError('operation timestamp follows export start')
        target.mkdir(parents=True, exist_ok=False)
        owned_target = True
        result.update(directory=str(target), export_begin_monotonic_s=begin,
                      export_attempted=True)
        exporter(target)
        end = clock()
        if not _time(end) or end < begin:
            raise ValueError('invalid export completion timestamp')
        result.update(export_end_monotonic_s=end, export_wall_time_s=end-begin)

        native = _path(target, 'native.json')
        if native.stat().st_size > 1024 * 1024:
            raise ValueError('native receipt exceeds size limit')
        record = json.loads(native.read_text(), parse_constant=_reject_constant)
        if not isinstance(record, dict):
            raise ValueError('native receipt must be an object')
        json.dumps(record, allow_nan=False)
        if (record.get('schema_version') != 1 or record.get('kind') != 'gaussians'
                or record.get('coordinate_frame') != 'benchmark_world_y_up_meters'
                or record.get('source') != 'method_native'
                or record.get('additional_training') is not False):
            raise ValueError('invalid terminal native Gaussian contract')
        artifact = _path(target, record['artifact'])
        if artifact.stat().st_size > LIMIT:
            raise ValueError('native artifact exceeds size limit')
        if _hash(artifact) != record['sha256']:
            raise ValueError('native array hash mismatch')
        primitive_model = _primitive_model(method_name, record)
        _arrays(artifact, 'gaussians', record['primitives'], LIMIT,
                primitive_model=primitive_model)
        result.update(status='exported', native_artifact='native.json',
                      native_sha256=_hash(native), artifact=record['artifact'],
                      sha256=record['sha256'], primitive_model=primitive_model,
                      record=record)
    except Exception as exc:
        result.update(status='error', reason=f'{type(exc).__name__}: {exc}')
        if result['export_attempted'] and 'export_end_monotonic_s' not in result:
            # Capture failed-export duration when the clock remains usable,
            # without replacing the original exporter/validation error.
            try:
                failed_end = clock()
                begin = result['export_begin_monotonic_s']
                if _time(failed_end) and failed_end >= begin:
                    result.update(export_end_monotonic_s=failed_end,
                                  export_wall_time_s=failed_end-begin)
            except Exception:
                pass

    if owned_target:
        # Persist errors as well. A failed export remains exclusive and cannot
        # be silently retried over its original operands or partial artifacts.
        try:
            _json(target / 'export.json', result)
        except Exception as exc:
            result.update(status='error', reason=f'export receipt: {type(exc).__name__}: {exc}')
    return result
