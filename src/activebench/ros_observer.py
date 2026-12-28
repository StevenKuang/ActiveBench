"""Read-only, CPU-only display contracts for the ROS observer.

No simulator, method client, torch, ROS or command path is imported here. This
module reads completed JSONL rows and bounded, hash-verified immutable manifests.
"""
from collections import deque
from pathlib import Path
import hashlib
import json
import math
import os
import time

import numpy as np

from activebench.common.camera import CameraPose
from activebench.convention import WORLD_YUP_TO_ZUP, pose_to_c2w_cv

# REP 103: optical right/down/forward -> colocated display body forward/left/up.
BASE_FROM_OPTICAL = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])


def se3(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=2e-4)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=2e-4)):
        raise ValueError('invalid finite SE(3)')
    return matrix.copy()


def executed_optical(pose5):
    """Exactly the renderer boundary: Y-up GL pose -> Z-up CV optical pose."""
    values = np.asarray(pose5, dtype=float)
    if values.shape != (5,) or not np.isfinite(values).all():
        raise ValueError('executed camera pose must have five finite values')
    return WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(
        CameraPose.from_xyz_yaw_pitch(values[:3], values[3], values[4]))


def body_from_optical_pose(optical):
    result = se3(optical)
    result[:3, :3] = result[:3, :3] @ BASE_FROM_OPTICAL.T
    return result


def quaternion_xyzw(matrix):
    """Stable conversion retaining roll, including rotations close to pi."""
    r = se3(matrix)[:3, :3]
    values, vectors = np.linalg.eigh(np.array([
        [r[0, 0]-r[1, 1]-r[2, 2], r[0, 1]+r[1, 0], r[0, 2]+r[2, 0], r[2, 1]-r[1, 2]],
        [r[0, 1]+r[1, 0], r[1, 1]-r[0, 0]-r[2, 2], r[1, 2]+r[2, 1], r[0, 2]-r[2, 0]],
        [r[0, 2]+r[2, 0], r[1, 2]+r[2, 1], r[2, 2]-r[0, 0]-r[1, 1], r[1, 0]-r[0, 1]],
        [r[2, 1]-r[1, 2], r[0, 2]-r[2, 0], r[1, 0]-r[0, 1], np.trace(r)],
    ]) / 3.)
    q = vectors[:, np.argmax(values)]
    return q if q[3] >= 0 else -q


def checked_json(path, root, expected_sha256=None, limit=4 * 1024**2):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(Path(root).resolve()):
        raise ValueError('viewer manifest escaped episode root')
    with resolved.open('rb') as stream:
        blob = stream.read(limit + 1)
    if len(blob) > limit:
        raise ValueError('viewer manifest exceeds byte bound')
    if expected_sha256 and hashlib.sha256(blob).hexdigest() != expected_sha256:
        raise ValueError('viewer manifest SHA256 mismatch')
    result = json.loads(blob)
    if not isinstance(result, dict):
        raise ValueError('viewer manifest must be an object')
    return result



def actor_display(value):
    """Validate and own a bounded Habitat-y-up GT-only display snapshot."""
    if not isinstance(value, dict) or value.get('schema') != 'observer_actor_display_v1' or value.get('frame') != 'habitat_yup':
        raise ValueError('invalid actor display schema/frame')
    stamp = value.get('scene_time_s')
    if isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(stamp) or stamp < 0:
        raise ValueError('invalid actor display time')
    rows = value.get('actors')
    if not isinstance(rows, list) or len(rows) > 64:
        raise ValueError('invalid actor display roster')
    result = []; ids = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('invalid actor row')
        identity = row.get('id'); kind = row.get('kind')
        if not isinstance(identity, str) or not 0 < len(identity.encode()) <= 128 or identity in ids:
            raise ValueError('invalid/duplicate actor identity')
        if (kind, row.get('representation')) not in (('rigid', 'rigid_bounds'), ('human', 'human_body_envelope')):
            raise ValueError('invalid actor representation')
        size = np.asarray(row.get('size_xyz'), dtype=float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError('invalid actor dimensions')
        item = dict(id=identity, kind=kind, representation=row['representation'],
            T_world_actor=se3(row.get('T_world_actor')).tolist(), size_xyz=size.tolist())
        if kind == 'human':
            item['T_world_root'] = se3(row.get('T_world_root')).tolist()
            if row.get('center_policy') not in (
                    'world_upright_actual_root_minus_declared_root_height_plus_half_body_height',
                    'world_upright_recorded_floor_plus_visual_floor_delta_plus_half_body_height'):
                raise ValueError('unknown human envelope center policy')
            item['center_policy'] = row['center_policy']
        ids.add(identity); result.append(item)
    return dict(schema='observer_actor_display_v1', frame='habitat_yup', scene_time_s=float(stamp), actors=result)


class JsonlTail:
    """Incremental bounded IO, including split lines and oversized-row recovery."""
    def __init__(self, path, max_read_bytes=256 * 1024, max_line_bytes=1024 * 1024):
        self.path = Path(path)
        self.max_read_bytes, self.max_line_bytes = max_read_bytes, max_line_bytes
        self.offset, self.identity, self.partial = 0, None, b''
        self.discard_partial = False
        self.malformed = self.oversized = self.resets = self.backlog_bytes = 0

    def poll(self):
        try:
            with self.path.open('rb') as stream:
                stat = os.fstat(stream.fileno())
                identity = (stat.st_dev, stat.st_ino)
                if self.identity is not None and (identity != self.identity or stat.st_size < self.offset):
                    self.offset, self.partial, self.discard_partial = 0, b'', False
                    self.resets += 1
                self.identity = identity
                stream.seek(self.offset)
                chunk = stream.read(self.max_read_bytes)
                self.offset += len(chunk)
                self.backlog_bytes = max(0, stat.st_size - self.offset)
        except FileNotFoundError:
            return []
        lines = (self.partial + chunk).split(b'\n')
        self.partial = lines.pop()
        rows = []
        for line in lines:
            if self.discard_partial:
                self.discard_partial = False
                continue
            if len(line) > self.max_line_bytes:
                self.oversized += 1
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('row is not object')
                rows.append(row)
            except (ValueError, UnicodeError):
                self.malformed += 1
        if len(self.partial) > self.max_line_bytes:
            self.partial = b''
            if not self.discard_partial:
                self.oversized += 1
            self.discard_partial = True
        return rows


class LedgerObserver:
    """Latest-only display state; all executed geometry comes from owner receipts."""
    def __init__(self, episode, max_path_points=4000, path_interval_s=.1, estimate_decoder=None):
        self.episode = Path(episode).resolve()
        self.estimate_decoder = estimate_decoder
        self.timing = JsonlTail(self.episode / 'runtime-timing.jsonl')
        self.events = JsonlTail(self.episode / 'runtime-events.jsonl')
        self.path = deque(maxlen=max_path_points)
        self.path_interval_s = path_interval_s
        self.epoch = self.deadline = self.pose = self.pose_time = None
        self.pose_completed = None
        self.rgb = self.publication = self.estimate = self.pending_publication = None
        self.revision = -1
        self.episode_id = None
        self.generation = 0
        self.active_command = None
        self.last_execution = None
        self.last_started_action = None
        self.planning_state = None
        self.execution_state = None
        self.last_runtime_terminal = None
        self.acquisition_stop = None
        self._clock_manifest_stat = None
        self.actor_counts = {}
        self.actor_display = None
        self.intrinsics = None
        self.errors = deque(maxlen=8)
        self.error_count = self.control_rows = self.sensor_rows = self.revision_rejections = 0
        self.estimated_status = 'unavailable: no validated publication'

    def _new_epoch(self, epoch):
        if not math.isfinite(epoch) or epoch < 0:
            raise ValueError('invalid runtime epoch')
        if self.epoch is not None and epoch < self.epoch:
            raise ValueError('stale prior-epoch row rejected')
        if self.epoch is not None and epoch != self.epoch:
            self.path.clear()
            self.pose = self.pose_time = self.rgb = self.publication = self.estimate = None
            self.revision, self.episode_id = -1, None
            self.pending_publication = self.active_command = self.last_execution = None
            self.last_started_action = None
            self.planning_state = self.execution_state = self.last_runtime_terminal = None
            self.acquisition_stop = self._clock_manifest_stat = None
            self.intrinsics = None
            self.actor_counts = {}
            self.actor_display = None
            self.pose_completed = None
            self.estimated_status = 'unavailable: new episode has no decoded publication'
            self.generation += 1
        self.epoch = epoch

    def poll(self):
        # Independent capped file reads do not call or wait for a core owner.
        for row in self.timing.poll():
            try:
                if 'epoch_monotonic_s' in row:
                    epoch = float(row['epoch_monotonic_s'])
                    if not math.isfinite(epoch):
                        raise ValueError('nonfinite epoch')
                    self._new_epoch(epoch)
                    self.deadline = row.get('deadline_monotonic_s')
                if row.get('type') == 'control_actor_update':
                    stamp = float(row['scene_time_s'])
                    if not math.isfinite(stamp) or stamp < 0 or (self.pose_time is not None and stamp < self.pose_time):
                        raise ValueError('executed pose time regressed')
                    self.pose = executed_optical(row['camera_pose_evaluator_only'])
                    self.pose_time = stamp
                    self.pose_completed = row.get('completed_monotonic_s')
                    self.active_command = row.get('active_command_id')
                    actors = row.get('actor_update') or {}
                    self.actor_counts = {key: actors[key] for key in ('distractor_count', 'human_count') if key in actors}
                    if 'actor_display_error' in actors:
                        self.actor_display = None
                        error = actors['actor_display_error']
                        self._error(ValueError('actor display export failed: ' + str(error)[:1200]))
                    elif 'actor_display' in actors:
                        try:
                            display = actor_display(actors['actor_display'])
                            if display['scene_time_s'] != stamp or (self.actor_display is not None and display['scene_time_s'] < self.actor_display['scene_time_s']):
                                raise ValueError('actor display time mismatch/regression')
                            self.actor_display = display
                        except (ValueError, TypeError, KeyError) as exc:
                            self.actor_display = None
                            self._error(exc)
                    self.control_rows += 1
                    if not self.path or stamp - self.path[-1][0] >= self.path_interval_s:
                        self.path.append((stamp, self.pose.copy()))
            except (ValueError, TypeError, KeyError) as exc:
                self._error(exc)
        for row in self.events.poll():
            kind = row.get('type')
            try:
                self._runtime_status_event(row)
                if kind == 'ready':
                    self._new_epoch(float(row['epoch_monotonic_s']))
                    self.deadline = row.get('deadline_monotonic_s')
                elif kind == 'sensor_published':
                    stamp = float(row['measurement_time_s'])
                    if not math.isfinite(stamp) or stamp < 0:
                        raise ValueError('invalid RGB measurement time')
                    if self.rgb is None or row['sequence'] > self.rgb['sequence']:
                        self.rgb = row
                        self.sensor_rows += 1
                elif kind == 'state_validated' and row.get('eligible_online') is True:
                    revision = row['state_ref']['revision']
                    if revision > self.revision and (self.pending_publication is None or
                            revision > self.pending_publication['state_ref']['revision']):
                        self.pending_publication = row
                    else:
                        self.revision_rejections += 1
                elif kind in ('command_started', 'command_completed', 'command_expired',
                              'command_rejected', 'trajectory_started', 'trajectory_completed'):
                    # Keep execution feedback only; plan/reply is never an executed path.
                    self.last_execution = {key: row.get(key) for key in
                        ('type', 'command_id', 'action', 'reason', 'execution_time_s', 'source_time_s')}
                    if kind == 'command_started':
                        self.last_started_action = {
                            'command_id': row.get('command_id'), 'action': row.get('action'),
                            'execution_time_s': row.get('execution_time_s')}
            except (ValueError, TypeError, KeyError) as exc:
                self._error(exc)
        if self.pending_publication is not None:
            publication, self.pending_publication = self.pending_publication, None
            try:
                self._load_estimate(publication)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.estimated_status = 'unavailable latest revision: ' + str(exc)
                self.estimate = None
                self._error(exc)

    def _runtime_status_event(self, row):
        """Small allowlist projection; never retain bundled method diagnostics."""
        kind = row.get('type')
        def scalar(value):
            if isinstance(value, str): return value[:512]
            if value is None or type(value) is bool: return value
            if type(value) in (int, float) and math.isfinite(value): return value
            return None
        if kind == 'decision_submitted':
            request = row.get('request_id'); submitted = row.get('submitted_monotonic_s')
            if not isinstance(request, str) or len(request) > 256 or type(submitted) not in (int, float) or not math.isfinite(submitted):
                raise ValueError('invalid planning request status')
            if self.planning_state is None or submitted >= self.planning_state['submitted_monotonic_s']:
                self.planning_state = dict(request_id=request, state='pending', submitted_monotonic_s=submitted,
                    completed_monotonic_s=None, reason=None)
        completions = {'request_completed', 'request_failed', 'decision_censored', 'action_rejected',
            'action_censored', 'command_started', 'scan_started', 'takeoff_started',
            'scan_request_completed', 'takeoff_request_completed', 'scan_control_rejected',
            'takeoff_control_rejected', 'scan_lease_accepted', 'scan_lease_rejected',
            'takeoff_lease_accepted', 'takeoff_lease_rejected', 'done_accepted'}
        if kind in completions and self.planning_state is not None and row.get('request_id') == self.planning_state['request_id']:
            stamp = next((row[k] for k in ('received_monotonic_s', 'validated_monotonic_s', 'created_monotonic_s')
                if type(row.get(k)) in (int, float) and math.isfinite(row[k])), None)
            self.planning_state.update(state='completed', completed_monotonic_s=stamp,
                reason=str(row['reason'])[:512] if row.get('reason') is not None else None)
        if kind in ('command_started', 'scan_started', 'takeoff_started'):
            command = row.get('command_id')
            if not isinstance(command, str) or len(command) > 512:
                raise ValueError('invalid command status identity')
            action = row.get('action')
            action_kind = action.get('kind') if isinstance(action, dict) else action if isinstance(action, str) else None
            if action_kind is None and kind != 'command_started': action_kind = kind[:-8]
            previous = self.execution_state
            if previous and previous['command_id'] == command and action_kind is None: action_kind = previous['action']
            self.execution_state = dict(command_id=command, request_id=row.get('request_id'), action=scalar(action_kind),
                state='executing', execution_time_s=scalar(row.get('execution_time_s')), terminal_reason=None, terminal_time_s=None)
        terminals = {'command_completed', 'command_expired', 'command_rejected', 'action_rejected',
            'scan_control_rejected', 'takeoff_control_rejected', 'decision_censored', 'done_accepted'}
        if kind in terminals:
            terminal = {k: scalar(row.get(k)) for k in ('type', 'command_id', 'request_id', 'reason',
                'execution_time_s', 'source_time_s', 'completed_monotonic_s', 'time_s')}
            self.last_runtime_terminal = terminal
            if self.execution_state is not None and row.get('command_id') == self.execution_state['command_id']:
                self.execution_state.update(state=kind, terminal_reason=scalar(row.get('reason')),
                    terminal_time_s=scalar(row.get('source_time_s', row.get('execution_time_s'))))

    def _completed_clock(self):
        path = self.episode / 'manifest.json'
        try:
            stat = path.stat(); identity = (self.epoch, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if identity == self._clock_manifest_stat: return
            self._clock_manifest_stat = identity
            if stat.st_size > 16 * 1024 * 1024:
                raise ValueError('completed manifest exceeds clock read bound')
            clock = json.loads(path.read_text()).get('clock', {})
            if self.epoch is None or clock.get('epoch_monotonic_s') != self.epoch: return
            stop = clock.get('acquisition_stop_monotonic_s')
            if type(stop) not in (int, float) or not math.isfinite(stop) or stop < self.epoch:
                raise ValueError('invalid completed acquisition stop')
            self.acquisition_stop = stop
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError) as exc:
            self._error(exc)

    def _error(self, exc):
        self.error_count += 1
        self.errors.append(str(exc))

    def _load_estimate(self, publication):
        """Verify generic publication identity; schema interpretation is opt-in."""
        reference = publication['state_ref']
        revision = reference['revision']
        if type(revision) is not int or revision <= self.revision:
            raise ValueError('nonincreasing observer revision')
        checked_json(reference['payload_ref'], self.episode, publication['payload_sha256'])
        self.publication = publication
        self.revision = revision
        self.estimate = None
        if self.estimate_decoder is None:
            self.estimated_status = 'unavailable: no explicit estimate decoder'
            return
        decoded = self.estimate_decoder(publication, episode_root=self.episode,
            epoch_monotonic_s=self.epoch, episode_id=self.episode_id)
        if not isinstance(decoded, dict) or decoded.get('revision') != revision:
            raise ValueError('estimate decoder revision mismatch')
        identity = decoded.get('episode_id')
        if not isinstance(identity, str) or not identity or self.episode_id not in (None, identity):
            raise ValueError('estimate decoder cross-episode identity')
        estimate = decoded.get('estimate')
        if estimate is not None:
            if not isinstance(estimate, dict) or estimate.get('revision') != revision:
                raise ValueError('estimate identity mismatch')
            stamp = estimate.get('time_s')
            if type(stamp) not in (int, float) or not math.isfinite(stamp) or stamp < 0:
                raise ValueError('invalid estimated measurement time')
            if not isinstance(estimate.get('frame'), str) or not estimate['frame'] or estimate['frame'] == 'scene_gt_zup':
                raise ValueError('estimate requires an explicit independent gauge frame')
            if not isinstance(estimate.get('kind'), str) or not estimate['kind']:
                raise ValueError('estimate requires an explicit pose kind')
            estimate = dict(estimate, matrix=se3(estimate['matrix']))
        self.episode_id = identity
        self.estimate = estimate
        self.intrinsics = decoded.get('intrinsics')
        self.estimated_status = str(decoded.get('status', 'explicit decoder estimate'))

    def status(self, monotonic_s=None):
        now = time.monotonic() if monotonic_s is None else monotonic_s
        self._completed_clock()
        duration = None if self.epoch is None or type(self.deadline) not in (int, float) or not math.isfinite(self.deadline) else max(0., self.deadline - self.epoch)
        endpoint = self.acquisition_stop
        if self.deadline is not None and type(self.deadline) in (int, float) and math.isfinite(self.deadline):
            endpoint = self.deadline if endpoint is None else min(endpoint, self.deadline)
        elapsed = None if self.epoch is None else max(0., min(now, endpoint) - self.epoch) if endpoint is not None else max(0., now - self.epoch)
        clock_state = 'waiting' if self.epoch is None else 'stopped' if self.acquisition_stop is not None else 'deadline_reached' if duration is not None and elapsed >= duration else 'running'
        planning = None if self.planning_state is None else dict(self.planning_state)
        if planning is not None:
            end = planning['completed_monotonic_s'] if planning['state'] == 'completed' else min(now, endpoint) if endpoint is not None else now
            planning['age_s'] = None if end is None else max(0., end - planning['submitted_monotonic_s'])
        age = None if self.pose_time is None or self.epoch is None else now - self.epoch - self.pose_time
        rgb_age = None if self.rgb is None or self.epoch is None else now-self.epoch-self.rgb['measurement_time_s']
        est_age = None if self.estimate is None or self.epoch is None else now-self.epoch-self.estimate['time_s']
        return {'episode': str(self.episode), 'episode_id': self.episode_id,
            'episode_elapsed_s': elapsed, 'episode_duration_s': duration, 'clock_state': clock_state,
            'acquisition_stop_monotonic_s': self.acquisition_stop,
            'planning_state': planning, 'execution_state': self.execution_state,
            'last_runtime_terminal': self.last_runtime_terminal,
            'epoch_monotonic_s': self.epoch, 'pose_measurement_time_s': self.pose_time,
            'pose_source_age_s': age, 'rgb_source_age_s': rgb_age, 'estimated_source_age_s': est_age,
            'pose_stale': age is None or age > 2., 'estimated_stale': est_age is None or est_age > 2.,
            'active_command_id': self.active_command, 'last_execution_event': self.last_execution,
            'last_started_action': self.last_started_action,
            'actor_counts_only_no_positions': self.actor_counts,
            'actor_display': self.actor_display,
            'estimated_status': self.estimated_status, 'estimated_revision': self.revision,
            'estimated_pose_kind': None if self.estimate is None else self.estimate['kind'],
            'control_rows_read': self.control_rows, 'rgb_rows_read': self.sensor_rows,
            'path_points': len(self.path), 'path_points_limit': self.path.maxlen,
            'tail_backlog_bytes': self.timing.backlog_bytes + self.events.backlog_bytes,
            'invalid_rows': self.timing.malformed + self.events.malformed,
            'oversized_rows': self.timing.oversized + self.events.oversized,
            'file_resets': self.timing.resets + self.events.resets,
            'revision_rejections': self.revision_rejections,
            'error_count': self.error_count, 'recent_errors': list(self.errors),
            'acquisition_manifest_present': (self.episode / 'manifest.json').is_file(),
            'authority': 'observer_only_no_command_or_estimator_input_path'}
