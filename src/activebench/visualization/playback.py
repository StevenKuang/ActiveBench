"""Bounded, read-only playback of recorded observer receipts.

Only the presentation clock changes. No simulator, estimator or ROS clock is
created, and recorded state is admitted at its original availability time.
"""
from bisect import bisect_right
from pathlib import Path
import json
import math
import time

from activebench.ros_observer import LedgerObserver

MAX_JSONL_BYTES = 256 * 1024**2
MAX_JSONL_ROWS = 1_000_000
MAX_LINE_BYTES = 1024**2

# Exactly the event families consumed by LedgerObserver, including its small
# runtime-status projection. Unknown diagnostics never enter observer state.
EVENT_TYPES = frozenset({
    'ready', 'sensor_published', 'state_validated', 'decision_submitted',
    'request_completed', 'request_failed', 'decision_censored', 'action_rejected',
    'action_censored', 'command_started', 'command_completed', 'command_expired',
    'command_rejected', 'trajectory_started', 'trajectory_completed',
    'scan_started', 'takeoff_started', 'scan_request_completed',
    'takeoff_request_completed', 'scan_control_rejected', 'takeoff_control_rejected',
    'scan_lease_accepted', 'scan_lease_rejected', 'takeoff_lease_accepted',
    'takeoff_lease_rejected', 'done_accepted',
})


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _number(value, name, *, positive=False):
    if not _finite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')
    return float(value)


class ReplayClock:
    """Monotonic-wall-driven cursor, initially paused at the recorded epoch."""
    def __init__(self, epoch_monotonic_s, duration_s, *, now=time.monotonic):
        self.epoch = _number(epoch_monotonic_s, 'epoch')
        self.duration_s = _number(duration_s, 'duration')
        self.cursor_s = 0.
        self.playing = False
        self.speed = 1.
        self.generation = 0
        self._now = now
        self._last_wall = self._wall()

    def _wall(self):
        value = self._now()
        if not _finite(value):
            raise ValueError('playback wall clock must be finite')
        return float(value)

    def update(self):
        wall = self._wall()
        if self.playing:
            self.cursor_s = min(self.duration_s, self.cursor_s + max(0., wall - self._last_wall) * self.speed)
            if self.cursor_s >= self.duration_s:
                self.playing = False
        self._last_wall = wall
        return self.cursor_s

    def seek(self, seconds):
        if not _finite(seconds):
            raise ValueError('seek position must be finite')
        self.cursor_s = min(self.duration_s, max(0., float(seconds)))
        self._last_wall = self._wall()
        self.generation += 1
        if self.cursor_s >= self.duration_s:
            self.playing = False
        return self.cursor_s

    def play(self):
        self.update()
        self.playing = self.cursor_s < self.duration_s

    def pause(self):
        self.update()
        self.playing = False

    def set_speed(self, speed):
        value = _number(speed, 'speed', positive=True)
        self.update()
        self.speed = value

    @property
    def now_monotonic_s(self):
        return self.epoch + self.cursor_s


def _event_time(row, epoch):
    kind = row.get('type')
    if kind == 'ready':
        return row.get('epoch_monotonic_s')
    # These fields represent actual host availability. A malformed explicit
    # availability is rejected, rather than silently replaced by an earlier time.
    for key in ('host_available_monotonic_s', 'availability_monotonic_s'):
        if key in row:
            return row[key]
    # A receipt may contain multiple lifecycle times; its last recorded stage
    # must have happened before the whole receipt is available for display.
    stamps = [row[key] for key in (
        'received_monotonic_s', 'validated_monotonic_s', 'submitted_monotonic_s',
        'completed_monotonic_s', 'execution_monotonic_s', 'published_monotonic_s',
        'created_monotonic_s',
    ) if _finite(row.get(key))]
    if stamps:
        return max(stamps)
    if kind and kind.startswith(('command_', 'trajectory_')):
        for key in ('execution_time_s', 'source_time_s'):
            if key in row:
                return epoch + row[key] if _finite(row[key]) and row[key] >= 0 else None
    return None


class _RecordedRows:
    """JsonlTail-compatible prefix reader; immutable rows are loaded once."""
    def __init__(self, records, stats, clock):
        self.records = records
        self.stamps = [stamp for stamp, _ in records]
        self.clock = clock
        self.position = 0
        self.malformed = stats['malformed']
        self.oversized = stats['oversized']
        self.resets = self.backlog_bytes = 0

    def poll(self):
        end = bisect_right(self.stamps, self.clock.now_monotonic_s)
        rows = [row for _, row in self.records[self.position:end]]
        self.position = end
        return rows


def _load_records(episode, clock):
    result = {}
    stats = dict(malformed=0, oversized=0, unknown=0, missing_timestamp=0,
                 outside_timeline=0, rows=0, bytes=0, missing_files=0)
    for name in ('runtime-timing.jsonl', 'runtime-events.jsonl'):
        path = (episode / name).resolve()
        if not path.is_relative_to(episode):
            raise ValueError('playback ledger escaped episode root')
        local = dict(malformed=0, oversized=0)
        records = []
        try:
            stream = path.open('rb')
        except FileNotFoundError:
            stats['missing_files'] += 1
            result[name] = (records, local)
            continue
        with stream:
            # Reads remain bounded even if the source is unexpectedly still live.
            discarding = False
            while True:
                chunk = stream.readline(min(MAX_LINE_BYTES + 1, MAX_JSONL_BYTES - stats['bytes'] + 1))
                if not chunk:
                    break
                stats['bytes'] += len(chunk)
                if stats['bytes'] > MAX_JSONL_BYTES:
                    raise ValueError('playback JSONL exceeds aggregate byte bound')
                if discarding:
                    discarding = not chunk.endswith(b'\n')
                    continue
                stats['rows'] += 1
                if stats['rows'] > MAX_JSONL_ROWS:
                    raise ValueError('playback JSONL exceeds aggregate row bound')
                if len(chunk) > MAX_LINE_BYTES:
                    local['oversized'] += 1
                    discarding = not chunk.endswith(b'\n')
                    continue
                # A split final write is not a completed recorded receipt.
                if not chunk.endswith(b'\n'):
                    local['malformed'] += 1
                    continue
                try:
                    row = json.loads(chunk)
                    if not isinstance(row, dict):
                        raise ValueError('non-object row')
                except (ValueError, UnicodeError, RecursionError):
                    local['malformed'] += 1
                    continue
                if name == 'runtime-timing.jsonl':
                    if row.get('type') != 'control_actor_update':
                        stats['unknown'] += 1
                        continue
                    stamp = row.get('completed_monotonic_s')
                else:
                    if not isinstance(row.get('type'), str) or row['type'] not in EVENT_TYPES:
                        stats['unknown'] += 1
                        continue
                    stamp = _event_time(row, clock.epoch)
                if not _finite(stamp):
                    stats['missing_timestamp'] += 1
                    continue
                if not clock.epoch <= stamp <= clock.epoch + clock.duration_s:
                    stats['outside_timeline'] += 1
                    continue
                # Refuse stale/cross-episode receipts before they can reset the
                # observer's epoch. Source geometry is never edited or rebased.
                if 'epoch_monotonic_s' in row and row['epoch_monotonic_s'] != clock.epoch:
                    local['malformed'] += 1
                    continue
                records.append((float(stamp), row))
        records.sort(key=lambda item: item[0])  # stable order for equal stamps
        stats['malformed'] += local['malformed']
        stats['oversized'] += local['oversized']
        result[name] = (records, local)
    return result, stats


class _ReplayObserver(LedgerObserver):
    def _completed_clock(self):
        # The caller already validated the completed recording's epoch/duration.
        # Do not reread a potentially huge final manifest during each HUD update.
        # Acquisition stop is fixed below from that explicit clock contract.
        return


class ReplayLedger:
    """LedgerObserver proxy which can rebuild any recorded cursor prefix."""
    def __init__(self, episode, clock, *, estimate_decoder=None, max_path_points=4000):
        if not isinstance(clock, ReplayClock):
            raise TypeError('clock must be ReplayClock')
        self.episode = Path(episode).resolve()
        self.clock = clock
        self.estimate_decoder = estimate_decoder
        self.max_path_points = max_path_points
        self._records, self.input_stats = _load_records(self.episode, clock)
        self.frame_times = tuple(stamp - clock.epoch
            for stamp, row in self._records['runtime-events.jsonl'][0]
            if row.get('type') == 'sensor_published')
        self._generation = None
        self._reset()

    @property
    def generation(self):
        return self.clock.generation

    def __getattr__(self, name):
        return getattr(self.ledger, name)

    def _reset(self):
        self.ledger = _ReplayObserver(self.episode, max_path_points=self.max_path_points,
                                     estimate_decoder=self.estimate_decoder)
        self.ledger._new_epoch(self.clock.epoch)
        self.ledger.deadline = self.clock.epoch + self.clock.duration_s
        self.ledger.acquisition_stop = self.clock.epoch + self.clock.duration_s
        for attribute, filename in (('timing', 'runtime-timing.jsonl'), ('events', 'runtime-events.jsonl')):
            records, stats = self._records[filename]
            setattr(self.ledger, attribute, _RecordedRows(records, stats, self.clock))
        self._generation = self.clock.generation

    def poll(self):
        self.clock.update()
        if self.clock.generation != self._generation:
            self._reset()
        self.ledger.poll()

    def status(self, monotonic_s=None):
        # Explicit caller/live monotonic time cannot change an offline cursor.
        result = self.ledger.status(monotonic_s=self.clock.now_monotonic_s)
        result.update(clock_state='OFFLINE REPLAY ' + ('playing' if self.clock.playing else 'paused'),
                      episode_elapsed_s=self.clock.cursor_s, episode_duration_s=self.clock.duration_s,
                      replay_cursor_s=self.clock.cursor_s, replay_speed=self.clock.speed,
                      replay_generation=self.generation, replay_input_stats=dict(self.input_stats))
        return result
