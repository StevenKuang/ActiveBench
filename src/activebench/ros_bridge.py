"""Jazzy transport sidecar for an unchanged, separately isolated method worker.

ROS admission acknowledges transport queues, never method processing. Protocol
bytes cross the pipe unchanged; algorithms and input contracts remain owned by
the original worker. Both processes stay in the host-owned process group.
"""
import argparse
import hashlib
import json
import math
import os
import select
import signal
import subprocess
import sys
import threading
import time


class BridgeError(RuntimeError):
    pass


class SensorCacheDeadline(BridgeError):
    """A fully validated cache packet was materialized after acquisition end."""


class SensorCacheAdmission:
    """Transport receipts only; never claim that the legacy method consumed it."""

    FIELDS = {'protocol', 'episode_id', 'op', 'sensor_sequence', 'measurement_time_s',
              'availability_monotonic_s', 'enqueued_monotonic_s', 'context', 'observation'}

    def __init__(self):
        self.info = None
        self.input_mode = None
        self.context = None
        self.sequence = -1
        self.measurement = -1.
        self.ready_at = None

    @staticmethod
    def finite(value):
        return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)

    def accept(self, payload, episode_id, materialized_at):
        if self.info is None or self.ready_at is None:
            raise BridgeError('sensor_cache requires a completed method ready frame')
        if not isinstance(payload, dict) or set(payload) != self.FIELDS:
            raise BridgeError('sensor_cache envelope must contain exactly the frozen fields')
        if (payload['protocol'] != 'activebench_realtime_rpc_v1' or payload['episode_id'] != episode_id
                or payload['op'] != 'sensor_cache'):
            raise BridgeError('sensor_cache protocol/session mismatch')
        sequence = payload['sensor_sequence']
        if type(sequence) is not int or sequence != self.sequence+1:
            raise BridgeError('sensor_cache sequence must be continuous and unique')
        context = payload['context']
        if not isinstance(context, dict) or set(context) != {'epoch_monotonic_s', 'deadline_monotonic_s', 'input_contract'}:
            raise BridgeError('sensor_cache requires the frozen context schema')
        epoch, deadline = context['epoch_monotonic_s'], context['deadline_monotonic_s']
        measurement, available, enqueued = (payload[key] for key in
            ('measurement_time_s', 'availability_monotonic_s', 'enqueued_monotonic_s'))
        if (not all(self.finite(value) for value in (epoch, deadline, measurement, available, enqueued, materialized_at))
                or not 0 <= measurement or measurement <= self.measurement
                or not epoch+measurement <= available <= enqueued <= materialized_at
                or enqueued >= deadline
                or enqueued < self.ready_at):
            raise BridgeError('sensor_cache violates immutable measurement/availability/deadline chronology')
        contract = context['input_contract']
        if not isinstance(contract, dict) or set(contract) != {'mode', 'rgb', 'depth', 'pose', 'intrinsics', 'imu', 'oracle_services'}:
            raise BridgeError('sensor_cache input contract schema mismatch')
        if contract['mode'] not in ('minimal', 'all_gt') or contract['mode'] != self.input_mode:
            raise BridgeError('sensor_cache input mode conflicts with initialized method')
        all_gt = contract['mode'] == 'all_gt'
        expected = dict(rgb='simulator' if all_gt or self.info.get('needs_rgb', True) else 'withheld',
            depth='gt' if all_gt or self.info.get('needs_depth', False) else 'withheld',
            pose='gt' if all_gt or self.info.get('pose_access', 'gt') == 'gt' else 'withheld',
            intrinsics='simulator_calibration' if all_gt or self.info.get('needs_intrinsics', True) else 'withheld',
            imu='causal_executed_kinematic_sensor' if self.info.get('needs_imu', False) else 'withheld')
        if any(contract[key] != value for key, value in expected.items()):
            raise BridgeError('sensor_cache input contract conflicts with original method privileges')
        services = contract['oracle_services']
        if (not isinstance(services, dict) or set(services) != set(self.info.get('required_services', []))
                or any(value not in ('simulator_gt', 'static_collision_mesh_gt', 'static_collision_proxy_gt',
                                     'native_calibrated_depth_sensor')
                       for value in services.values())):
            raise BridgeError('sensor_cache oracle services conflict with method declaration')
        frozen = json.dumps(context, allow_nan=False, sort_keys=True)
        if self.context is not None and self.context != frozen:
            raise BridgeError('sensor_cache context cannot change during an episode')
        observation = payload['observation']
        fields = {'rgb_path', 'depth_path', 'pose', 'time', 'intrinsics', 'imu_samples',
                  'imu_calibration', 'stream_frames', 'action_candidates', 'step', 'task'}
        if (not isinstance(observation, dict) or not fields <= set(observation)
                or set(observation) - fields - {'action_feedback'}
                or not self.finite(observation.get('time')) or observation['time'] != measurement):
            raise BridgeError('sensor_cache observation does not match the frozen sensor schema/time')
        from activebench.realtime_rpc import _mask_wire_observation
        if observation != _mask_wire_observation(observation, contract):
            raise BridgeError('sensor_cache exposes withheld method inputs')
        if materialized_at >= deadline:
            raise SensorCacheDeadline('validated sensor_cache materialized after original acquisition deadline')
        self.context, self.sequence, self.measurement = frozen, sequence, measurement
        return dict(sensor_sequence=sequence, measurement_time_s=measurement,
            availability_monotonic_s=available, enqueued_monotonic_s=enqueued,
            materialized_monotonic_s=materialized_at, deadline_monotonic_s=deadline,
            scope='transport_materialized_not_estimator_consumed')


class PipeFrames:
    """A bounded byte buffer, including any read-ahead from batched writes."""

    def __init__(self, maximum):
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
            raise ValueError('frame bound must be a positive integer')
        self.maximum = maximum
        self.buffer = bytearray()

    def feed(self, data):
        self.buffer.extend(data)
        if len(self.buffer) > self.maximum:
            raise BridgeError('method pipe frame exceeds byte bound')
        end = self.buffer.find(b'\n')
        if end >= 0:
            frame = bytes(self.buffer[:end + 1])
            del self.buffer[:end + 1]
            return frame
        return None

    def eof(self):
        if self.buffer:
            raise BridgeError('method pipe ended with an incomplete frame')


def relay(wire, process, *, max_bytes, setup_deadline, parent_alive,
          stop=None, stall_timeout_s=5.):
    """Relay with bounded pipe I/O, independent directions and bounded shutdown.

    wire.receive has its own bounded admission queue. This adds only one held
    input frame and one held output frame, each at most max_bytes. The sole
    transport-only sensor_cache operation terminates here; every method request
    is relayed unchanged without retries, timestamp changes or action rebasing.
    """
    if not math.isfinite(setup_deadline) or stall_timeout_s <= 0 or not math.isfinite(stall_timeout_s):
        raise ValueError('finite deadlines and positive stall timeout required')
    stop = stop if stop is not None else threading.Event()
    ready = threading.Event()
    cache = SensorCacheAdmission()
    cleanup_lock = threading.Lock()
    input_delivery_lock = threading.Lock()
    cleanup_deadline = None
    method_cleanup_deadline = None
    errors = []  # At most one receiver failure; only that thread appends.
    delivered_terminal = None
    closed_frame = None
    closed_count = 0
    stats = dict(to_method_frames=0, from_method_frames=0,
                 to_method_bytes=0, from_method_bytes=0,
                 max_held_frame_bytes=max_bytes, extra_held_frames_per_direction=1,
                 sensor_cache_packets=0, sensor_cache_last_sequence=None,
                 sensor_cache_last_materialized_monotonic_s=None, sensor_cache_deadline_censored=0)
    os.set_blocking(process.stdin.fileno(), False)
    os.set_blocking(process.stdout.fileno(), False)

    def final_native_policy():
        # The original setup and ready frames must agree. No timing frame is
        # rewritten; only this opt-in policy may spend the existing grace on
        # copying its one terminal Gaussian model.
        return (stats.get('native_deadline_policy') == 'final_gaussian_v1'
            and stats.get('method_execution') == 'legacy_blocking'
            and stats.get('method_native_deadline_policy') == 'final_gaussian_v1')

    def check():
        if stop.is_set():
            raise BridgeError('bridge cancelled')
        if not parent_alive():
            raise BridgeError('bridge parent exited')
        if not ready.is_set() and time.monotonic() >= setup_deadline:
            raise BridgeError('bridge exceeded original setup deadline')
        with cleanup_lock:
            deadline = cleanup_deadline
        drain = stats.get('legacy_drain_deadline_monotonic_s')
        if (drain is not None and not final_native_policy()
                and not stats.get('method_closed_observed_monotonic_s') and time.monotonic() >= drain):
            raise BridgeError('method worker exceeded original legacy drain deadline')
        if deadline is not None and time.monotonic() >= deadline:
            raise BridgeError('method worker exceeded original cleanup deadline')

    def incoming():
        nonlocal cleanup_deadline, method_cleanup_deadline, delivered_terminal
        try:
            while not stop.is_set():
                data = wire.receive()
                if not data:
                    if not stop.is_set():
                        raise BridgeError('ROS peer closed before method exit')
                    return
                if len(data) > max_bytes or not data.endswith(b'\n') or b'\n' in data[:-1]:
                    raise BridgeError('ROS protocol frame is oversized or not one complete line')
                try:
                    payload = json.loads(data)
                except (ValueError, UnicodeError) as error:
                    raise BridgeError('malformed JSON protocol frame') from error
                terminal_valid = (isinstance(payload, dict)
                    and set(payload) <= {'protocol', 'episode_id', 'op', 'reason',
                        'cleanup_deadline_monotonic_s', 'method_cleanup_deadline_monotonic_s',
                        'legacy_drain_policy', 'legacy_drain_deadline_monotonic_s'}
                    and payload.get('protocol') == 'activebench_realtime_rpc_v1'
                    and payload.get('episode_id') == wire.episode_id
                    and payload.get('op') in ('cancel', 'close')
                    and SensorCacheAdmission.finite(payload.get('cleanup_deadline_monotonic_s'))
                    and ('method_cleanup_deadline_monotonic_s' not in payload
                        or SensorCacheAdmission.finite(payload['method_cleanup_deadline_monotonic_s'])
                        and payload['method_cleanup_deadline_monotonic_s'] <= payload['cleanup_deadline_monotonic_s'])
                    and ('reason' not in payload or isinstance(payload['reason'], str))
                    and ('legacy_drain_policy' not in payload
                        or payload.get('legacy_drain_policy') == 'bounded_postdeadline_v1'
                        and 'legacy_drain_deadline_monotonic_s' in payload))
                if payload.get('op') == 'initialize':
                    cache.input_mode = payload.get('input_mode') or payload.get('options', {}).get('input_mode', 'minimal')
                    stats.setdefault('native_deadline_policy', payload.get('native_deadline_policy', 'none'))
                if payload.get('op') in ('cancel', 'close'):
                    supplied = payload.get('cleanup_deadline_monotonic_s', setup_deadline)
                    if not SensorCacheAdmission.finite(supplied):
                        raise BridgeError('cleanup deadline must be a finite monotonic timestamp')
                    method_supplied = payload.get('method_cleanup_deadline_monotonic_s', supplied)
                    if (not SensorCacheAdmission.finite(method_supplied) or method_supplied > supplied):
                        raise BridgeError('method cleanup deadline must be finite and no later than transport cleanup')
                    drain = payload.get('legacy_drain_deadline_monotonic_s')
                    if drain is not None:
                        if (payload.get('legacy_drain_policy') != 'bounded_postdeadline_v1'
                                or not SensorCacheAdmission.finite(drain) or drain > supplied):
                            raise BridgeError('invalid legacy drain/teardown endpoints')
                        stats['legacy_drain_deadline_monotonic_s'] = min(stats.get('legacy_drain_deadline_monotonic_s', drain), drain)
                        stats.setdefault('reserved_teardown_s', supplied - drain)
                    with cleanup_lock:
                        cleanup_deadline = supplied if cleanup_deadline is None else min(cleanup_deadline, supplied)
                        method_cleanup_deadline = (method_supplied if method_cleanup_deadline is None
                            else min(method_cleanup_deadline, method_supplied))
                        method_cleanup_deadline = min(method_cleanup_deadline, cleanup_deadline)
                        stats['cleanup_deadline_monotonic_s'] = cleanup_deadline
                        if ('method_cleanup_deadline_monotonic_s' in payload
                                or 'method_cleanup_deadline_monotonic_s' in stats):
                            stats['method_cleanup_deadline_monotonic_s'] = method_cleanup_deadline
                        stats['cleanup_deadline_source'] = ('host_control' if 'cleanup_deadline_monotonic_s' in payload
                                                            else 'existing_setup_deadline_compatibility')
                if payload.get('op') == 'sensor_cache':
                    # ready's metadata ACK and this receive thread can race by a
                    # scheduler tick. The immutable enqueue stamp must still be
                    # after the original worker's ready generation time.
                    while not ready.wait(.01):
                        check()
                    codec = getattr(wire, '_sensor_codec', None)
                    batch = getattr(codec, 'last_decoded_batch', None)
                    materialized = (batch['materialized_monotonic_s']
                        if batch is not None and batch.get('completed') else time.monotonic())
                    try:
                        receipt = cache.accept(payload, wire.episode_id, materialized)
                    except SensorCacheDeadline:
                        wire._record('sensor_cache_deadline_censored',
                            sensor_sequence=payload['sensor_sequence'],
                            measurement_time_s=payload['measurement_time_s'],
                            materialized_monotonic_s=materialized,
                            deadline_monotonic_s=payload['context']['deadline_monotonic_s'])
                        stats['sensor_cache_deadline_censored'] += 1
                        continue
                    if batch is not None:
                        receipt.update(typed_new_assets=batch['new_assets'],
                            typed_reused_references=batch['reused_references'],
                            asset_arrival_min_monotonic_s=batch['asset_arrival_min_monotonic_s'],
                            asset_arrival_max_monotonic_s=batch['asset_arrival_max_monotonic_s'],
                            typed_batch_materialized_monotonic_s=batch.get('materialized_monotonic_s'))
                    wire._record('sensor_cache_materialized', **receipt)
                    stats['sensor_cache_packets'] += 1
                    stats['sensor_cache_last_sequence'] = receipt['sensor_sequence']
                    stats['sensor_cache_last_materialized_monotonic_s'] = receipt['materialized_monotonic_s']
                    continue
                view = memoryview(data)
                deadline = time.monotonic() + stall_timeout_s
                with input_delivery_lock:
                    try:
                        while view:
                            if process.poll() is not None:
                                if not terminal_valid or delivered_terminal is None:
                                    raise BridgeError('method exited during input delivery')
                                raise BrokenPipeError('method exited during input delivery')
                            check()
                            if time.monotonic() >= deadline:
                                raise BridgeError('method pipe input stalled')
                            if not select.select([], [process.stdin], [], .02)[1]:
                                continue
                            try:
                                size = os.write(process.stdin.fileno(), view)
                            except BlockingIOError:
                                continue
                            if size <= 0:
                                raise BridgeError('method pipe input closed')
                            view = view[size:]
                    except BrokenPipeError as error:
                        if not terminal_valid or delivered_terminal is None:
                            raise
                        # One bounded redundant control may race a clean worker
                        # exit. Its failure is provisional until stdout/EOF/exit
                        # and the actual cleanup receipt have all been verified.
                        stats['deferred_terminal_control'] = dict(operation=payload['op'],
                            frame_sha256=hashlib.sha256(data).hexdigest(),
                            frame_bytes=len(data), bytes_delivered=len(data)-len(view),
                            error_type=type(error).__name__, error=str(error),
                            previously_delivered_operation=delivered_terminal,
                            cleanup_deadline_monotonic_s=cleanup_deadline)
                        return
                    stats['to_method_frames'] += 1
                    stats['to_method_bytes'] += len(data)
                    if terminal_valid:
                        delivered_terminal = payload['op']
        except BaseException as error:
            # receive also performs sensor/schema/integrity validation. Keep
            # those errors even when method EOF wins the shutdown race; local
            # endpoint closure is already handled by the empty receive above.
            errors.append(error)
            stop.set()

    frames = PipeFrames(max_bytes)
    receiver = threading.Thread(target=incoming, name='activebench-bridge-input', daemon=True)
    receiver.start()
    failure = None
    try:
        while True:
            if errors:
                raise errors[0]
            check()
            frame = frames.feed(b'')
            if frame is None:
                if not select.select([process.stdout], [], [], .02)[0]:
                    continue
                data = os.read(process.stdout.fileno(), min(65536, max_bytes - len(frames.buffer)))
                if not data:
                    frames.eof()
                    stats['method_stdout_eof_monotonic_s'] = time.monotonic()
                    # Closing stdout does not finish CUDA/Python interpreter
                    # teardown. Wait only within the already supplied host
                    # cleanup window; repeated controls can only shorten it.
                    while process.poll() is None:
                        if errors:
                            raise errors[0]
                        check()
                        with cleanup_lock:
                            original_deadline = cleanup_deadline if cleanup_deadline is not None else setup_deadline
                        remaining = original_deadline-time.monotonic()
                        if remaining <= 0:
                            raise BridgeError('method worker teardown exceeded original cleanup deadline')
                        stop.wait(min(.02, remaining))
                    code = process.returncode
                    stats['method_exit_observed_monotonic_s'] = time.monotonic()
                    if code:
                        raise BridgeError('method worker exited with code %s' % code)
                    # Finish any input delivery already in progress before
                    # shutdown closes its transport and inspects its errors.
                    with input_delivery_lock:
                        stop.set()
                    break
                frame = frames.feed(data)
                if frame is None and len(frames.buffer) == max_bytes:
                    raise BridgeError('method pipe frame exceeds byte bound')
            if frame is not None:
                payload = json.loads(frame)
                if payload.get('type') == 'closed':
                    closed_count += 1
                    closed_frame = payload
                    observed = time.monotonic()
                    drain = stats.get('legacy_drain_deadline_monotonic_s')
                    if drain is not None and not final_native_policy() and observed >= drain:
                        raise BridgeError('method worker closed after original legacy drain deadline')
                    with cleanup_lock:
                        original_cleanup = cleanup_deadline
                    if final_native_policy() and original_cleanup is not None and observed >= original_cleanup:
                        raise BridgeError('method worker closed after original cleanup deadline')
                    stats['method_closed_observed_monotonic_s'] = observed
                    stats['method_closed_frame_number'] = stats['from_method_frames'] + 1
                if payload.get('type') == 'error':
                    stats['method_error_frames'] = stats.get('method_error_frames', 0) + 1
                if payload.get('type') == 'ready':
                    cache.info = payload.get('info')
                    cache.ready_at = time.monotonic()
                    capabilities = payload.get('capabilities', {})
                    if not isinstance(capabilities, dict):
                        capabilities = {}
                    stats['method_execution'] = capabilities.get('execution')
                    stats['method_native_deadline_policy'] = capabilities.get('native_deadline_policy')
                wire.send(frame)
                stats['from_method_frames'] += 1
                stats['from_method_bytes'] += len(frame)
                # Only a lifecycle observation: the bytes are never rewritten.
                if payload.get('type') == 'ready':
                    wire.mark_setup_complete()
                    ready.set()
    except BaseException as error:
        failure = error
    finally:
        stop.set()
        with cleanup_lock:
            original_cleanup_deadline = cleanup_deadline
        # A normally closed method may have used most of its inner budget.
        # Its original outer window still owns terminal transport teardown.
        deadline = (original_cleanup_deadline if failure is None and original_cleanup_deadline is not None
                    else min(time.monotonic()+1., original_cleanup_deadline)
                    if original_cleanup_deadline is not None else time.monotonic()+1.)
        try:
            wire.close(deadline_monotonic_s=deadline)
        except BaseException as error:
            failure = failure or error
        receiver.join(timeout=max(0., deadline - time.monotonic()))
        if receiver.is_alive():
            failure = failure or BridgeError('bridge input thread cleanup incomplete')
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=.3)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=.3)
                except subprocess.TimeoutExpired:
                    failure = failure or BridgeError('method worker cleanup incomplete')
        process.stdin.close()
        process.stdout.close()
        if errors:
            failure = failure or errors[0]
        if stats.get('deferred_terminal_control') is not None and failure is None:
            cleanup = closed_frame.get('cleanup') if isinstance(closed_frame, dict) else None
            valid = (closed_count == 1 and closed_frame.get('protocol') == 'activebench_realtime_rpc_v1'
                and closed_frame.get('episode_id') == wire.episode_id
                and 'request_id' in closed_frame and closed_frame['request_id'] is None
                and isinstance(closed_frame.get('reason'), str)
                and isinstance(cleanup, dict) and cleanup.get('schema') == 'activebench_cooperative_shutdown_v1'
                and {'perception_receipt', 'censored_queued_jobs'} <= set(cleanup)
                and cleanup.get('clean') is True and cleanup.get('planner_stopped') is True
                and cleanup.get('planner_cleanup_completed') is True and cleanup.get('perception_stopped') is True
                and cleanup.get('live_owner_threads') == [] and cleanup.get('errors') == []
                and cleanup.get('acquisition_credit_added') is False
                and type(cleanup['censored_queued_jobs']) is int and cleanup['censored_queued_jobs'] >= 0
                and all(SensorCacheAdmission.finite(cleanup.get(key)) for key in
                    ('cleanup_began_monotonic_s', 'cleanup_completed_monotonic_s', 'cleanup_deadline_monotonic_s'))
                and cleanup['cleanup_began_monotonic_s'] <= cleanup['cleanup_completed_monotonic_s']
                    <= cleanup['cleanup_deadline_monotonic_s'] <= cleanup_deadline
                and ('method_cleanup_deadline_monotonic_s' not in stats
                    or cleanup['cleanup_deadline_monotonic_s'] <= stats['method_cleanup_deadline_monotonic_s'])
                and ('cleanup_transport_deadline_monotonic_s' not in cleanup
                    or SensorCacheAdmission.finite(cleanup['cleanup_transport_deadline_monotonic_s'])
                    and cleanup['cleanup_deadline_monotonic_s']
                        <= cleanup['cleanup_transport_deadline_monotonic_s'] <= cleanup_deadline)
                and cleanup['cleanup_completed_monotonic_s'] <= stats['method_closed_observed_monotonic_s']
                and stats['method_closed_frame_number'] == stats['from_method_frames']
                and not stats.get('method_error_frames') and process.poll() == 0
                and 'method_stdout_eof_monotonic_s' in stats
                and 'method_exit_observed_monotonic_s' in stats
                and stats['method_stdout_eof_monotonic_s'] <= cleanup_deadline
                and stats['method_exit_observed_monotonic_s'] <= cleanup_deadline
                and not receiver.is_alive())
            if not valid and final_native_policy():
                native = closed_frame.get('native_final') if isinstance(closed_frame, dict) else None
                valid = (closed_count == 1
                    and closed_frame.get('protocol') == 'activebench_realtime_rpc_v1'
                    and closed_frame.get('episode_id') == wire.episode_id
                    and 'request_id' in closed_frame and closed_frame['request_id'] is None
                    and isinstance(closed_frame.get('reason'), str)
                    and isinstance(native, dict)
                    and native.get('schema') == 'native_final_gaussian_export_v1'
                    and native.get('status') in ('exported', 'unavailable', 'error')
                    and native.get('online_credit') is False
                    and native.get('acquisition_credit') is False
                    and type(native.get('export_attempted')) is bool
                    and closed_frame.get('native_export_attempted') is native['export_attempted']
                    and stats['method_closed_frame_number'] == stats['from_method_frames']
                    and not stats.get('method_error_frames') and process.poll() == 0
                    and all(key in stats and stats[key] <= cleanup_deadline for key in
                        ('method_closed_observed_monotonic_s', 'method_stdout_eof_monotonic_s',
                         'method_exit_observed_monotonic_s'))
                    and not receiver.is_alive())
            stats['deferred_terminal_control_accepted'] = bool(valid)
            if not valid:
                failure = BridgeError('redundant terminal control lacks clean protocol-bound method closure')
        stats.update(method_pid=process.pid, method_returncode=process.poll(),
                     receiver_stopped=not receiver.is_alive(), wire=wire.stats(),
                     error=repr(failure) if failure else None)
        print(json.dumps(dict(event='ros_bridge_summary', **stats), allow_nan=False),
              file=sys.stderr, flush=True)
    if failure is not None:
        raise failure
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method-python', required=True)
    parser.add_argument('--worker-module', default='activebench.realtime_rpc')
    parser.add_argument('--agent', required=True)
    args = parser.parse_args(argv)
    maximum = int(os.environ['ACTIVEBENCH_RUNTIME_MAX_FRAME_BYTES'])
    messages = int(os.environ['ACTIVEBENCH_RUNTIME_MAX_PENDING_MESSAGES'])
    deadline = float(os.environ['ACTIVEBENCH_ROS_SETUP_DEADLINE'])
    owner = os.environ['ACTIVEBENCH_RUNTIME_OWNER']
    parent = os.getppid()
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    from activebench.ros_wire import RosWireEndpoint
    wire = RosWireEndpoint('worker', owner, messages, maximum, deadline,
                           os.environ['ACTIVEBENCH_ROS_LOG_PATH'])
    alive = lambda: parent > 1 and os.getppid() == parent and not stop.is_set()
    wire.set_peer_alive(alive)
    process = None
    relay_stats = None
    try:
        if not alive() or time.monotonic() >= deadline:
            raise BridgeError('parent exited or original setup deadline expired before spawn')
        env = dict(os.environ, ACTIVEBENCH_RUNTIME_TRANSPORT='pipe', PYTHONDONTWRITEBYTECODE='1')
        # Do not resolve interpreter symlinks or create a new session/process group.
        process = subprocess.Popen([args.method_python, '-B', '-m', args.worker_module, args.agent],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, env=env, bufsize=0)
        print(json.dumps(dict(event='ros_bridge_spawn', method_python=args.method_python,
            worker_module=args.worker_module, method_pid=process.pid, bridge_pid=os.getpid(),
            process_group=os.getpgrp(), transport='ros2_v1_pipe_sidecar')),
            file=sys.stderr, flush=True)
        relay_stats = relay(wire, process, max_bytes=maximum, setup_deadline=deadline,
                            parent_alive=alive, stop=stop)
    finally:
        # Cover failures after Popen but before relay acquired lifecycle ownership
        # (for example a broken stderr receipt destination).
        try:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=.3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=.3)
        finally:
            outer = (relay_stats or {}).get('cleanup_deadline_monotonic_s')
            wire.close(deadline_monotonic_s=outer if outer is not None else time.monotonic() + 1.)


if __name__ == '__main__':
    main()
