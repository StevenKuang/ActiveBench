"""Bounded same-host DDS bytes transport; algorithm ownership stays outside ROS.

Imports of rclpy are lazy. ACK confirms bounded transport admission only, never
estimator processing. Application timestamps, anchors and deadlines are opaque.
"""
from collections import deque
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time

PROTOCOL = 'activebench_ros_wire_v1'
FRAME_FIELDS = {'protocol', 'episode_id', 'role', 'sequence', 'sha256', 'size', 'kind'}
ACK_TIMEOUT_S = 2.0
ACK_RETRY_INTERVAL_S = .25


class RosWireError(RuntimeError):
    pass


class RosWireProtocolError(RosWireError):
    pass


class RosWireOverflow(RosWireError):
    pass


class RosWireTimeout(RosWireError):
    pass


def _integer(value, minimum=1):
    return type(value) is int and value >= minimum


def _wire_limit(max_bytes):
    # base64 payload plus a bounded identity envelope, including escaped session.
    return 4 * ((max_bytes + 2) // 3) + 2048


def encode_frame(data, episode_id, role, sequence, max_bytes):
    if not isinstance(data, bytes) or not data or len(data) > max_bytes:
        raise RosWireOverflow('transport frame must contain 1..max_bytes bytes')
    frame = dict(protocol=PROTOCOL, episode_id=episode_id, role=role,
        sequence=sequence, sha256=hashlib.sha256(data).hexdigest(), size=len(data),
        kind='data', payload_b64=base64.b64encode(data).decode('ascii'))
    return json.dumps(frame, separators=(',', ':'), ensure_ascii=True)


def validate_frame(text, *, episode_id, role, sequence, max_bytes, kind='data'):
    """Validate a bounded frame before queue admission; pure and ROS-independent."""
    limit = _wire_limit(max_bytes) if kind == 'data' else 2048
    if not isinstance(text, str) or len(text) > limit or len(text.encode('utf-8')) > limit:
        raise RosWireOverflow('serialized ROS frame exceeds transport bound')
    try:
        frame = json.loads(text)
    except (ValueError, TypeError) as error:
        raise RosWireProtocolError('invalid ROS frame JSON') from error
    fields = FRAME_FIELDS | ({'payload_b64'} if kind == 'data' else set())
    if (not isinstance(frame, dict) or set(frame) != fields
            or frame['protocol'] != PROTOCOL or frame['episode_id'] != episode_id
            or frame['role'] != role or frame['kind'] != kind
            or not _integer(frame['sequence']) or frame['sequence'] != sequence
            or not _integer(frame['size']) or frame['size'] > max_bytes
            or not isinstance(frame['sha256'], str) or len(frame['sha256']) != 64
            or any(c not in '0123456789abcdef' for c in frame['sha256'])):
        raise RosWireProtocolError('ROS frame identity, sequence or declared bounds mismatch')
    if kind == 'ack':
        return None, frame
    encoded = frame['payload_b64']
    if not isinstance(encoded, str) or len(encoded) > 4 * ((max_bytes + 2) // 3):
        raise RosWireOverflow('base64 payload exceeds transport bound')
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as error:
        raise RosWireProtocolError('invalid base64 payload') from error
    if (len(data) != frame['size'] or hashlib.sha256(data).hexdigest() != frame['sha256']):
        raise RosWireProtocolError('ROS frame payload size/hash mismatch')
    return data, frame


def _op(data):
    try:
        payload = json.loads(data)
        value = payload.get('op', payload.get('type')) if isinstance(payload, dict) else None
        return value[:80] if isinstance(value, str) else None
    except (ValueError, UnicodeError):
        return None


class RosWireEndpoint:
    def __init__(self, role, episode_id, max_messages, max_bytes,
                 setup_deadline_monotonic_s, log_path, *, sensor_payloads=None,
                 reuse_sensor_payloads=None, canonical_sensor_dir=None):
        if role not in ('host', 'worker') or not isinstance(episode_id, str) or not 0 < len(episode_id) <= 128:
            raise ValueError('wire requires host|worker and a bounded nonempty episode ID')
        if not _integer(max_messages) or not _integer(max_bytes):
            raise ValueError('wire bounds must be positive integers')
        if (isinstance(setup_deadline_monotonic_s, bool)
                or not isinstance(setup_deadline_monotonic_s, (int, float))
                or not math.isfinite(setup_deadline_monotonic_s)):
            raise ValueError('wire setup deadline must be finite')
        self.role, self.episode_id = role, episode_id
        self.peer_role = 'worker' if role == 'host' else 'host'
        self.max_messages, self.max_bytes = max_messages, max_bytes
        self.setup_deadline = float(setup_deadline_monotonic_s)
        self._condition = threading.Condition()
        self._log_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._queue = deque()
        self._queued_bytes = self._peak_messages = self._peak_bytes = 0
        self._tx_sequence = self._rx_sequence = self._sent = self._received = self._acked = 0
        self._pending = None
        self._pending_deadline = None
        self._last_rx_identity = self._last_ack_identity = None
        self._retransmitted = self._duplicate_data = self._duplicate_acks = 0
        self._error = None
        self._closed = False
        self._setup_complete = False
        self._peer_alive = None
        self._executor = self._node = self._context = self._thread = None
        self._cleanup_complete = False
        self._executor_stopped = False
        self._cleanup_error = None
        self._close_thread = None
        self._sensor_codec = None
        self._sensor_acquisition_deadline = None
        self._sensor_censored_send = self._sensor_censored_receive = 0
        self._sensor_payloads = (os.environ.get('ACTIVEBENCH_ROS_SENSOR_PAYLOADS') == '1'
            if sensor_payloads is None else bool(sensor_payloads))
        self._reuse_sensor_payloads = (os.environ.get('ACTIVEBENCH_ROS_SENSOR_REUSE') == '1'
            if reuse_sensor_payloads is None else bool(reuse_sensor_payloads))
        canonical = (os.environ.get('ACTIVEBENCH_ROS_CANONICAL_SENSOR_DIR')
                     if canonical_sensor_dir is None else canonical_sensor_dir)
        self._canonical_sensor_dir = None
        if self._sensor_payloads and canonical is not None and canonical is not False and canonical != '':
            if not isinstance(canonical, (str, os.PathLike)) or not Path(canonical).is_absolute():
                raise ValueError('canonical sensor directory must be an absolute episode path')
            # The simulator creates stream/ after transport setup. The codec
            # validates actual regular files against received DDS pixels later.
            self._canonical_sensor_dir = Path(canonical)
        self.namespace = '/activebench_wire/e_' + hashlib.sha256(episode_id.encode()).hexdigest()[:24]
        self.topics = dict(data=self.namespace + '/' + role + '/data',
            ack=self.namespace + '/' + role + '/ack',
            peer_data=self.namespace + '/' + self.peer_role + '/data',
            peer_ack=self.namespace + '/' + self.peer_role + '/ack')
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = log_path.open('x', buffering=1)
        self._sensor_cache_dir = log_path.parent / ('ros-sensors-' + role)
        try:
            self._create_ros()
            self._discover()
            self._record('discovered', **self.metadata())
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup_error:
                if hasattr(error, 'add_note'):
                    error.add_note('ROS construction cleanup: ' + repr(cleanup_error))
            raise

    def _create_ros(self):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
        from std_msgs.msg import String
        self._String = String
        self._context = Context()
        rclpy.init(context=self._context, args=[])
        self._node = rclpy.create_node('activebench_wire_' + self.role,
            namespace=self.namespace, context=self._context, enable_rosout=False,
            start_parameter_services=False)
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=2,
            reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        self._data_pub = self._node.create_publisher(String, self.topics['data'], qos)
        self._ack_pub = self._node.create_publisher(String, self.topics['peer_ack'], qos)
        self._data_sub = self._node.create_subscription(String, self.topics['peer_data'], self._on_data, qos)
        self._ack_sub = self._node.create_subscription(String, self.topics['ack'], self._on_ack, qos)
        if self._sensor_payloads:
            from activebench.ros_sensors import RosSensorCodec
            self._sensor_codec = RosSensorCodec(self._node, self.namespace, self.role,
                max_bytes=self.max_bytes, max_messages=self.max_messages,
                cache_dir=self._sensor_cache_dir,
                setup_deadline_monotonic_s=self.setup_deadline,
                reuse_delivered=self._reuse_sensor_payloads,
                canonical_sensor_dir=self._canonical_sensor_dir)
        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self._node)
        self._thread = threading.Thread(target=self._spin, name='activebench-ros-' + self.role, daemon=True)
        self._thread.start()

    def _spin(self):
        try:
            self._executor.spin()
        except BaseException as error:
            with self._condition:
                closed = self._closed
            if not closed:
                self._fail(RosWireError('ROS executor failed: ' + repr(error)))

    def _discover(self):
        while True:
            with self._condition:
                self._check_locked()
            if time.monotonic() >= self.setup_deadline:
                raise RosWireTimeout('ROS data/ACK discovery exceeded original setup deadline')
            if (self._data_pub.get_subscription_count() == 1
                    and self._ack_pub.get_subscription_count() == 1
                    and self._data_sub.get_publisher_count() == 1
                    and self._ack_sub.get_publisher_count() == 1):
                return
            with self._condition:
                self._condition.wait(min(.02, max(0., self.setup_deadline - time.monotonic())))

    def _record(self, event, **fields):
        record = dict(event=event, monotonic_s=time.monotonic(), role=self.role,
            episode_id=self.episode_id, transport='ros2_v1', **fields)
        with self._log_lock:
            if not self._log.closed:
                self._log.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')

    def _fail(self, error):
        with self._condition:
            if self._error is None and not self._closed:
                self._error = error
            self._condition.notify_all()
        self._record('failure', error=repr(error))

    def _check_locked(self):
        if self._error is not None:
            raise self._error
        if self._closed:
            raise RosWireError('ROS wire is closed')
        if self._peer_alive is not None and not self._peer_alive():
            raise RosWireError('ROS peer process has exited')

    def set_peer_alive(self, callback):
        if not callable(callback):
            raise TypeError('peer liveness check must be callable')
        with self._condition:
            self._peer_alive = callback
            self._condition.notify_all()

    def mark_setup_complete(self):
        with self._condition:
            self._check_locked()
            self._setup_complete = True
        self._record('setup_complete')

    def _on_data(self, message):
        try:
            with self._condition:
                if self._closed:
                    return
                self._check_locked()
                duplicate = False
                try:
                    data, identity = validate_frame(message.data, episode_id=self.episode_id,
                        role=self.peer_role, sequence=self._rx_sequence + 1, max_bytes=self.max_bytes)
                except RosWireProtocolError:
                    if self._last_rx_identity is None:
                        raise
                    data, identity = validate_frame(message.data, episode_id=self.episode_id,
                        role=self.peer_role, sequence=self._rx_sequence, max_bytes=self.max_bytes)
                    actual = {key:identity[key] for key in ('sequence', 'size', 'sha256')}
                    if actual != self._last_rx_identity:
                        raise RosWireProtocolError('duplicate frame conflicts with last committed identity')
                    duplicate = True
                if duplicate:
                    self._duplicate_data += 1
                else:
                    if len(self._queue) >= self.max_messages or self._queued_bytes + len(data) > self.max_bytes:
                        raise RosWireOverflow('bounded ROS admission queue overflow')
                    self._queue.append((data, identity))
                    self._queued_bytes += len(data)
                    self._rx_sequence += 1
                    self._received += 1
                    self._last_rx_identity = {key:identity[key] for key in ('sequence', 'size', 'sha256')}
                    self._peak_messages = max(self._peak_messages, len(self._queue))
                    self._peak_bytes = max(self._peak_bytes, self._queued_bytes)
                    self._condition.notify_all()
            self._record('receive_duplicate' if duplicate else 'receive_commit',
                sequence=identity['sequence'], sha256=identity['sha256'],
                input_bytes=len(data), wire_bytes=len(message.data.encode('utf-8')), op=_op(data))
            ack = {key: value for key, value in identity.items() if key != 'payload_b64'}
            ack.update(kind='ack', role=self.role)
            self._ack_pub.publish(self._String(data=json.dumps(ack, separators=(',', ':'))))
            self._record('ack_publish', sequence=identity['sequence'], sha256=identity['sha256'], input_bytes=len(data))
        except BaseException as error:
            self._fail(error)

    def _on_ack(self, message):
        try:
            with self._condition:
                if self._closed:
                    return
                self._check_locked()
                # A replayed data frame can produce an ACK after send() has
                # advanced. Only the exact most recently accepted ACK is benign.
                previous = self._last_ack_identity
                duplicate = False
                if previous is not None:
                    try:
                        _, candidate = validate_frame(message.data, episode_id=self.episode_id,
                            role=self.peer_role, sequence=previous['sequence'], max_bytes=self.max_bytes, kind='ack')
                        duplicate = all(candidate[key] == previous[key] for key in ('sequence', 'size', 'sha256'))
                    except RosWireProtocolError:
                        pass
                if duplicate:
                    self._duplicate_acks += 1
                    identity = candidate
                else:
                    if self._pending is None:
                        raise RosWireProtocolError('ACK without an in-flight frame')
                    _, identity = validate_frame(message.data, episode_id=self.episode_id,
                        role=self.peer_role, sequence=self._pending['sequence'], max_bytes=self.max_bytes, kind='ack')
                    if (identity['sha256'], identity['size']) != (self._pending['sha256'], self._pending['size']):
                        raise RosWireProtocolError('ACK hash/size differs from in-flight frame')
                    if time.monotonic() >= self._pending_deadline:
                        raise RosWireTimeout('ROS admission ACK arrived after original deadline')
                    self._last_ack_identity = dict(self._pending)
                    self._pending = None
                    self._acked += 1
                    self._condition.notify_all()
            self._record('ack_duplicate' if duplicate else 'ack_receive', sequence=identity['sequence'],
                sha256=identity['sha256'], input_bytes=identity['size'])
        except BaseException as error:
            self._fail(error)

    def send(self, data):
        # Existing dedicated writer is the only caller; reject accidental concurrent sends.
        if not self._send_lock.acquire(blocking=False):
            raise RosWireProtocolError('ROS wire requires one dedicated writer')
        try:
            sensor_deadline = self._sensor_deadline(data) if self._sensor_codec is not None else None
            if self._sensor_codec is not None:
                data = self._sensor_codec.encode(data)
                if ((self._sensor_codec.batch_has_sensors or _op(data) == 'sensor_cache')
                        and self._setup_complete
                        and self._sensor_acquisition_deadline is not None
                        and time.monotonic() >= self._sensor_acquisition_deadline):
                    from activebench.ros_sensors import SensorPayloadDeadline
                    self._sensor_codec.censor_outgoing()
                    self._censor_sensor_deadline(SensorPayloadDeadline(
                        'sensor batch expired before metadata admission'), data, None, 'send')
                    return
            with self._condition:
                self._check_locked()
                text = encode_frame(data, self.episode_id, self.role, self._tx_sequence + 1, self.max_bytes)
                identity = dict(sequence=self._tx_sequence + 1, size=len(data), sha256=hashlib.sha256(data).hexdigest())
                self._pending = identity  # Register BEFORE publish: ACK can arrive immediately.
                deadline = time.monotonic() + ACK_TIMEOUT_S
                if not self._setup_complete:
                    deadline = min(deadline, self.setup_deadline)
                self._pending_deadline = deadline
                if time.monotonic() >= deadline:
                    raise RosWireTimeout('ROS send exceeded original setup deadline')
            self._record('send', **identity, input_bytes=len(data), wire_bytes=len(text.encode('utf-8')), op=_op(data))
            self._data_pub.publish(self._String(data=text))
            with self._condition:
                self._sent += 1
            next_retry = time.monotonic() + ACK_RETRY_INTERVAL_S
            attempt = 1
            while True:
                with self._condition:
                    self._check_locked()
                    if self._pending is None:
                        self._tx_sequence += 1
                        break
                    now = time.monotonic()
                    remaining = deadline - now
                    if remaining <= 0:
                        raise RosWireTimeout('ROS transport admission ACK timeout; original deadline after identity retries')
                    if now < next_retry:
                        self._condition.wait(min(.05, remaining, next_retry - now))
                        continue
                    self._retransmitted += 1
                    attempt += 1
                # Re-publish the exact immutable metadata only. The receiver
                # re-ACKs a committed identity without another queue admission;
                # typed sensor publication still runs exactly once below.
                self._record('send_retry', **identity, attempt=attempt,
                    deadline_monotonic_s=deadline, input_bytes=len(data), op=_op(data))
                self._data_pub.publish(self._String(data=text))
                next_retry = time.monotonic() + ACK_RETRY_INTERVAL_S
            if self._sensor_codec is not None:
                # Metadata is admitted first so the independent receive owner
                # can drain standard sensor messages as each one arrives.
                # Only one asset is in flight, regardless of passive batch size.
                try:
                    self._sensor_codec.flush_outgoing(deadline_monotonic_s=sensor_deadline)
                except Exception as error:
                    if not self._censor_sensor_deadline(error, data, identity, 'send'):
                        raise
        except BaseException as error:
            self._fail(error)
            raise
        finally:
            self._send_lock.release()

    def receive(self):
        # A sensor batch that cannot finish before the shared acquisition
        # deadline is censored as a whole. Keep receiving control messages so
        # cancellation and cleanup do not depend on finishing that batch.
        while True:
            data, identity = self._receive_metadata()
            if not data or self._sensor_codec is None:
                return data
            try:
                return self._sensor_codec.decode(data, deadline_monotonic_s=self._sensor_deadline(data))
            except Exception as error:
                if not self._censor_sensor_deadline(error, data, identity, 'receive'):
                    raise

    def _receive_metadata(self):
        with self._condition:
            if not self._closed and not self._setup_complete and time.monotonic() >= self.setup_deadline:
                raise RosWireTimeout('ROS receive exceeded original setup deadline')
            while not self._queue:
                if self._error is not None:
                    raise self._error
                if self._closed:
                    return b'', None
                self._check_locked()
                if not self._setup_complete and time.monotonic() >= self.setup_deadline:
                    raise RosWireTimeout('ROS receive exceeded original setup deadline')
                self._condition.wait(.05)
            if self._error is not None:
                raise self._error
            data, identity = self._queue.popleft()
            self._queued_bytes -= len(data)
        self._record('receive_consume', sequence=identity['sequence'], sha256=identity['sha256'], input_bytes=len(data), op=_op(data))
        return data, identity

    def _censor_sensor_deadline(self, error, data, identity, direction):
        from activebench.ros_sensors import SensorPayloadDeadline
        deadline = self._sensor_acquisition_deadline
        if (not isinstance(error, SensorPayloadDeadline) or not self._setup_complete
                or deadline is None or time.monotonic() < deadline):
            return False
        # The codec removes exact batch IDs and bounds late asset/ACK handling.
        # It never returns a partially materialized observation to the method.
        if direction == 'send':
            self._sensor_censored_send += 1
        else:
            self._sensor_censored_receive += 1
        self._record('sensor_batch_censored', direction=direction,
            sequence=None if identity is None else identity['sequence'],
            metadata_admitted=identity is not None, op=_op(data), reason=str(error),
            deadline_monotonic_s=deadline, sensor_payloads=self._sensor_codec.stats())
        return True

    def _sensor_deadline(self, data):
        """A passive batch shares its original episode deadline, never a new clock."""
        payload = json.loads(data)
        context = (payload.get('request') if payload.get('op') == 'act' else
            payload.get('context') if payload.get('op') in ('begin_episode', 'sensor_cache') else None)
        if isinstance(context, dict) and 'deadline_monotonic_s' in context:
            deadline = context['deadline_monotonic_s']
            if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not math.isfinite(deadline):
                raise RosWireProtocolError('invalid sensor episode deadline')
            if self._sensor_acquisition_deadline is not None and deadline != self._sensor_acquisition_deadline:
                raise RosWireProtocolError('sensor transport cannot renew the episode deadline')
            self._sensor_acquisition_deadline = deadline
        if not self._setup_complete:
            return self.setup_deadline
        return (self._sensor_acquisition_deadline if self._sensor_acquisition_deadline is not None
            else time.monotonic() + ACK_TIMEOUT_S)

    def stats(self):
        with self._condition:
            return dict(sent=self._sent, received=self._received, acknowledged=self._acked,
                metadata_retransmissions=self._retransmitted, duplicate_data_frames=self._duplicate_data,
                duplicate_admission_acks=self._duplicate_acks, queued_messages=len(self._queue), queued_bytes=self._queued_bytes,
                peak_messages=self._peak_messages, peak_bytes=self._peak_bytes,
                tx_sequence=self._tx_sequence, rx_sequence=self._rx_sequence,
                closed=self._closed, cleanup_complete=self._cleanup_complete,
                executor_stopped=self._executor_stopped,
                executor_thread_stopped=self._thread is None or not self._thread.is_alive(),
                cleanup_thread_stopped=self._close_thread is None or not self._close_thread.is_alive(),
                cleanup_error=self._cleanup_error,
                sensor_batches_censored_send=self._sensor_censored_send,
                sensor_batches_censored_receive=self._sensor_censored_receive,
                sensor_payloads=None if self._sensor_codec is None else self._sensor_codec.stats(),
                error=repr(self._error) if self._error is not None else None)

    def metadata(self):
        # Without the sensor codec the ROS RPC envelope carries the packet,
        # including its file references. No separate Image or Imu is published.
        storage = dict(policy='rpc_references_v1', payload_source='rpc_envelope',
                       canonical_sensor_dir=None)
        if self._sensor_payloads:
            directory = self._canonical_sensor_dir
            storage = dict(policy='same_host_verified_hardlink_v1' if directory is not None
                           else 'receiver_materialized_v1', payload_source='typed_dds_messages',
                           canonical_sensor_dir=str(directory) if directory is not None else None)
        return dict(protocol=PROTOCOL, namespace=self.namespace, topics=dict(self.topics),
            qos=dict(reliability='reliable', durability='volatile', history='keep_last', depth=2),
            max_messages=self.max_messages, max_bytes=self.max_bytes,
            ack_semantics='bounded_transport_queue_commit_not_estimator_processing',
            max_inflight_per_direction=1, ack_timeout_s=ACK_TIMEOUT_S,
            ack_retry_interval_s=ACK_RETRY_INTERVAL_S,
            ack_recovery='exact_last_committed_identity_reack_no_readmission_original_deadline_v1',
            sensor_storage=storage)

    def close(self, deadline_monotonic_s=None):
        deadline = time.monotonic() + .75 if deadline_monotonic_s is None else deadline_monotonic_s
        if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not math.isfinite(deadline):
            raise ValueError('ROS close deadline must be finite')
        with self._condition:
            already_closed = self._closed
            self._closed = True
            self._condition.notify_all()
        if not already_closed:
            self._record('close_requested', deadline_monotonic_s=deadline, **self.stats())
            if self._sensor_codec is not None:
                self._sensor_codec.close()
        # ROS destruction may wait on middleware. Keep that work off caller and
        # preserve the existing process owner's independent kill/cleanup budget.
        def cleanup():
            try:
                if self._executor is not None:
                    self._executor_stopped = self._executor.shutdown(
                        timeout_sec=max(0., deadline - time.monotonic()))
                else:
                    self._executor_stopped = True
                if self._thread is not None:
                    self._thread.join(timeout=max(0., deadline - time.monotonic()))
                    if self._thread.is_alive():
                        raise RosWireTimeout('ROS executor thread did not stop before cleanup deadline')
                if self._node is not None:
                    self._node.destroy_node()
                if self._context is not None:
                    self._context.try_shutdown()
                self._cleanup_complete = self._executor_stopped
                self._record('closed', **self.stats())
            except BaseException as error:
                self._cleanup_error = repr(error)
                self._record('cleanup_failure', error=repr(error))
            finally:
                with self._log_lock:
                    self._log.close()
        if not already_closed:
            self._close_thread = threading.Thread(target=cleanup, name='activebench-ros-close', daemon=True)
            self._close_thread.start()
        closer = self._close_thread
        if closer is not None:
            closer.join(timeout=max(0., deadline - time.monotonic()))
        if closer is None or closer.is_alive() or not self._cleanup_complete or self._cleanup_error is not None:
            self._cleanup_error = self._cleanup_error or 'ROS cleanup not proven before original deadline'
            self._record('cleanup_incomplete', deadline_monotonic_s=deadline)
            raise RosWireTimeout(self._cleanup_error)
