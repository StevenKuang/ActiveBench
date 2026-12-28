"""Opt-in standard ROS sensor payloads with receiver-owned file adaptation.

The wire carries identity/schema descriptors, never duplicate sensor values or
sender file paths. The receiver consumes Image/CameraInfo/PoseStamped/Imu DDS
messages and creates its own bounded, per-run compatibility files. Cache files
remain valid until episode cleanup because original methods may retain paths.
An optional same-host canonical store shares verified source file blocks only
after the full DDS Image has arrived and its received pixels match exactly.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import threading
import time
import uuid

import numpy as np

POLICY = 'ros_sensor_payloads_v1'
MARKER = '__ros_sensor_payload_v1__'


def _canonical_basename(kind, value):
    prefix, suffix = ('frame_', '.png') if kind == 'rgb' else ('depth_', '.npy')
    return (isinstance(value, str)
            and re.fullmatch(prefix + r'[0-9]+' + re.escape(suffix), value) is not None)


class SensorPayloadError(RuntimeError):
    pass


class SensorPayloadDeadline(SensorPayloadError):
    """A bounded wait reached its supplied deadline, not a corruption verdict."""


def _stamp(header, seconds, *, exact=False):
    if not math.isfinite(seconds) or seconds < 0:
        raise SensorPayloadError('sensor timestamp must be finite and nonnegative')
    ticks = round(seconds * 1_000_000_000)
    error = abs(ticks / 1_000_000_000 - seconds)
    if exact and error > 1e-12:
        raise SensorPayloadError('sensor timestamp cannot be represented as ROS nanoseconds')
    header.stamp.sec, header.stamp.nanosec = divmod(ticks, 1_000_000_000)
    return error


def _seconds(header):
    return header.stamp.sec + header.stamp.nanosec / 1_000_000_000


def _quaternion(yaw, pitch):
    # R_y(yaw) R_x(pitch), matching common.transforms.yaw_pitch_to_rotation.
    cy, sy, cp, sp = math.cos(yaw/2), math.sin(yaw/2), math.cos(pitch/2), math.sin(pitch/2)
    return [cy*sp, sy*cp, -sy*sp, cy*cp]


def _angles(quaternion):
    x, y, z, w = quaternion
    if not np.isfinite(quaternion).all() or not math.isclose(sum(v*v for v in quaternion), 1., abs_tol=1e-10):
        raise SensorPayloadError('pose quaternion is not finite and unit length')
    # Matrix elements unaffected by pitch branch/gimbal lock: yaw from first
    # column, pitch from second/third rows of the full rotation matrix.
    return math.atan2(2*(w*y-x*z), 1-2*(y*y+z*z)), math.atan2(2*(w*x-y*z), 1-2*(x*x+z*z))


def _payload(kind, message):
    """Canonical semantic bytes for integrity and aggregate queue accounting."""
    stamp = [message.header.stamp.sec, message.header.stamp.nanosec]
    if kind in ('rgb', 'depth'):
        meta = [stamp, message.height, message.width, message.encoding,
                message.is_bigendian, message.step]
        return json.dumps(meta, separators=(',', ':')).encode() + b'\0' + bytes(message.data)
    if kind == 'intrinsics':
        value = [stamp, message.width, message.height, list(message.k), list(message.p),
                 list(message.r), message.distortion_model, list(message.d)]
    elif kind == 'pose':
        p, q = message.pose.position, message.pose.orientation
        value = [stamp, p.x, p.y, p.z, q.x, q.y, q.z, q.w]
    elif kind == 'imu':
        g, a = message.angular_velocity, message.linear_acceleration
        value = [stamp, g.x, g.y, g.z, a.x, a.y, a.z]
    else:
        raise SensorPayloadError('unknown standard sensor kind')
    return json.dumps(value, allow_nan=False, separators=(',', ':')).encode()


class RosSensorCodec:
    def __init__(self, node, namespace, role, *, max_bytes, max_messages, cache_dir,
                 setup_deadline_monotonic_s=None, max_cache_bytes=64*2**30, max_cache_files=65536,
                 reuse_delivered=None, canonical_sensor_dir=None):
        if role not in ('host', 'worker') or min(max_bytes, max_messages) <= 0:
            raise ValueError('valid role and positive bounds required')
        from sensor_msgs.msg import Image, CameraInfo, Imu
        from geometry_msgs.msg import PoseStamped
        from std_msgs.msg import String
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
        self.types = dict(rgb=Image, depth=Image, intrinsics=CameraInfo, pose=PoseStamped, imu=Imu)
        self.node, self.role = node, role
        self.max_bytes, self.max_messages = max_bytes, max_messages
        self.cache_dir = Path(cache_dir)
        if self.cache_dir.exists() and any(self.cache_dir.iterdir()):
            raise SensorPayloadError('sensor cache must be a new or empty per-run directory')
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.canonical_sensor_dir = (None if canonical_sensor_dir is None else
            Path(canonical_sensor_dir).absolute())
        self.max_cache_bytes = max_cache_bytes
        self.max_cache_files = max_cache_files
        self.setup_deadline = setup_deadline_monotonic_s
        self.reuse_delivered = (os.environ.get('ACTIVEBENCH_ROS_SENSOR_REUSE') == '1'
                                if reuse_delivered is None else bool(reuse_delivered))
        self.batch_has_sensors = False
        self.last_decoded_batch = None
        self.delivered_sources = {}
        self.materialized = {}
        self._pending_arrival = {}
        self.outgoing = []
        self.awaiting_ack = None
        self.acknowledged = False
        self.expired_ack_ids = set()
        self.discarded_assets = {}
        self._incoming_censor_batches = {}
        self._incoming_censor_bytes = 0
        self._peak_incoming_censor_batches = 0
        self._peak_incoming_censor_bytes = 0
        self.String = String
        self.cache_bytes = self.cache_files = 0
        self.pending = {}
        self.pending_bytes = 0
        self.condition = threading.Condition()
        self.error = None
        self.closed = False
        self.counts = dict(published=0, consumed=0, received=0, peak_pending_messages=0,
                           peak_pending_bytes=0, published_payload_bytes=0, consumed_payload_bytes=0,
                           consume_acknowledged=0, outgoing_peak_asset_bytes=0,
                           max_header_quantization_error_s=0., censored_outgoing_batches=0,
                           censored_incoming_batches=0, discarded_pending_assets=0,
                           discarded_late_assets=0, late_consumption_acks=0,
                           sender_reused_references=0, receiver_reused_references=0,
                           canonical_link_files=0, canonical_link_bytes=0, canonical_reuse_misses=0,
                           last_asset_arrival_monotonic_s=None, last_materialized_monotonic_s=None)
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=max_messages,
            reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        peer = 'worker' if role == 'host' else 'host'
        self.publishers, self.subscriptions = {}, []
        for kind, cls in self.types.items():
            self.publishers[kind] = node.create_publisher(cls, namespace+'/'+role+'/sensors/'+kind, qos)
            self.subscriptions.append(node.create_subscription(cls, namespace+'/'+peer+'/sensors/'+kind,
                lambda message, kind=kind: self._receive(kind, message), qos))
        self.ack_publisher = node.create_publisher(String, namespace+'/'+peer+'/sensors/consumed', qos)
        self.subscriptions.append(node.create_subscription(String, namespace+'/'+role+'/sensors/consumed',
            self._acknowledge, qos))

    def _acknowledge(self, message):
        with self.condition:
            if self.closed:
                return
            if message.data in self.expired_ack_ids:
                self.expired_ack_ids.remove(message.data)
                self.counts['late_consumption_acks'] += 1
                self.condition.notify_all()
                return
            if message.data != self.awaiting_ack or self.acknowledged:
                self.error = 'unexpected or duplicate typed sensor consumption ACK'
            else:
                self.acknowledged = True
                self.counts['consume_acknowledged'] += 1
            self.condition.notify_all()

    def _check(self):
        if self.error:
            raise SensorPayloadError(self.error)
        if self.closed:
            raise SensorPayloadError('sensor codec is closed')

    def _receive(self, kind, message):
        try:
            identity = message.header.frame_id
            if not isinstance(identity, str) or not identity.startswith('abs_') or len(identity) != 36:
                raise SensorPayloadError('invalid standard sensor identity')
            payload = _payload(kind, message)
            with self.condition:
                self._check()
                if identity in self.discarded_assets:
                    expected = self.discarded_assets[identity]
                    if (kind, len(payload), hashlib.sha256(payload).hexdigest()) != expected[:3]:
                        raise SensorPayloadError('late censored sensor payload integrity mismatch')
                    self.counts['discarded_late_assets'] += 1
                    return
                if identity in self.pending:
                    raise SensorPayloadError('duplicate standard sensor identity')
                if self.reuse_delivered and identity in self.materialized:
                    raise SensorPayloadError('duplicate DDS publication of delivered sensor identity')
                if len(self.pending) >= self.max_messages or self.pending_bytes + len(payload) > self.max_bytes:
                    raise SensorPayloadError('standard sensor admission exceeds aggregate bound')
                self.pending[identity] = (kind, message, len(payload), hashlib.sha256(payload).hexdigest())
                arrival = time.monotonic()
                self._pending_arrival[identity] = arrival
                self.counts['last_asset_arrival_monotonic_s'] = arrival
                self.pending_bytes += len(payload)
                self.counts['received'] += 1
                self.counts['peak_pending_messages'] = max(self.counts['peak_pending_messages'], len(self.pending))
                self.counts['peak_pending_bytes'] = max(self.counts['peak_pending_bytes'], self.pending_bytes)
                self.condition.notify_all()
        except Exception as error:
            with self.condition:
                self.error = str(error)
                self.condition.notify_all()

    def _message(self, kind, value, when):
        message = self.types[kind]()
        error = _stamp(message.header, when)
        self.counts['max_header_quantization_error_s'] = max(self.counts['max_header_quantization_error_s'], error)
        schema = {}
        if kind in ('rgb', 'depth'):
            from PIL import Image
            if kind == 'rgb':
                with Image.open(value) as source:
                    if source.width * source.height * 3 > self.max_bytes:
                        raise SensorPayloadError('RGB exceeds pixel byte bound')
                    array = np.asarray(source.convert('RGB'))
                message.encoding = 'rgb8'
            else:
                if isinstance(value, list):
                    source = np.asarray(value)
                    array = np.asarray(value, dtype='<f4')
                    if source.shape != array.shape or not np.array_equal(source, array, equal_nan=True):
                        raise SensorPayloadError('inline depth must be exactly representable as float32')
                    schema['inline_depth_list'] = True
                else:
                    array = np.load(value, allow_pickle=False, mmap_mode='r')
                if array.ndim != 2 or array.dtype.kind != 'f' or array.dtype.itemsize != 4 or array.size * 4 > self.max_bytes:
                    raise SensorPayloadError('depth must be bounded HxW float32 for lossless 32FC1')
                array = np.asarray(array, dtype='<f4')
                message.encoding = '32FC1'
            message.height, message.width = array.shape[:2]
            message.is_bigendian = 0
            message.step = message.width * (3 if kind == 'rgb' else 4)
            message.data = array.tobytes(order='C')
            if (self.canonical_sensor_dir is not None and isinstance(value, str)
                    and Path(value).absolute().parent == self.canonical_sensor_dir
                    and _canonical_basename(kind, Path(value).name)):
                # A basename is a non-authoritative storage hint, never an input
                # path: receivers still require the complete typed DDS payload.
                schema['canonical_basename'] = Path(value).name
        elif kind == 'intrinsics':
            if set(value) != {'width', 'height', 'fx', 'fy', 'cx', 'cy'}:
                raise SensorPayloadError('CameraInfo requires the exact calibrated intrinsic schema')
            message.width, message.height = int(value['width']), int(value['height'])
            fx, fy, cx, cy = (float(value[key]) for key in ('fx', 'fy', 'cx', 'cy'))
            message.k = [fx, 0., cx, 0., fy, cy, 0., 0., 1.]
            message.p = [fx, 0., cx, 0., 0., fy, cy, 0., 0., 0., 1., 0.]
            message.r = [1., 0., 0., 0., 1., 0., 0., 0., 1.]
            message.distortion_model = 'plumb_bob'
            message.d = [0., 0., 0., 0., 0.]
        elif kind == 'pose':
            if not isinstance(value, list) or len(value) != 5 or not np.isfinite(value).all():
                raise SensorPayloadError('pose must match the original five-value CameraPose schema')
            p, q = message.pose.position, message.pose.orientation
            p.x, p.y, p.z = map(float, value[:3])
            quat = _quaternion(value[3], value[4])
            q.x, q.y, q.z, q.w = quat
            base = _angles(quat)
            schema['angle_turns'] = [round((value[index+3]-base[index])/(2*math.pi)) for index in range(2)]
        elif kind == 'imu':
            if len(value) != 7 or not np.isfinite(value).all():
                raise SensorPayloadError('IMU sample must be finite t,gxyz,axyz')
            _stamp(message.header, float(value[0]), exact=True)
            g, a = message.angular_velocity, message.linear_acceleration
            g.x, g.y, g.z, a.x, a.y, a.z = map(float, value[1:])
            message.orientation_covariance[0] = -1.  # Orientation is not measured.
        # Exact clock provenance supplements ROS's quantized Header stamp. It
        # cannot replace any pixel, pose, calibration or inertial measurement.
        schema['measurement_time_s'] = float(value[0]) if kind == 'imu' else float(when)
        message.header.frame_id = 'abs_' + uuid.uuid4().hex
        payload = _payload(kind, message)
        return message, {MARKER: POLICY, 'id': message.header.frame_id, 'kind': kind,
                         'size': len(payload), 'sha256': hashlib.sha256(payload).hexdigest(), 'schema': schema}

    def _walk(self, value, convert):
        if not isinstance(value, (dict, list)):
            return value
        if isinstance(value, list):
            return [self._walk(item, convert) for item in value]
        result = dict(value)
        # Only sensor observations and explicit calibration catalog entries;
        # action targets/request anchors/planning priors remain untouched.
        observation = ('rgb_path' in value and 'time' in value and 'pose' in value
                       or 'depth_path' in value and 'time_s' in value)
        if observation:
            when = float(value.get('time', value.get('time_s')))
            for key, kind in (('rgb_path', 'rgb'), ('depth_path', 'depth'), ('pose', 'pose'), ('intrinsics', 'intrinsics')):
                if value.get(key) is not None:
                    origin = next((value.get(name) for name in ('rgb_path', 'depth_path')
                                   if isinstance(value.get(name), str)), 'observation')
                    result[key] = convert(kind, value[key], when, origin)
            if value.get('imu_samples') is not None:
                calibration_origin = hashlib.sha256(json.dumps(value.get('imu_calibration'),
                    sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()
                result['imu_samples'] = [convert('imu', sample, when, 'calibrated_imu:'+calibration_origin)
                                         for sample in value['imu_samples']]
        for key, item in value.items():
            if key == 'factory_option_sources':
                # Initialize provenance maps option names to source labels;
                # those names do not identify sensor values in this mapping.
                result[key] = item
            elif key == 'camera_intrinsics' and item is not None:
                # A calibration document is identified by its content, as calibrated IMU samples are above.
                # A method's declared intrinsics (initialize options) and the platform's catalog are different
                # documents; they coincide bit for bit only on some hosts (numpy's tan differs by one ulp across
                # CPUs), so a shared label made delivery reuse refuse the catalog as a changed source.
                catalog_origin = hashlib.sha256(json.dumps(item, sort_keys=True, allow_nan=False,
                    separators=(',', ':')).encode()).hexdigest()
                result[key] = convert('intrinsics', item, 0., 'calibration_catalog:' + catalog_origin)
            elif key not in ('rgb_path', 'depth_path', 'pose', 'intrinsics', 'imu_samples') or not observation:
                result[key] = self._walk(item, convert)
        if 'rgb_ref' in result and isinstance(result.get('observation'), dict):
            result['rgb_ref'] = result['observation'].get('rgb_path') or ''
        if result.get('imu_ref') and isinstance(result.get('observation'), dict):
            result['imu_ref'] = POLICY
        return result

    def encode(self, data):
        self._check()
        self.batch_has_sensors = False
        if self.outgoing:
            raise SensorPayloadError('previous typed sensor batch has not been flushed')
        original = json.loads(data)
        bundle = []
        def convert(kind, value, when, origin=None):
            self.batch_has_sensors = True
            message, descriptor = self._message(kind, value, when)
            if descriptor['size'] > self.max_bytes:
                raise SensorPayloadError('individual sensor asset exceeds byte bound')
            # No retained pixels: only immutable source specifications already
            # bounded by the metadata input frame. Reload and verify on flush.
            exposure = float(value[0]) if kind == 'imu' else when
            if kind in ('rgb', 'depth') and isinstance(value, str):
                origin = str(Path(value).absolute())
            key = (kind, float(exposure).hex(), origin)
            if self.reuse_delivered and key in self.delivered_sources:
                prior = self.delivered_sources[key]
                if (prior['size'], prior['sha256'], prior['schema']) != (descriptor['size'], descriptor['sha256'], descriptor['schema']):
                    raise SensorPayloadError('previously delivered sensor source changed at the same exposure')
                self.counts['sender_reused_references'] += 1
                return dict(prior)
            if self.reuse_delivered and len(self.delivered_sources) + len(bundle) >= self.max_cache_files:
                raise SensorPayloadError('delivered sensor descriptor catalog bound exceeded')
            bundle.append((kind, value, when, descriptor, key))
            return descriptor
        result = self._walk(original, convert)
        def query_values(item):
            if isinstance(item, list):
                return [query_values(value) for value in item]
            if not isinstance(item, dict):
                return item
            result = {key: query_values(value) for key, value in item.items()}
            if isinstance(item.get('depth'), list):
                result['depth'] = convert('depth', item['depth'], float(item.get('time_s', 0.)))
            if 'central_depth_min' in item:
                if not isinstance(item.get('frames'), list) or len(item['frames']) != 1:
                    raise SensorPayloadError('collision depth reduction requires exactly one typed frame')
                result['central_depth_min'] = {'__ros_depth_reduction_v1__': 'central_abs_min_2x2'}
            return result
        if original.get('op') == 'query_reply' and isinstance(result.get('result'), dict):
            result['result'] = query_values(result['result'])
        if not self.batch_has_sensors:
            return data
        encoded = (json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n').encode()
        if len(encoded) > self.max_bytes:
            raise SensorPayloadError('sensor descriptor frame exceeds byte bound')
        self.outgoing = bundle
        return encoded

    def flush_outgoing(self, deadline_monotonic_s=None):
        """After metadata admission ACK, stream one asset per consumption ACK.

        Call outside wire's condition, from its sole writer. The receiver's
        receive owner concurrently decodes/materializes assets. DDS callbacks
        only admit messages/ACKs and never wait for file I/O or another callback.
        """
        deadline = deadline_monotonic_s
        if deadline is None:
            deadline = self.setup_deadline if self.setup_deadline is not None else time.monotonic()+5.
        if not math.isfinite(deadline):
            raise ValueError('finite sensor flush deadline required')
        try:
            for kind, value, when, descriptor, key in self.outgoing:
                while (self.publishers[kind].get_subscription_count() < 1
                       or self.ack_publisher.get_subscription_count() != 1):
                    self._check()
                    if time.monotonic() >= deadline:
                        raise SensorPayloadDeadline('standard sensor discovery deadline exceeded')
                    time.sleep(.01)
                message, actual = self._message(kind, value, when)
                if actual['size'] != descriptor['size'] or actual['sha256'] != descriptor['sha256']:
                    raise SensorPayloadError('sensor source changed between metadata freeze and publication')
                message.header.frame_id = descriptor['id']
                with self.condition:
                    self._check()
                    if time.monotonic() >= deadline:
                        raise SensorPayloadDeadline('standard sensor flush deadline exceeded')
                    self.awaiting_ack = descriptor['id']
                    self.acknowledged = False
                self.publishers[kind].publish(message)
                self.counts['published'] += 1
                self.counts['published_payload_bytes'] += descriptor['size']
                self.counts['outgoing_peak_asset_bytes'] = max(self.counts['outgoing_peak_asset_bytes'], descriptor['size'])
                with self.condition:
                    while not self.acknowledged:
                        self._check()
                        remaining = deadline-time.monotonic()
                        if remaining <= 0:
                            raise SensorPayloadDeadline('standard sensor consumption ACK deadline exceeded')
                        self.condition.wait(min(.05, remaining))
                    self.awaiting_ack = None
                    if self.reuse_delivered:
                        self.delivered_sources[key] = dict(descriptor)
        except SensorPayloadDeadline:
            self.censor_outgoing()
            raise
        finally:
            self.outgoing = []

    def censor_outgoing(self):
        """Discard staged sources; allow only an exact in-flight late ACK.

        Call from the sole send owner after a deadline. This does not turn
        corruption into cancellation and does not acknowledge unseen assets.
        """
        with self.condition:
            if self.outgoing:
                self.counts['censored_outgoing_batches'] += 1
            if self.awaiting_ack is not None and not self.acknowledged:
                if len(self.expired_ack_ids) >= self.max_messages:
                    raise SensorPayloadError('late sensor ACK tombstone bound exceeded')
                self.expired_ack_ids.add(self.awaiting_ack)
            self.awaiting_ack = None
            self.acknowledged = False
            self.outgoing = []
            self.condition.notify_all()

    def censor_incoming(self, data):
        """Retain bounded exact batch/asset identities without materialization ACKs.

        Distinct original metadata frames share the existing message/byte bounds.
        Validate the entire batch, including existing bindings and pending payloads,
        before committing any tombstone or removing a pending transport asset.
        """
        if len(data) > self.max_bytes:
            raise SensorPayloadError('censored sensor metadata exceeds byte bound')
        descriptors = {}
        def visit(item):
            if isinstance(item, dict):
                if MARKER in item:
                    identity = item.get('id')
                    digest = item.get('sha256')
                    schema = item.get('schema')
                    kind = item.get('kind')
                    if (set(item) != {MARKER, 'id', 'kind', 'size', 'sha256', 'schema'}
                            or item.get(MARKER) != POLICY
                            or not isinstance(identity, str) or len(identity) != 36
                            or not identity.startswith('abs_')
                            or any(c not in '0123456789abcdef' for c in identity[4:])
                            or kind not in ('rgb', 'depth', 'intrinsics', 'pose', 'imu')
                            or type(item.get('size')) is not int or not 0 < item['size'] <= self.max_bytes
                            or not isinstance(digest, str) or len(digest) != 64
                            or any(c not in '0123456789abcdef' for c in digest)
                            or not isinstance(schema, dict)):
                        raise SensorPayloadError('invalid censored sensor descriptor')
                    measurement = schema.get('measurement_time_s')
                    allowed = {'measurement_time_s'}
                    if kind in ('rgb', 'depth'):
                        allowed.add('canonical_basename')
                    if kind == 'depth':
                        allowed.add('inline_depth_list')
                    if kind == 'pose':
                        allowed.add('angle_turns')
                    if (set(schema) - allowed or type(measurement) not in (int, float)
                            or not math.isfinite(measurement) or measurement < 0
                            or ('inline_depth_list' in schema and schema['inline_depth_list'] is not True)
                            or ('canonical_basename' in schema
                                and not _canonical_basename(kind, schema['canonical_basename']))
                            or (kind == 'pose' and (not isinstance(schema.get('angle_turns'), list)
                                or len(schema['angle_turns']) != 2
                                or any(type(v) is not int for v in schema['angle_turns'])))):
                        raise SensorPayloadError('invalid censored sensor schema')
                    expected = (kind, item['size'], digest,
                                json.dumps(schema, sort_keys=True, separators=(',', ':'), allow_nan=False))
                    if identity in descriptors and descriptors[identity] != expected:
                        raise SensorPayloadError('conflicting censored sensor identities')
                    descriptors[identity] = expected
                else:
                    for value in item.values():
                        visit(value)
            elif isinstance(item, list):
                for value in item:
                    visit(value)
        visit(json.loads(data))
        key = hashlib.sha256(data).hexdigest()
        with self.condition:
            self._check()
            if key in self._incoming_censor_batches:
                return
            if (len(self._incoming_censor_batches) >= self.max_messages
                    or self._incoming_censor_bytes + len(data) > self.max_bytes):
                raise SensorPayloadError('censored sensor batch aggregate bound exceeded')
            for identity, expected in descriptors.items():
                if identity in self.discarded_assets and self.discarded_assets[identity] != expected:
                    raise SensorPayloadError('conflicting censored sensor identities')
                if identity in self.materialized:
                    prior = self.materialized[identity][0]
                    binding = (prior['kind'], prior['size'], prior['sha256'],
                               json.dumps(prior['schema'], sort_keys=True, separators=(',', ':'), allow_nan=False))
                    if binding != expected:
                        raise SensorPayloadError('conflicting materialized censored sensor identity')
                if identity in self.pending:
                    kind, _, size, digest = self.pending[identity]
                    if (kind, size, digest) != expected[:3]:
                        raise SensorPayloadError('censored pending sensor payload integrity mismatch')
            for identity in descriptors:
                item = self.pending.pop(identity, None)
                if item is not None:
                    self.pending_bytes -= item[2]
                    self._pending_arrival.pop(identity, None)
                    self.counts['discarded_pending_assets'] += 1
            self.discarded_assets.update(descriptors)
            self._incoming_censor_batches[key] = len(data)
            self._incoming_censor_bytes += len(data)
            self._peak_incoming_censor_batches = max(self._peak_incoming_censor_batches,
                                                     len(self._incoming_censor_batches))
            self._peak_incoming_censor_bytes = max(self._peak_incoming_censor_bytes,
                                                  self._incoming_censor_bytes)
            self.counts['censored_incoming_batches'] += 1
            self.condition.notify_all()

    def _take(self, descriptor, kind, deadline):
        if not isinstance(descriptor, dict) or set(descriptor) != {MARKER, 'id', 'kind', 'size', 'sha256', 'schema'}:
            raise SensorPayloadError('expected typed sensor descriptor; shared path fallback forbidden')
        if descriptor[MARKER] != POLICY or descriptor['kind'] != kind:
            raise SensorPayloadError('standard sensor kind/policy mismatch')
        identity = descriptor['id']
        with self.condition:
            while identity not in self.pending:
                self._check()
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise SensorPayloadDeadline('standard sensor receive deadline exceeded')
                self.condition.wait(min(.05, remaining))
            self._check()
            actual_kind, message, size, digest = self.pending.pop(identity)
            self.pending_bytes -= size
        if actual_kind != kind or size != descriptor['size'] or digest != descriptor['sha256']:
            raise SensorPayloadError('standard sensor payload integrity mismatch')
        if time.monotonic() >= deadline:
            raise SensorPayloadDeadline('standard sensor receive deadline exceeded')
        self.counts['consumed'] += 1
        self.counts['consumed_payload_bytes'] += size
        return message

    def _link_canonical(self, kind, basename, array, target):
        """Share a local file only when its pixels equal the received DDS data."""
        root = self.canonical_sensor_dir
        temporary = target.with_name('.canonical-' + uuid.uuid4().hex)
        try:
            if (root is None or root.is_symlink() or not root.is_dir()
                    or root.resolve() != root):
                return None
            source = root / basename
            if not stat.S_ISREG(source.lstat().st_mode):
                return None
            descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(descriptor, 'rb') as handle:
                before = os.fstat(handle.fileno())
                identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)
                if (not stat.S_ISREG(before.st_mode)
                        or before.st_dev != self.cache_dir.stat().st_dev
                        or before.st_size > self.max_bytes + 4096
                        or self.cache_bytes + before.st_size > self.max_cache_bytes):
                    return None
                if kind == 'rgb':
                    from PIL import Image
                    with Image.open(handle) as image:
                        if image.mode != 'RGB' or image.size != (array.shape[1], array.shape[0]):
                            return None
                        previous = np.asarray(image)
                else:
                    previous = np.load(handle, allow_pickle=False)
                if (previous.dtype != array.dtype or previous.shape != array.shape
                        or previous.tobytes() != array.tobytes()
                        or identity(os.fstat(handle.fileno())) != identity(before)):
                    return None
            os.link(source, temporary, follow_symlinks=False)
            linked, current = temporary.lstat(), source.lstat()
            if (not stat.S_ISREG(linked.st_mode) or not stat.S_ISREG(current.st_mode)
                    or identity(linked) != identity(before) or identity(current) != identity(before)):
                return None
            temporary.rename(target)
            return before.st_size
        except (OSError, ValueError, EOFError):
            # Missing, changed, foreign-filesystem or incompatible source files
            # cannot provide sensor values. Materialize the received data below.
            return None
        finally:
            temporary.unlink(missing_ok=True)

    def _value(self, kind, message, schema):
        if kind in ('rgb', 'depth'):
            expected = 'rgb8' if kind == 'rgb' else '32FC1'
            step = message.width * (3 if kind == 'rgb' else 4)
            if message.encoding != expected or message.is_bigendian != 0 or message.step != step or len(message.data) != step * message.height:
                raise SensorPayloadError('invalid packed standard Image layout')
            dtype = np.uint8 if kind == 'rgb' else np.dtype('<f4')
            shape = (message.height, message.width, 3) if kind == 'rgb' else (message.height, message.width)
            array = np.frombuffer(bytes(message.data), dtype=dtype).reshape(shape)
            basename = schema.get('canonical_basename')
            if basename is not None and not _canonical_basename(kind, basename):
                raise SensorPayloadError('invalid canonical sensor basename hint')
            if schema.get('inline_depth_list'):
                return array.tolist()
            # Timestamp/transport IDs differ when the same observation is sent
            # again for planning. Stable content paths preserve worker equality
            # checks without consulting the sender's path or file system.
            identity = hashlib.sha256(kind.encode()+repr(shape).encode()+array.tobytes()).hexdigest()
            target = self.cache_dir / (identity + ('.png' if kind == 'rgb' else '.npy'))
            if target.exists():
                if kind == 'rgb':
                    from PIL import Image
                    with Image.open(target) as source:
                        previous = np.asarray(source)
                else:
                    previous = np.load(target, allow_pickle=False)
                if previous.dtype != array.dtype or previous.shape != array.shape or previous.tobytes() != array.tobytes():
                    raise SensorPayloadError('receiver content cache integrity mismatch')
                return str(target.absolute())
            temporary = target.with_suffix('.tmp')
            if self.cache_files >= self.max_cache_files or self.cache_bytes + array.nbytes + 4096 > self.max_cache_bytes:
                raise SensorPayloadError('receiver per-run sensor cache byte budget exhausted')
            if basename is not None and self.canonical_sensor_dir is not None:
                size = self._link_canonical(kind, basename, array, target)
                if size is not None:
                    self.cache_bytes += size
                    self.cache_files += 1
                    self.counts['canonical_link_files'] += 1
                    self.counts['canonical_link_bytes'] += size
                    return str(target.absolute())
                self.counts['canonical_reuse_misses'] += 1
            try:
                with temporary.open('xb') as handle:
                    if kind == 'rgb':
                        from PIL import Image
                        Image.fromarray(array).save(handle, format='PNG')
                    else:
                        np.save(handle, array, allow_pickle=False)
                size = temporary.stat().st_size
                if self.cache_bytes + size > self.max_cache_bytes:
                    raise SensorPayloadError('receiver sensor cache byte budget exhausted')
                temporary.rename(target)
                self.cache_bytes += size
                self.cache_files += 1
            finally:
                temporary.unlink(missing_ok=True)
            return str(target.absolute())
        if kind == 'intrinsics':
            if (list(message.r) != [1., 0., 0., 0., 1., 0., 0., 0., 1.]
                    or message.distortion_model != 'plumb_bob'
                    or list(message.d) != [0., 0., 0., 0., 0.]):
                raise SensorPayloadError('CameraInfo must retain the calibrated ideal pinhole model')
            return dict(width=message.width, height=message.height, fx=message.k[0], fy=message.k[4],
                        cx=message.k[2], cy=message.k[5])
        if kind == 'pose':
            p, q = message.pose.position, message.pose.orientation
            yaw, pitch = _angles([q.x, q.y, q.z, q.w])
            turns = schema.get('angle_turns')
            if not isinstance(turns, list) or len(turns) != 2 or any(type(item) is not int for item in turns):
                raise SensorPayloadError('invalid pose schema winding')
            return [p.x, p.y, p.z, yaw+turns[0]*2*math.pi, pitch+turns[1]*2*math.pi]
        g, a = message.angular_velocity, message.linear_acceleration
        return [_seconds(message.header), g.x, g.y, g.z, a.x, a.y, a.z]

    def decode(self, data, deadline_monotonic_s=None):
        self._check()
        deadline = time.monotonic()+5. if deadline_monotonic_s is None else deadline_monotonic_s
        batch = dict(decode_started_monotonic_s=time.monotonic(), new_assets=0, reused_references=0,
                     asset_arrival_min_monotonic_s=None, asset_arrival_max_monotonic_s=None)
        self.last_decoded_batch = batch
        def convert(kind, descriptor, when, origin=None):
            if not isinstance(descriptor, dict) or not isinstance(descriptor.get('schema'), dict):
                raise SensorPayloadError('expected typed sensor descriptor; shared path fallback forbidden')
            measurement = descriptor['schema'].get('measurement_time_s')
            if (isinstance(measurement, bool) or not isinstance(measurement, (int, float))
                    or not math.isfinite(measurement) or measurement < 0
                    or (measurement > when if kind == 'imu' else measurement != when)):
                raise SensorPayloadError('sensor descriptor measurement time does not match observation provenance')
            if self.reuse_delivered and isinstance(descriptor, dict) and descriptor.get('id') in self.materialized:
                prior, value, file_digest, prior_measurement = self.materialized[descriptor['id']]
                if prior != descriptor or prior.get('kind') != kind:
                    raise SensorPayloadError('reused sensor descriptor identity/integrity mismatch')
                if measurement != prior_measurement:
                    raise SensorPayloadError('reused sensor measurement time changed')
                if time.monotonic() >= deadline:
                    raise SensorPayloadDeadline('reused sensor reference exceeded batch deadline')
                if file_digest is not None and self._file_digest(value) != file_digest:
                    raise SensorPayloadError('reused receiver sensor cache integrity mismatch')
                self.counts['receiver_reused_references'] += 1
                batch['reused_references'] += 1
                return json.loads(json.dumps(value))
            message = self._take(descriptor, kind, deadline)
            if message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec != round(measurement*1_000_000_000):
                raise SensorPayloadError('standard sensor Header time does not match descriptor provenance')
            arrival = self._pending_arrival.get(descriptor['id'])
            batch['new_assets'] += 1
            if arrival is not None:
                low, high = batch['asset_arrival_min_monotonic_s'], batch['asset_arrival_max_monotonic_s']
                batch['asset_arrival_min_monotonic_s'] = arrival if low is None else min(low, arrival)
                batch['asset_arrival_max_monotonic_s'] = arrival if high is None else max(high, arrival)
            value = self._value(kind, message, descriptor['schema'])
            if time.monotonic() >= deadline:
                raise SensorPayloadDeadline('standard sensor materialization deadline exceeded')
            if self.reuse_delivered:
                if len(self.materialized) >= self.max_cache_files:
                    raise SensorPayloadError('materialized sensor descriptor catalog bound exceeded')
                digest = self._file_digest(value) if kind in ('rgb', 'depth') and isinstance(value, str) else None
                self.materialized[descriptor['id']] = (json.loads(json.dumps(descriptor)),
                    json.loads(json.dumps(value)), digest, measurement)
            self._pending_arrival.pop(descriptor['id'], None)
            self.counts['last_materialized_monotonic_s'] = time.monotonic()
            self.ack_publisher.publish(self.String(data=descriptor['id']))
            return value
        original = json.loads(data)
        # Every observation in an opted-in wire must carry descriptors for all
        # nonwithheld inputs. Never accept original paths or numeric copies.
        try:
            result = self._walk(original, convert)
        except SensorPayloadDeadline:
            self.censor_incoming(data)
            raise
        def query_values(item):
            if isinstance(item, list):
                return [query_values(value) for value in item]
            if not isinstance(item, dict):
                return item
            result = {key: query_values(value) for key, value in item.items()}
            if 'depth' in item:
                descriptor = item['depth']
                if not isinstance(descriptor, dict) or descriptor.get(MARKER) != POLICY:
                    raise SensorPayloadError('numeric or malformed query depth fallback forbidden')
                result['depth'] = convert('depth', descriptor, float(item.get('time_s', 0.)))
            if 'central_depth_min' in item:
                if item['central_depth_min'] != {'__ros_depth_reduction_v1__': 'central_abs_min_2x2'}:
                    raise SensorPayloadError('inline collision depth fallback forbidden')
                if not isinstance(result.get('frames'), list) or len(result['frames']) != 1:
                    raise SensorPayloadError('collision depth reduction requires exactly one received frame')
                depth = np.load(result['frames'][0]['depth_path'], allow_pickle=False)
                h, w = depth.shape
                if min(h, w) < 2:
                    raise SensorPayloadError('collision depth image is too small')
                result['central_depth_min'] = float(np.abs(depth[h//2-1:h//2+1, w//2-1:w//2+1]).min())
            return result
        if original.get('op') == 'query_reply' and isinstance(result.get('result'), dict):
            try:
                result['result'] = query_values(result['result'])
            except SensorPayloadDeadline:
                self.censor_incoming(data)
                raise
        encoded = (json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n').encode()
        batch['materialized_monotonic_s'] = time.monotonic()
        if (batch['new_assets'] or batch['reused_references'] or original.get('op') == 'sensor_cache') and batch['materialized_monotonic_s'] >= deadline:
            self.censor_incoming(data)
            raise SensorPayloadDeadline('complete sensor batch exceeded materialization deadline')
        batch['completed'] = True
        return encoded

    @staticmethod
    def _file_digest(path):
        digest = hashlib.sha256()
        try:
            with Path(path).open('rb') as source:
                for block in iter(lambda: source.read(65536), b''):
                    digest.update(block)
        except OSError as error:
            raise SensorPayloadError('receiver materialized sensor file unavailable') from error
        return digest.hexdigest()

    def stats(self):
        with self.condition:
            return dict(policy=POLICY, **self.counts, pending_messages=len(self.pending),
                pending_bytes=self.pending_bytes, cache_bytes=self.cache_bytes,
                cache_files=self.cache_files, cache_budget_bytes=self.max_cache_bytes,
                cache_budget_files=self.max_cache_files, receiver_materialized=True,
                stream_mode='one_asset_per_receiver_materialization_ack',
                header_time_policy='nearest_nanosecond_camera_exact_grid_imu',
                camera_header_quantization_bound_s=0.5e-9,
                header_clock='episode_monotonic_elapsed_seconds_not_ros_system_wall',
                camera_pose_convention='original_habitat_world_y_up_camera_pose_Ry_yaw_Rx_pitch',
                image_convention='original_optical_pixels_unrotated_rgb8_depth32FC1',
                imu_convention='original_calibrated_sensor_frame_metadata_unchanged',
                outgoing_assets=len(self.outgoing),
                reuse_delivered=self.reuse_delivered, batch_has_sensors=self.batch_has_sensors,
                sender_delivered_catalog_entries=len(self.delivered_sources),
                receiver_materialized_catalog_entries=len(self.materialized),
                canonical_storage_mode=('same_host_verified_hardlink_v1' if
                    self.canonical_sensor_dir is not None else 'receiver_materialized_v1'),
                canonical_sensor_dir=(None if self.canonical_sensor_dir is None else str(self.canonical_sensor_dir)),
                reused_outgoing_assets=self.counts['sender_reused_references'],
                last_decoded_batch=None if self.last_decoded_batch is None else dict(self.last_decoded_batch),
                expired_ack_tombstones=len(self.expired_ack_ids),
                discarded_asset_tombstones=len(self.discarded_assets),
                incoming_censor_batches=len(self._incoming_censor_batches),
                incoming_censor_bytes=self._incoming_censor_bytes,
                peak_incoming_censor_batches=self._peak_incoming_censor_batches,
                peak_incoming_censor_bytes=self._peak_incoming_censor_bytes,
                cache_lifetime='episode', error=self.error, closed=self.closed)

    def close(self):
        with self.condition:
            self.closed = True
            self.pending.clear()
            self._pending_arrival.clear()
            self.outgoing = []
            self.expired_ack_ids.clear()
            self.discarded_assets.clear()
            self._incoming_censor_batches.clear()
            self._incoming_censor_bytes = 0
            self.pending_bytes = 0
            self.condition.notify_all()
        # Node owns entity destruction. Retain compatibility files for methods
        # still finishing and for truthful per-run evidence; owner cleans run.
