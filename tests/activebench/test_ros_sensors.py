"""Real standard-message DDS consumption and independent receiver adaptation."""
import hashlib
import json
import math
from pathlib import Path
import threading
import time
import uuid
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.ros_sensors import (MARKER, POLICY, RosSensorCodec,
    SensorPayloadDeadline, SensorPayloadError, _angles, _quaternion)


@pytest.mark.parametrize('yaw,pitch', [(0., 0.), (1.3, -.7), (7.8, .5), (-9., -2.), (2., math.pi/2)])
def test_full_quaternion_preserves_original_camera_rotation(yaw, pitch):
    from activebench.common.transforms import yaw_pitch_to_rotation
    angles = _angles(_quaternion(yaw, pitch))
    np.testing.assert_allclose(yaw_pitch_to_rotation(*angles), yaw_pitch_to_rotation(yaw, pitch), atol=1e-14)


def test_walk_keeps_option_provenance_opaque_without_ros():
    codec = object.__new__(RosSensorCodec)
    camera = dict(width=4, height=3, fx=2., fy=2.5, cx=1.5, cy=1.)
    sources = {'camera_intrinsics': 'explicit_agent_option'}
    calls = []
    def convert(kind, value, when, origin):
        calls.append((kind, value, when, origin))
        return 'typed-calibration'
    result = codec._walk(dict(options={'camera_intrinsics': camera},
                              factory_option_sources=sources), convert)
    assert result['factory_option_sources'] == sources
    assert result['options']['camera_intrinsics'] == 'typed-calibration'
    digest = hashlib.sha256(json.dumps(camera, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    assert calls == [('intrinsics', camera, 0., 'calibration_catalog:' + digest)]


class _NoDds:
    def __getattr__(self, name):
        return lambda *args, **kwargs: _NoDds()


@pytest.mark.parametrize('platform_fx, reused', [(415.69219381653056, 1), (415.6921938165306, 0)])
def test_reuse_keeps_declared_and_platform_calibrations_apart(tmp_path, platform_fx, reused):
    """Seen in a container run: the method's declared intrinsics (workstation fx) went out with initialize; the
    platform's catalog there (fx one ulp apart) then shared their reuse key and was refused as a changed source."""
    pytest.importorskip('sensor_msgs.msg')
    codec = RosSensorCodec(_NoDds(), '/t', 'host', max_bytes=1 << 20, max_messages=8, cache_dir=tmp_path/'c',
                           reuse_delivered=True)
    camera = lambda fx: dict(width=640, height=480, fx=fx, fy=fx, cx=319.5, cy=239.5)
    def deliver():  # what flush() records once the consumption ACK arrived
        for _kind, _value, _when, descriptor, key in codec.outgoing:
            codec.delivered_sources[key] = dict(descriptor)
        codec.outgoing = []
    codec.encode(json.dumps(dict(options=dict(camera_intrinsics=camera(415.69219381653056)))))
    deliver()
    codec.encode(json.dumps(dict(calibrations={'calibrated-imu-v1': dict(camera_intrinsics=camera(platform_fx))})))
    assert codec.counts['sender_reused_references'] == reused and len(codec.outgoing) == 1 - reused
    deliver()
    rgb = tmp_path/'frame.png'
    from activebench.common.image import save_rgb_png
    save_rgb_png(rgb, np.zeros((2, 2, 3), np.uint8))
    observation = dict(rgb_path=str(rgb), time=0.5, pose=None, intrinsics=None)
    codec.encode(json.dumps(dict(observation=observation)))
    deliver()
    save_rgb_png(rgb, np.ones((2, 2, 3), np.uint8))  # a real source change at the same exposure is still refused
    with pytest.raises(SensorPayloadError, match='changed at the same exposure'):
        codec.encode(json.dumps(dict(observation=observation)))


def canonical_codec(tmp_path, root):
    codec = object.__new__(RosSensorCodec)
    codec.cache_dir = tmp_path/'cache'
    codec.cache_dir.mkdir()
    codec.canonical_sensor_dir = root
    codec.max_bytes = codec.max_cache_bytes = 1 << 20
    codec.max_cache_files = 100
    codec.cache_bytes = codec.cache_files = 0
    codec.counts = dict(canonical_link_files=0, canonical_link_bytes=0, canonical_reuse_misses=0)
    return codec


def image_message(kind, array):
    return SimpleNamespace(encoding='rgb8' if kind == 'rgb' else '32FC1', is_bigendian=0,
        width=array.shape[1], height=array.shape[0], step=array.shape[1]*(3 if kind == 'rgb' else 4),
        data=array.tobytes())


@pytest.mark.parametrize('kind', ['rgb', 'depth'])
def test_canonical_reuse_shares_received_pixel_identical_source_without_ros(tmp_path, kind):
    from activebench.common.image import save_rgb_png
    root = tmp_path/'stream'
    root.mkdir()
    codec = canonical_codec(tmp_path, root)
    if kind == 'rgb':
        array = np.arange(72, dtype=np.uint8).reshape(4, 6, 3)
        source = root/'frame_00000.png'
        save_rgb_png(source, array)
    else:
        array = np.arange(24, dtype='<f4').reshape(4, 6)
        source = root/'depth_00000.npy'
        np.save(source, array)
    target = Path(codec._value(kind, image_message(kind, array), {'canonical_basename': source.name}))
    assert target.stat().st_ino == source.stat().st_ino
    assert codec.counts['canonical_link_files'] == 1
    assert codec.counts['canonical_link_bytes'] == source.stat().st_size
    assert not codec.counts['canonical_reuse_misses']
    assert codec.cache_bytes == source.stat().st_size


def test_canonical_depth_compares_nan_payload_bits_without_ros(tmp_path):
    root = tmp_path/'stream'
    root.mkdir()
    codec = canonical_codec(tmp_path, root)
    received = np.array([[0x7fc00001]], dtype='<u4').view('<f4')
    different = np.array([[0x7fc00002]], dtype='<u4').view('<f4')
    source = root/'depth_00000.npy'
    np.save(source, different)
    target = Path(codec._value('depth', image_message('depth', received), {'canonical_basename': source.name}))
    assert target.stat().st_ino != source.stat().st_ino
    assert np.load(target).tobytes() == received.tobytes()
    assert codec.counts['canonical_reuse_misses'] == 1


@pytest.mark.parametrize('unsafe', ['file-symlink', 'directory-symlink', 'missing', 'different-pixels', 'fifo'])
def test_canonical_hint_cannot_supply_missing_or_different_dds_values_without_ros(tmp_path, unsafe):
    from PIL import Image
    root = tmp_path/'stream'
    root.mkdir()
    codec = canonical_codec(tmp_path, root)
    received = np.arange(72, dtype=np.uint8).reshape(4, 6, 3)
    source = root/'frame_00000.png'
    if unsafe == 'file-symlink':
        external = tmp_path/'external.png'
        Image.fromarray(received).save(external)
        source.symlink_to(external)
    elif unsafe == 'directory-symlink':
        root.rmdir()
        external = tmp_path/'external'
        external.mkdir()
        Image.fromarray(received).save(external/source.name)
        root.symlink_to(external, target_is_directory=True)
    elif unsafe == 'different-pixels':
        Image.fromarray(np.zeros_like(received)).save(source)
    elif unsafe == 'fifo':
        import os
        os.mkfifo(source)
    target = Path(codec._value('rgb', image_message('rgb', received), {'canonical_basename': source.name}))
    np.testing.assert_array_equal(np.asarray(Image.open(target)), received)
    assert codec.counts['canonical_link_files'] == 0
    assert codec.counts['canonical_reuse_misses'] == 1


def test_canonical_traversal_and_bad_dds_layout_fail_before_storage_without_ros(tmp_path):
    codec = canonical_codec(tmp_path, tmp_path/'stream')
    array = np.zeros((4, 6, 3), dtype=np.uint8)
    with pytest.raises(SensorPayloadError, match='basename'):
        codec._value('rgb', image_message('rgb', array), {'canonical_basename': '../frame_00000.png'})
    message = image_message('rgb', array)
    message.step += 1
    with pytest.raises(SensorPayloadError, match='layout'):
        codec._value('rgb', message, {'canonical_basename': 'frame_00000.png'})
    assert not list(codec.cache_dir.iterdir())


def test_canonical_link_failure_falls_back_to_received_image_without_ros(tmp_path, monkeypatch):
    from PIL import Image
    root = tmp_path/'stream'
    root.mkdir()
    codec = canonical_codec(tmp_path, root)
    array = np.arange(72, dtype=np.uint8).reshape(4, 6, 3)
    Image.fromarray(array).save(root/'frame_00000.png')
    def fail(*args, **kwargs):
        raise OSError('foreign filesystem')
    monkeypatch.setattr('activebench.ros_sensors.os.link', fail)
    target = Path(codec._value('rgb', image_message('rgb', array), {'canonical_basename': 'frame_00000.png'}))
    np.testing.assert_array_equal(np.asarray(Image.open(target)), array)
    assert list(codec.cache_dir.iterdir()) == [target]
    assert codec.counts['canonical_reuse_misses'] == 1


@pytest.fixture
def codecs(tmp_path):
    pytest.importorskip('rclpy')
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    context = Context()
    rclpy.init(context=context, args=[])
    suffix = uuid.uuid4().hex
    nodes = [rclpy.create_node('sensor_'+role+'_'+suffix, context=context,
        enable_rosout=False, start_parameter_services=False) for role in ('host', 'worker')]
    pair = [RosSensorCodec(node, '/test_sensor_'+suffix, role, max_bytes=65536,
        max_messages=32, cache_dir=tmp_path/role) for node, role in zip(nodes, ('host', 'worker'))]
    executor = SingleThreadedExecutor(context=context)
    for node in nodes:
        executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        yield pair
    finally:
        for codec in pair:
            codec.close()
        executor.shutdown(timeout_sec=1.)
        thread.join(timeout=1.)
        for node in nodes:
            node.destroy_node()
        context.try_shutdown()
        assert not thread.is_alive()


def observation(tmp_path):
    from PIL import Image
    rgb = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    depth = np.arange(12, dtype=np.float32).reshape(3, 4)/10
    Image.fromarray(rgb).save(tmp_path/'sender-rgb.png')
    np.save(tmp_path/'sender-depth.npy', depth)
    intr = dict(width=4, height=3, fx=2., fy=2.5, cx=1.5, cy=1.)
    obs = dict(time=.1, rgb_path=str(tmp_path/'sender-rgb.png'), depth_path=str(tmp_path/'sender-depth.npy'),
        pose=[1.2, -2., 3., 7.8, -.4], intrinsics=intr,
        imu_samples=[[.005, .1, .2, .3, 1., 2., 9.81]],
        imu_calibration={'sensor_frame': 'camera_opencv'}, stream_frames=[])
    return obs, rgb, depth


def test_camera_info_declares_ideal_pinhole_rectification_and_hashes_it(codecs):
    from activebench.ros_sensors import _payload
    sender, receiver = codecs
    intrinsics = dict(width=4, height=3, fx=2., fy=2.5, cx=1.5, cy=1.)
    message, descriptor = sender._message('intrinsics', intrinsics, .1)
    assert list(message.r) == [1., 0., 0., 0., 1., 0., 0., 0., 1.]
    assert message.distortion_model == 'plumb_bob' and list(message.d) == [0.]*5
    assert receiver._value('intrinsics', message, descriptor['schema']) == intrinsics
    before = _payload('intrinsics', message)
    message.r[0] = 0.
    assert _payload('intrinsics', message) != before
    with pytest.raises(SensorPayloadError, match='pinhole'):
        receiver._value('intrinsics', message, descriptor['schema'])


def packet(obs):
    return dict(op='sensor', request={'anchor_id': 'immutable-anchor', 'deadline_monotonic_s': 123.},
                observation=obs, rgb_ref=obs['rgb_path'], imu_ref='/sender/private/imu.csv')


def transfer(sender, receiver, data, *, before_decode=None):
    encoded = sender.encode(data)
    errors = []
    def flush():
        try:
            sender.flush_outgoing(time.monotonic()+5.)
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=flush, daemon=True)
    thread.start()
    try:
        if before_decode:
            before_decode(encoded)
        return receiver.decode(encoded, deadline_monotonic_s=time.monotonic()+5.)
    finally:
        thread.join(timeout=5.1)
        assert not thread.is_alive()
        if errors:
            raise errors[0]


def test_initialize_provenance_and_begin_calibration_actual_dds(codecs):
    sender, receiver = codecs
    camera = dict(width=4, height=3, fx=2., fy=2.5, cx=1.5, cy=1.)
    provenance = dict(camera_intrinsics='explicit_agent_option',
                      imu_calibration='explicit_agent_option')
    calibration = dict(camera_intrinsics=camera,
                       imu_calibration={'sensor_frame': 'camera_opencv'})
    initialize = dict(type='initialize', options=dict(calibration),
        factory_option_sources=provenance, input_mode='minimal', seed=0,
        task=None, native_deadline_policy='none', input_receipts=True,
        setup_deadline_monotonic_s=time.monotonic()+5.)

    def inspect(encoded):
        wire = json.loads(encoded)
        assert wire['factory_option_sources'] == provenance
        assert wire['options']['camera_intrinsics'][MARKER] == POLICY
        assert 'fx' not in wire['options']['camera_intrinsics']

    assert json.loads(transfer(sender, receiver, json.dumps(initialize).encode(), before_decode=inspect)) == initialize
    begin = dict(type='begin', context=dict(calibration_id='calibration-0',
        calibration=calibration, input_mode='minimal'))
    assert json.loads(transfer(sender, receiver, json.dumps(begin).encode())) == begin
    assert sender.counts['published'] == receiver.counts['consumed'] == 2


@pytest.mark.parametrize('bad_camera', ['explicit_agent_option', {'width': 4}])
@pytest.mark.parametrize('location', ['options', 'calibration'])
def test_actual_initialize_and_begin_calibration_remains_fail_closed(codecs, bad_camera, location):
    sender, _ = codecs
    frame = {location: {'camera_intrinsics': bad_camera},
             'factory_option_sources': {'camera_intrinsics': 'explicit_agent_option'}}
    with pytest.raises(SensorPayloadError, match='CameraInfo'):
        sender.encode(json.dumps(frame).encode())


def test_actual_dds_consumes_pixels_pose_calibration_imu_without_sender_files(codecs, tmp_path):
    from PIL import Image
    sender, receiver = codecs
    obs, rgb, depth = observation(tmp_path)
    original = packet(obs)
    def inspect_metadata(encoded):
        intermediate = json.loads(encoded)
        assert intermediate['observation']['rgb_path'][MARKER] == POLICY
        assert str(tmp_path/'sender-rgb.png').encode() not in encoded
        assert str(tmp_path/'sender-depth.npy').encode() not in encoded
        assert b'/sender/private/imu.csv' not in encoded
    materialize = receiver._value
    def poison_sender(kind, message, schema):
        # Source was loaded by sender before publication. Delete it before
        # receiver adaptation; sender waits for our consumption ACK.
        if kind in ('rgb', 'depth'):
            Path(obs[kind+'_path']).unlink()
        return materialize(kind, message, schema)
    receiver._value = poison_sender
    decoded = json.loads(transfer(sender, receiver, (json.dumps(original)+'\n').encode(),
                                 before_decode=inspect_metadata))
    result = decoded['observation']
    assert decoded['request'] == original['request']
    assert decoded['rgb_ref'] == result['rgb_path']
    assert decoded['imu_ref'] == POLICY
    assert result['imu_calibration'] == obs['imu_calibration']
    assert result['intrinsics'] == obs['intrinsics']
    np.testing.assert_allclose(result['pose'], obs['pose'], atol=1e-14)
    np.testing.assert_allclose(result['imu_samples'], obs['imu_samples'], atol=1e-14)
    np.testing.assert_array_equal(np.asarray(Image.open(result['rgb_path'])), rgb)
    np.testing.assert_array_equal(np.load(result['depth_path']), depth)
    assert Path(result['rgb_path']).parent == receiver.cache_dir
    assert receiver.stats()['cache_files'] == 2
    assert receiver.stats()['receiver_materialized']
    assert receiver.stats()['consumed'] == sender.stats()['published'] == 5


def test_actual_dds_canonical_reuse_keeps_one_copy_and_requires_received_images(codecs, tmp_path):
    sender, receiver = codecs
    obs, _, _ = observation(tmp_path)
    root = tmp_path/'stream'
    root.mkdir()
    for kind, basename in (('rgb', 'frame_00000.png'), ('depth', 'depth_00000.npy')):
        Path(obs[kind+'_path']).rename(root/basename)
        obs[kind+'_path'] = str(root/basename)
    sender.canonical_sensor_dir = receiver.canonical_sensor_dir = root
    def inspect_metadata(encoded):
        wire = json.loads(encoded)['observation']
        assert wire['rgb_path']['schema']['canonical_basename'] == 'frame_00000.png'
        assert wire['depth_path']['schema']['canonical_basename'] == 'depth_00000.npy'
        assert str(root).encode() not in encoded
    payload = json.dumps(packet(obs)).encode()
    result = json.loads(transfer(sender, receiver, payload, before_decode=inspect_metadata))['observation']
    for kind in ('rgb', 'depth'):
        assert Path(result[kind+'_path']).stat().st_ino == Path(obs[kind+'_path']).stat().st_ino
    assert receiver.stats()['consumed'] == sender.stats()['published'] == 5
    assert receiver.stats()['canonical_link_files'] == 2
    assert receiver.stats()['canonical_storage_mode'] == 'same_host_verified_hardlink_v1'
    assert not receiver.stats()['canonical_reuse_misses']
    # Existing local files cannot satisfy a new descriptor without its DDS data.
    encoded = sender.encode(payload)
    with pytest.raises(SensorPayloadDeadline):
        receiver.decode(encoded, deadline_monotonic_s=time.monotonic()+.01)
    assert receiver.stats()['canonical_link_files'] == 2


def test_streaming_sensor_and_plan_preserve_cached_observation_equality(codecs, tmp_path):
    sender, receiver = codecs
    obs, _, _ = observation(tmp_path)
    obs['stream_frames'] = [{key: obs[key] for key in ('rgb_path', 'depth_path', 'time', 'pose')}]
    first = transfer(sender, receiver, json.dumps(packet(obs)).encode())
    second = transfer(sender, receiver, json.dumps(dict(op='plan', observation=obs)).encode())
    assert json.loads(first)['observation'] == json.loads(second)['observation']
    assert receiver.stats()['cache_files'] == 2
    assert sender.stats()['published'] == 16  # Repeated transmission is charged.


def test_withheld_sensor_inputs_publish_nothing(codecs):
    sender, receiver = codecs
    data = json.dumps(dict(op='act', observation=dict(time=0., rgb_path=None, depth_path=None,
        pose=None, intrinsics=None, imu_samples=None, stream_frames=[]))).encode()
    assert sender.encode(data) == data
    assert json.loads(receiver.decode(data)) == json.loads(data)
    assert sender.stats()['published'] == receiver.stats()['received'] == 0


def test_bundle_bounds_fail_before_any_publication_and_no_shared_path_fallback(codecs, tmp_path):
    sender, receiver = codecs
    obs, _, _ = observation(tmp_path)
    sender.max_bytes = 12
    with pytest.raises(SensorPayloadError, match='pixel byte bound'):
        sender.encode(json.dumps(packet(obs)).encode())
    assert sender.stats()['published'] == 0
    with pytest.raises(SensorPayloadError, match='shared path fallback'):
        receiver.decode(json.dumps(packet(obs)).encode())


def test_corrupt_descriptor_and_missing_typed_payload_fail_closed(codecs, tmp_path):
    sender, receiver = codecs
    obs, _, _ = observation(tmp_path)
    encoded = json.loads(sender.encode(json.dumps(packet(obs)).encode()))
    # Admit only the first asset directly; corruption must fail without ACK.
    message, _ = sender._message('rgb', obs['rgb_path'], obs['time'])
    message.header.frame_id = encoded['observation']['rgb_path']['id']
    receiver._receive('rgb', message)
    encoded['observation']['rgb_path']['sha256'] = '0'*64
    with pytest.raises(SensorPayloadError, match='integrity'):
        receiver.decode(json.dumps(encoded).encode())
    encoded['observation']['rgb_path']['id'] = 'abs_'+'0'*32
    started = time.monotonic()
    with pytest.raises(SensorPayloadError, match='deadline'):
        receiver.decode(json.dumps(encoded).encode(), deadline_monotonic_s=started+.1)
    assert time.monotonic()-started < .5


def test_nonrepresentable_imu_timestamp_rejected(codecs, tmp_path):
    sender, _ = codecs
    obs, _, _ = observation(tmp_path)
    obs['imu_samples'][0][0] = .0050000004
    with pytest.raises(SensorPayloadError, match='nanoseconds'):
        sender.encode(json.dumps(packet(obs)).encode())
    assert sender.stats()['published'] == 0


def test_receiver_aggregate_admission_is_bounded(codecs):
    sender, receiver = codecs
    receiver.max_messages = 1
    first, _ = sender._message('pose', [0., 0., 0., 0., 0.], 0.)
    second, _ = sender._message('pose', [1., 0., 0., 0., 0.], 0.)
    receiver._receive('pose', first)
    receiver._receive('pose', second)
    assert receiver.stats()['pending_messages'] == 1
    assert 'aggregate bound' in receiver.stats()['error']


def test_receiver_cache_exhaustion_fails_instead_of_deleting_retained_frames(codecs, tmp_path):
    sender, receiver = codecs
    obs, _, _ = observation(tmp_path)
    encoded = sender.encode(json.dumps(packet(obs)).encode())
    descriptor = json.loads(encoded)['observation']['rgb_path']
    message, _ = sender._message('rgb', obs['rgb_path'], obs['time'])
    message.header.frame_id = descriptor['id']
    receiver._receive('rgb', message)
    receiver.max_cache_bytes = 1
    with pytest.raises(SensorPayloadError, match='cache byte budget'):
        receiver.decode(encoded)
    assert receiver.stats()['cache_files'] == 0


def test_actual_dds_bundle_above_eight_megabytes_streams_one_asset_at_a_time(codecs, tmp_path):
    from PIL import Image
    sender, receiver = codecs
    sender.max_bytes = receiver.max_bytes = 8*2**20
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.ones((480, 640), dtype=np.float32)
    Image.fromarray(rgb).save(tmp_path/'large.png')
    np.save(tmp_path/'large.npy', depth)
    frame = dict(time=.1, rgb_path=str(tmp_path/'large.png'), depth_path=str(tmp_path/'large.npy'), pose=None)
    obs = dict(frame, intrinsics=None, imu_samples=None, stream_frames=[dict(frame) for _ in range(3)])
    decoded = json.loads(transfer(sender, receiver, json.dumps(packet(obs)).encode()))
    assert sender.stats()['published_payload_bytes'] > 8*2**20
    assert receiver.stats()['peak_pending_messages'] == 1
    assert receiver.stats()['peak_pending_bytes'] < 8*2**20
    assert receiver.stats()['cache_files'] == 2
    assert sender.stats()['consume_acknowledged'] == 8
    assert all(item['rgb_path'] == decoded['observation']['rgb_path']
               for item in decoded['observation']['stream_frames'])


def test_changed_source_fails_before_publication(codecs, tmp_path):
    from PIL import Image
    sender, _ = codecs
    obs, rgb, _ = observation(tmp_path)
    sender.encode(json.dumps(packet(obs)).encode())
    Image.fromarray(255-rgb).save(obs['rgb_path'])
    with pytest.raises(SensorPayloadError, match='source changed'):
        sender.flush_outgoing(time.monotonic()+1.)
    assert sender.stats()['published'] == 0


def test_candidate_and_gleam_query_depths_use_typed_receiver_paths(codecs, tmp_path):
    sender, receiver = codecs
    obs, _, depth = observation(tmp_path)
    candidate = dict(op='query_reply', query_id='candidate-q', request_id='original-request',
        result=dict(depth_path=obs['depth_path'], time_s=.1))
    decoded = json.loads(transfer(sender, receiver, json.dumps(candidate).encode()))
    assert decoded['query_id'] == 'candidate-q'
    assert decoded['result']['depth_path'] != obs['depth_path']
    np.testing.assert_array_equal(np.load(decoded['result']['depth_path']), depth)
    collision = dict(op='query_reply', query_id='collision-q', request_id='original-request',
        result=dict(frames=[dict(depth_path=obs['depth_path'], time_s=.1, pose=obs['pose'])],
                    central_depth_min=999.))
    decoded = json.loads(transfer(sender, receiver, json.dumps(collision).encode()))
    assert decoded['query_id'] == 'collision-q'
    assert decoded['result']['central_depth_min'] == float(np.abs(depth[0:2, 1:3]).min())
    np.testing.assert_allclose(decoded['result']['frames'][0]['pose'], obs['pose'], atol=1e-14)


def test_inline_query_depth_values_reconstructed_from_standard_image(codecs):
    sender, receiver = codecs
    source = np.arange(12, dtype=np.float32).reshape(3, 4)/10
    data = dict(op='query_reply', query_id='inline-q', result=dict(depth=source.tolist()))
    decoded = json.loads(transfer(sender, receiver, json.dumps(data).encode()))
    assert decoded == data
    assert sender.stats()['published'] == receiver.stats()['consumed'] == 1


def test_arbitrary_actual_wall_exposure_time_keeps_original_control_provenance(codecs, tmp_path):
    sender, receiver = codecs
    obs, _, _ = observation(tmp_path)
    obs['time'] = .05249511101283133
    data = packet(obs)
    data['measurement_time_s'] = obs['time']
    decoded = json.loads(transfer(sender, receiver, json.dumps(data).encode()))
    assert decoded['observation']['time'] == obs['time']
    assert decoded['measurement_time_s'] == data['measurement_time_s']
    assert decoded['request'] == data['request']
    assert 0 < sender.stats()['max_header_quantization_error_s'] <= .5e-9


@pytest.mark.parametrize('depth', [[[1., 2.]], {'id': 'malformed'}, {MARKER: 'wrong-policy'}])
def test_query_decode_rejects_numeric_or_malformed_depth_fallback(codecs, depth):
    _, receiver = codecs
    with pytest.raises(SensorPayloadError, match='fallback forbidden'):
        receiver.decode(json.dumps(dict(op='query_reply', result=dict(depth=depth))).encode())


def test_control_receipts_and_actions_are_unchanged(codecs):
    sender, receiver = codecs
    for message in [dict(type='input_consumed', time=.123, pose=True, intrinsics=True, depth=True,
                         rgb=False, imu=False),
                    dict(type='action', action=dict(kind='hover', duration_s=.1),
                         input_consumption=dict(time=.123, pose=True, intrinsics=True, depth=True)),
                    dict(type='input_consumption', summary=dict(time=.123, pose=True,
                         intrinsics=False, depth=False))]:
        data = json.dumps(message).encode()
        assert sender.encode(data) == data
        assert json.loads(receiver.decode(data)) == message
    assert sender.stats()['published'] == receiver.stats()['received'] == 0


def test_extra_standard_topic_observer_does_not_break_delivery(codecs, tmp_path):
    from sensor_msgs.msg import Image
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    sender, receiver = codecs
    observer = receiver.node.create_subscription(Image,
        sender.publishers['rgb'].topic_name, lambda _: None,
        QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE))
    deadline = time.monotonic()+2.
    try:
        while sender.publishers['rgb'].get_subscription_count() < 2:
            assert time.monotonic() < deadline
            time.sleep(.01)
        obs, rgb, _ = observation(tmp_path)
        decoded = json.loads(transfer(sender, receiver, json.dumps(packet(obs)).encode()))
        from PIL import Image as PillowImage
        np.testing.assert_array_equal(np.asarray(PillowImage.open(decoded['observation']['rgb_path'])), rgb)
    finally:
        receiver.node.destroy_subscription(observer)


def test_actual_dds_deadline_discards_whole_batch_and_accepts_only_exact_late_ack(codecs, tmp_path):
    sender, receiver = codecs
    obs, _, _ = observation(tmp_path)
    encoded = sender.encode(json.dumps(packet(obs)).encode())
    descriptors = json.loads(encoded)['observation']
    discovery_deadline = time.monotonic()+2.
    while (sender.publishers['rgb'].get_subscription_count() < 1
           or sender.ack_publisher.get_subscription_count() != 1):
        assert time.monotonic() < discovery_deadline
        time.sleep(.01)
    original_materialize = receiver._value
    materialize_started = threading.Event()
    def slow_materialize(kind, message, schema):
        materialize_started.set()
        value = original_materialize(kind, message, schema)
        time.sleep(.15)
        return value
    receiver._value = slow_materialize
    errors = []
    deadline = time.monotonic()+.1
    def flush():
        try:
            sender.flush_outgoing(deadline)
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=flush, daemon=True)
    thread.start()
    with pytest.raises(SensorPayloadDeadline):
        receiver.decode(encoded, deadline_monotonic_s=deadline)
    thread.join(timeout=1.)
    assert not thread.is_alive() and len(errors) == 1
    assert isinstance(errors[0], SensorPayloadDeadline)
    assert sender.stats()['outgoing_assets'] == 0
    assert sender.stats()['censored_outgoing_batches'] == 1
    assert receiver.stats()['censored_incoming_batches'] == 1
    assert receiver.stats()['pending_messages'] == 0
    assert materialize_started.is_set()
    assert receiver.stats()['consumed'] == 1  # No observation returned to method.
    receiver.censor_incoming(encoded)  # Idempotent even when RosWire calls it.
    sender.censor_outgoing()
    # Exact late ACK is accepted as late evidence, not corruption or a renewed
    # transfer. No other expired asset is acknowledged or marked materialized.
    identity = descriptors['rgb_path']['id']
    receiver.ack_publisher.publish(receiver.String(data=identity))
    until = time.monotonic()+1.
    while sender.stats()['late_consumption_acks'] != 1:
        assert time.monotonic() < until
        time.sleep(.01)
    assert sender.stats()['consume_acknowledged'] == 0
    # An already in-flight DDS asset can arrive after receiver censorship.
    message, _ = sender._message('depth', obs['depth_path'], obs['time'])
    message.header.frame_id = descriptors['depth_path']['id']
    sender.publishers['depth'].publish(message)
    while receiver.stats()['discarded_late_assets'] != 1:
        assert time.monotonic() < until
        time.sleep(.01)
    assert receiver.stats()['pending_messages'] == 0
    assert sender.stats()['error'] is None and receiver.stats()['error'] is None
    # Cleanup control bytes pass after acquisition time, with no partial obs.
    control = json.dumps(dict(op='cancel', reason='deadline')).encode()
    assert json.loads(receiver.decode(sender.encode(control), deadline_monotonic_s=deadline)) == json.loads(control)
    # A different ACK remains a real protocol error; no broad late-ACK waiver.
    receiver.ack_publisher.publish(receiver.String(data='abs_'+'f'*32))
    while sender.stats()['error'] is None:
        assert time.monotonic() < until
        time.sleep(.01)
    assert 'unexpected' in sender.stats()['error']


def test_corrupt_pending_or_late_asset_remains_failure_after_deadline(codecs, tmp_path):
    sender, receiver = codecs
    obs, _, _ = observation(tmp_path)
    encoded = sender.encode(json.dumps(packet(obs)).encode())
    descriptor = json.loads(encoded)['observation']['rgb_path']
    receiver.censor_incoming(encoded)
    message, _ = sender._message('rgb', obs['rgb_path'], obs['time'])
    message.header.frame_id = descriptor['id']
    message.data = b'\xff' + bytes(message.data)[1:]
    receiver._receive('rgb', message)
    with pytest.raises(SensorPayloadError, match='integrity') as error:
        receiver.decode(b'{"op":"cancel"}', deadline_monotonic_s=time.monotonic()-1.)
    assert not isinstance(error.value, SensorPayloadDeadline)


def test_delivered_references_reuse_actual_dds_without_new_publications_or_acks(codecs, tmp_path):
    sender, receiver = codecs
    sender.reuse_delivered = receiver.reuse_delivered = True
    obs, _, _ = observation(tmp_path)
    first = json.loads(transfer(sender, receiver, json.dumps(dict(op='sensor_cache', observation=obs)).encode()))
    assert sender.stats()['published'] == 5
    second = json.loads(transfer(sender, receiver, json.dumps(dict(op='act', observation=obs)).encode()))
    assert sender.batch_has_sensors and not sender.outgoing
    assert second['observation'] == first['observation']
    assert sender.stats()['published'] == sender.stats()['consume_acknowledged'] == 5
    assert sender.stats()['reused_outgoing_assets'] == 5
    assert receiver.stats()['receiver_reused_references'] == 5
    batch = receiver.last_decoded_batch
    assert batch['new_assets'] == 0 and batch['reused_references'] == 5
    assert batch['asset_arrival_min_monotonic_s'] is None
    assert batch['materialized_monotonic_s'] >= batch['decode_started_monotonic_s']


def test_reuse_keeps_distinct_exposures_and_file_origins_distinct(codecs, tmp_path):
    from PIL import Image
    sender, receiver = codecs
    sender.reuse_delivered = receiver.reuse_delivered = True
    obs, rgb, depth = observation(tmp_path)
    transfer(sender, receiver, json.dumps(packet(obs)).encode())
    obs['time'] += .1
    transfer(sender, receiver, json.dumps(packet(obs)).encode())
    # New camera exposure republishes four camera assets. The same calibrated
    # IMU sample keeps its own original measurement identity across packets.
    assert sender.stats()['published'] == 9
    Image.fromarray(rgb).save(tmp_path/'other-camera.png')
    np.save(tmp_path/'other-camera.npy', depth)
    obs.update(rgb_path=str(tmp_path/'other-camera.png'), depth_path=str(tmp_path/'other-camera.npy'))
    transfer(sender, receiver, json.dumps(packet(obs)).encode())
    assert sender.stats()['published'] == 13


def test_reused_descriptor_source_and_receiver_integrity_are_strict(codecs, tmp_path):
    from PIL import Image
    sender, receiver = codecs
    sender.reuse_delivered = receiver.reuse_delivered = True
    obs, rgb, _ = observation(tmp_path)
    first = json.loads(transfer(sender, receiver, json.dumps(packet(obs)).encode()))
    encoded = json.loads(sender.encode(json.dumps(packet(obs)).encode()))
    encoded['observation']['rgb_path']['sha256'] = '0'*64
    with pytest.raises(SensorPayloadError, match='identity/integrity'):
        receiver.decode(json.dumps(encoded).encode())
    Image.fromarray(255-rgb).save(obs['rgb_path'])
    with pytest.raises(SensorPayloadError, match='source changed'):
        sender.encode(json.dumps(packet(obs)).encode())
    Image.fromarray(rgb).save(obs['rgb_path'])
    encoded = sender.encode(json.dumps(packet(obs)).encode())
    Path(first['observation']['rgb_path']).write_bytes(b'corrupt receiver cache')
    with pytest.raises(SensorPayloadError, match='receiver sensor cache integrity'):
        receiver.decode(encoded)


def test_reference_only_batch_remains_subject_to_whole_deadline(codecs, tmp_path):
    sender, receiver = codecs
    sender.reuse_delivered = receiver.reuse_delivered = True
    obs, _, _ = observation(tmp_path)
    transfer(sender, receiver, json.dumps(packet(obs)).encode())
    encoded = sender.encode(json.dumps(packet(obs)).encode())
    assert sender.batch_has_sensors and len(sender.outgoing) == 0
    with pytest.raises(SensorPayloadDeadline):
        receiver.decode(encoded, deadline_monotonic_s=time.monotonic()-1.)
    assert sender.stats()['published'] == 5
    assert receiver.stats()['censored_incoming_batches'] == 1


@pytest.mark.parametrize('reuse', [False, True])
@pytest.mark.parametrize('delta', [.1, 1e-10])
def test_relabelled_exposure_time_rejected_for_new_and_reused_assets(codecs, tmp_path, reuse, delta):
    sender, receiver = codecs
    sender.reuse_delivered = receiver.reuse_delivered = reuse
    obs, _, _ = observation(tmp_path)
    if reuse:
        transfer(sender, receiver, json.dumps(packet(obs)).encode())
    encoded = json.loads(sender.encode(json.dumps(packet(obs)).encode()))
    encoded['observation']['time'] += delta
    with pytest.raises(SensorPayloadError, match='measurement time'):
        receiver.decode(json.dumps(encoded).encode())


def test_message_header_is_bound_to_exact_descriptor_time(codecs, tmp_path):
    from activebench.ros_sensors import _payload
    import hashlib
    sender, receiver = codecs
    obs, _, _ = observation(tmp_path)
    encoded = json.loads(sender.encode(json.dumps(packet(obs)).encode()))
    descriptor = encoded['observation']['rgb_path']
    message, _ = sender._message('rgb', obs['rgb_path'], obs['time'])
    message.header.frame_id = descriptor['id']
    message.header.stamp.nanosec += 1
    payload = _payload('rgb', message)
    descriptor['size'], descriptor['sha256'] = len(payload), hashlib.sha256(payload).hexdigest()
    receiver._receive('rgb', message)
    with pytest.raises(SensorPayloadError, match='Header time'):
        receiver.decode(json.dumps(encoded).encode())


def test_empty_cache_packet_has_deadline_gate_but_cleanup_controls_do_not(codecs):
    sender, receiver = codecs
    data = json.dumps(dict(op='sensor_cache', observation=dict(time=0., rgb_path=None, depth_path=None,
        pose=None, intrinsics=None, imu_samples=None, stream_frames=[]))).encode()
    encoded = sender.encode(data)
    assert not sender.batch_has_sensors
    with pytest.raises(SensorPayloadDeadline):
        receiver.decode(encoded, deadline_monotonic_s=time.monotonic()-1.)
    control = b'{"op":"cancel"}'
    assert json.loads(receiver.decode(control, deadline_monotonic_s=time.monotonic()-1.)) == {'op': 'cancel'}


def test_reuse_catalog_capacity_is_explicit_and_retains_old_references(codecs, tmp_path):
    sender, receiver = codecs
    sender.reuse_delivered = receiver.reuse_delivered = True
    sender.max_cache_files = receiver.max_cache_files = 1
    obs, _, _ = observation(tmp_path)
    obs.update(depth_path=None, pose=None, intrinsics=None, imu_samples=None)
    first = json.loads(transfer(sender, receiver, json.dumps(packet(obs)).encode()))
    obs['time'] += .1
    with pytest.raises(SensorPayloadError, match='catalog bound'):
        sender.encode(json.dumps(packet(obs)).encode())
    obs['time'] -= .1
    second = json.loads(transfer(sender, receiver, json.dumps(packet(obs)).encode()))
    assert second['observation'] == first['observation']
    assert sender.stats()['sender_delivered_catalog_entries'] == receiver.stats()['receiver_materialized_catalog_entries'] == 1
