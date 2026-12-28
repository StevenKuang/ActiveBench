"""CPU-only ROS display contracts; run under qualified system CPython 3.12/Jazzy."""
import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

pytest.importorskip('rclpy', reason='ROS message checks require the qualified Jazzy Python environment')
from rclpy.serialization import serialize_message, deserialize_message
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import Marker
from activebench.visualization.node import (
    MAP_FRAME, ObserverNode, arguments, validate_map_snapshot)


class Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        serialize_message(message)  # Exercise actual generated ROS message bindings.
        self.messages.append(message)


def snapshot():
    pose = np.eye(4)
    angle = .4
    pose[:3, :3] = [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
    pose[:3, 3] = [1., 2., 3.]
    return {'episode_id': 'map-fixture', 'capture_sequence': 2,
            'native_revision': 7, 'host_pose_revision': 11,
            'source_time_s': 4., 'geometry_time_s': 3.,
            'captured_monotonic_s': 105., 'available_monotonic_s': 106.,
            'epoch_monotonic_s': 100., 'frame_id': MAP_FRAME,
            'origin': 'offline_native_occupancy_replay',
            'current_pose': pose, 'voxel_size': [.2, .3, .4],
            'current_cell_state': {'classification': 'occupied'},
            'counts': {'occupied': 1, 'free': 1, 'observed_ambiguous': 1},
            'arrays': {'occupied_xyz': np.array([[1., 2., 3.]], np.float32),
                       'free_xyz': np.array([[.1, .2, .3]], np.float32),
                       'ambiguous_xyz': np.array([[.4, .5, .6]], np.float32),
                       'surface_xyz': np.array([[1.1, 2.2, 3.3]], np.float32),
                       'current_cell_xyz': np.array([[1., 2., 3.]], np.float32)}}


def observer(value, mode='recorded-inspection'):
    node = object.__new__(ObserverNode)
    # These tests exercise the opt-in world labels explicitly; ordinary viewers
    # now keep their textual status in the HUD and disable diagnostic image IO.
    node.args = SimpleNamespace(mode=mode, world_labels=True, diagnostic_images=False)
    node.ledger = SimpleNamespace(epoch=None, episode_id=None)
    node.wall_minus_mono = 1000.
    node.map_reader = SimpleNamespace(poll=lambda: value)
    node.map_snapshot = node.map_key = node.map_error = None
    node.map_was_visible = False
    node.est_path = []  # Estimated camera path the constructor starts empty (0d667e02).
    node.map_transforms = []
    node.tf = SimpleNamespace(sendTransform=node.map_transforms.append)
    for name in ('map_voxels_pub', 'map_surface_pub', 'map_pose_pub', 'map_status_pub',
                 'gaussian_pub', 'ellipsoids_pub', 'keyframes_pub', 'kf_rgb_pub',
                 'kf_uncertainty_pub', 'reliability_pub', 'renderability_pub',
                 'renderability_panel_pub', 'query_markers_pub', 'actors_pub',
                 'candidates_pub', 'hud_pub'):
        setattr(node, name, Publisher())
    node.last_renderability_key = node.last_candidates_key = node.last_actor_key = None
    node.get_logger = lambda: SimpleNamespace(warning=lambda *a, **kw: None)
    return node


def test_map_decoder_independent_and_generic_import_is_cpu_only():
    args = arguments(['--episode', '/tmp/example', '--mesh', '/tmp/reference.dae',
                      '--map-decoder', 'example:Reader'])
    assert args.map_decoder == 'example:Reader' and not args.estimated
    code = ('import sys; import activebench.visualization.node; '
            'assert not any(name in sys.modules for name in '
            '("torch", "droid_backends", "r3con", "raum.visualization"))')
    subprocess.run([sys.executable, '-c', code], check=True)


def test_native_voxel_scale_full_roll_original_stamp_and_surface_bytes():
    state = snapshot()
    node = observer(state)
    node.map_tick()
    pose = node.map_pose_pub.messages[-1]
    assert pose.header.frame_id == MAP_FRAME
    assert pose.header.stamp.sec == 1104  # Manifest epoch, never current/receive time.
    assert pose.pose.orientation.x == pytest.approx(np.sin(.2))
    assert pose.pose.orientation.w == pytest.approx(np.cos(.2))
    markers = node.map_voxels_pub.messages[-1].markers
    cubes = [marker for marker in markers if marker.type == Marker.CUBE_LIST and marker.action == Marker.ADD]
    assert len(cubes) == 3
    for marker in cubes:
        assert marker.header.frame_id == MAP_FRAME
        assert marker.header.stamp.sec == 1103
        np.testing.assert_allclose([marker.scale.x, marker.scale.y, marker.scale.z], [.2, .3, .4])
        assert len(marker.points) == 1
    assert cubes[0].color.r == pytest.approx(1.)
    assert cubes[1].color.a < .2
    label = next(marker.text for marker in markers if marker.type == Marker.TEXT_VIEW_FACING)
    assert 'RECORDED' in label and 'OFFLINE NATIVE OCCUPANCY REPLAY' in label
    assert 'camera cell OCCUPIED' in label and 'unseen hidden' in label
    assert all(len(line) <= 45 for line in label.splitlines())
    cloud = deserialize_message(serialize_message(node.map_surface_pub.messages[-1]), PointCloud2)
    assert cloud.header.frame_id == MAP_FRAME and cloud.header.stamp.sec == 1103
    np.testing.assert_allclose(np.frombuffer(bytes(cloud.data), dtype='<f4').reshape(-1, 3), state['arrays']['surface_xyz'])
    status = json.loads(node.map_status_pub.messages[-1].data)
    assert status['native_revision'] == 7 and status['host_pose_revision'] == 11
    assert status['state'] == 'recorded' and status['gt_alignment'] == 'none'
    assert status['voxel_size'] == [.2, .3, .4]


@pytest.mark.parametrize('failure', ['missing', 'corrupt', 'new_epoch', 'new_episode', 'bad_frame', 'nonfinite'])
def test_unavailable_or_wrong_generation_clears_voxels_and_surface(failure):
    state = snapshot()
    node = observer(state)
    node.map_tick()
    if failure == 'missing':
        node.map_reader.poll = lambda: None
    elif failure == 'corrupt':
        def corrupt():
            raise ValueError('payload hash mismatch')
        node.map_reader.poll = corrupt
    elif failure == 'new_epoch':
        node.ledger.epoch = 200.
    elif failure == 'new_episode':
        node.ledger.episode_id = 'next-episode'
    elif failure == 'bad_frame':
        state['frame_id'] = 'scene_gt_zup'
    else:
        state['arrays']['free_xyz'][0, 0] = np.nan
    node.map_tick()
    assert node.map_snapshot is None and node.map_key is None
    assert node.map_voxels_pub.messages[-1].markers[0].action == Marker.DELETEALL
    assert all(marker.type != Marker.CUBE_LIST for marker in node.map_voxels_pub.messages[-1].markers[1:])
    assert node.map_surface_pub.messages[-1].width == 0
    assert len(node.map_surface_pub.messages[-1].data) == 0
    status = json.loads(node.map_status_pub.messages[-1].data)
    assert status['state'] == 'waiting' and not status['available']
    assert 'WAITING' in node.map_voxels_pub.messages[-1].markers[-1].text


def test_recorded_provenance_cannot_be_relabelled_live_and_stable_revision_keeps_stamp():
    node = observer(snapshot(), mode='live')
    node.map_tick()
    stamp = node.map_pose_pub.messages[-1].header.stamp
    node.map_tick()
    assert len(node.map_pose_pub.messages) == 2 and len(node.map_surface_pub.messages) == 1
    assert stamp.sec == 1104
    assert json.loads(node.map_status_pub.messages[-1].data)['state'] == 'recorded'


def test_validation_refuses_bad_sizes_poses_and_never_observed_array():
    state = snapshot()
    state['voxel_size'] = [.2, 0, .4]
    with pytest.raises(ValueError, match='voxel size'):
        validate_map_snapshot(state)
    state = snapshot()
    state['current_pose'][2, 2] = 4.
    with pytest.raises(ValueError, match='SE'):
        validate_map_snapshot(state)
    # No unobserved array can enter any marker even if a plugin supplies one.
    state = snapshot()
    state['arrays']['unobserved_xyz'] = np.ones((10, 3), np.float32)
    node = observer(state)
    node.map_tick()
    cubes = [marker for marker in node.map_voxels_pub.messages[-1].markers if marker.type == Marker.CUBE_LIST]
    assert sum(len(marker.points) for marker in cubes) == 3


def test_rviz_both_uses_two_layouts_one_observer_and_cleans_children(monkeypatch):
    entry = importlib.import_module('activebench.visualization.__main__')
    calls, children, received, layouts = [], [], [], []
    class Child:
        def poll(self):
            return None
        def terminate(self):
            calls.append('terminate')
        def wait(self, timeout):
            calls.append('wait')
    def spawn(command):
        # Ordinary layouts are temporary copies with optional image docks
        # disabled; read them while the subprocess would actually open them.
        config = Path(command[-1])
        assert config.is_file()
        layouts.append((config, yaml.safe_load(config.read_text())))
        child = Child()
        children.append(child)
        calls.append(command)
        return child
    monkeypatch.setattr(entry.subprocess, 'Popen', spawn)
    monkeypatch.setattr('activebench.visualization.node.main', lambda args: received.append(args))
    entry.main(['--rviz', '--rviz-view', 'both', '--episode', '/tmp/run'])
    assert len(children) == 2 and len(received) == 1
    assert [path.name for path, _ in layouts] == ['activebench.rviz', 'estimated_map.rviz']
    assert layouts[0][0].parent == layouts[1][0].parent
    assert layouts[0][0].parent.name.startswith('activebench-rviz-layout-')
    diagnostics = []
    for path, config in layouts:
        assert not path.exists()  # Temporary layout lifecycle ends with RViz.
        for display in config['Visualization Manager']['Displays']:
            topic = display.get('Topic', {})
            topic = topic.get('Value', '') if isinstance(topic, dict) else topic
            if '/keyframe/' in topic or topic.endswith('/renderability_image'):
                diagnostics.append(display)
                assert display['Enabled'] is False
    assert diagnostics
    assert calls.count('terminate') == calls.count('wait') == 2
    assert received == [['--episode', '/tmp/run']]


def test_default_camera_axes_retain_full_roll_and_clear_with_missing_map():
    state = snapshot()
    node = observer(state)
    node.map_tick()
    axes = [marker for marker in node.map_voxels_pub.messages[-1].markers
            if marker.ns == 'actual_map_camera_axes']
    assert len(axes) == 3
    pose = state['current_pose']
    for axis, marker in enumerate(axes):
        assert marker.type == Marker.ARROW and marker.header.frame_id == MAP_FRAME
        assert marker.header.stamp.sec == 1104
        start, end = marker.points
        np.testing.assert_allclose([start.x, start.y, start.z], pose[:3, 3])
        np.testing.assert_allclose([end.x, end.y, end.z], pose[:3, 3] + .35 * pose[:3, axis])
        assert marker.pose.orientation.w == 1.  # Points already have full SE(3).
    assert axes[1].points[1].z > axes[1].points[0].z  # Roll must survive.
    node.map_reader.poll = lambda: None
    node.map_tick()
    cleared = node.map_voxels_pub.messages[-1].markers
    assert cleared[0].action == Marker.DELETEALL
    assert not any(marker.ns == 'actual_map_camera_axes' for marker in cleared)
    assert node.map_surface_pub.messages[-1].width == 0


def test_map_tf_uses_only_coherent_estimated_frame_and_original_pose_stamp():
    state = snapshot()
    state.update(availability_scope='observer_observed_after_pointer_read',
                 payload_ready_monotonic_s=105.5, publication_started_monotonic_s=105.7)
    node = observer(state)
    node.map_tick()
    node.map_tick()
    assert len(node.map_transforms) == 2
    for transform in node.map_transforms:
        assert transform.header.frame_id == MAP_FRAME
        assert transform.child_frame_id == 'camera_r3con_map_optical'
        assert 'gt' not in transform.header.frame_id and 'gt' not in transform.child_frame_id
        assert transform.header.stamp.sec == 1104
        translation = transform.transform.translation
        np.testing.assert_allclose([translation.x, translation.y, translation.z], state['current_pose'][:3, 3])
        assert transform.transform.rotation.x == pytest.approx(np.sin(.2))
        assert transform.transform.rotation.w == pytest.approx(np.cos(.2))
    status = json.loads(node.map_status_pub.messages[-1].data)
    assert status['availability_scope'] == 'observer_observed_after_pointer_read'
    assert status['payload_ready_monotonic_s'] == 105.5
    assert status['publication_started_monotonic_s'] == 105.7
    node.map_reader.poll = lambda: None
    node.map_tick()
    assert len(node.map_transforms) == 2  # No invented transform while waiting.
