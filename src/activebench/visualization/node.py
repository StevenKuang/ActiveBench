"""Jazzy observer. Only immutable files enter; only viewer topics leave."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image as PillowImage
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.utilities import remove_ros_args
from geometry_msgs.msg import PoseStamped, Point, TransformStamped
from nav_msgs.msg import Path as RosPath
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster

from activebench.ros_observer import (
    LedgerObserver, BASE_FROM_OPTICAL, body_from_optical_pose, quaternion_xyzw, se3)
from activebench.convention import WORLD_YUP_TO_ZUP
from .diagnostics import frustum_lines, scalar_colors
from .hud import render_hud
from .renderability_panel import render_kf_view

PREFIX = '/activebench/observer'
SCENE = 'scene_gt_zup'
MAP_FRAME = 'map_est_gravity'
MAP_PREFIX = PREFIX + '/estimated'


def load_decoder(reference):
    """Only an explicit CLI plugin may import method-specific visualization."""
    import importlib
    module, separator, function = reference.rpartition(':')
    if not separator or not module or not function.isidentifier():
        raise ValueError('estimate decoder must be package.module:callable')
    result = getattr(importlib.import_module(module), function)
    if not callable(result):
        raise TypeError('estimate decoder is not callable')
    return result


def assign_pose(pose, matrix):
    pose.position.x, pose.position.y, pose.position.z = map(float, matrix[:3, 3])
    q = quaternion_xyzw(matrix)
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, q)


def set_color(message, rgba):
    message.r, message.g, message.b, message.a = map(float, rgba)


def validate_map_snapshot(snapshot):
    """Defend the generic display boundary; coordinates are already aligned."""
    if not isinstance(snapshot, dict) or snapshot.get('frame_id') != MAP_FRAME:
        raise ValueError('map must declare its independent map_est_gravity frame')
    se3(snapshot['current_pose'])
    size = np.asarray(snapshot['voxel_size'], dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError('map voxel size must contain three finite positive lengths')
    for name in ('source_time_s', 'geometry_time_s', 'epoch_monotonic_s',
                 'captured_monotonic_s', 'available_monotonic_s'):
        value = float(snapshot[name])
        if not np.isfinite(value) or value < 0:
            raise ValueError('map timestamp must be finite and nonnegative: ' + name)
    total = 0
    for name in ('occupied_xyz', 'free_xyz', 'ambiguous_xyz', 'surface_xyz', 'current_cell_xyz'):
        points = np.asarray(snapshot['arrays'][name])
        if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
                or len(points) > (1 if name == 'current_cell_xyz' else 1000000)):
            raise ValueError('invalid bounded map points: ' + name)
        total += len(points)
    if total > 2000000:
        raise ValueError('map exceeds total display point bound')
    return snapshot


def surface_cloud(points, stamp):
    """Native surface hash centers, without an extra ROS/NumPy bridge."""
    message = PointCloud2()
    message.header.frame_id, message.header.stamp = MAP_FRAME, stamp
    array = np.asarray(points, dtype='<f4').reshape(-1, 3)
    message.height, message.width = 1, len(array)
    message.fields = [PointField(name=name, offset=offset, datatype=PointField.FLOAT32, count=1)
                      for name, offset in (('x', 0), ('y', 4), ('z', 8))]
    message.is_bigendian, message.is_dense = False, True
    message.point_step, message.row_step = 12, len(array) * 12
    message.data = array.tobytes(order='C')
    return message


def colored_cloud(points, colors, stamp, **scalars):
    """XYZ/RGB and actual scalar channels, without a native ROS bridge."""
    message = surface_cloud(points, stamp)
    colors = np.asarray(colors, dtype=float)
    if colors.shape != (message.width, 3) or not np.isfinite(colors).all():
        raise ValueError('invalid point colors')
    dtype = [(name, '<f4') for name in ('x', 'y', 'z', 'rgb', *scalars)]
    rows = np.empty(message.width, dtype=dtype)
    for axis, name in enumerate(('x', 'y', 'z')):
        rows[name] = np.asarray(points)[:, axis]
    rgb = np.rint(np.clip(colors, 0, 1)*255).astype(np.uint32)
    packed = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
    rows['rgb'] = packed.view('<f4')
    for name, values in scalars.items():
        rows[name] = np.asarray(values).reshape(message.width)
    message.fields = [PointField(name=name, offset=4*index, datatype=PointField.FLOAT32, count=1)
                      for index, (name, _) in enumerate(dtype)]
    message.point_step, message.row_step = rows.dtype.itemsize, rows.nbytes
    message.data = rows.tobytes()
    return message


def delete_markers(frame):
    marker = Marker()
    marker.header.frame_id, marker.action = frame, Marker.DELETEALL
    return MarkerArray(markers=[marker])


def world_marker_view(markers, show_text=False):
    if not show_text:
        markers.markers = [marker for marker in markers.markers if marker.type != Marker.TEXT_VIEW_FACING]
    return markers


class ObserverNode(Node):
    def __init__(self, args):
        super().__init__('activebench_observer')
        self.args = args
        if args.mode == 'live' and (Path(args.episode) / 'manifest.json').exists():
            raise ValueError('completed episode: use --mode recorded-inspection explicitly')
        self.ledger = LedgerObserver(args.episode, max_path_points=args.max_path_points,
            estimate_decoder=load_decoder(args.estimate_decoder) if args.estimated else None)
        self.map_reader = load_decoder(args.map_decoder)(args.episode) if args.map_decoder else None
        if self.map_reader is not None and not callable(getattr(self.map_reader, 'poll', None)):
            raise TypeError('map decoder must construct a reader with poll()')
        self.map_snapshot = self.map_key = None
        self.map_error = None
        self.map_was_visible = False
        self.wall_minus_mono = time.time() - time.monotonic()
        self.last_pose = self.last_rgb = self.last_estimate = None
        self.last_path_at = self.last_status_at = self.last_console_at = -1e30
        self.last_generation = 0
        self.rgb_published = self.pose_published = self.rgb_skipped = 0
        self.rgb_keepalives = 0
        self.cached_rgb = None
        self.last_rgb_sent_at = -1e30
        self.image_error = None
        self.last_rgb_dimensions = None
        self.calibration = args.intrinsics
        viewer = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        retained = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pose_pub = self.create_publisher(PoseStamped, PREFIX + '/gt/pose', viewer)
        self.path_pub = self.create_publisher(RosPath, PREFIX + '/gt/path', viewer)
        self.markers_pub = self.create_publisher(MarkerArray, PREFIX + '/gt/markers', viewer)
        self.mesh_pub = self.create_publisher(Marker, PREFIX + '/gt/mesh', retained)
        self.rgb_pub = self.create_publisher(Image, PREFIX + '/gt/rgb', viewer)
        self.info_pub = self.create_publisher(CameraInfo, PREFIX + '/gt/camera_info', retained)
        self.status_pub = self.create_publisher(String, PREFIX + '/status', viewer)
        self.estimate_pub = self.create_publisher(PoseStamped, PREFIX + '/estimated/pose', viewer)
        # Reconstruction view: the estimated camera path, and the executed GT path rigidly
        # (SE3, no scale) aligned to it by time-matched positions; viewer-only, never fed back.
        self.est_path_pub = self.create_publisher(RosPath, MAP_PREFIX + '/estimated_path', viewer)
        self.gt_aligned_pub = self.create_publisher(RosPath, MAP_PREFIX + '/gt_path_aligned', viewer)
        self.est_path = []
        self.map_voxels_pub = self.create_publisher(MarkerArray, MAP_PREFIX + '/voxels', retained)
        self.map_surface_pub = self.create_publisher(PointCloud2, MAP_PREFIX + '/surface', retained)
        self.map_pose_pub = self.create_publisher(PoseStamped, MAP_PREFIX + '/map_pose', viewer)
        self.map_status_pub = self.create_publisher(String, MAP_PREFIX + '/map_status', retained)
        self.gaussian_pub = self.create_publisher(PointCloud2, MAP_PREFIX + '/gaussians', retained)
        self.ellipsoids_pub = self.create_publisher(MarkerArray, MAP_PREFIX + '/gaussian_ellipsoids', retained)
        self.keyframes_pub = self.create_publisher(MarkerArray, MAP_PREFIX + '/keyframes', retained)
        self.kf_rgb_pub = self.create_publisher(Image, MAP_PREFIX + '/keyframe/rgb', retained)
        self.kf_uncertainty_pub = self.create_publisher(Image, MAP_PREFIX + '/keyframe/uncertainty', retained)
        self.reliability_pub = self.create_publisher(PointCloud2, MAP_PREFIX + '/reliability', retained)
        self.renderability_pub = self.create_publisher(PointCloud2, MAP_PREFIX + '/renderability', retained)
        self.renderability_panel_pub = self.create_publisher(Image, MAP_PREFIX + '/renderability_image', retained)
        self.last_renderability_key = None
        self.query_markers_pub = self.create_publisher(MarkerArray, MAP_PREFIX + '/query', retained)
        self.actors_pub = self.create_publisher(MarkerArray, PREFIX + '/gt/actors', retained)
        self.candidates_pub = self.create_publisher(MarkerArray, MAP_PREFIX + '/candidates', retained)
        self.hud_pub = self.create_publisher(Image, PREFIX + '/hud', retained)
        self.last_candidates_key = None
        self.last_actor_key = None
        # Standard TF listeners request reliable delivery. This observer owns
        # its publishing process; middleware never runs on a core owner thread.
        self.tf = TransformBroadcaster(self, qos=QoSProfile(depth=10))
        self._publish_mesh(args.mesh)
        self._publish_renderability(None, self.stamp(0.), 'Waiting for KF perspective renderability')
        self.timer = self.create_timer(1. / args.pose_hz, self.tick)
        # Decoder IO is independent of the pose timer and bounded to one poll/s.
        self.map_timer = self.create_timer(1., self.map_tick) if self.map_reader is not None else None
        self.get_logger().info('READ ONLY %s: %s; no command path; mesh is GT viewer-only' % (args.mode, args.episode))

    def stamp(self, episode_time, epoch=None):
        # Explicit map from actual measurement's host monotonic epoch to wall ROS
        # stamps. No receive-time stamping, /clock, pausing or core-clock mutation.
        epoch = self.ledger.epoch if epoch is None else epoch
        seconds = self.wall_minus_mono + (epoch if epoch is not None else time.monotonic()) + float(episode_time)
        from builtin_interfaces.msg import Time
        nanos = int(round(seconds * 1e9))
        return Time(sec=nanos // 1000000000, nanosec=nanos % 1000000000)

    @property
    def optical_frame(self):
        return 'camera_gt_optical_e%d' % self.ledger.generation

    @property
    def body_frame(self):
        return 'camera_gt_virtual_body_e%d' % self.ledger.generation

    def _publish_estimated_paths(self, ledger):
        if len(self.est_path) < 2:
            return
        def ros_path(rows, frame):
            message = RosPath()
            message.header.frame_id, message.header.stamp = frame, self.stamp(rows[-1][0])
            for source_time, matrix in rows:
                point = PoseStamped()
                point.header.frame_id, point.header.stamp = frame, self.stamp(source_time)
                assign_pose(point.pose, matrix)
                message.poses.append(point)
            return message
        self.est_path_pub.publish(ros_path(self.est_path, MAP_FRAME))
        gt = list(ledger.path)
        if len(gt) < 3:
            return
        gt_times = np.array([row[0] for row in gt])
        gt_positions = np.array([np.asarray(row[1])[:3, 3] for row in gt])
        est_times = np.array([row[0] for row in self.est_path])
        matched = gt_positions[np.abs(gt_times[None] - est_times[:, None]).argmin(1)]
        estimated = np.array([row[1][:3, 3] for row in self.est_path])
        if len(estimated) < 3:
            return
        mg, me = matched.mean(0), estimated.mean(0)
        U, _, Vt = np.linalg.svd((estimated - me).T @ (matched - mg))
        D = np.diag([1., 1., np.sign(np.linalg.det(U @ Vt))])
        R = U @ D @ Vt  # GT (scene) -> estimated map frame, rigid
        aligned = []
        for source_time, matrix in gt:
            moved = np.eye(4)
            moved[:3, :3] = R @ np.asarray(matrix)[:3, :3]
            moved[:3, 3] = R @ (np.asarray(matrix)[:3, 3] - mg) + me
            aligned.append((source_time, moved))
        self.gt_aligned_pub.publish(ros_path(aligned, MAP_FRAME))

    def _publish_mesh(self, filename):
        mesh = Path(filename).resolve()
        if mesh.suffix.lower() != '.dae' or not mesh.is_file():
            raise ValueError('--mesh must be an existing prepared viewer .dae (run prepare_mesh first)')
        provenance = mesh.parent / 'mesh-provenance.json'
        if not provenance.is_file():
            raise ValueError('prepared mesh provenance missing')
        self.mesh_provenance = json.loads(provenance.read_text())
        if self.mesh_provenance.get('schema') != 'activebench_viewer_mesh_v1':
            raise ValueError('unknown viewer mesh provenance')
        from .mesh import digest
        if self.mesh_provenance.get('derivative_sha256') != digest(mesh):
            raise ValueError('viewer mesh SHA256 mismatch')
        marker = Marker()
        marker.header.frame_id = SCENE
        marker.ns, marker.id, marker.type, marker.action = 'reference_mesh_GT_viewer_only', 0, Marker.MESH_RESOURCE, Marker.ADD
        assign_pose(marker.pose, WORLD_YUP_TO_ZUP)
        marker.scale.x = marker.scale.y = marker.scale.z = 1.
        set_color(marker.color, [1, 1, 1, 1])
        marker.mesh_resource = mesh.as_uri()
        marker.mesh_use_embedded_materials = True
        self.mesh_pub.publish(marker)

    def transform(self, matrix, parent, child, stamp):
        message = TransformStamped()
        message.header.frame_id, message.child_frame_id = parent, child
        message.header.stamp = stamp
        message.transform.translation.x, message.transform.translation.y, message.transform.translation.z = map(float, matrix[:3, 3])
        q = quaternion_xyzw(matrix)
        (message.transform.rotation.x, message.transform.rotation.y,
         message.transform.rotation.z, message.transform.rotation.w) = map(float, q)
        return message

    def tick(self):
        try:
            self._tick()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.ledger._error(exc)
            self.get_logger().warning('observer row/display error: ' + str(exc), throttle_duration_sec=5.)

    def _tick(self):
        now = time.monotonic()
        self.ledger.poll()
        ledger = self.ledger
        if self.last_generation != ledger.generation:
            self.last_generation = ledger.generation
            self.last_pose = self.last_rgb = self.last_estimate = None
            self.cached_rgb = None
            self.est_path = []
            self._clear_map('waiting: new ledger generation')
            self.candidates_pub.publish(delete_markers(MAP_FRAME))
            self.last_candidates_key = None
            self.actors_pub.publish(delete_markers(SCENE))
            self.last_actor_key = None
        actor_display = getattr(ledger, 'actor_display', None)
        actor_key = None if actor_display is None else (ledger.generation, actor_display['scene_time_s'])
        if actor_key != self.last_actor_key:
            self._publish_actors(actor_display)
            self.last_actor_key = actor_key
        if ledger.pose is not None and ledger.pose_time != self.last_pose:
            stamp = self.stamp(ledger.pose_time)
            message = PoseStamped()
            message.header.frame_id, message.header.stamp = SCENE, stamp
            assign_pose(message.pose, ledger.pose)
            self.pose_pub.publish(message)
            body = body_from_optical_pose(ledger.pose)
            extrinsic = np.eye(4)
            extrinsic[:3, :3] = BASE_FROM_OPTICAL
            self.tf.sendTransform([self.transform(body, SCENE, self.body_frame, stamp),
                                   self.transform(extrinsic, self.body_frame, self.optical_frame, stamp)])
            self.last_pose = ledger.pose_time
            self.pose_published += 1
            self.markers_pub.publish(self._world_markers(self._markers(ledger.status(now))))
        if now - self.last_path_at >= .5 and ledger.pose is not None:
            path = RosPath()
            path.header.frame_id, path.header.stamp = SCENE, self.stamp(ledger.pose_time)
            for source_time, matrix in ledger.path:
                point = PoseStamped()
                point.header.frame_id, point.header.stamp = SCENE, self.stamp(source_time)
                assign_pose(point.pose, matrix)
                path.poses.append(point)
            self.path_pub.publish(path)
            self._publish_estimated_paths(ledger)
            self.last_path_at = now
        if ledger.rgb is not None and ledger.rgb['sequence'] != self.last_rgb:
            if now - getattr(self, 'last_rgb_at', -1e30) >= 1. / self.args.rgb_hz:
                self._publish_rgb(ledger.rgb)
                self.last_rgb_at = now
        if self.cached_rgb is not None and now - self.last_rgb_sent_at >= 1.:
            # Late RViz joins and completed live views retain the actual last
            # exposure. This is a declared republish, not another sensor frame.
            self.rgb_pub.publish(self.cached_rgb)
            self.rgb_keepalives += 1
            self.last_rgb_sent_at = now
        estimate = ledger.estimate
        if self.args.estimated and estimate is not None and estimate['revision'] != self.last_estimate:
            message = PoseStamped()
            message.header.frame_id = estimate['frame']
            message.header.stamp = self.stamp(estimate['time_s'])
            assign_pose(message.pose, estimate['matrix'])
            self.estimate_pub.publish(message)
            self.tf.sendTransform(self.transform(estimate['matrix'], estimate['frame'],
                'camera_est_optical_e%d' % ledger.generation, message.header.stamp))
            self.last_estimate = estimate['revision']
        if now - self.last_status_at >= .5:
            status = ledger.status(now)
            if self.map_snapshot is not None:
                selected = self.map_snapshot.get('diagnostics', {}).get('selected_keyframe')
                if selected is not None:
                    status['display_kf'] = {name: selected.get(name) for name in ('source_id', 'time_s', 'native_revision', 'selection')}
                status['kf_renderability'] = (self.map_snapshot.get('kf_view_status', {'available': False})
                    if getattr(self.args, 'diagnostic_images', False) else dict(available=False, disabled=True, reason='debug recording disabled'))
            planning = status.get('planning_state')
            read_candidates = getattr(self.map_reader, 'poll_candidates', None)
            if callable(read_candidates):
                candidates = read_candidates(status, now)
                self._publish_candidates(candidates)
                status['candidates'] = {key: candidates.get(key) for key in (
                    'state', 'request_id', 'reason', 'selected_row', 'source_time_s', 'native_revision')}
                status['candidates']['count'] = candidates.get('evaluated_count', len(candidates['candidate_rows']))
                status['candidates']['displayed_count'] = len(candidates['candidate_rows'])
                if candidates.get('request_id') is not None and (
                        planning is None or planning.get('request_id') == candidates['request_id']):
                    planning = dict(candidates)
                    if (status.get('planning_state') or {}).get('request_id') == planning['request_id']:
                        planning['age_s'] = status['planning_state']['age_s']
                    planning['reason'] += ' | %d candidates, selected %s' % (
                        len(candidates['candidate_rows']), candidates.get('selected_row'))
            # One clock sample/image shared by both RViz windows, viewer-only.
            elapsed = status.get('episode_elapsed_s') or 0.
            self.hud_pub.publish(self._image(render_hud(status, planning), self.stamp(elapsed)))
            status.update(mode=self.args.mode, observer_pid=__import__('os').getpid(),
                publish_monotonic_s=time.monotonic(), pose_messages=self.pose_published,
                rgb_messages=self.rgb_published + self.rgb_keepalives,
                rgb_new_images=self.rgb_published, rgb_keepalive_republishes=self.rgb_keepalives,
                rgb_keepalive_preserves_original_measurement_stamp=getattr(self, 'preserves_measurement_stamp', True),
                rgb_display_skipped=self.rgb_skipped,
                image_error=self.image_error, calibration_source=('explicit_cli' if self.args.intrinsics else
                    'validated_composite_calibration' if ledger.intrinsics else 'unavailable'),
                stamp_policy=getattr(self, 'stamp_policy', 'measurement_host_monotonic_plus_frozen_wall_minus_monotonic'),
                physical_screen_latency_measured=False, mesh_is_online_reconstruction=False,
                completed_episode_frozen_view=status['acquisition_manifest_present'] and self.args.mode != 'recorded-playback',
                mesh_appearance=self.mesh_provenance['appearance'],
                viewer_cutaway_display_z=self.mesh_provenance['cutaway_display_z'])
            self.status_pub.publish(String(data=json.dumps(status, allow_nan=False)))
            self.markers_pub.publish(self._world_markers(self._markers(status)))
            if now - self.last_console_at >= 2.:
                print(json.dumps({'observer_status': status}, allow_nan=False), flush=True)
                self.last_console_at = now
            self.last_status_at = now

    def _clear_map(self, reason):
        self.map_snapshot = self.map_key = None
        self.map_error = reason
        markers = MarkerArray()
        clear = Marker()
        clear.header.frame_id = MAP_FRAME
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        label = Marker()
        label.header.frame_id = MAP_FRAME
        label.ns, label.id = 'estimated_map_waiting', 5
        label.type, label.action = Marker.TEXT_VIEW_FACING, Marker.ADD
        label.pose.orientation.w = 1.
        label.pose.position.z, label.scale.z = 1., .16
        set_color(label.color, [1., .85, .25, 1.])
        label.text = '%s | estimated map WAITING\n%s' % (self.args.mode.upper(), reason)
        markers.markers.append(label)
        self.map_voxels_pub.publish(self._world_markers(markers))
        # Clearing both retained publications prevents late RViz from seeing a
        # previous generation's geometry after a missing/corrupt pointer.
        self.map_surface_pub.publish(surface_cloud(np.empty((0, 3)), clear.header.stamp))
        self._publish_renderability(None, clear.header.stamp, reason)
        for publisher in (self.gaussian_pub, self.reliability_pub, self.renderability_pub):
            publisher.publish(colored_cloud(np.empty((0, 3)), np.empty((0, 3)), clear.header.stamp))
        for publisher in (self.ellipsoids_pub, self.keyframes_pub, self.query_markers_pub):
            publisher.publish(delete_markers(MAP_FRAME))
        for publisher in (self.kf_rgb_pub, self.kf_uncertainty_pub):
            publisher.publish(self._image(np.zeros((1, 1, 3), np.uint8), clear.header.stamp))
        self.map_was_visible = False

    def _map_status(self, now):
        snapshot = self.map_snapshot
        status = {'mode': self.args.mode, 'frame_id': MAP_FRAME,
                  'available': snapshot is not None, 'error': self.map_error,
                  'display_is_control_input': False, 'gt_alignment': 'none',
                  'surface_representation': ('sampled internal Gaussians; RGB centers and 2-sigma ellipsoids'
                      if snapshot is not None and 'diagnostics' in snapshot else 'native surface hash centers'),
                  'never_observed_space': 'hidden; not free',
                  'publish_monotonic_s': now}
        if snapshot is None:
            status.update(state='waiting', stale=True)
            return status
        epoch = float(snapshot['epoch_monotonic_s'])
        age = now - (epoch + float(snapshot['source_time_s']))
        provenance_mode = str(snapshot.get('capture_mode', snapshot.get('source_mode', 'unspecified')))
        source = snapshot.get('source_provenance', {name: snapshot[name] for name in (
            'source_manifest_path', 'source_manifest_sha256', 'geometry_signature',
            'host_manifest_path', 'host_manifest_sha256') if name in snapshot})
        origin = str(snapshot.get('origin', 'committed_runtime_map'))
        mode_text = (provenance_mode + ' ' + origin + ' ' + str(source)).lower()
        recorded = (self.args.mode != 'live' or any(word in mode_text for word in ('recorded', 'replay', 'fixture', 'diagnostic')))
        status.update(state='recorded' if recorded else 'live',
                      capture_mode=provenance_mode, origin=origin, source_provenance=source,
                      source_age_s=age, stale=age < 0. or age > 2.,
                      episode_id=snapshot['episode_id'], capture_sequence=snapshot['capture_sequence'],
                      native_revision=snapshot['native_revision'],
                      host_pose_revision=snapshot.get('host_pose_revision'),
                      source_time_s=snapshot['source_time_s'], geometry_time_s=snapshot['geometry_time_s'],
                      captured_monotonic_s=snapshot['captured_monotonic_s'],
                      available_monotonic_s=snapshot['available_monotonic_s'],
                      availability_scope=snapshot.get('availability_scope', 'unspecified'),
                      payload_ready_monotonic_s=snapshot.get('payload_ready_monotonic_s'),
                      publication_started_monotonic_s=snapshot.get('publication_started_monotonic_s'),
                      counts=snapshot.get('counts', {}),
                      shown_counts=snapshot.get('shown_counts', {}),
                      truncated_counts=snapshot.get('truncated_counts', {}),
                      display_scope=snapshot.get('display_scope', 'committed_map_bounds'),
                      voxel_size=list(map(float, snapshot['voxel_size'])),
                      voxel_bounds=snapshot.get('voxel_bounds'),
                      current_cell_state=snapshot.get('current_cell_state', {}))
        if 'diagnostics' in snapshot:
            diagnostic = snapshot['diagnostics']
            selected = diagnostic.get('selected_keyframe')
            status.update(gaussian_count=diagnostic['gaussian_count'],
                geometry_age_s=now-(epoch+float(snapshot['geometry_time_s'])),
                displayed_gaussian_count=len(diagnostic['centers']),
                retained_keyframes=len(diagnostic['keyframes']),
                training_keyframes=sum(k['training'] for k in diagnostic['keyframes']),
                selected_keyframe=None if selected is None else {
                    name: selected[name] for name in ('source_id', 'time_s', 'selection', 'uncertainty_observed')},
                uncertainty_semantics='1 - native static weight; feature reliability proxy, gray=unknown',
                renderability=snapshot.get('kf_view_status', snapshot.get('query_status',
                    {'available': False, 'reason': 'no completed query'})))
        return status

    def map_tick(self):
        """Read immutable CPU state only; no method client, TF alignment or control."""
        try:
            read_publication = getattr(self.map_reader, 'poll_publication', None)
            snapshot = (read_publication(self.ledger.publication, epoch_monotonic_s=self.ledger.epoch,
                        episode_id=self.ledger.episode_id) if callable(read_publication) else self.map_reader.poll())
            if snapshot is None:
                self._clear_map('waiting: no committed display snapshot')
            else:
                validate_map_snapshot(snapshot)
                if (self.ledger.epoch is not None and
                        not np.isclose(self.ledger.epoch, snapshot['epoch_monotonic_s'], rtol=0., atol=1e-6)):
                    raise ValueError('map belongs to another ledger epoch')
                if (self.ledger.episode_id is not None and
                        snapshot['episode_id'] != self.ledger.episode_id):
                    raise ValueError('map belongs to another ledger episode')
                self.map_snapshot, self.map_error = snapshot, None
                key = (snapshot['episode_id'], snapshot['capture_sequence'],
                       snapshot['native_revision'], snapshot.get('host_pose_revision'), snapshot.get('kf_view_key'))
                # Late RViz joins receive the actual pose without replacing its
                # measurement timestamp with the time of this republish.
                stamp = self.stamp(snapshot['source_time_s'], snapshot['epoch_monotonic_s'])
                message = PoseStamped()
                message.header.frame_id, message.header.stamp = MAP_FRAME, stamp
                assign_pose(message.pose, np.asarray(snapshot['current_pose']))
                self.map_pose_pub.publish(message)
                source_time = float(snapshot['source_time_s'])
                if not self.est_path or source_time > self.est_path[-1][0]:
                    self.est_path.append((source_time, np.asarray(snapshot['current_pose'], float)))
                # This is the same committed estimated pose and original source
                # stamp, with no invented edge to a reference/GT coordinate frame.
                self.tf.sendTransform(self.transform(np.asarray(snapshot['current_pose']),
                    MAP_FRAME, 'camera_r3con_map_optical', stamp))
                if key != self.map_key:
                    geometry_stamp = self.stamp(snapshot['geometry_time_s'], snapshot['epoch_monotonic_s'])
                    self.map_surface_pub.publish(surface_cloud(snapshot['arrays']['surface_xyz'], geometry_stamp))
                    if 'diagnostics' in snapshot:
                        self._publish_diagnostics(snapshot, geometry_stamp)
                    self.map_key, self.map_was_visible = key, True
                self._publish_query(snapshot, self.stamp(snapshot['geometry_time_s'], snapshot['epoch_monotonic_s']))
        except Exception as exc:
            # A plugin failure must fail closed, never preserve a stale map as a
            # current map or affect acquisition/control owners in other processes.
            self._clear_map('invalid map snapshot: ' + str(exc))
            self.get_logger().warning(self.map_error, throttle_duration_sec=5.)
        status = self._map_status(time.monotonic())
        self.map_status_pub.publish(String(data=json.dumps(status, allow_nan=False)))
        # Keep the age/legend current even when the immutable revision is stable.
        if self.map_snapshot is not None:
            self.map_voxels_pub.publish(self._world_markers(self._map_markers(status)))

    def _world_markers(self, markers):
        return world_marker_view(markers, getattr(getattr(self, 'args', None), 'world_labels', False))

    @staticmethod
    def _image(array, stamp):
        array = np.ascontiguousarray(array, dtype=np.uint8)
        message = Image()
        message.header.frame_id, message.header.stamp = MAP_FRAME, stamp
        message.height, message.width = array.shape[:2]
        message.encoding, message.step = 'rgb8', message.width*3
        message.data = array.tobytes()
        return message

    def _publish_actors(self, display):
        result = delete_markers(SCENE)
        for index, actor in enumerate([] if display is None else display['actors']):
            marker = Marker()
            marker.header.frame_id = SCENE
            marker.header.stamp = self.stamp(display['scene_time_s'])
            marker.ns, marker.id = 'actual_actor_bounds_GT_viewer_only', index
            marker.type, marker.action = Marker.CUBE, Marker.ADD
            assign_pose(marker.pose, WORLD_YUP_TO_ZUP @ np.asarray(actor['T_world_actor']))
            marker.scale.x, marker.scale.y, marker.scale.z = map(float, actor['size_xyz'])
            human = actor['kind'] == 'human'
            set_color(marker.color, [.9, .25, .7, .45] if human else [1., .55, .08, .8])
            result.markers.append(marker)
            label = Marker()
            label.header = marker.header
            label.ns, label.id = 'actor_labels', index
            label.type, label.action = Marker.TEXT_VIEW_FACING, Marker.ADD
            assign_pose(label.pose, WORLD_YUP_TO_ZUP @ np.asarray(actor['T_world_actor']))
            label.pose.orientation.x = label.pose.orientation.y = label.pose.orientation.z = 0.
            label.pose.orientation.w = 1.
            label.pose.position.z += float(actor['size_xyz'][1])*.5 + .12
            label.scale.z = .12
            set_color(label.color, [1., .85, .7, 1.])
            label.text = '%s\n%s | t=%.2fs' % (actor['id'], actor['representation'], display['scene_time_s'])
            result.markers.append(label)
        self.actors_pub.publish(self._world_markers(result))

    def _publish_diagnostics(self, snapshot, stamp):
        diagnostic = snapshot['diagnostics']
        self.gaussian_pub.publish(colored_cloud(diagnostic['centers'], diagnostic['colors'], stamp,
            opacity=diagnostic['opacities']))
        ellipsoids = delete_markers(MAP_FRAME)
        # Actual anisotropic 2-sigma dimensions, sampled for interactive viewing.
        stride = max(1, int(np.ceil(len(diagnostic['centers'])/1200)))
        for index in range(0, len(diagnostic['centers']), stride):
            marker = Marker()
            marker.header.frame_id, marker.header.stamp = MAP_FRAME, stamp
            marker.ns, marker.id = 'sampled_Gaussian_2sigma', index
            marker.type, marker.action = Marker.SPHERE, Marker.ADD
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = map(float, diagnostic['centers'][index])
            w, x, y, z = map(float, diagnostic['rotations'][index])
            marker.pose.orientation.x, marker.pose.orientation.y = x, y
            marker.pose.orientation.z, marker.pose.orientation.w = z, w
            marker.scale.x, marker.scale.y, marker.scale.z = map(float, 4*np.asarray(diagnostic['scales'][index]))
            set_color(marker.color, [*np.clip(diagnostic['colors'][index], 0, 1),
                float(np.asarray(diagnostic['opacities'][index]).item())])
            ellipsoids.markers.append(marker)
        self.ellipsoids_pub.publish(ellipsoids)
        frames = delete_markers(MAP_FRAME)
        groups = {name: [] for name in ('retained', 'supervision', 'training', 'selected')}
        selected = diagnostic.get('selected_keyframe')
        selected_id = None if selected is None else selected['source_id']
        for kf in diagnostic['keyframes']:
            group = ('selected' if kf['source_id'] == selected_id else 'training' if kf['training']
                     else 'supervision' if kf['supervision'] else 'retained')
            shown = selected if group == 'selected' else kf
            groups[group].extend(frustum_lines(shown['pose'], shown['intrinsics'], shown['image_size']))
        if selected is not None and not any(kf['source_id'] == selected_id for kf in diagnostic['keyframes']):
            groups['selected'].extend(frustum_lines(selected['pose'], selected['intrinsics'], selected['image_size']))
        for index, (name, color) in enumerate((('retained', [.5, .55, .65, .5]),
                ('supervision', [1., .75, .15, .9]), ('training', [.15, 1., .3, 1.]),
                ('selected', [.05, .85, 1., 1.]))):
            marker = Marker()
            marker.header.frame_id, marker.header.stamp = MAP_FRAME, stamp
            marker.ns, marker.id = name+'_keyframes', index
            marker.type, marker.action = Marker.LINE_LIST, Marker.ADD
            marker.pose.orientation.w, marker.scale.x = 1., .022 if name == 'selected' else .012
            set_color(marker.color, color)
            marker.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in groups[name]]
            frames.markers.append(marker)
        self.keyframes_pub.publish(frames)
        if not getattr(self.args, 'diagnostic_images', False):
            return
        if selected is not None:
            kf_stamp = self.stamp(selected['time_s'], snapshot['epoch_monotonic_s'])
            self.kf_rgb_pub.publish(self._image(selected['rgb'], kf_stamp))
            uncertainty = 1.-np.asarray(selected['static_weight'])
            colors = scalar_colors(uncertainty, selected['uncertainty_observed'])
            self.kf_uncertainty_pub.publish(self._image(np.rint(colors*255), kf_stamp))
        else:
            for publisher in (self.kf_rgb_pub, self.kf_uncertainty_pub):
                publisher.publish(self._image(np.full((1, 1, 3), 115, np.uint8), stamp))

    def _publish_query(self, snapshot, stamp):
        query = snapshot.get('query_display')
        empty = np.empty((0, 3), np.float32)
        if query is None:
            self.reliability_pub.publish(colored_cloud(empty, empty, stamp))
        else:
            stamp = self.stamp(query['source_time_s'], snapshot['epoch_monotonic_s'])
            arrays = query['arrays']
            points = arrays['map_points']
            self.reliability_pub.publish(colored_cloud(points,
                scalar_colors(1.-arrays['q'], arrays['q_known']), stamp, reliability=arrays['q'], known=arrays['q_known']))
        self._publish_renderability(snapshot, stamp)

    def _publish_renderability(self, snapshot, stamp, reason='KF renderability has not been computed'):
        if not getattr(self.args, 'diagnostic_images', False):
            return
        bundle = None if snapshot is None else snapshot.get('kf_renderability')
        status = {'available': False, 'reason': reason} if snapshot is None else snapshot.get(
            'kf_view_status', {'available': False, 'reason': reason})
        key = (status['available'], status['reason'], None if bundle is None else (
            bundle['native_manifest_sha256'], bundle['selected_keyframe']['source_id'], bundle['completed_monotonic_s']))
        if key == getattr(self, 'last_renderability_key', None):
            return
        self.last_renderability_key = key
        if bundle is not None:
            stamp = self.stamp(bundle['selected_keyframe']['time_s'], bundle['epoch_monotonic_s'])
        # The requested output is a KF perspective image, never a score cloud.
        empty = np.empty((0, 3), np.float32)
        self.renderability_pub.publish(colored_cloud(empty, empty, stamp))
        self.query_markers_pub.publish(delete_markers(MAP_FRAME))
        self.renderability_panel_pub.publish(self._image(render_kf_view(bundle, status['reason']), stamp))

    def _publish_candidates(self, data):
        rows = data['candidate_rows']
        basis = tuple(np.asarray(data.get('display_gravity_transform', [])).ravel())
        key = (data.get('request_id'), data['state'], data.get('selected_row'),
               tuple(row['row_id'] for row in rows), data['reason'], basis)
        if key == self.last_candidates_key:
            return
        self.last_candidates_key = key
        result = delete_markers(MAP_FRAME)
        stamp = self.stamp(data.get('source_time_s') or 0.)
        position_counts = {}
        for row in rows:
            target = np.asarray(row['target_pose_c2w_cv'])
            selected = row['row_id'] == data['selected_row']
            color = ([.1, 1., .35, 1.] if data.get('executing') else [1., .12, .85, 1.]) if selected else (
                [1., .75, .15, .75] if row['feasible'] else [.55, .55, .6, .5])
            marker = Marker()
            marker.header.frame_id, marker.header.stamp = MAP_FRAME, stamp
            marker.ns, marker.id, marker.type, marker.action = 'evaluated_candidates', row['row_id'], Marker.ARROW, Marker.ADD
            marker.pose.orientation.w = 1.
            marker.scale.x, marker.scale.y, marker.scale.z = (.045, .09, .12) if selected else (.018, .04, .06)
            set_color(marker.color, color)
            for point in (target[:3, 3], target[:3, 3]+(.5 if selected else .3)*target[:3, 2]):
                marker.points.append(Point(x=float(point[0]), y=float(point[1]), z=float(point[2])))
            result.markers.append(marker)
            label = Marker()
            label.header = marker.header
            label.ns, label.id, label.type, label.action = 'candidate_labels', row['row_id'], Marker.TEXT_VIEW_FACING, Marker.ADD
            label.pose.orientation.w = 1.
            position_id = row.get('position_id', row['row_id'])
            offset = position_counts.get(position_id, 0)
            position_counts[position_id] = offset+1
            label.pose.position.x, label.pose.position.y, label.pose.position.z = map(float, target[:3, 3]+[0., 0., .16+.09*offset])
            label.scale.z = .12 if selected else .08
            set_color(label.color, color)
            label.text = '%s#%s %s gain=%.3g%s' % (
                ('EXECUTING ' if data.get('executing') else 'SELECTED ') if selected else '',
                row['row_id'], row['priority_class'], row['gain'],
                '' if row['rejection'] is None else '\n'+row['rejection'])
            result.markers.append(label)
        self.candidates_pub.publish(self._world_markers(result))

    def _map_markers(self, status):
        snapshot = self.map_snapshot
        result = MarkerArray()
        clear = Marker()
        clear.header.frame_id = MAP_FRAME
        clear.action = Marker.DELETEALL
        result.markers.append(clear)
        stamp = self.stamp(snapshot['geometry_time_s'], snapshot['epoch_monotonic_s'])
        size = np.asarray(snapshot['voxel_size'], dtype=float)
        for index, (name, color, label) in enumerate((
                ('occupied_xyz', [1., .12, .12, .9], 'occupied_native'),
                ('free_xyz', [.1, .45, 1., .12], 'observed_free_native'),
                ('ambiguous_xyz', [1., .85, .05, .65], 'observed_ambiguous_native'))):
            marker = Marker()
            marker.header.frame_id, marker.header.stamp = MAP_FRAME, stamp
            marker.ns, marker.id, marker.type, marker.action = label, index, Marker.CUBE_LIST, Marker.ADD
            marker.pose.orientation.w = 1.
            marker.scale.x, marker.scale.y, marker.scale.z = map(float, size)
            set_color(marker.color, color)
            marker.points = [Point(x=float(x), y=float(y), z=float(z))
                             for x, y, z in snapshot['arrays'][name]]
            result.markers.append(marker)
        # PoseStamped cannot express deletion. Put the default visible camera
        # axes in this same MarkerArray so DELETEALL clears the complete scene.
        pose = np.asarray(snapshot['current_pose'])
        pose_stamp = self.stamp(snapshot['source_time_s'], snapshot['epoch_monotonic_s'])
        for axis, color in enumerate(([1., .15, .15, 1.], [.15, 1., .15, 1.], [.15, .35, 1., 1.])):
            marker = Marker()
            marker.header.frame_id, marker.header.stamp = MAP_FRAME, pose_stamp
            marker.ns, marker.id = 'actual_map_camera_axes', 6 + axis
            marker.type, marker.action = Marker.ARROW, Marker.ADD
            marker.pose.orientation.w = 1.
            marker.scale.x, marker.scale.y, marker.scale.z = .018, .04, .06
            set_color(marker.color, color)
            for point in (pose[:3, 3], pose[:3, 3] + .35 * pose[:3, axis]):
                marker.points.append(Point(x=float(point[0]), y=float(point[1]), z=float(point[2])))
            result.markers.append(marker)
        cell = np.asarray(snapshot['arrays']['current_cell_xyz'])
        if len(cell):
            marker = Marker()
            marker.header.frame_id, marker.header.stamp = MAP_FRAME, stamp
            marker.ns, marker.id = 'actual_map_camera_cell_outline', 3
            marker.type, marker.action = Marker.LINE_LIST, Marker.ADD
            marker.pose.orientation.w = 1.
            marker.scale.x = float(min(size) * .08)
            set_color(marker.color, [1., .2, 1., 1.])
            corners = [cell[0] + size * np.array([x, y, z]) * .52
                       for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
            for a in range(8):
                for bit in (1, 2, 4):
                    b = a ^ bit
                    if a < b:
                        for point in (corners[a], corners[b]):
                            marker.points.append(Point(x=float(point[0]), y=float(point[1]), z=float(point[2])))
            result.markers.append(marker)
        text = Marker()
        text.header.frame_id = MAP_FRAME
        text.header.stamp = self.stamp(snapshot['source_time_s'], snapshot['epoch_monotonic_s'])
        text.ns, text.id, text.type, text.action = 'estimated_map_legend', 4, Marker.TEXT_VIEW_FACING, Marker.ADD
        text.pose.orientation.w = 1.
        local_diagnostic = snapshot.get('display_scope') == 'local_resolution_diagnostic'
        position = np.asarray(snapshot['current_pose'])[:3, 3] + [0., 0., 1.4 if local_diagnostic else .8]
        text.pose.position.x, text.pose.position.y, text.pose.position.z = map(float, position)
        text.scale.z = .065 if local_diagnostic else .13
        set_color(text.color, [1., 1., 1., 1.])
        classification = snapshot.get('current_cell_state', {}).get('classification', 'unknown')
        lines = ['%s map r%s / host r%s' % (status['state'].upper(),
                     snapshot['native_revision'], snapshot.get('host_pose_revision'))]
        if 'diagnostics' in snapshot:
            diagnostic = snapshot['diagnostics']
            selected = diagnostic.get('selected_keyframe')
            query = status['renderability']
            lines.extend([
                'ONE Gaussian map | %s shown / %s total' % (len(diagnostic['centers']), diagnostic['gaussian_count']),
                'KF: %s retained / %s training' % (len(diagnostic['keyframes']), status['training_keyframes']),
                'cyan=latest training KF; green=training; yellow=supervision',
                'selected KF: %s' % ('none' if selected is None else selected['source_id']),
                'uncertainty proxy: red=high, green=low, gray=unknown',
                'renderability: %s' % query.get('reason', 'completed matching query'),
                'source age %.1fs | %s' % (status['source_age_s'], 'STALE' if status['stale'] else 'fresh'),
                'Gaussian source age %.1fs' % status['geometry_age_s'],
                'sampled Gaussian preview; independent estimated frame'])
            text.text = '\n'.join(lines)
            result.markers.append(text)
            return result
        if status['origin'] == 'offline_native_occupancy_replay':
            lines.append('OFFLINE NATIVE OCCUPANCY REPLAY')
        lines.append('voxel %s cm' % ' x '.join('%g' % (v * 100.) for v in size))
        if snapshot.get('display_scope') == 'local_resolution_diagnostic':
            extent = np.diff(np.asarray(snapshot['voxel_bounds']), axis=0)[0]
            lines.append('LOCAL %s m diagnostic' % ' x '.join('%g' % v for v in extent))
        lines.extend([
            'source age %.1fs | %s' % (status['source_age_s'], 'STALE' if status['stale'] else 'fresh'),
            'camera cell %s' % classification.upper(),
            'red=occupied  blue=observed free',
            'yellow=observed ambiguous',
            'unseen hidden; surface=hash centers',
            'frame: map_est_gravity (independent)'])
        text.text = '\n'.join(lines)
        result.markers.append(text)
        return result

    def _publish_rgb(self, row):
        path = Path(row['rgb_ref']).resolve()
        if not path.is_relative_to(self.ledger.episode):
            raise ValueError('RGB reference escaped episode')
        try:
            with PillowImage.open(path) as source:
                if source.width * source.height > 4096 * 4096:
                    raise ValueError('viewer image exceeds pixel bound')
                image = source.convert('RGB')
                data, width, height = image.tobytes(), image.width, image.height
        except (OSError, ValueError) as exc:
            self.image_error = str(exc)
            return
        message = Image()
        message.header.frame_id = self.optical_frame
        message.header.stamp = self.stamp(row['measurement_time_s'])
        message.height, message.width = height, width
        message.encoding, message.is_bigendian, message.step = 'rgb8', 0, width * 3
        message.data = data  # Explicit bytes, no cv_bridge or NumPy ABI conversion.
        self.rgb_pub.publish(message)
        self.cached_rgb = message
        self.last_rgb_sent_at = time.monotonic()
        self.last_rgb_dimensions = (width, height)
        calibration = self._calibration(width, height)
        if calibration is not None:
            _, _, fx, fy, cx, cy = calibration
            info = CameraInfo()
            info.header = message.header
            info.width, info.height = width, height
            info.distortion_model, info.d = 'plumb_bob', [0.] * 5
            info.k = [fx, 0., cx, 0., fy, cy, 0., 0., 1.]
            info.r = [1., 0., 0., 0., 1., 0., 0., 0., 1.]
            info.p = [fx, 0., cx, 0., 0., fy, cy, 0., 0., 0., 1., 0.]
            self.info_pub.publish(info)
        if self.last_rgb is not None:
            self.rgb_skipped += max(0, row['sequence'] - self.last_rgb - 1)
        self.last_rgb = row['sequence']
        self.rgb_published += 1
        self.image_error = None

    def _calibration(self, width, height):
        if self.calibration:
            values = self.calibration
            if (int(values[0]), int(values[1])) != (width, height):
                raise ValueError('explicit calibration dimensions differ from actual RGB')
            return values
        if self.ledger.intrinsics:
            return [float(width), float(height), *map(float, self.ledger.intrinsics)]
        return None

    def _markers(self, status):
        result = MarkerArray()
        ledger = self.ledger
        if ledger.pose is not None:
            glyph = Marker()
            glyph.header.frame_id, glyph.header.stamp = SCENE, self.stamp(ledger.pose_time)
            glyph.ns, glyph.id, glyph.type, glyph.action = 'actual_virtual_camera', 0, Marker.CUBE, Marker.ADD
            assign_pose(glyph.pose, body_from_optical_pose(ledger.pose))
            glyph.scale.x, glyph.scale.y, glyph.scale.z = .16, .24, .10
            set_color(glyph.color, [1., .55, .05, 1.])
            result.markers.append(glyph)
            if self.last_rgb_dimensions:
                width, height = self.last_rgb_dimensions
                calibration = self._calibration(width, height)
                if calibration:
                    _, _, fx, fy, cx, cy = calibration
                    points = [np.zeros(3)]
                    distance = self.args.frustum_m
                    points.extend(np.array([(u-cx)/fx, (v-cy)/fy, 1.]) * distance
                        for u, v in ((0., 0.), (width-1., 0.), (width-1., height-1.), (0., height-1.)))
                    frustum = Marker()
                    frustum.header = glyph.header
                    frustum.ns, frustum.id, frustum.type, frustum.action = 'actual_camera_frustum', 0, Marker.LINE_LIST, Marker.ADD
                    frustum.pose.orientation.w = 1.
                    frustum.scale.x = .018
                    set_color(frustum.color, [1., .65, .15, .9])
                    for a, b in ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)):
                        for index in (a, b):
                            value = ledger.pose[:3, :3] @ points[index] + ledger.pose[:3, 3]
                            frustum.points.append(Point(x=float(value[0]), y=float(value[1]), z=float(value[2])))
                    result.markers.append(frustum)
        text = Marker()
        text.header.frame_id = SCENE
        text.ns, text.id, text.type, text.action = 'truthful_status', 0, Marker.TEXT_VIEW_FACING, Marker.ADD
        text.pose.orientation.w = 1.
        text.pose.position.x, text.pose.position.y, text.pose.position.z = 2., -2., 1.8
        text.scale.z = .14
        set_color(text.color, [1., 1., .85, 1.])
        last = status.get('last_execution_event') or {}
        started = status.get('last_started_action') or {}
        counts = status['actor_counts_only_no_positions']
        text.text = ('%s | GT reference + executed camera\npose age %ss | active %s\nlast action %s | estimate r%s %s\npeople %s, distractors %s | %s' % (
            'LIVE' if self.args.mode == 'live' else 'RECORDED INSPECTION',
            'missing' if status['pose_source_age_s'] is None else '%.2f' % status['pose_source_age_s'],
            status['active_command_id'] or 'none',
            (started.get('action') or {}).get('kind', 'none'), status['estimated_revision'],
            'stale' if status['estimated_stale'] else 'unaligned',
            counts.get('human_count', '?'), counts.get('distractor_count', '?'),
            'actual bounds shown' if ledger.actor_display is not None else 'positions unavailable'))
        result.markers.append(text)
        return result


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
        epilog='Launcher: --rviz opens RViz; --rviz-view reference|estimated|both selects layouts (default reference).')
    parser.add_argument('--episode', required=True, help='Exact episode directory; files may not exist yet')
    parser.add_argument('--mesh', required=True, help='Prepared viewer-only apartment_viewer.dae')
    parser.add_argument('--mode', choices=['live', 'recorded-inspection'], default='live')
    parser.add_argument('--pose-hz', type=float, default=20.)
    parser.add_argument('--rgb-hz', type=float, default=10.)
    parser.add_argument('--max-path-points', type=int, default=4000)
    parser.add_argument('--frustum-m', type=float, default=.6)
    parser.add_argument('--world-labels', action='store_true', help='Optional world-space text; default status is shown in the fixed HUD')
    parser.add_argument('--diagnostic-images', action='store_true', help='Show recorded KF diagnostic images; enabled by the debug-recording launcher')
    parser.add_argument('--estimated', action='store_true', help='Publish explicitly decoded estimated pose in its independent gauge')
    parser.add_argument('--estimate-decoder', help='Explicit method plugin package.module:callable; required with --estimated')
    parser.add_argument('--map-decoder', help='Explicit CPU map-reader plugin package.module:callable; independent of --estimated')
    parser.add_argument('--intrinsics', nargs=6, type=float, metavar=('W', 'H', 'FX', 'FY', 'CX', 'CY'),
                        help='Actual simulator calibration; withheld rather than guessed when omitted')
    args = parser.parse_args(argv)
    if args.estimated and not args.estimate_decoder:
        parser.error('--estimated requires an explicit --estimate-decoder')
    if args.estimate_decoder and not args.estimated:
        parser.error('--estimate-decoder requires --estimated')
    if not 1 <= args.pose_hz <= 20 or not .1 <= args.rgb_hz <= 10 or not 1 <= args.max_path_points <= 10000:
        parser.error('viewer rates/path exceed bounds')
    if not np.isfinite(args.frustum_m) or not .01 <= args.frustum_m <= 5.:
        parser.error('frustum length must be finite and between .01 and 5 meters')
    if args.intrinsics and (not np.isfinite(args.intrinsics).all() or min(args.intrinsics[:4]) <= 0):
        parser.error('invalid actual camera calibration')
    return args


def main(argv=None):
    import sys
    raw = sys.argv if argv is None else [sys.argv[0], *argv]
    args = arguments(remove_ros_args(args=raw)[1:])
    rclpy.init(args=raw)
    node = None
    try:
        node = ObserverNode(args)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
