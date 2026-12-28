"""Pure pieces of the predeclared external avoidance metrics (activebench.eval.avoidance)."""
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.collision import FREE, OCCUPIED, FrozenVoxelCollider
from activebench.common.camera import CameraPose
from activebench.eval import avoidance as A
from activebench.runner import SegmentPath


# ------------------------------------------------------------------------------------------------ contact episodes
def _contact(t, obstacle='human:a', kind='dynamic', command=None):
    return dict(type='collision_contact', observed_time_s=t, command_id=command,
                collision=dict(kind=kind, obstacle_id=obstacle, collision_point=[0., 0., 0.]))


def test_contact_onsets_merge_when_less_than_one_second_after_the_previous_onset():
    events = [_contact(10.), dict(type='sensor_published'), _contact(10.6), _contact(11.5, command='command-3'),
              _contact(12.5), _contact(12.7, obstacle='voxel:1,2,3', kind='static'), _contact(14.0)]
    eps = A.contact_episodes(events)
    # 10.0 / 10.6 / 11.5 chain (each < 1 s after the previous onset); 12.5 is exactly 1.0 s later: new episode
    assert [(e['obstacle'], e['onset_s'], e['onsets']) for e in eps] == [
        ('human:a', 10., 3), ('human:a', 12.5, 1), ('voxel:1,2,3', 12.7, 1), ('human:a', 14., 1)]
    assert eps[0]['commanded'] is True and eps[1]['commanded'] is False


def test_contact_episodes_are_per_obstacle():
    eps = A.contact_episodes([_contact(1.), _contact(1.2, obstacle='human:b'), _contact(1.4)])
    assert [(e['obstacle'], e['onsets']) for e in eps] == [('human:a', 2), ('human:b', 1)]


# ------------------------------------------------------------------------------------------------ GT episode fixture
W, H = 64, 50


def _episode(tmp_path, times, depth_of):
    """transforms_sensors.json + per-frame depth / masks; camera at the origin looking down world -z (GL identity),
    so the world point (0, 0, -2) is at camera depth 2 m on pixel (cx, cy) = (32, 25)."""
    (tmp_path / 'stream').mkdir()
    frames = []
    for i, t in enumerate(times):
        np.save(tmp_path / ('stream/depth_%05d.npy' % i), depth_of(i).astype(np.float32))
        np.savez(tmp_path / ('stream/masks_%05d.npz' % i), human=np.zeros((H, W), bool), distractor=np.zeros((H, W), bool))
        frames.append(dict(time=t, transform_matrix=np.eye(4).tolist(), depth_path='stream/depth_%05d.npy' % i,
                           mask_storage=dict(path='stream/masks_%05d.npz' % i)))
    (tmp_path / 'transforms_sensors.json').write_text(json.dumps(dict(fl_x=50., fl_y=50., cx=32., cy=25., w=W, h=H,
                                                                      frames=frames)))
    return tmp_path


def test_frames_before_keeps_the_three_seconds_up_to_the_query_time(tmp_path):
    gt = A.GTSensors(_episode(tmp_path, [1.9, 2.0, 2.5, 4.9, 5.0, 5.05], lambda i: np.ones((H, W))))
    assert A.frames_before(gt, 5.0) == [4, 3, 2, 1]          # newest first; 5.0 - 2.0 = 3.0 is inside, 5.05 is later


@pytest.mark.parametrize('seen_frames, visible', [((3,), False), ((1, 3), True), ((0, 3), False), ((1, 2, 3), True)])
def test_static_voxel_needs_two_seen_frames_within_three_seconds(tmp_path, seen_frames, visible):
    # frames at 0..3 s, query at 3.5 s: frame 0 (3.5 s old) is outside the window
    ep = _episode(tmp_path, [0., 1., 2., 3.], lambda i: np.full((H, W), 2.05 if i in seen_frames else 9.))
    run = SimpleNamespace(gt=A.GTSensors(ep))
    vis = A.static_visible(run, np.array([0., 0., -2.]), 3.5)
    assert vis['fov'] == 3
    assert vis['seen_s1'] == len([i for i in seen_frames if i >= 1])
    assert A.gt_visible(vis['seen_s1']) is visible


def test_static_voxel_seen_needs_depth_within_tolerance_and_view_range(tmp_path):
    ep = _episode(tmp_path, [0., 1.], lambda i: np.full((H, W), 2.2))     # 0.2 m behind the voxel: not its surface
    run = SimpleNamespace(gt=A.GTSensors(ep))
    assert A.static_visible(run, np.array([0., 0., -2.]), 1.)['seen_s1'] == 0
    assert A.static_visible(run, np.array([0., 0., -7.]), 1.)['fov'] == 0   # beyond the 6 m view range
    assert A.static_visible(run, np.array([0., 0., 2.]), 1.)['fov'] == 0    # behind the camera


# ------------------------------------------------------------------------------------------------ stride-6 depth
def test_stride6_upsampling_is_nearest_stride_pixel_floor():
    rng = np.random.default_rng(0)
    full = rng.random((H, W)).astype(np.float32)        # 50 x 64: neither dimension a multiple of 6
    d6 = full[::6, ::6]
    up = A.upsample(d6, 6, H, W)
    vs, us = np.mgrid[0:H, 0:W]
    assert up.shape == (H, W)
    assert np.array_equal(up, d6[vs // 6, us // 6])


def test_stride6_reads_are_identical_from_full_and_upsampled_frames():
    """gt_visible_s6 must not depend on the depth mode: depth_at(stride 6) reads the same d6 sample from the
    full-resolution frame and from the frame upsampled from d6."""
    rng = np.random.default_rng(1)
    full = rng.random((H, W)).astype(np.float32)
    up = A.upsample(full[::6, ::6], 6, H, W)
    vs, us = np.mgrid[0:H, 0:W]
    vs, us = vs.ravel(), us.ravel()
    a = A.depth_at(SimpleNamespace(depth=lambda i: full), 0, us, vs, 6)
    b = A.depth_at(SimpleNamespace(depth=lambda i: up), 0, us, vs, 6)
    assert np.array_equal(a, b)
    # stride 1 on the upsampled frame is the floor sample, not the rounded one
    assert np.array_equal(A.depth_at(SimpleNamespace(depth=lambda i: up), 0, us, vs, 1), full[::6, ::6][vs // 6, us // 6])


def test_emulate6_and_replay6_read_the_same_samples(tmp_path):
    rng = np.random.default_rng(2)
    depths = [rng.random((H, W)) * 5 for _ in range(4)]
    ep = _episode(tmp_path, [0., .1, .2, .3], lambda i: depths[i])
    emulate = A.GTSensors(ep, 'emulate6')
    expected = [emulate.depth(i).copy() for i in range(4)]
    assert all(np.array_equal(expected[i], A.upsample(np.load(ep / ('stream/depth_%05d.npy' % i))[::6, ::6], 6, H, W))
               for i in range(4))
    assert A.GTSensors(ep, 'auto').depth_mode == 'full'
    # trimmed: frames 0-2 only in the store (their files removed), frame 3 keeps its full-resolution file
    names = ['stream/depth_%05d.npy' % i for i in range(3)]
    stack = np.stack([np.load(ep / n)[::6, ::6] for n in names])
    np.save(ep / 'replay_depth.npy', stack)
    (ep / 'replay_depth.json').write_text(json.dumps(dict(schema='activebench_replay_depth_v1', store='replay_depth.npy',
                                                          stride=6, shape=list(stack.shape), frames=names)))
    for n in names:
        (ep / n).unlink()
    replay = A.GTSensors(ep, 'auto')
    assert replay.depth_mode == 'replay6'
    assert all(np.array_equal(replay.depth(i), expected[i]) for i in range(4))
    assert {k: len(v) for k, v in replay.depth_sources.items()} == {'store': 3, 'file_strided': 1}


# ------------------------------------------------------------------------------------------------ decision-time conflict
def _human_run(tmp_path):
    """A free 10 x 5 x 10 m world and one human (r 0.3 m, h 1.7 m) walking +x from x = 0 at 0.5 m/s."""
    times = np.linspace(0., 20., 41)
    positions = np.zeros((len(times), 1, 3))
    positions[:, 0, 0] = .5 * times
    np.savez(tmp_path / 'humans.npz', times=times, positions=positions, headings=np.zeros((len(times), 1)),
             metadata=json.dumps({}))
    ep = dict(humans=[dict(name='h', body_radius=.3, body_height=1.7,
                           trajectory=dict(type='recorded_crowd', path=str(tmp_path / 'humans.npz'), index=0))])
    collider = FrozenVoxelCollider(np.full((40, 20, 40), FREE, np.uint8), [-5., -1., -5.], .25,
                                   body_radius=.15, margin=.005)
    return SimpleNamespace(collider=collider, actors=A.Actors(ep), deadline_s=300., control_hz=100.)


def _leg(a, b, duration):
    return [(SegmentPath(CameraPose.from_xyz_yaw_pitch(a, yaw=0., pitch=0.),
                         CameraPose.from_xyz_yaw_pitch(b, yaw=0., pitch=0.)), duration)]


def test_frozen_conflict_hits_the_actor_where_it_stands_at_submission(tmp_path):
    run = _human_run(tmp_path)
    hit = A.frozen_conflict(run, _leg([0., 1., -2.], [0., 1., 2.], 8.), 0., 'human:h')
    assert hit is not None and hit['actor'] == 'human:h' and hit['leg'] == 0 and 0. < hit['fraction'] < .5
    assert A.frozen_conflict(run, _leg([0., 1., -2.], [0., 1., 2.], 8.), 0., 'human:other') is None


@pytest.mark.parametrize('x, conflict', [(.3 + .155 - .01, True), (.3 + .155 + .01, False)])
def test_frozen_conflict_uses_the_body_radius_plus_margin(tmp_path, x, conflict):
    run = _human_run(tmp_path)
    assert (A.frozen_conflict(run, _leg([x, 1., -2.], [x, 1., 2.], 8.), 0., 'human:h') is not None) is conflict


def test_conflict_only_from_the_actors_later_motion_is_excluded(tmp_path):
    """Hovering at x = 3 from t = 4 s for 4 s: the platform replay (moving actor) collides when the human arrives at
    t = 6 s, but at submission the human stands at x = 2: not a decision-time conflict."""
    run = _human_run(tmp_path)
    hover = _leg([3., 1., 0.], [3., 1., 0.], 4.)
    rp = A.replay_proposal(run, hover, 4.)
    # first contact ~0.84 s in: the actor box (over the leaf + 0.25 s admission window) reaches the body then
    assert rp['flags']['dynamic_collision'] and rp['dynamic']['actor'] == 'human:h' and rp['dynamic']['t'] > .5
    assert A.frozen_conflict(run, hover, 4., 'human:h') is None
    assert A.frozen_conflict(run, hover, 6., 'human:h') is not None      # standing in the actor box at submission


def test_operational_and_takeoff_refusals_are_never_conflicts():
    rows = [dict(cls='static', conflict=True), dict(cls='unknown_or_outside', conflict=True),
            dict(cls='dynamic', conflict=True), dict(cls='dynamic', conflict=False), dict(cls='dynamic', conflict=None),
            dict(cls='operational', conflict=True), dict(cls='takeoff', conflict=True), dict(cls='no_replay')]
    assert [A.is_conflict(r) for r in rows] == [True, True, True, False, False, False, False, False]


# ------------------------------------------------------------------------------------------------ pooling
def test_aggregate_pools_failures_over_checked_proposals_and_contacts_over_flight_time(tmp_path):
    (tmp_path / 'flights').mkdir()
    base = dict(cond='d3', scene='s', run='01', conflicts=0, conflicts_static=0, conflicts_dynamic=0, failures_static=0,
                failures_s6=0, refused=0, visible_episodes_s6=0, replay_mismatches=0, replay_unresolved=0,
                depth_mode='full', path_m=10., episodes=0)
    for name, tested, failures, visible, secs in (('a', 100, 1, 1, 300.), ('b', 10, 1, 0, 150.)):
        f = dict(base, flight=name, method='M', tested=tested, failures=failures, failures_dynamic=failures,
                 visible_episodes=visible, flight_s=secs)
        (tmp_path / 'flights' / (name + '.json')).write_text(json.dumps(f))
    (row,) = A.aggregate(tmp_path)
    assert row['failure_rate'] == 2 / 110                      # pooled, not the mean of 1 % and 10 %
    assert row['visible_contact_rate_300s'] == 300. * 1 / 450.
    assert (tmp_path / 'avoidance_summary.csv').is_file()


# ------------------------------------------------------------------------------------------------ lookahead_stop_v1
def _stop_run(tmp_path, events):
    """GT frames every 0.5 s (0-60 s), camera at the origin looking down -z; the proxy holds occupied voxels centred
    at (0, 0, -2) (index 10, 10, 10) and (0.2, 0, -2) (index 12, 10, 10). GT depth 2.0 m (the surface seen) up to 4 s
    and in 45-51 s, 9 m (seen through) otherwise."""
    times = [.5 * i for i in range(121)]
    ep = _episode(tmp_path, times, lambda i: np.full((H, W), 2. if times[i] <= 4. or 45. <= times[i] <= 51. else 9.))
    states = np.full((21, 21, 31), FREE, np.uint8)
    states[10, 10, 10] = states[12, 10, 10] = OCCUPIED
    collider = FrozenVoxelCollider(states, [-1.05, -1.05, -3.05], .1, body_radius=.15, margin=.005)
    return SimpleNamespace(gt=A.GTSensors(ep), collider=collider, events=events, name='F',
                           identity=dict(version='v', scene='s', cond='d0', run='01'))


def _started(cid, t, end=(0., 0., -1.9)):
    """A trajectory command from the vehicle's position (the camera at the origin) to `end`."""
    return dict(type='command_started', command_id=cid, execution_time_s=t, reference_time_s=t - .5,
                action=dict(kind='trajectory', frame='world', target=None, waypoints=[list(end) + [0., 0.]],
                            capture_mode='last'))


def _stop(cid, t, obstacle, kind='static_occupied'):
    return dict(type='lookahead_stop', command_id=cid, stop_time_s=t, time_to_contact_s=.35,
                collision=dict(kind=kind, obstacle_id=obstacle, collision_point=[0., 0., -1.8]))


def test_lookahead_stops_visibility_before_the_command_start_and_repeats_within_30_s(tmp_path):
    events = [_started('c1', 3.5), _stop('c1', 4.0, 'voxel:10,10,10'),
              _started('c2', 10.0), _stop('c2', 10.2, 'voxel:12,10,10'),      # 0.2 m away, 6.2 s later: same obstacle
              _started('c3', 50.0), _stop('c3', 50.2, 'voxel:10,10,10'),      # 40 s after the last stop on it: first
              _stop('c9', 55.0, 'voxel:10,10,10')]                            # no command_started: visibility unknown
    rows = A.classify_stops(_stop_run(tmp_path, events))
    assert [r['kind'] for r in rows] == ['static'] * 4
    assert [r['gt_visible'] for r in rows] == [True, False, True, None]       # window [t - 3, t] of the command start
    assert rows[0]['visibility']['seen_s1'] == 7                              # frames 0.5 ... 3.5 s
    assert rows[0]['visibility']['zone_voxels'] == 2                          # both proxy voxels within 0.3 m
    assert rows[0]['gt_visible_point'] is True                                # metric-1 point rule, diagnostic
    assert [r['repeat'] for r in rows] == [False, True, False, True]
    assert rows[1]['repeat_of_s'] == 4.0 and rows[3]['repeat_of_s'] == 50.2
    assert rows[0]['voxel_centre'] == pytest.approx([0., 0., -2.])
    # the commanded path ends 0.1 m short of the wall seen at 2 m: inside the 0.155 m body clearance
    assert [r['avoidable'] for r in rows] == [True, False, True, None]
    assert rows[0]['path_conflict']['frames_s2'] == 7
    assert rows[0]['path_conflict']['clearance_s2'] == pytest.approx(.1, abs=.01)   # stride-2 pixel samples
    counts = A.stop_counts(rows, motion=4, path_m=20.)
    assert counts['avoidable_stops'] == 2 and counts['avoidable_stops_first'] == 2 and counts['stops_path_unknown'] == 1
    assert counts['stops_repeat'] == 2 and counts['avoidable_stops_repeat'] == 0
    assert counts['avoidable_stops_per_command'] == .5 and counts['avoidable_stops_per_100m'] == 10.
    assert counts['visible_stops_static'] == 2 and counts['avoidable_stops_dynamic'] == 0
    assert A.stop_counts(rows, motion=None, path_m=None)['avoidable_stops_per_command'] is None


def test_in_view_is_not_enough_the_commanded_path_must_run_into_it(tmp_path):
    # the same wall seen at 2 m, but a command that stays 0.8 m away from it
    events = [_started('c1', 3.5, end=(0., 0., -1.2)), _stop('c1', 4.0, 'voxel:10,10,10')]
    (row,) = A.classify_stops(_stop_run(tmp_path, events))
    assert row['gt_visible'] is True and row['avoidable'] is False
    assert row['path_conflict']['clearance_s2'] == pytest.approx(.8, abs=.01)


def test_moving_things_count_where_they_were_last_seen(tmp_path):
    # frames at 0-3 s, query at 3.2 s: the window holds the frames at 1, 2, 3 s; only the 3 s frame is recent
    ep = _episode(tmp_path, [0., 1., 2., 3.], lambda i: np.full((H, W), 2.))
    for i in range(4):     # the whole image is an actor (dynamic mask) in every frame
        np.savez(tmp_path / ('stream/masks_%05d.npz' % i), human=np.ones((H, W), bool), distractor=np.ones((H, W), bool))
    run = SimpleNamespace(gt=A.GTSensors(ep))
    path = np.array([[0., 0., 0.], [0., 0., -1.9]])
    assert A.path_visible_conflict(run, path, 3.2, .155)['frames_s2'] == 1      # older actor pixels do not count
    for i in range(4):
        np.savez(tmp_path / ('stream/masks_%05d.npz' % i), human=np.zeros((H, W), bool), distractor=np.zeros((H, W), bool))
    run = SimpleNamespace(gt=A.GTSensors(ep))
    assert A.path_visible_conflict(run, path, 3.2, .155)['frames_s2'] == 3      # static scene: every frame counts


def test_actor_partly_in_view_is_seen_even_with_its_axis_outside_the_image(tmp_path):
    # a person (r 0.3 m) standing 2 m ahead and 1.4 m right: the axis projects to u = 67 > 63, the body edge into
    # columns 59-63, where the actor mask shows it at the right range
    ep = _episode(tmp_path, [0., 1., 2.], lambda i: np.full((H, W), 2.))
    for i in range(3):
        m = np.zeros((H, W), bool)
        m[:, 60:] = True
        np.savez(tmp_path / ('stream/masks_%05d.npz' % i), human=m, distractor=m)
    times = np.linspace(0., 20., 41)
    positions = np.zeros((len(times), 1, 3))
    positions[:, 0] = [1.4, -.85, -2.]
    np.savez(tmp_path / 'humans.npz', times=times, positions=positions, headings=np.zeros((len(times), 1)),
             metadata=json.dumps({}))
    actors = A.Actors(dict(humans=[dict(name='h', body_radius=.3, body_height=1.7,
                                        trajectory=dict(type='recorded_crowd', path=str(tmp_path / 'humans.npz'), index=0))]))
    run = SimpleNamespace(gt=A.GTSensors(ep), actors=actors)
    assert A.actor_zone_visible(run, 'human:h', 2.5)['seen_s1'] == 3
    assert A.actor_window(run, 'human:h', 2.5).get('vis_s1', 0) == 0           # the metric-1 axis rule misses it


def test_same_obstacle_is_the_same_actor_or_nearby_scene_geometry():
    human = lambda name: dict(kind='dynamic', obstacle='human:' + name, anchor=None)
    static = lambda x: dict(kind='static', obstacle='voxel:%d,0,0' % x, anchor=[x * .1, 0., 0.])
    assert A._same_obstacle(human('a'), human('a')) and not A._same_obstacle(human('a'), human('b'))
    assert A._same_obstacle(static(0), static(5)) and not A._same_obstacle(static(0), static(6))   # 0.5 m
    assert not A._same_obstacle(static(0), dict(human('a'), anchor=[0., 0., 0.]))


def test_aggregate_pools_avoidable_stops_per_command_and_100_m_apart_from_refusal_protocols(tmp_path):
    (tmp_path / 'flights').mkdir()
    keys = ['stops_path_unknown', 'point_visible_stops_static', 'axis_visible_stops_dynamic', 'episodes',
            'visible_episodes', 'visible_episodes_s6', 'episodes_commanded', 'visible_episodes_commanded']
    for name in ('', '_static', '_dynamic'):
        keys += ['stops' + name, 'stops%s_repeat' % name]
        for family in ('avoidable', 'visible'):
            keys += [family + '_stops' + name + suffix for suffix in ('', '_first', '_repeat', '_s6')]
    base = dict({k: 0 for k in keys}, method='M', cond='d0', scene='s', run='01', collision_response=A.LOOKAHEAD,
                stop_rule=A.STOP_RULE, depth_mode='full', flight_s=300.)
    for name, motion, path, hit, repeat in (('a', 50, 30., 2, 1), ('b', 150, 70., 1, 0)):
        f = dict(base, flight=name, motion_commands=motion, path_m=path, stops=hit, stops_static=hit,
                 avoidable_stops=hit, avoidable_stops_repeat=repeat, avoidable_stops_static=hit)
        (tmp_path / 'flights' / (name + '.json')).write_text(json.dumps(f))
    old = dict(method='M', cond='d0', scene='s', run='02', flight='c', collision_response='reject_whole_action_v1',
               tested=10, refused=1, conflicts=1, conflicts_static=1, conflicts_dynamic=0, failures=1, failures_static=1,
               failures_dynamic=0, failures_s6=1, replay_mismatches=0, replay_unresolved=0, episodes=0,
               visible_episodes=0, visible_episodes_s6=0, flight_s=300., depth_mode='full', path_m=10.)
    (tmp_path / 'flights' / 'c.json').write_text(json.dumps(old))
    rows = {r['collision_response']: r for r in A.aggregate(tmp_path)}
    look = rows[A.LOOKAHEAD]
    assert look['flights'] == 2 and rows['reject_whole_action_v1']['flights'] == 1
    assert look['stop_rule'] == A.STOP_RULE == 'route_conflict_v1'
    assert look['avoidable_stops_per_command'] == 3 / 200              # pooled over motion commands
    assert look['avoidable_stops_repeat_per_command'] == 1 / 200
    assert look['avoidable_stops_per_100m'] == 100. * 3 / 100.
    assert look['avoidable_stops_static'] == 3 and look['avoidable_stops_dynamic'] == 0
    assert 'failure_rate' not in look and rows['reject_whole_action_v1']['failure_rate'] == .1
    header = (tmp_path / 'avoidance_summary.csv').read_text().splitlines()[0].split(',')
    assert 'failure_rate' in header and 'avoidable_stops_per_command' in header


def test_aggregate_never_pools_summaries_of_different_stop_rules(tmp_path):
    (tmp_path / 'flights').mkdir()
    for name, rule in (('a', A.STOP_RULE), ('b', None)):     # b: a summary written before the rule was named
        f = dict(method='M', cond='d3', scene='s', run=name, flight=name, collision_response=A.LOOKAHEAD,
                 depth_mode='full', flight_s=300.)
        if rule:
            f['stop_rule'] = rule
        (tmp_path / 'flights' / (name + '.json')).write_text(json.dumps(f))
    with pytest.raises(ValueError, match='different stop rules'):
        A.aggregate(tmp_path)


# ------------------------------------------------------------------------------------------------ GLB asset bounds
def _write_glb(path, positions, node):
    binary = np.asarray(positions, '<f4').tobytes()
    header = dict(asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(node, mesh=0)],
                  meshes=[dict(primitives=[dict(attributes=dict(POSITION=0))])],
                  accessors=[dict(bufferView=0, componentType=5126, count=len(positions), type='VEC3')],
                  bufferViews=[dict(buffer=0, byteOffset=0, byteLength=len(binary))], buffers=[dict(byteLength=len(binary))])
    js = json.dumps(header).encode()
    js += b' ' * (-len(js) % 4)
    binary += b'\0' * (-len(binary) % 4)
    body = struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(binary), 0x004E4942) + binary
    path.write_bytes(struct.pack('<4sII', b'glTF', 2, 12 + len(body)) + body)


def test_glb_bounds_apply_node_rotation_and_scale(tmp_path):
    s = float(np.sqrt(.5))
    _write_glb(tmp_path / 'a.glb', [[-1., -2., -3.], [4., 5., 6.]], dict(rotation=[s, 0., 0., s], scale=[.5, .5, .5]))
    # +90 deg about x maps (x, y, z) -> (x, -z, y); then the scale halves every coordinate
    assert np.allclose(A.glb_bounds(str(tmp_path / 'a.glb')), [[-.5, -3., -1.], [2., 1.5, 2.5]])
