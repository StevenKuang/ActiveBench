"""Small deterministic owner fixture extracted from preserved runtime contracts."""
from dataclasses import asdict
import hashlib
import threading
import numpy as np
from activebench.api import AgentAction, MethodInfo
from activebench.common.camera import CameraIntrinsics, CameraPose
from activebench.episode import EpisodeSpec
from activebench.realtime_runner import run_realtime_episode
from activebench.realtime_protocol import PROTOCOL, PlanningAnchor, StatePublication, StateRef

class Clock:
    def __init__(self):
        self.now = 100.
    def __call__(self):
        return self.now
    def sleep(self, duration):
        self.now += duration

class Sim:
    def __init__(self, clock=None, render_cost=0):
        self.clock, self.render_cost = clock, render_cost
        self.intrinsics = CameraIntrinsics.from_hfov(4, 3, 90)
        self.observed, self.service_threads = [], []
    def start_pose(self):
        return CameraPose.from_xyz_yaw_pitch([0, 0, 0])
    def observe(self, pose, stamp, include_mask=False):
        self.observed.append((stamp, pose.as_list(), threading.get_ident()))
        if self.clock:
            self.clock.sleep(self.render_cost)
        return dict(rgb=np.full((3, 4, 3), int(stamp * 100) % 256, np.uint8),
                    depth=np.ones((3, 4), np.float32), distractor_mask=np.zeros((3, 4), bool))
    def query_depth(self, pose, stamp):
        self.service_threads.append(threading.get_ident())
        if self.clock:
            self.clock.sleep(.25)
        return np.ones((3, 4), np.float32)

class Transport:
    def __init__(self, clock, actions, latencies, info=None, query=False):
        self.clock, self.actions, self.latencies = clock, iter(actions), iter(latencies)
        self.info = info or MethodInfo("script", pose_access="none")
        self.pending = None
        self.observations, self.requests, self.query_replies = [], [], []
        self.closed, self.query, self.query_sent = False, query, False
    def initialize(self, **kwargs):
        self.clock.sleep(3.)
        return dict(info=asdict(self.info), capabilities=dict(execution="legacy_blocking", bundled_diagnostics=True,
            legacy_observation_contract="latest_periodic_v1", legacy_observation_contract_source="method_hook"), setup_wall_s=3.)
    def submit_act(self, observation, request):
        assert self.pending is None
        self.observations.append(observation); self.requests.append(dict(request))
        self.pending = dict(request=request, action=next(self.actions).to_dict(),
                            at=self.clock() + next(self.latencies))
    def poll_events(self):
        if self.pending and self.query and not self.query_sent:
            self.query_sent = True
            return [dict(type="query", request_id=self.pending["request"]["request_id"], query_id="q1",
                         request=dict(service="candidate_depth", c2w_cv=np.eye(4).tolist()))]
        if self.pending and self.clock() >= self.pending["at"] - 1e-9:
            pending, self.pending = self.pending, None
            return [dict(type="action", request_id=pending["request"]["request_id"], request=pending["request"],
                         action=pending["action"], created_monotonic_s=pending["at"], received_monotonic_s=self.clock())]
        return []
    def reply_query(self, query_id, **payload):
        self.query_replies.append((query_id, payload))
    def cancel(self, reason):
        self.cancel_reason = reason
    def close(self, **kwargs):
        self.closed = True
        return {"closed": True, "remaining_owned_pids": [], "reaped": True, "threads_stopped": True}

# The fake Clock drives the owner loop; the asynchronous writer children
# (the platform default since 2026-11-06) use the real monotonic clock for
# their setup/close deadlines. Fake-clock fixtures therefore state the inline
# policy unless a test selects a writer policy itself.
INLINE = {"capture_persistence_policy": "inline_v1"}


def inline(runtime=None):
    """Realtime settings for a fake-clock runner: inline persistence unless stated."""
    return {**INLINE, **(runtime or {})}


def specification(**runtime):
    spec = EpisodeSpec.from_dict({"habitat": {"scene_path": "/tmp/fake.glb"},
        "motion": {"speed": 1.}, "episode": {"max_captures": 10, "max_sim_time": 2.,
        "capture_cost": 0., "reconstruction_interval": .1, "stream_observations": True}})
    spec.clock_mode = PROTOCOL
    spec.realtime = inline(runtime)
    return spec

def run(tmp_path, *, actions, latencies, runtime=None, render_cost=0, imu=False, query=False, info=None, **spec_changes):
    clock = Clock(); sim = Sim(clock, render_cost)
    spec = specification(**(runtime or {}))
    if imu:
        from activebench.imu import SyntheticImuConfig
        spec.imu = SyntheticImuConfig(synthesis="causal_delayed_centered_v2")
    for k, v in spec_changes.items():
        setattr(spec, k, v)
    transport = Transport(clock, actions, latencies, info, query)
    manifest = run_realtime_episode(spec, transport, tmp_path, sim, clock=clock, sleep=clock.sleep)
    return manifest, transport, sim, clock


def publication_fixture(tmp_path):
    root = tmp_path / "method"; root.mkdir()
    path = root / "revision-1.json"; path.write_text('{"pose":"estimated","depth":"owned"}')
    anchor = PlanningAnchor("rgb-0", .5, 3)
    publication = StatePublication(StateRef(1, .5, 100.6, 100.7, path.name), anchor, 0,
                                   "fixture_estimate_v1", hashlib.sha256(path.read_bytes()).hexdigest(), True)
    catalog = {"rgb-0": dict(anchor=anchor, sequence=0, availability_monotonic_s=100.5,
                            ack_received_monotonic_s=100.9)}
    options = dict(epoch=100., received_monotonic_s=101., delivered_anchors=catalog,
        highest_revision=-1, highest_consumed_sequence=-1, payload_root=root,
        used_payload_paths=set(), max_payload_bytes=1024)
    return publication, path, options
