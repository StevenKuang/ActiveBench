"""RGB + IMU scan. Perception publishes a small immutable state for each frame."""
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import threading
import time

import numpy as np

from activebench.api import AgentAction, MethodInfo, Observation
from activebench.realtime_protocol import PlanningAnchor, StatePublication, StateRef


class StreamingScan:
    def __init__(self, options):
        self.directory = Path(options["output_dir"]) / "scan"
        self.turn = math.radians(float(options.get("turn_deg", 25)))
        if not 0 < self.turn <= math.pi / 2:
            raise ValueError("turn_deg must be in (0, 90]")

    def info(self):
        return MethodInfo("streaming_agent", needs_rgb=True, needs_intrinsics=False,
                          needs_imu=True, needs_depth=False, pose_access="none")

    def perceive(self, obs: Observation):
        # Replace this with your estimator. Only this thread updates it.
        gray = obs.rgb[::8, ::8].astype(float).mean(axis=2)
        texture = np.abs(np.diff(gray, axis=1)).mean()
        self.texture = .7 * self.texture + .3 * float(texture)
        # Adjacent packets can share an IMU sample. Do not integrate it twice.
        rows = obs.imu_samples
        new = rows[rows[:, 0] > self.last_imu_time]
        if len(new):
            self.last_imu_time = float(new[-1, 0])
            self.spin = float(np.linalg.norm(new[:, 1:4], axis=1).mean())
        return {"texture": self.texture, "spin_rad_s": self.spin}

    def plan(self, observation: Observation, *, state_ref, request):
        # The planner runs concurrently. Read the exact revision tied to this camera.
        if self.active_command:
            return AgentAction.keep()
        state = json.loads(Path(state_ref["payload_ref"]).read_text())
        # Take smaller angular steps when the view is detailed or the camera is rotating.
        scale = 1 + state["texture"] / 25 + state["spin_rad_s"]
        return AgentAction.move_rel([0, 0, 0], dyaw=self.turn / scale)

    def on_action_feedback(self, feedback):
        if feedback["event"] == "command_started":
            self.active_command = feedback["command_id"]
        elif feedback["event"] in ("command_completed", "command_expired"):
            if feedback["command_id"] == self.active_command:
                self.active_command = None

    # ActiveBench lifecycle. Keep sensor reception short and never block the planner.
    def realtime_capabilities(self):
        return dict(execution="streaming", streaming_api="activebench_streaming_v1",
                    action_feedback=True, compute_control=True, plan_without_state=False)

    def reset(self, seed, task=None):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.texture = self.spin = 0.
        self.last_imu_time = -1.
        self.active_command = None
        self.condition = threading.Condition()
        self.frames, self.controls = deque(), deque()
        self.enabled, self.closing, self.ended = True, False, False
        self.thread = None

    def start_streaming(self, *, emit_state, emit_control, emit_error):
        self.emit_state, self.emit_control, self.emit_error = emit_state, emit_control, emit_error

    def begin_episode(self, context):
        self.deadline = context["deadline_monotonic_s"]
        self.thread = threading.Thread(target=self.consume, name="scan-perception")
        self.thread.start()

    def enqueue_sensor(self, packet):
        with self.condition:
            if self.ended or len(self.frames) >= 32:
                raise RuntimeError("Sensor input closed or scan queue full")
            self.frames.append(packet)
            self.condition.notify()

    def set_compute_enabled(self, enabled, control_id):
        with self.condition:
            self.controls.append((enabled, control_id))
            self.condition.notify()

    def consume(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.closing or self.controls or
                                            (self.enabled and self.frames))
                    if self.closing:
                        return
                    control = self.controls.popleft() if self.controls else None
                    if control is None:
                        packet = self.frames.popleft()
                # Emit callbacks outside the lock. Only the perception thread may publish.
                if control is not None:
                    self.enabled, control_id = control
                    self.emit_control(dict(control_id=control_id, compute_enabled=self.enabled,
                                           quiescent=not self.enabled))
                elif time.monotonic() < self.deadline:
                    state = self.perceive(Observation.from_dict(packet["observation"]))
                    self.publish(packet, state)
        except Exception as error:
            self.emit_error(str(error))

    def publish(self, packet, state):
        seq = packet["sequence"]
        anchor = PlanningAnchor(packet["controller_anchor_id"], packet["measurement_time_s"],
                                packet["motion_generation"])
        path = self.directory / f"{seq:06d}.json"
        data = json.dumps(state, allow_nan=False).encode()
        with path.open("xb") as file:
            file.write(data)
        completed = time.monotonic()
        digest = hashlib.sha256(data).hexdigest()
        published = time.monotonic()
        if published < self.deadline:
            ref = StateRef(seq + 1, anchor.measurement_time_s, completed, published, str(path))
            self.emit_state(StatePublication(ref, anchor, seq, "json", digest, True).to_dict())

    def end_input(self, last_sequence):
        with self.condition:
            self.ended = True

    def close_streaming(self, *, deadline_monotonic_s):
        with self.condition:
            self.closing = True
            self.condition.notify()
        if self.thread is not None:
            self.thread.join(max(0., deadline_monotonic_s - time.monotonic()))
        stopped = self.thread is None or not self.thread.is_alive()
        return dict(method_threads_stopped=stopped, perception_stopped=stopped)


def build(options):
    return StreamingScan(options)
