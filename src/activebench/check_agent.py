"""Exercise the actual method worker on one synthetic observation, with no simulator."""
from pathlib import Path
import tempfile
import time

import numpy as np
from PIL import Image

from activebench.api import AgentAction, MethodInfo, Observation, provision_observation
from activebench.common.camera import CameraIntrinsics, CameraPose
from activebench.episode import AgentMotionModel
from activebench.imu import ImuRecorder, SyntheticImuConfig
from activebench.realtime_protocol import SensorPacket, embodiment_limits
from activebench.realtime_rpc import RealtimeProcessProxy


def observation(root, info):
    k = CameraIntrinsics.from_hfov(160, 120, 75.)
    rgb = np.zeros((k.height, k.width, 3), dtype=np.uint8)
    rgb[::4, :k.width // 2] = [240, 160, 32]
    depth = np.full((k.height, k.width), 2., np.float32)
    rgb_file, depth_file = root / "rgb.png", root / "depth.npy"
    Image.fromarray(rgb).save(rgb_file)
    np.save(depth_file, depth)
    # A stationary camera. Both 100 Hz samples are available at t=20 ms.
    imu = ImuRecorder(SyntheticImuConfig(synthesis="causal_delayed_centered_v2"), seed=0)
    obs = Observation(rgb, CameraPose.from_xyz_yaw_pitch([0, 0, 0]), .02, k, depth,
                      rgb_path=str(rgb_file), depth_path=str(depth_file),
                      imu_samples=[[t, 0, 0, 0, 0, -9.81, 0] for t in (0., .01)],
                      imu_calibration=imu.calibration())
    return provision_observation(obs, info)


def wait_for(proxy, kind, deadline):
    while time.monotonic() < deadline:
        for event in proxy.poll_events():
            if event["type"] == "error":
                raise RuntimeError(event["message"])
            if event["type"] == kind:
                return event
        time.sleep(.002)
    raise TimeoutError(f"Timed out waiting for {kind} on one synthetic frame")


def exercise(proxy, root):
    limits = embodiment_limits(AgentMotionModel())
    ready = proxy.initialize(seed=0, input_mode="minimal", timeout_s=15.,
                             embodiment=limits, embodiment_policy="native_optional_v1")
    info = MethodInfo(**ready["info"])
    if info.required_services:
        raise ValueError(f"Use a real scene to check services {info.required_services}")
    obs = observation(root, info)
    inputs = dict(mode="minimal", rgb="simulator" if info.needs_rgb else "withheld",
                  intrinsics="simulator_calibration" if info.needs_intrinsics else "withheld",
                  pose="gt" if info.pose_access == "gt" else "withheld",
                  depth="gt" if info.needs_depth else "withheld",
                  imu="causal_executed_kinematic_sensor" if info.needs_imu else "withheld",
                  oracle_services={})
    deadline = time.monotonic() + 10.
    state = None
    caps = ready["capabilities"]
    streaming = caps["execution"] == "streaming"
    if streaming:
        wire = obs.to_dict()
        calibration = dict(camera_intrinsics=wire["intrinsics"], imu_calibration=wire["imu_calibration"])
        proxy.begin_episode(dict(protocol="realtime_wall_v1", epoch_monotonic_s=time.monotonic() - obs.time,
                                 deadline_monotonic_s=deadline, embodiment=limits,
                                 input_contract=inputs, calibrations={"camera": calibration}))
        packet = SensorPacket(0, obs.time, time.monotonic(), "camera", obs.rgb_path or "", "", "frame-0", 0)
        proxy.publish_sensor(dict(packet.to_dict(), packet_id=f"{proxy.episode_id}:sensor:0", observation=wire))
        if caps["plan_without_state"]:
            wait_for(proxy, "sensor_ack", deadline)
        else:
            publication = wait_for(proxy, "state", deadline)["publication"]
            if not publication["ready_for_planning"]:
                raise ValueError("This agent needs more than one frame to initialize. Try a short flight.")
            state = publication["state_ref"]
    request = dict(request_id="check-0", anchor_id="frame-0", motion_generation=0,
                   submitted_monotonic_s=time.monotonic(), deadline_monotonic_s=deadline,
                   reference_time_s=obs.time, state_ref=state)
    proxy.submit_act(obs, request)
    action = AgentAction.from_dict(wait_for(proxy, "action", deadline)["action"])
    if streaming:
        proxy.end_input(0)
        wait_for(proxy, "end_of_input_ack", deadline)
    return info, caps["execution"], inputs, ready["factory_inputs"], action, state


def check(factory, python, options):
    with tempfile.TemporaryDirectory(prefix="activebench-check-") as directory:
        root = Path(directory)
        method = root / "method"
        params = dict(options, seed=0, max_sim_time=10., max_captures=1, output_dir=str(method),
                      scene_bbox=[[-20., -5., -20.], [20., 5., 20.]], start_pose=[0.] * 5,
                      width=160, height=120, hfov=75., uav_min_translation_m=0.)
        proxy = RealtimeProcessProxy(factory, params, python, state_root=method, output_dir=root / "worker",
                                     env={"CUDA_VISIBLE_DEVICES": "", "PYTHONNOUSERSITE": "1"}, setup_timeout_s=15.)
        try:
            info, execution, inputs, receipt, action, state = exercise(proxy, root)
        except Exception as error:
            log = root / "worker/realtime-worker.stderr.log"
            detail = log.read_text(errors="replace")[-1200:] if log.exists() else ""
            raise RuntimeError(f"{error}\n{detail}".strip()) from error
        finally:
            cleanup = proxy.close()
        if (cleanup.get("returncode") != 0 or not cleanup.get("reaped") or
                not cleanup.get("threads_stopped") or cleanup.get("remaining_owned_pids") or
                (cleanup.get("worker_cleanup") or {}).get("clean") is False):
            raise RuntimeError("The method worker did not exit cleanly")
    labels = {"rgb": "RGB", "intrinsics": "intrinsics", "pose": "GT pose", "depth": "GT depth", "imu": "IMU"}
    fields = [label for key, label in labels.items() if inputs[key] != "withheld"]
    print(f"{info.name} · {execution.removeprefix('legacy_')} · synthetic observation")
    print(f"Python      {python}")
    print(f"Inputs      {', '.join(fields) or 'none'}")
    print(f"Priors      {', '.join(info.required_priors) or 'none'}")
    print(f"Factory     {', '.join(receipt['delivered_keys']) or 'no privileged inputs'}")
    if state:
        print(f"State       revision {state['revision']}, anchored at {state['source_watermark_s']:.3f} s")
    kind = "move_rel" if action.kind == "move_to" and action.frame == "camera" else action.kind
    details = f"{len(action.waypoints)} waypoints" if action.waypoints else action.frame
    print(f"Action      {kind} ({details})")
    print("Worker exited cleanly.")
