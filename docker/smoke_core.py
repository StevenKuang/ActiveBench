#!/usr/bin/env python3
"""Self-test of the ActiveBench core image.

Checks the imports the realtime runtime needs, then renders RGB frames of the packaged
apartment_1 stage with habitat-sim and requires a hardware NVIDIA OpenGL renderer
(a Mesa/llvmpipe fallback would make every realtime timing invalid).

    activebench-env /opt/venvs/habitat-ros312/bin/python docker/smoke_core.py [--frames N]

Prints one JSON object; exits non-zero on any failed check.
"""
import argparse
import importlib
import json
import os
import platform
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=200)
    ap.add_argument('--scene', default='${HABITAT_SIM_ROOT}/data/scene_datasets/habitat-test-scenes/apartment_1.glb')
    args = ap.parse_args()
    report = {'schema': 'activebench_core_smoke_v1', 'python': sys.version.split()[0],
              'machine': platform.node(), 'checks': {}}
    ok = True
    for name in ('numpy', 'scipy', 'yaml', 'PIL', 'numba', 'quaternion', 'habitat_sim', 'magnum',
                 'rclpy', 'sensor_msgs.msg', 'activebench.cli', 'activebench.realtime_rpc',
                 'activebench.ros_bridge', 'activebench.realtime_campaign'):
        try:
            mod = importlib.import_module(name)
            report['checks']['import:' + name] = getattr(mod, '__version__', 'ok')
        except Exception as exc:  # report every failure, not only the first
            report['checks']['import:' + name] = 'FAILED: %r' % exc
            ok = False
    if ok:
        import numpy as np
        import habitat_sim
        scene = os.path.expandvars(args.scene)
        sim_cfg = habitat_sim.SimulatorConfiguration()
        sim_cfg.scene_id = scene
        sim_cfg.gpu_device_id = 0
        sensor = habitat_sim.CameraSensorSpec()
        sensor.uuid = 'rgb'
        sensor.sensor_type = habitat_sim.SensorType.COLOR
        sensor.resolution = [480, 640]
        agent = habitat_sim.agent.AgentConfiguration()
        agent.sensor_specifications = [sensor]
        # The GL context belongs to habitat-sim's C++ renderer, and glvnd maps Mesa next to
        # NVIDIA while enumerating EGL devices. The authoritative answer is the renderer line
        # Magnum prints when it creates the context, so capture the process's C-level output.
        import re
        import tempfile
        cap = tempfile.TemporaryFile(mode='w+b')
        sys.stdout.flush(); sys.stderr.flush()
        saved = os.dup(1), os.dup(2)
        os.dup2(cap.fileno(), 1); os.dup2(cap.fileno(), 2)
        try:
            t0 = time.perf_counter()
            sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent]))
            report['sim_create_s'] = round(time.perf_counter() - t0, 3)
        finally:
            sys.stdout.flush(); sys.stderr.flush()
            os.dup2(saved[0], 1); os.dup2(saved[1], 2)
            os.close(saved[0]); os.close(saved[1])
        cap.seek(0)
        log = cap.read().decode('utf-8', 'replace')
        m = re.search(r'^Renderer: (.*)$', log, re.M)
        v = re.search(r'^OpenGL version: (.*)$', log, re.M)
        report['gl_renderer'] = m.group(1).strip() if m else 'not reported'
        report['gl_version'] = v.group(1).strip() if v else 'not reported'
        obs = sim.get_sensor_observations()
        t0 = time.perf_counter()
        for i in range(args.frames):
            state = sim.get_agent(0).get_state()
            state.rotation = state.rotation * habitat_sim.utils.common.quat_from_angle_axis(
                0.03, np.array([0.0, 1.0, 0.0]))
            sim.get_agent(0).set_state(state)
            obs = sim.get_sensor_observations()
        dt = time.perf_counter() - t0
        rgb = obs['rgb']
        report['render_fps'] = round(args.frames / dt, 1)
        report['rgb_shape'] = list(rgb.shape)
        report['rgb_mean'] = round(float(rgb[..., :3].mean()), 2)
        sim.close()
        renderer = report['gl_renderer'].lower()
        report['checks']['nvidia_renderer'] = ('nvidia' in renderer and 'llvmpipe' not in renderer
                                               and 'softpipe' not in renderer)
        report['checks']['nonblack_frame'] = report['rgb_mean'] > 1.0
        ok = ok and report['checks']['nvidia_renderer'] and report['checks']['nonblack_frame']
    report['ok'] = bool(ok)
    print(json.dumps(report, indent=1))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
