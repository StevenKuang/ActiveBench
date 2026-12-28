"""Actual isolated DDS peer, only for bounded sensor/action/feedback contracts."""
import argparse
import json
from pathlib import Path
import time
from activebench.ros_wire import RosWireEndpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episode', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    endpoint = RosWireEndpoint('worker', args.episode, 4, 16384, time.monotonic()+8,
                               Path(args.out) / 'worker-wire.jsonl')
    try:
        sensor = json.loads(endpoint.receive())
        assert sensor['op'] == 'sensor' and sensor['rgb8'] == [10, 20, 30]
        assert sensor['imu'] == [[0, 1, 2, 3, 4, 5, 6]]
        endpoint.send(json.dumps({'op': 'action', 'anchor_id': sensor['anchor_id'],
            'action': {'kind': 'hover', 'duration_s': .1}}).encode())
        feedback = json.loads(endpoint.receive())
        assert feedback['event'] == 'command_completed' and feedback['anchor_id'] == sensor['anchor_id']
        endpoint.send(json.dumps({'op': 'feedback_received', 'anchor_id': sensor['anchor_id']}).encode())
    finally:
        endpoint.close(deadline_monotonic_s=time.monotonic()+1.)


if __name__ == '__main__':
    main()
