"""RGB-only example. Turn toward the half of the image with more contrast."""
import math

from activebench.api import AgentAction, MethodInfo, Observation


class CameraPan:
    def __init__(self, turn_deg):
        if not 0 < turn_deg <= 90:
            raise ValueError("turn_deg must be in (0, 90]")
        self.turn = math.radians(turn_deg)

    def info(self):
        return MethodInfo("minimal_agent", needs_rgb=True, needs_intrinsics=False,
                          needs_depth=False, pose_access="none")

    def reset(self, seed, task=None):
        self.direction = 1

    def act(self, observation: Observation):
        # Replace this decision rule with your policy. Positive yaw turns left.
        image = observation.rgb[::4, ::4]
        middle = image.shape[1] // 2
        left = image[:, :middle].std()
        right = image[:, middle:].std()
        if abs(left - right) > 2:
            self.direction = 1 if left > right else -1
        return AgentAction.move_rel([0, 0, 0], dyaw=self.direction * self.turn)


def build(options):
    return CameraPan(float(options.get("turn_deg", 18)))
