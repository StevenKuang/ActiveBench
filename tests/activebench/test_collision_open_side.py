"""six_axis_open_v2: an open (unclosed) scene side does not disqualify a scan origin."""
import math

import numpy as np

from activebench import collision_builder as cli


class Scene:
    """Depth per axis by camera pitch/yaw: ``depths[axis]`` (np.inf or 0 means no surface)."""
    def __init__(self, depths):
        self.depths = depths

    def render_clean(self, pose):
        for index, (yaw, pitch) in enumerate(cli.AXES):
            if math.isclose(pose.pitch, pitch) and (pitch != 0 or math.isclose(math.remainder(pose.yaw - yaw, 2 * math.pi), 0, abs_tol=1e-9)):
                return dict(depth=np.full((4, 4), self.depths[index]))
        raise AssertionError('unexpected probe pose')


def test_open_horizontal_axis_qualifies_only_with_v2():
    open_side = Scene([3., np.inf, 2., 0., 2.5, 1.2])  # two horizontal axes see no surface
    assert not cli.origin_qualification(open_side, np.zeros(3), .2)[0]  # v1 unchanged
    qualified, receipt = cli.origin_qualification(open_side, np.zeros(3), .2, policy='six_axis_open_v2')
    assert qualified and receipt['open_axes'] == [1, 3] and receipt['axis_min_depths_m'][1] is None


def test_v2_still_requires_the_floor_and_clearance():
    no_floor = Scene([3., 3., 3., 3., 2.5, np.inf])
    qualified, receipt = cli.origin_qualification(no_floor, np.zeros(3), .2, policy='six_axis_open_v2')
    assert not qualified and receipt['failed_axis'] == cli.DOWN_AXIS and receipt['failed_axis_min_depth_m'] is None
    too_close = Scene([3., np.inf, .1, 3., 2.5, 1.2])
    qualified, receipt = cli.origin_qualification(too_close, np.zeros(3), .2, policy='six_axis_open_v2')
    assert not qualified and receipt['failed_axis'] == 2 and receipt['failed_axis_min_depth_m'] == .1


def test_v1_receipt_keys_are_historical():
    _, receipt = cli.origin_qualification(Scene([3., np.inf, 2., 2., 2., 1.]), np.zeros(3), .2)
    assert set(receipt) == {'reason', 'checked_axis_min_depths_m'}
    _, receipt = cli.origin_qualification(Scene([3., 3., 2., 2., 2., 1.]), np.zeros(3), .2)
    assert set(receipt) == {'reason', 'axis_min_depths_m', 'limitation'}
