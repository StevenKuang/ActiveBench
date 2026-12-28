import numpy as np

from activebench.realtime_runner import _pose_on_segments


class _Fake:
    def __init__(self, index, start, end):
        self.index, self.start, self.end = index, start, end

    def pose_at(self, stamp):
        return np.array([self.index, stamp])


def _linear(segments, initial, stamp):
    """The original executed-pose scan."""
    pose = initial
    for segment in segments:
        if stamp < segment.start:
            break
        pose = segment.pose_at(min(stamp, segment.end))
        if stamp <= segment.end:
            break
    return pose


def test_bisection_matches_linear_scan_with_gaps_and_zero_length_segments():
    rng = np.random.default_rng(0)
    initial = np.array([-1., -1.])
    for _ in range(50):
        segments, t = [], float(rng.uniform(0, 1))
        for index in range(int(rng.integers(0, 30))):
            start = t + float(rng.choice([0., 0., rng.uniform(0, .5)]))  # contiguous or gap
            end = start + float(rng.choice([0., rng.uniform(0, 1)]))      # zero length allowed
            segments.append(_Fake(index, start, end)); t = end
        stamps = [0.] + [s.start for s in segments] + [s.end for s in segments] + list(rng.uniform(0, t + 1, 40))
        for stamp in stamps:
            assert np.array_equal(_pose_on_segments(segments, initial, stamp), _linear(segments, initial, stamp))
