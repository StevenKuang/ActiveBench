import importlib.util
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent / 'fixtures'))


def pytest_configure(config):
    config.addinivalue_line('markers', 'archived_entry: the test builds or looks up a registry entry that only a '
                            'checkout with the module activebench.registry_archive registers')


def pytest_collection_modifyitems(config, items):
    """The released registry holds the adapters of the published comparison. A test of another entry runs where
    the checkout registers that entry and is skipped, with this reason, where it does not."""
    if importlib.util.find_spec('activebench.registry_archive') is not None:
        return
    skip = pytest.mark.skip(reason='needs a registry entry that this checkout does not register')
    for item in items:
        if item.get_closest_marker('archived_entry'):
            item.add_marker(skip)


def _stand_in_for_the_reference_method():
    """Platform tests exercise the stages that a method package declares under the registry name ``raum``.
    Where no installed method package declares it (this repository without RAUM), a stand-in with the same
    declarations is put on the path, for this process and for the processes the tests start, and discovered by the
    ordinary mechanism (method_stand_in/activebenchcontrib/reference_method.py). With RAUM installed nothing
    happens here."""
    from activebench import method_packages
    if 'raum' in method_packages.registration().methods:
        return
    stand_in = str(Path(__file__).parent / 'method_stand_in')
    sys.path.insert(0, stand_in)
    os.environ['PYTHONPATH'] = stand_in + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH')
                                           else '')
    import importlib
    importlib.invalidate_caches()
    method_packages._registration = None
    registry = sys.modules.get('activebench.registry')
    if registry is not None:
        registry._merge_method_packages()
    if 'raum' not in method_packages.registration().methods:
        raise RuntimeError('the stand-in of the reference method was not discovered')


_stand_in_for_the_reference_method()

import numpy as np
import pytest
from PIL import Image
from activebench.api import Observation, StreamFrame
from activebench.common.camera import CameraPose, CameraIntrinsics


@pytest.fixture
def observation(tmp_path):
    rgb = np.full((3, 4, 3), 137, dtype=np.uint8)
    depth = np.ones((3, 4), dtype=np.float32)
    rp, dp = tmp_path / 'rgb.png', tmp_path / 'depth.npy'
    Image.fromarray(rgb).save(rp)
    np.save(dp, depth)
    pose = CameraPose.from_xyz_yaw_pitch([1, 2, 3], .7, .1)
    return Observation(rgb, pose, 2., CameraIntrinsics.from_hfov(4, 3, 90), depth,
        rgb_path=str(rp), depth_path=str(dp), stream_frames=[StreamFrame(pose, 1., str(rp), str(dp))])
