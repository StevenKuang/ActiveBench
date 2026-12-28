"""Native/common-backend scoring identities and raw export preservation."""
import json
import numpy as np
import pytest
from activebench.native import save_gaussians, validate_native

def test_selected_reconstruction_failure_does_not_display_other_backend_score(tmp_path):
    selected, other = "native", "gsplat"
    from activebench.eval.reconstruction import resolve_reconstruction_eval
    (tmp_path/'reconstructions'/other).mkdir(parents=True)
    (tmp_path/'reconstructions'/other/'eval.json').write_text('{}')
    (tmp_path/'benchmark-run.json').write_text(json.dumps({'recipe': {'run_name': selected}}))
    assert resolve_reconstruction_eval(tmp_path) is None
    assert resolve_reconstruction_eval(tmp_path, other).is_file()

def test_export_preserves_raw_rgb_scale_opacity_and_world_covariance(tmp_path):
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_euler('xyz', [.1,.3,.8]).as_matrix()
    transform = np.eye(4)
    transform[:3,:3] = rotation
    transform[:3,3] = [1,2,3]
    rgb = np.array([[-.2,.4,1.3]])
    record = save_gaussians(tmp_path, centers=[[2,3,4]], scales=[[.1,.2,.3]],
        rotations=[[1,0,0,0]], opacities=[[.01]], colors=rgb, transform=transform)
    with np.load(tmp_path/'gaussians.npz') as data:
        np.testing.assert_allclose(data['centers'], np.array([[2,3,4]]) @ rotation.T + [1,2,3])
        np.testing.assert_allclose(data['sh0'][:,0]*.28209479177387814+.5,rgb,atol=1e-7)
        np.testing.assert_allclose(data['opacities'], [.01])  # no visibility pruning
        q = data['quats_wxyz'][0,[1,2,3,0]]
        r = Rotation.from_quat(q).as_matrix()
        np.testing.assert_allclose(r @ np.diag(data['scales'][0]**2) @ r.T,
            rotation @ np.diag([.01,.04,.09]) @ rotation.T, atol=1e-8)
    assert validate_native(tmp_path) == record
    (tmp_path/'gaussians.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        validate_native(tmp_path)
