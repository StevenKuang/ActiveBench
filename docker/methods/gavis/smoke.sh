#!/bin/bash
# Self-test of the ActiveBench GAVIS method image (registry entry gavis-public-api-v1).
#
#   activebench-env bash /opt/activebench/docker/methods/gavis/smoke.sh            # no GPU needed
#   activebench-env bash /opt/activebench/docker/methods/gavis/smoke.sh --gpu      # + CUDA kernels
#   activebench-env bash /opt/activebench/docker/methods/gavis/smoke.sh --gpu-e2e  # + one GAVIS round
#
# Checks with the method env's python: the locked torch/cuDNN, the three rebuilt CUDA extensions
# (sm_90 SASS), the gavis_rasterizer alias shim, the pinned upstream checkout with the FIX1
# patch, and builds the realtime worker's agent (registry.build_agent) for gavis-public-api-v1
# with and without single_center_extent_fallback (the campaign passes true), without a
# simulator. --gpu runs simple_knn and the dr_aa rasterizer on the GPU. --gpu-e2e also runs one
# selection round of the entry's public GAVIS selector (the released train_gaussian_model 3DGS
# fit + visibility field + uncertainty scoring) and its Gaussian export on synthetic frames.
# Prints one JSON object; exits non-zero on failure.
set -euo pipefail
ENV_PY="${ACTIVEBENCH_ENVS_DIR:-/opt/conda/envs}/gavis/bin/python"
export GAVIS_REPO="${GAVIS_REPO:-/opt/methods/gavis}"
export PYTHONPATH="${ACTIVEBENCH_ROOT:-/opt/activebench}/src${PYTHONPATH:+:${PYTHONPATH}}"
cd /tmp
exec "$ENV_PY" - "$@" <<'PY'
import importlib, inspect, json, os, subprocess, sys, tempfile, time

mode = set(sys.argv[1:])
unknown = mode - {'--gpu', '--gpu-e2e'}
if unknown:
    sys.exit('unknown arguments: %s' % sorted(unknown))
gpu = bool(mode & {'--gpu', '--gpu-e2e'})
ENTRY = 'gavis-public-api-v1'
report = {'schema': 'activebench_method_smoke_v1', 'method': ENTRY, 'environment': 'gavis',
          'python': sys.version.split()[0], 'executable': sys.executable, 'checks': {}}
ok = True

def check(name, fn):
    global ok
    try:
        value = fn()
        report['checks'][name] = 'ok' if value is None else value
    except Exception as exc:  # report every failure, not only the first
        report['checks'][name] = 'FAILED: %r' % exc
        ok = False

def torch_check():
    import torch
    info = dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    assert info['torch'] == '2.8.0+cu128' and info['cuda'] == '12.8', info
    assert info['cudnn'] == 92000, 'reference env loads cuDNN 9.20.0 (cu13 wheel files): %r' % info
    return info

check('torch', torch_check)  # imports torch first: loads libtorch/libcudart for the extensions
for name in ('numpy', 'scipy', 'omegaconf', 'plyfile', 'jaxtyping', 'nerfacc', 'lpips', 'PIL',
             'matplotlib', 'imageio', 'diff_gaussian_rasterization', 'gavis_rasterization',
             'gavis_rasterizer', 'simple_knn._C', 'activebench.realtime_rpc', 'activebench.registry'):
    check('import:' + name, lambda name=name: getattr(importlib.import_module(name), '__version__', 'ok'))

def numpy_check():
    import numpy
    assert numpy.__version__ == '2.2.6', numpy.__version__
check('numpy==2.2.6', numpy_check)

def shim_check():
    import gavis_rasterizer, gavis_rasterization
    assert gavis_rasterizer.GaussianRasterizer is gavis_rasterization.GaussianRasterizer
    assert gavis_rasterizer._C is gavis_rasterization._C
check('gavis_rasterizer_shim', shim_check)

def dr_aa_check():
    from diff_gaussian_rasterization import GaussianRasterizationSettings
    assert 'antialiasing' in GaussianRasterizationSettings._fields
check('dgr_dr_aa_antialiasing_field', dr_aa_check)

def archs_check():
    path = '/opt/wheels/gavis/cuda-archs.txt'
    lines = [line.strip() for line in open(path) if line.strip()]
    assert len(lines) == 3 and all(' sm_90 ' in line.replace('[', ' ').replace(']', ' ') for line in lines), lines
    return lines
check('cuda_archs', archs_check)

def repo_check():
    from activebench.runtime import external_repo
    root = external_repo('gavis')
    assert root == os.environ['GAVIS_REPO'], root
    git = lambda *a: subprocess.run(['git', '-C', root, *a], check=True, capture_output=True, text=True).stdout
    head = git('rev-parse', 'HEAD').strip()
    status = git('status', '--porcelain=v1', '--untracked-files=normal')
    assert head == '85a7197ccc6dafd48feb6655706eb8dd9bef3eff', head
    assert status == ' M gavis/train_utils.py\n', status
    sys.path.insert(0, root)
    from gavis import GAVIS  # noqa: F401
    from gavis.train_utils import train_gaussian_model
    assert 'single_center_extent_fallback' in inspect.signature(train_gaussian_model).parameters
    return dict(root=root, head=head, status=status.strip())
check('gavis_repo_fix1', repo_check)

BBOX = [[-2.0, 0.0, -1.0], [2.0, 2.5, 4.0]]
def construct(**options):
    # As the realtime worker builds the agent (activebench.realtime_rpc).
    from activebench import registry
    return registry.build_agent(ENTRY, dict(scene_bbox=BBOX, **options), allow_streaming=True,
                                factory_input_policy='realtime_factory_inputs_v1')

def agent_check():
    from activebench import registry
    assert registry.default_env(ENTRY) == 'gavis' and registry.native_reconstruction(ENTRY) == 'gaussians'
    names = {}
    for fix1 in (False, True):
        agent = construct(width=64, height=48, hfov=90.0, single_center_extent_fallback=fix1)
        info = agent.info()
        contract = agent.selector.contract
        names[str(fix1)] = dict(name=info.name, single_center_extent_fallback=contract['single_center_extent_fallback'])
        assert info.name == 'gavis-public-components-v1', info
        assert info.needs_depth and info.native_reconstruction == 'gaussians', info
        assert contract['single_center_extent_fallback'] is fix1 and contract['complete_native_method'] is False, contract
        assert agent.selector.repo_root == os.path.realpath(os.environ['GAVIS_REPO']), agent.selector.repo_root
    assert 'habitat_sim' not in sys.modules and 'rclpy' not in sys.modules
    return names
check('registry.build_agent', agent_check)

if gpu:
    def cuda_check():
        import torch
        assert torch.cuda.is_available(), 'no CUDA device visible'
        cap = torch.cuda.get_device_capability()
        from simple_knn._C import distCUDA2
        pts = torch.rand(256, 3, device='cuda')
        d = distCUDA2(pts)
        assert d.shape == (256,) and torch.isfinite(d).all()
        import math
        from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
        n = 64
        view = torch.eye(4, device='cuda'); view[3, 2] = 3.0  # world -> camera, column-major (3DGS)
        tan = math.tan(math.radians(30))
        proj = torch.zeros(4, 4, device='cuda')
        znear, zfar = 0.01, 100.0  # transposed 3DGS getProjectionMatrix
        proj[0, 0] = proj[1, 1] = 1 / tan; proj[2, 3] = 1.0
        proj[2, 2] = zfar / (zfar - znear); proj[3, 2] = -(zfar * znear) / (zfar - znear)
        settings = GaussianRasterizationSettings(image_height=48, image_width=64, tanfovx=tan, tanfovy=tan,
            bg=torch.zeros(3, device='cuda'), scale_modifier=1.0, viewmatrix=view, projmatrix=view @ proj,
            sh_degree=0, campos=torch.tensor([0.0, 0.0, -3.0], device='cuda'), prefiltered=False,
            debug=False, antialiasing=False)
        means = (torch.rand(n, 3, device='cuda') - 0.5)
        out = GaussianRasterizer(settings)(means3D=means, means2D=torch.zeros_like(means),
            opacities=torch.full((n, 1), 0.8, device='cuda'), colors_precomp=torch.rand(n, 3, device='cuda'),
            scales=torch.full((n, 3), 0.1, device='cuda'),
            rotations=torch.tensor([[1.0, 0, 0, 0]], device='cuda').repeat(n, 1))
        image = out[0]
        torch.cuda.synchronize()
        assert torch.isfinite(image).all() and float(image.sum()) > 0, 'empty render'
        return dict(device=torch.cuda.get_device_name(), capability='sm_%d%d' % cap,
                    render_sum=round(float(image.sum()), 3))
    check('cuda_kernels', cuda_check)

if '--gpu-e2e' in mode:
    def e2e_check():
        import numpy as np
        from PIL import Image
        from activebench.api import CaptureRecord
        from activebench.common.camera import CameraPose
        work = tempfile.mkdtemp(prefix='gavis-smoke-')
        rng = np.random.default_rng(0)
        w, h = 96, 72
        history = []
        for i, x in enumerate((-0.3, 0.0, 0.3)):
            rgb = (rng.random((h, w, 3)) * 255).astype(np.uint8)
            Image.fromarray(rgb).save(os.path.join(work, 'rgb%d.png' % i))
            np.save(os.path.join(work, 'depth%d.npy' % i), np.full((h, w), 2.0, dtype=np.float32))
            history.append(CaptureRecord(pose=CameraPose.from_xyz_yaw_pitch([x, 1.2, 0.0]), time=float(i),
                rgb_path=os.path.join(work, 'rgb%d.png' % i), depth_path=os.path.join(work, 'depth%d.npy' % i)))
        candidates = [CameraPose.from_xyz_yaw_pitch([0.0, 1.2, 0.5], yaw=a) for a in (0.0, 1.5, 3.1)]
        # The released entry's selector under the common acquisition deadline, as the worker runs it.
        agent = construct(width=w, height=h, hfov=90.0, train_iterations=50, single_center_extent_fallback=True,
                          output_dir=os.path.join(work, 'selector'))
        agent.reset(0)
        agent.set_acquisition_deadline(time.monotonic() + float(os.environ.get('GAVIS_SMOKE_DEADLINE_S', '600')))
        start = time.monotonic()
        best = agent.selector.select(history, candidates)
        assert 0 <= best < len(candidates), best
        # The export saves the trained model through its public PLY output; it fails on an empty or non-finite one.
        out = agent.export_reconstruction(os.path.join(work, 'export'))
        return dict(best=best, select_s=round(time.monotonic() - start, 2), gaussians=int(out['primitives']),
                    export=str(out))
    check('gavis_select_e2e', e2e_check)

report['ok'] = ok
print(json.dumps(report, indent=1, default=str))
sys.exit(0 if ok else 1)
PY
