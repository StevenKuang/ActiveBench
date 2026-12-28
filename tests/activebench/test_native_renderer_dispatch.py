"""CPU contracts for native surfel rendering without CUDA or method training."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.eval import retrain
from activebench.eval.reconstruction import ReconstructionCamera, reconstruction_artifacts
from activebench.native import save_gaussians


SURFEL = "activegs_surfel_2d_v1"
GAUSSIAN = "gaussian_3d_v1"
C0 = 0.28209479177387814


@pytest.fixture
def cpu_renderers(monkeypatch):
    """Use real CPU tensors, while replacing only CUDA placement and gsplat."""
    import torch
    from activebench.eval import gsplat_backend

    monkeypatch.setattr(gsplat_backend, "ensure_gsplat_build_env", lambda: None)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    original_tensor = torch.tensor

    def cpu_tensor(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    calls = []

    def render(family, **kwargs):
        calls.append((family, kwargs))
        if family == SURFEL:
            # The qualified gsplat 1.5.3 2D RGB+ED API concatenates per-camera
            # depths with raw RGB. Nx3 input passes its initial validation but
            # fails that concatenation; require the usable CxNx3 contract.
            assert kwargs["colors"].shape == (
                kwargs["viewmats"].shape[-3], kwargs["means"].shape[-2], 3)
        pixels = torch.empty((1, kwargs["height"], kwargs["width"], 4))
        pixels[..., :3] = original_tensor([-.3, .4, 1.2])
        pixels[..., 3] = 2.75
        if family == SURFEL:
            return pixels, None, None, None, None, None, {}
        return pixels, None, {}

    monkeypatch.setitem(sys.modules, "gsplat", SimpleNamespace(
        rasterization=lambda **kw: render(GAUSSIAN, **kw),
        rasterization_2dgs=lambda **kw: render(SURFEL, **kw),
    ))
    return calls


def model_file(tmp_path, *, surfel=True, degree=0, raw_dc=True, **overrides):
    raw_rgb = np.array([[-.2, .4, 1.3], [.1, .6, .9]], np.float32)
    payload = dict(
        centers=np.array([[1., 2., 3.], [4., 5., 6.]], np.float32),
        scales=np.array([[.1, .2, 0. if surfel else .3], [.2, .3, 0. if surfel else .4]], np.float32),
        quats_wxyz=np.array([[1., 0., 0., 0.], [1., 0., 0., 0.]], np.float32),
        opacities=np.array([.01, .8], np.float32),
        colors=np.clip(raw_rgb, 0, 1), sh_degree=degree,
    )
    if raw_dc:
        payload["sh0"] = ((raw_rgb - .5) / C0)[:, None, :]
    if degree:
        payload["sh_rest"] = np.arange(2 * ((degree + 1) ** 2 - 1) * 3, dtype=np.float32).reshape(2, -1, 3)
    payload.update(overrides)
    path = tmp_path / "gaussians.npz"
    np.savez(path, **payload)
    return path, payload, raw_rgb


@pytest.mark.parametrize("family", [SURFEL, GAUSSIAN])
def test_renderer_dispatch_preserves_camera_and_rgb_depth(tmp_path, cpu_renderers, family):
    path, payload, raw_rgb = model_file(tmp_path, surfel=family == SURFEL,
                                       degree=0 if family == SURFEL else 1)
    model = retrain.NpzGaussianReconstruction(path, primitive_model=family)
    camera = ReconstructionCamera(width=8, height=6, fx=7.2, fy=9.3, cx=3.1, cy=2.4)
    pose = np.array([[0., -1., 0., 1.], [1., 0., 0., 2.],
                     [0., 0., 1., 3.], [0., 0., 0., 1.]])
    result = model.render(pose, camera)
    assert len(cpu_renderers) == 1
    selected, kwargs = cpu_renderers[0]
    assert selected == family
    assert kwargs["render_mode"] == "RGB+ED"
    assert (kwargs["width"], kwargs["height"]) == (8, 6)
    np.testing.assert_allclose(kwargs["viewmats"].numpy(), np.linalg.inv(pose)[None])
    np.testing.assert_allclose(kwargs["Ks"].numpy(), [[[7.2, 0., 3.1], [0., 9.3, 2.4], [0., 0., 1.]]])
    np.testing.assert_array_equal(kwargs["scales"].numpy(), payload["scales"])
    np.testing.assert_array_equal(kwargs["opacities"].numpy(), payload["opacities"])
    if family == SURFEL:
        # Both negative RGB and values above one must reach the rasterizer;
        # clipping the viewer colors or taking the SH path changes blending.
        assert kwargs["sh_degree"] is None
        np.testing.assert_allclose(kwargs["colors"].numpy(), raw_rgb[None], atol=1e-7)
        assert "rasterization_2dgs" in model.metadata["renderer"]
    else:
        assert kwargs["sh_degree"] == 1
        np.testing.assert_array_equal(kwargs["colors"].numpy(),
                                      np.concatenate([payload["sh0"], payload["sh_rest"]], axis=1))
        assert model.metadata["renderer"] == "npz-reload (gsplat rasterization)"
    np.testing.assert_allclose(result.rgb, np.broadcast_to([0., .4, 1.], (6, 8, 3)))
    np.testing.assert_array_equal(result.depth, np.full((6, 8), 2.75))
    assert model.metadata["primitive_model"] == family


def test_default_3d_legacy_dc_behavior_remains(tmp_path, cpu_renderers):
    path, payload, _ = model_file(tmp_path, surfel=False)
    model = retrain.NpzGaussianReconstruction(path, force_legacy_dc=True)
    model.render(np.eye(4), ReconstructionCamera(8, 6, 7., 7., 4., 3.))
    assert model.primitive_model == GAUSSIAN
    assert not model.raw_dc
    np.testing.assert_allclose(cpu_renderers[0][1]["colors"].numpy(),
                              ((payload["colors"] - .5) / C0)[:, None], atol=1e-7)


@pytest.mark.parametrize("case", ["unknown", "wrong_3d", "wrong_2d", "higher_sh", "no_raw", "legacy_dc", "stored_conflict"])
def test_renderer_rejects_wrong_or_lossy_family(tmp_path, cpu_renderers, case):
    path, _, _ = model_file(tmp_path, surfel=case != "wrong_2d",
                            degree=1 if case == "higher_sh" else 0,
                            raw_dc=case != "no_raw",
                            **({"primitive_model": GAUSSIAN} if case == "stored_conflict" else {}))
    family = "unknown" if case == "unknown" else GAUSSIAN if case == "wrong_3d" else SURFEL
    with pytest.raises(ValueError):
        retrain.NpzGaussianReconstruction(path, primitive_model=family,
                                          force_legacy_dc=case == "legacy_dc")
    assert not cpu_renderers


@pytest.mark.archived_entry     # rows of the first ActiveGS adapters (activebench.entry_tables_archive)
@pytest.mark.parametrize("method", ["activegs", "activegs-zero-step-fix1"])
def test_native_identity_selects_surfel_from_external_manifest(tmp_path, method):
    (tmp_path / "manifest.json").write_text(json.dumps({"method": {"name": method}}))
    receipt = {"kind": "gaussians", "method": "activegs", "model": "released_online_gaussian_map"}
    assert retrain._native_primitive_model(tmp_path, receipt) == SURFEL


@pytest.mark.parametrize("method,receipt", [
    (None, {"kind": "gaussians", "method": "activegs", "model": "released_online_gaussian_map"}),
    ("gavis", {"kind": "gaussians", "method": "activegs", "model": "released_online_gaussian_map"}),
    ("activegs", {"kind": "gaussians", "method": "activegs", "model": "generic_gaussian"}),
    pytest.param("activegs", {"kind": "gaussians", "method": "gavis", "model": "released_online_gaussian_map"},
                 marks=pytest.mark.archived_entry),
    ("gavis", {"kind": "gaussians", "method": "gavis", "primitive_model": SURFEL}),
])
def test_native_identity_rejects_ambiguous_or_wrong_family(tmp_path, method, receipt):
    if method is not None:
        (tmp_path / "manifest.json").write_text(json.dumps({"method": {"name": method}}))
    with pytest.raises(ValueError):
        retrain._native_primitive_model(tmp_path, receipt)


NATIVE_LOOP_RECEIPT = {"kind": "gaussians", "method": "activegs", "model": "native_mapper_run_public_map_getters",
                       "native_loop": True, "additional_training": False}


def native_loop_manifest(bound="activegs-native-loop-v1", declared="activegs-native-loop-v1"):
    # As the realtime runner writes it for the black-box native loop: method.name is the upstream name, the registry
    # identity is in the native-final export binding and the factory declaration source.
    manifest = {"method": {"name": "activegs", "protocol": "native_mapper_run_bridge_v1"}}
    if bound is not None:
        manifest["native_final_reconstruction"] = {"method_name": bound}
    if declared is not None:
        manifest["runtime"] = {"factory_inputs": {"declaration_source": "registry:" + declared}}
    return manifest


@pytest.mark.parametrize("bound,declared", [("activegs-native-loop-v1", "activegs-native-loop-v1"),
                                            ("activegs-native-loop-v1", None), (None, "activegs-native-loop-v1")])
def test_native_loop_identity_comes_from_the_registry_binding(tmp_path, bound, declared):
    (tmp_path / "manifest.json").write_text(json.dumps(native_loop_manifest(bound, declared)))
    assert retrain._native_primitive_model(tmp_path, NATIVE_LOOP_RECEIPT) == SURFEL


@pytest.mark.parametrize("manifest,receipt", [
    # upstream name only: the legacy ActiveGS branch still refuses a native-loop receipt
    ({"method": {"name": "activegs"}}, NATIVE_LOOP_RECEIPT),
    # the two runtime identities must agree
    (native_loop_manifest("activegs-native-loop-v1", "activegs-adapter-v2"), NATIVE_LOOP_RECEIPT),
    # the native-loop identity still requires its own exporter receipt
    (native_loop_manifest(), {"kind": "gaussians", "method": "activegs", "model": "released_online_gaussian_map"}),
    (native_loop_manifest(), dict(NATIVE_LOOP_RECEIPT, native_loop=False)),
    # a registry identity outside the ActiveGS family cannot select the ActiveGS renderer
    (native_loop_manifest("gavis-public-api-v1", "gavis-public-api-v1"), NATIVE_LOOP_RECEIPT),
])
def test_native_loop_identity_rejects_mismatches(tmp_path, manifest, receipt):
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        retrain._native_primitive_model(tmp_path, receipt)


def test_legacy_native_3d_can_load_without_manifest(tmp_path):
    assert retrain._native_primitive_model(tmp_path, {"kind": "gaussians", "method": "gavis"}) == GAUSSIAN


def test_surfel_generic_export_requires_explicit_family_on_reload(tmp_path, cpu_renderers):
    path, payload, raw_rgb = model_file(tmp_path)
    model = retrain.NpzGaussianReconstruction(path, primitive_model=SURFEL)
    output = reconstruction_artifacts(tmp_path, "surfel-export")
    output.root.mkdir(parents=True)
    retrain.export_gaussian_artifacts(model, output, retrain.RetrainConfig())
    # Generic visibility export keeps its normal cutoff, and must preserve raw
    # color/family rather than creating a silently 3D re-renderable artifact.
    with np.load(output.gaussians_path) as exported:
        assert str(exported["primitive_model"]) == SURFEL
        np.testing.assert_allclose(exported["sh0"][:, 0] * C0 + .5, raw_rgb[1:], atol=1e-7)
    with pytest.raises(ValueError, match="primitive model conflicts"):
        retrain.NpzGaussianReconstruction(output.gaussians_path)
    reloaded = retrain.NpzGaussianReconstruction(output.gaussians_path, primitive_model=SURFEL)
    assert reloaded.num_loaded == 1
    np.testing.assert_array_equal(reloaded.gaussian_splats().scales, payload["scales"][1:])


@pytest.mark.archived_entry     # rows of the first ActiveGS adapters (activebench.entry_tables_archive)
def test_native_eval_and_rescore_keep_surfel_identity_and_full_model(tmp_path, cpu_renderers, monkeypatch):
    from PIL import Image

    episode = tmp_path / "episode"
    native = reconstruction_artifacts(episode, "native")
    episode.mkdir()
    (episode / "manifest.json").write_text(json.dumps({"method": {"name": "activegs"}}))
    model_path, payload, raw_rgb = model_file(tmp_path)
    record = save_gaussians(native.root, centers=payload["centers"], scales=payload["scales"],
        rotations=payload["quats_wxyz"], opacities=payload["opacities"], colors=raw_rgb,
        metadata={"method": "activegs", "model": "released_online_gaussian_map", "num_training_views": 7})
    original_bytes = native.gaussians_path.read_bytes()
    Image.fromarray(np.full((6, 8, 3), 128, np.uint8)).save(episode / "rgb.png")
    np.save(episode / "depth.npy", np.full((6, 8), 2.75, np.float32))
    frame = {"file_path": "rgb.png", "depth_path": "depth.npy",
             "transform_matrix": np.diag([1., -1., -1., 1.]).tolist()}
    transforms = dict(w=8, h=6, fl_x=7., fl_y=7., frames=[frame])
    (episode / "transforms.json").write_text(json.dumps(transforms))
    (episode / "transforms_eval.json").write_text(json.dumps(transforms))
    surface = tmp_path / "surface.npz"
    np.savez(surface, points=payload["centers"], normals=np.array([[0., 1., 0.], [0., 1., 0.]]))
    monkeypatch.setattr(retrain, "_load_lpips_model", lambda *a: None)
    monkeypatch.setattr(retrain, "_torch_ssim", lambda *a: .5)

    for _ in range(2):
        result = retrain.run_retrain_eval(episode, surface,
            config=retrain.RetrainConfig(backend="native", train_iterations=999, save_renders=True))
        metadata = result["config"]["backend_metadata"]
        assert metadata["primitive_model"] == SURFEL
        assert metadata["evaluation_renderer"] == "npz-reload (gsplat rasterization_2dgs)"
        assert result["eval_mode"]["renderer"] == metadata["evaluation_renderer"]
        assert result["config"]["train_iterations"] == 0
        assert result["num_train_views"] == 7
        assert result["scored_artifact"]["sha256"] == record["sha256"]
        assert result["scored_artifact"]["visibility_cutoff"] is None
        assert result["num_gaussians"] == 2
        assert native.gaussians_path.read_bytes() == original_bytes
    assert len(cpu_renderers) == 2
    assert all(family == SURFEL for family, _ in cpu_renderers)
    assert all(len(kwargs["opacities"]) == 2 for _, kwargs in cpu_renderers)
    assert native.eval_path.with_suffix(".json.bak").exists()


@pytest.mark.archived_entry     # rows of the first ActiveGS adapters (activebench.entry_tables_archive)
def test_class_summary_carries_ssim_and_lpips_of_the_same_views(tmp_path, cpu_renderers, monkeypatch):
    # The regional class summary reported only PSNR although SSIM / LPIPS are computed for every view:
    # each view row and each class now carries them; LPIPS is null where its model did not run.
    from PIL import Image

    episode = tmp_path / "episode"
    native = reconstruction_artifacts(episode, "native")
    episode.mkdir()
    (episode / "manifest.json").write_text(json.dumps({"method": {"name": "activegs"}}))
    model_path, payload, raw_rgb = model_file(tmp_path)
    save_gaussians(native.root, centers=payload["centers"], scales=payload["scales"],
        rotations=payload["quats_wxyz"], opacities=payload["opacities"], colors=raw_rgb,
        metadata={"method": "activegs", "model": "released_online_gaussian_map", "num_training_views": 7})
    shared = tmp_path / "regional"
    shared.mkdir()
    frames = []
    for index, label in enumerate(["severe", "clean", "severe"]):
        Image.fromarray(np.full((6, 8, 3), 100 + 20 * index, np.uint8)).save(shared / ("rgb%d.png" % index))
        np.save(shared / ("depth%d.npy" % index), np.full((6, 8), 2.75, np.float32))
        frames.append({"file_path": "rgb%d.png" % index, "depth_path": "depth%d.npy" % index, "stratum": "level",
                       "transform_matrix": np.diag([1., -1., -1., 1.]).tolist(),
                       "occlusion": {"d3": {"class": label}, "d1": {"class": "clean"}}})
    transforms = dict(w=8, h=6, fl_x=7., fl_y=7., frames=frames)
    (shared / "transforms_eval_shared.json").write_text(json.dumps(transforms))
    (episode / "transforms.json").write_text(json.dumps(dict(transforms, frames=frames[:1])))
    surface = tmp_path / "surface.npz"
    np.savez(surface, points=payload["centers"], normals=np.array([[0., 1., 0.], [0., 1., 0.]]))
    monkeypatch.setattr(retrain, "_load_lpips_model", lambda *a: None)
    values = iter([.2, .9, .6])                       # one SSIM per view, in view order
    monkeypatch.setattr(retrain, "_torch_ssim", lambda *a: next(values))

    result = retrain.run_retrain_eval(episode, surface, config=retrain.RetrainConfig(backend="native"),
                                      eval_set_dir=shared)
    summary = json.loads((native.root / "eval_shared.json").read_text())
    assert [view["ssim"] for view in summary["views"]] == [.2, .9, .6]
    assert all(view["lpips"] is None and "psnr" in view for view in summary["views"])
    classes = summary["class_psnr"]["d3"]
    assert classes["severe"]["n"] == 2 and classes["clean"]["n"] == 1
    assert classes["severe"]["ssim"] == pytest.approx(.4) and classes["clean"]["ssim"] == pytest.approx(.9)
    assert classes["severe"]["lpips"] is None and classes["clean"]["lpips"] is None
    psnr = {label: np.mean([view["psnr"] for view in summary["views"] if view["occlusion"]["d3"]["class"] == label])
            for label in ("severe", "clean")}
    assert classes["severe"]["psnr"] == pytest.approx(psnr["severe"], abs=1e-3)      # PSNR and n as before
    assert summary["class_psnr"]["d1"]["clean"]["n"] == 3
    assert result["appearance_per_stratum"]["all"]["ssim"] == pytest.approx(np.mean([.2, .9, .6]))
