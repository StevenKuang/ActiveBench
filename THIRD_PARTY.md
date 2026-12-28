# Third-party material

`LICENSE` (MIT) covers the code written for ActiveBench. It does not cover the third-party material
listed here, which keeps its own terms. Where this repository records no license, the entry says
"see upstream"; check the upstream project before using or redistributing it.

## Contained in this tree

| Path | What it is | License / terms |
| --- | --- | --- |
| `src/campaign_editor/static/assets/drone/drone.glb` | Quadcopter illustration by Innerscene, unmodified bytes (source, SHA256 and alignment in `SOURCE.md` there) | CC0-1.0; full dedication in `LICENSE.txt` next to it |
| `scenes/apartment_1/seal/tile_1.png`, `tile_11.png` | Crops of apartment_1's own texture atlas (Habitat test scenes), used by the void seal | CC BY-NC 4.0, as the source (`scenes/apartment_1/scene.yaml`) |
| `webdemo/apartment/`, `docs/assets/apartment-replay.webp` and the generated HTML | Recorded simulation, viewer data, predicted renders and screenshot | [Apartment replay](#apartment-replay) |
| `docker/methods/*/patches/`, `scripts/dependencies/*.patch` | Patches against the upstream sources of the comparison baselines and of habitat-gs | see upstream (the patched projects below) |
| `docker/methods/*/locks/`, `scripts/dependencies/*.txt`, `*.json` | Package lists, hashes and source pins; they name third-party packages but contain none | each package's own terms |

The seal geometry of apartment_1, the stage config, glTF wrapper and metric NavMesh of
skokloster-castle and the InteriorGS non-collidable dataset config
(`train_activebench_noncollide…json`) are recorded as ActiveBench's own files
(`scenes/*/scene.yaml`); the collision proxies under `scenes/*/collision/` are
built by this repository's tools from the upstream scenes. All of them are derived from or bound to
the upstream scenes below, whose terms are unchanged by this repository's license.

For the [InteriorGS dataset](https://github.com/manycore-research/InteriorGS), request
access and check the permitted uses with its authors. For the sealed apartment in
`interior_0637`, the installer reads the navigation mesh from
the [pinned upstream scene](https://huggingface.co/datasets/RukawaY/gs_scenes/tree/ea6453855938dd3d4395c4c449fedefb7e6603b7/val/interior_0637_841444),
checks its SHA-256 and copies it locally. Review the [InteriorGS terms](https://kloudsim-usa-cos.kujiale.com/InteriorGS/InteriorGS_Terms_of_Use.pdf)
and the [Matterport academic terms](https://matterport.com/legal/matterport-end-user-license-agreement-academic-use-model-data)
before downloading or sharing any scene-derived material.

## Apartment replay

The ActiveBench authors recorded a five-minute RAUM flight in Habitat. The replay contains
resized camera images and video, sampled tracks, an observed point cloud, and predictions
from two saved reconstructions. The point cloud is subsampled, masked and cut below the
ceiling for display. Evaluation reference images, character models, motion files and the
source apartment mesh are not included.

Use the replay for non-commercial research and education. The MIT license for the code
does not cover these assets. The same credits and restrictions travel with the HTML.

- Apartment 1 comes from Meta's [Habitat Test Scenes](https://huggingface.co/datasets/ai-habitat/habitat_test_scenes)
  ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).
- Moving objects come from Meta's [ReplicaCAD](https://huggingface.co/datasets/ai-habitat/ReplicaCAD_dataset).
  Its included license specifies CC BY-NC 4.0. The dataset card lists CC BY 4.0.
- Avatars and textures come from Meta's [Habitat Humanoids](https://huggingface.co/datasets/ai-habitat/habitat_humanoids).
  The README specifies CC BY-NC 4.0 for the avatars and textures. The dataset card lists
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
  The walking motion uses the CMU 10_04 clip from [AMASS](https://amass.is.tue.mpg.de/)
  under the [SMPL Body Motion File License](https://smpl.is.tue.mpg.de/bodylicense.html).

## The evaluation package (published apart from this tree)

`scripts/install_evaluation.py` installs the evaluation package of the paper ([docs/REPRODUCE.md](docs/REPRODUCE.md)).
The package is for non-commercial research and education only; its own `LICENSE` and its manifest name the terms
per scene with their sources. Its documents archive (campaign documents, frozen episodes, camera
catalogs, routes of the people, catalogs of sha256) is ActiveBench's own material. Its scene archives hold
reference images, depth maps, surface samples and exposure masks rendered from the scenes below, and no scene
file; the terms of a scene apply to its archive: `apartment_1` CC BY-NC 4.0 (Habitat Test Scenes);
`skokloster-castle` CC BY-NC 4.0 as part of Habitat Test Scenes (the scan "The King's Hall" by Skokloster Castle
is CC BY 4.0 on Sketchfab); `mp3d_17DRP5sb8fy` the Matterport agreement for academic use (`MP_TOS.pdf`:
non-commercial academic use, the agreement or a link to it with published data and derived information, a
click-through acceptance for a substantial portion of the data); `interior_0007`, `interior_0044`,
`interior_0637` the InteriorGS Terms of Use (non-commercial research and education only; the downloaded data is
not redistributed but referred to on the dataset's website; the dataset is cited).

## Fetched at install or build time

### Scenes, objects and actors

Fetched by `scripts/install_scenes.py` and `scripts/setup_humans.py` and checked by SHA256; none of
these files is committed. Scenes and actors: [docs/BENCHMARK.md](docs/BENCHMARK.md#scenes).

| Source | Used for | License / terms (as recorded in this repository) |
| --- | --- | --- |
| Habitat test scenes (`habitat_test_scenes`, rev 910c783f) | apartment_1 stage and NavMesh; skokloster-castle GLB | CC BY-NC 4.0 (dataset card) |
| MP3D example scene (`mp3d_example_scene`, v1.1) | mp3d_17DRP5sb8fy stage, NavMesh, house, semantics | Matterport3D Terms of Use (`MP_TOS.pdf` ships with the download); not redistributable here |
| [ReplicaCAD](https://huggingface.co/datasets/ai-habitat/ReplicaCAD_dataset) (`replica_cad_dataset`, rev 6be07e53) | dynamic object templates, render and collision GLBs | dataset card CC BY 4.0, installed `LICENSE.txt` CC BY-NC 4.0 (both statements retained, not resolved here) |
| [Habitat humanoids](https://huggingface.co/datasets/ai-habitat/habitat_humanoids) (rev 79cd237f) | human actors: URDF, GLB, configs, SMPL-X walking motion | see the upstream README (avatar/texture and motion terms differ) |
| InteriorGS via Hugging Face `RukawaY/gs_scenes` | interior_0007, interior_0044, interior_0637 Gaussian stages and NavMeshes | InteriorGS (SpatialVerse/Manycore) terms; check upstream before redistribution or publication use. The derived interior_0637 stage stays under those terms |
| HabitatGS test assets | one legacy chair preset of the campaign editor | see upstream |

### Simulators and platform images

| Component | Pin | License / terms |
| --- | --- | --- |
| habitat-sim (`facebookresearch/habitat-sim`, `docker/Dockerfile.core`) | `acbe6f49` | see upstream |
| habitat-gs (`zju3dv/habitat-gs`, `docker/Dockerfile.gs`, with `scripts/dependencies/habitat-gs.patch`) | `adbc83eb` | see upstream |
| gsplat (`nerfstudio-project/gsplat`, offline evaluation in `docker/Dockerfile.campaign`) | `937e2991` | see upstream |
| ROS 2 Jazzy, CUDA base images, conda / PyPI packages | as pinned in `docker/` and `scripts/dependencies/` | see upstream. Some method images pull conda packages from `repo.anaconda.com/pkgs/main`, whose terms of service apply (method READMEs) |
| three.js 0.180.0 and `@sparkjsdev/spark` 2.1.0 | loaded by the campaign editor's pages and the web viewer (`webdemo/`) from a CDN at runtime, not bundled | see upstream |

### Comparison baselines (`docker/methods/<name>/`)

Each image clones the upstream source at a pinned commit and applies only the declared patches.
The license statements are those recorded in the method's `README.md` or `weights.json`.

| Image | Upstream source and pin | License / terms |
| --- | --- | --- |
| `activegamer` | `oppo-us-research/ActiveGAMER` `2b6dfebc`, SplaTAM `da6bbcd2`, diff-gaussian-rasterization-w-depth `cb65e4b8` | ActiveGAMER MIT (OPPO), SplaTAM BSD-3; the rasterizer is under the Inria Gaussian-Splatting license (non-commercial research use only) |
| `activegs` | `dmar-bonn/active-gs` `558121a0`, `liren-jin/diff-gaussian-rasterization_2d` `53be5e91` | ActiveGS MIT; both rasterizers under the Inria Gaussian-Splatting license (non-commercial research) |
| `fisherrf` | `JiangWenPL/FisherRF` `b7473281` with its submodules | FisherRF, its `diff/` fork and both submodules under the Inria/MPII Gaussian-Splatting license (non-commercial research and evaluation only) |
| `gavis` | `xsj01/gavis` `85a7197c`, graphdeco-inria diff-gaussian-rasterization (`dr_aa`) `9c5c2028`, `xsj01/gavis_rasterizer` `9fe5f62d`, `YixunLiang/simple-knn` `a019aef2` | see upstream |
| `magician` | `shiyao-li/MAGICIAN` `1aad1787`, RaDe-GS `5f5cd3b0`, simple-knn `44f76429`, glm `5c46b9c0`, pytorch3d `7f8a8a14`, fused-ssim `a7c48d6d` | MAGICIAN has no LICENSE file (unspecified; its weights must not be redistributed); the diff-gaussian-rasterization and simple-knn sources carry the Inria Gaussian-Splatting license (non-commercial research use only) |
| `r3con` | `jkff00/R3CON` `d980adcb` plus one patch (= `c3f5778a`), glm `6f14f479`, `liren-jin/diff-gaussian-rasterization_2d` `53be5e91` | R3CON MIT; the rasterizers are under the Inria Gaussian-Splatting license (non-commercial) |
| `trace` | `spikelab-jhu/trace-active-reconstruction` `17364d42` | MIT |

### Method weights (`docker/methods/*/weights.json`)

Weights are never baked into an image; they are staged by hash under `/data/methods/<name>/`.

| Weights | License / terms (from `weights.json`) |
| --- | --- |
| torchvision AlexNet for LPIPS (`activegamer`, `activegs`, `r3con`, `trace`) | BSD-3-Clause code; ImageNet-trained weights, ImageNet terms apply |
| GLEAM stage-1 / stage-2 checkpoints | CC BY-NC-SA 4.0 |
| MAGICIAN / MACARONS weights | unspecified (no LICENSE file upstream); stage privately, do not redistribute |

### Optional external reconstruction backends

`src/activebench/eval/` can call external checkouts that no recipe here installs: AnySplat
(MIT, per its module docstring), i3dgs (`graphdeco-inria/i3dgs`; see upstream), HunyuanWorld-Mirror
(its community license excludes the EU, the UK and South Korea, per its module docstring) and GAVIS
as a reconstruction backend (see upstream).

Licenses of upstream data and code are unchanged by this repository's license.
