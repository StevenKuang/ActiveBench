# Container reference

For a first flight, use [the ActiveBench CLI](../docs/DEPLOYMENT.md#install-one-method).
The commands below are the underlying tools for inspecting a build or
preparing a machine for a campaign. Run them from the ActiveBench checkout.

## Build and inspect

```bash
docker/activebench.sh plan activegs trace
docker/activebench.sh ensure bench
```

`plan` prints the dependency order without contacting the engine. `ensure`
builds missing layers. `build` asks the engine to rebuild specific targets
and uses the engine's normal build cache. For the seven compiled baselines,
`docker/activebench.sh ensure campaign` resolves their dependencies.

| Command under `docker/activebench.sh` | Purpose |
| --- | --- |
| `check` | Inspect the engine, driver, runtime and free disk |
| `fetch --scenes SCENE --weights METHOD` | Install and verify selected assets |
| `fly SCENE LEVEL METHOD` | Run a packaged episode with a registered key |
| `paper` | [Install references, freeze, fly, score and report](../docs/REPRODUCE.md) |
| `run COMMAND`, `python ARGS`, `shell` | Use the selected image directly |

Set `ACTIVEBENCH_IMAGE` to select an installed image, `BUILD_JOBS` to limit
compilation or `ACTIVEBENCH_ENGINE=podman` to use Podman. Set
`ACTIVEBENCH_DRY_RUN=1` to inspect the engine commands for an image build.

## Images

| Target | Image | Contents |
| --- | --- | --- |
| `core` | `activebench-core` | Ubuntu 24.04, ROS 2 Jazzy, habitat-sim 0.3.3 (headless EGL), ActiveBench. Mesh scenes, methods without an environment of their own. 3.5 GB. |
| `gs` | `activebench-gs` | core + the habitat-gs simulator for the 3DGS scenes (CUDA 13) |
| `bench` | `activebench` | gs + the common evaluator (gsplat 1.5.3). Flies and scores all six scenes. 23 GB. |
| `r3con`, `activegs`, `trace`, `activegamer`, `fisherrf`, `gavis`, `magician` | `activebench-NAME` | gs + one baseline, built from `methods/NAME/`; its README lists the pins and every deviation |
| `baselines` | | the seven baselines above, in the order their builds need |
| `campaign` | `activebench-campaign` | Both simulators, seven compiled baseline environments and the evaluator |

Each image uses the repository root as the build context. Large datasets
and model weights live outside the images. [RAUM](https://github.com/StevenKuang/RAUM)
adds its method environment to `bench` and uses the same mounts.

## Data, weights, outputs

| Host directory (setting, default) | In the container | Holds |
| --- | --- | --- |
| `ACTIVEBENCH_DATA_DIR`, `./data` | `/data`, read-only except during `fetch` | scenes; weights under `/data/methods/NAME/` |
| `ACTIVEBENCH_WORK_DIR`, `./work` | `/work` | the evaluation package and campaign roots |
| `ACTIVEBENCH_OUT_DIR`, `./runs` | `/out` | single flights |

- The evaluation package names `/data`, `/work` and `/opt/activebench` in its episodes, so a plan compared with
  the paper's is frozen in this layout.
- `HF_TOKEN` is handed to the container of `paper install` only, by name; no flight sees it.
- `ACTIVEBENCH_*` policy variables pass into the container; the path roots are the image's own.
- Write flights to fast local storage, and run one flight per GPU at a time.

`docker/run.sh` is the layer below: one command in one image with these mounts (`--src CHECKOUT` mounts a
checkout over `/opt/activebench`, `--no-gpu`, `--rw-data`, `--dry-run`).

## Checking an image

```bash
docker/activebench.sh python docker/smoke_core.py                 # imports, hardware NVIDIA EGL renderer, render rate
ACTIVEBENCH_IMAGE=activebench-r3con docker/activebench.sh run bash docker/methods/r3con/smoke.sh   # one baseline
bash docker/test_container.sh                                     # build, fetch, 60 s trial flight, score
```
