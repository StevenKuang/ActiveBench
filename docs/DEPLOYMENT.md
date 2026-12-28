# Running a method

For a first look, [play the included flight](../README.md#quick-start).
For your own code, [check an agent](../examples/README.md) on the CPU.
The GPU setup below is for new recordings.

## What you need

| Task | Requirements |
| --- | --- |
| Replay Apartment D3 or recompute Table 1 | Python 3.9+ from the checkout. The replay also needs a browser. |
| Use the CLI or test an external agent | Python 3.9–3.12. We use 3.12 in the examples. |
| Fly a method | Linux x86-64, an NVIDIA GPU and Docker Engine with the NVIDIA Container Toolkit, or Podman with NVIDIA CDI |
| Use Gaussian scenes or MAGICIAN | NVIDIA driver 580 or newer for CUDA 13 |
| Score a campaign | [Evaluation package access](REPRODUCE.md#evaluation-data) and the benchmark image |

Start with an idle GPU. The paper used an RTX 5090 (32 GB) and eight CPU
cores per flight. ActiveBench measures elapsed time, so sharing the GPU
can change the path. Review the [scene, actor and model terms](../THIRD_PARTY.md)
before downloading. Apartment 1 needs no token for a trial.

### Storage

A flight with depth can take several GB. The benchmark image needs about
35 GB in the image store. Allow roughly 90 GB free during the build and
another 100 GB to install all baselines. These estimates exclude RAUM.
Keep the recordings on fast local storage.

| Default location in ActiveBench | Use | Override before setup |
| --- | --- | --- |
| `data/` | Scenes, weights and GPU-specific engines | `ACTIVEBENCH_DATA_DIR` |
| `work/` | Install logs, method environments, reference data and campaigns | `ACTIVEBENCH_WORK_DIR` |
| `runs/` | Individual flights and their outputs | `ACTIVEBENCH_OUT_DIR` |

Use absolute paths for overrides. For Podman, set `ACTIVEBENCH_ENGINE=podman`
in the same shell. Both repositories use these settings.

## Install the CLI

From the repository root, run the following once. On a new terminal, activate
the same environment with `source .venv/bin/activate`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[viewer]'
activebench methods
activebench scenes
```

The CLI reads the checkout directly. It runs simulator and method code in
their own environments. If `venv` cannot create a Python environment, install
the matching venv package or use `uv venv --seed --python /usr/bin/python3.12 .venv`.

## Install one method

```bash
activebench install activegs --dry-run
activebench doctor
activebench install activegs
activebench doctor activegs
```

The preview reads the build dependencies and model sizes offline. The
first diagnostic checks the container engine, driver and storage. The
second also reports installation status. Launch verifies the actual inputs.

ActiveGS uses a CUDA extension built by R3CON. The installer handles the
order and stages the selected method's weights. You can also install
several methods together, for example `activebench install activegs trace`.
See [method inputs and services](METHODS.md#registered-methods) before
choosing a comparison.

- For **RAUM**, place the [companion repository](https://github.com/StevenKuang/RAUM)
  beside ActiveBench or set `RAUM_ROOT`. See the [RAUM guide](https://github.com/StevenKuang/RAUM/blob/main/docs/INSTALL.md).
- For **MAGICIAN**, `activebench install magician --dry-run` lists the three
  manually supplied files and their destinations. Install the [evaluation
  surface](REPRODUCE.md#install-the-reference-views) for the scene as well.

## First flight

```bash
activebench run --method activegs --scene apartment_1 --level d1 --seconds 20
activebench view
```

The first run fetches missing scene data and checks the four packaged episodes
against [scene.yaml](../scenes/apartment_1/scene.yaml). The 20 s limit
covers acquisition. Setup and cleanup take additional time. The CLI prints
a fresh output directory and a log path. Expect about 200 periodic RGB frames.
A method may consume fewer observations while it plans.

Omit `--seconds 20` for the 300 s budget. For a paper comparison,
[freeze a campaign](REPRODUCE.md#freeze-a-plan) before acquisition.
To follow a trial from a second terminal or take a replay to your laptop,
see [the viewer guide](VIEWER.md).

### Edit code and settings

- **External agent** — Edit `agent.py`, then use
  [`--agent-options @options.yaml`](../examples/README.md#edit-method-settings)
  for your settings. Sensor privileges remain part of the method declaration.
- **Packaged method** — The CLI reads [configs/methods.yaml](../configs/methods.yaml)
  on the host. A change to a paper setting defines a variant.
- **RAUM** — Edit the local Python or pass a [copy of its recipe](https://github.com/StevenKuang/RAUM/blob/main/docs/INSTALL.md#change-the-method).
  New compiled code needs a matching verified build.

A fresh run sees saved changes. Resuming a campaign checks its frozen inputs.
Use a new campaign directory after changing your method or its settings.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `engine offline` | Start Docker Engine and run `activebench doctor`. For Podman, check the engine selection. |
| No GPU in the container | Check `nvidia-smi` and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) or CDI configuration. |
| Build runs out of memory | Reduce compiler parallelism with `BUILD_JOBS=2 activebench install activegs`. |
| A scene or weight has different bytes | Inspect the file named in the error. Keep it aside before fetching a fresh copy. The installer preserves conflicting files. |
| Method exits during setup | Inspect the CLI's printed log in `work/logs/` and the recording's `runtime_worker/realtime-worker.stderr.log`. |
| The browser opens an earlier run | `activebench view` chooses the latest closed recording. Pass a run directory explicitly or use `--live`. |

### Existing simulator workstations

If you already maintain a compatible mesh simulator and ROS 2 Jazzy,
set `ACTIVEBENCH_SIM_PYTHON` to that environment's own `bin/python`.
The random agents and ActiveGS can reuse it. ActiveGS also needs micromamba
or conda, Git and GCC/G++ 13. Its environment stays in `work/methods/activegs/`.
An explicit `ACTIVEBENCH_ENGINE` selects containers unless a simulator
interpreter was explicitly supplied. For the image stages and mounts, see
[the container reference](../docker/README.md).
