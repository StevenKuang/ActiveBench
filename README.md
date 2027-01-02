<h1 align="center">ActiveBench</h1>

<p align="center"><strong>Benchmarking Indoor Active Reconstruction in a World That Does Not Wait</strong></p>

<p align="center">
  Liming&nbsp;Kuang, Yordanka&nbsp;Velikova, Luca&nbsp;Collorone, Arthur&nbsp;Moreau, Eduardo&nbsp;Pérez-Pellitero, Benjamin&nbsp;Busam
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.04350">Paper</a>&nbsp;·
  <a href="https://stevenlk.xyz/activebench/">Project&nbsp;page</a>&nbsp;·
  <a href="https://stevenlk.xyz/activebench/#video">Video</a>&nbsp;·
  <a href="https://stevenlk.xyz/activebench/leaderboard/">Leaderboard</a>&nbsp;·
  <a href="https://huggingface.co/datasets/StevenLKK/activebench-eval">Evaluation&nbsp;data</a>&nbsp;·
  <a href="https://github.com/StevenKuang/RAUM">RAUM</a>
</p>

![ActiveBench and RAUM. Six indoor scenes, four dynamic levels, the shared clock and the RGB–IMU reference method.](docs/assets/teaser_large.png)

**ActiveBench** is an extendable benchmark platform for active reconstruction methods.
The world, the sensors, and the drone run on one live clock.
Thinking, turning, and flying therefore all cost the same, **one second per second**.

<p align="center">
  <strong><a href="#quick-start">Quick&nbsp;Start</a>&nbsp;·
  <a href="#run-existing-methods">Run&nbsp;Existing&nbsp;Methods</a>&nbsp;·
  <a href="#add-your-own-method">Add&nbsp;Your&nbsp;Own&nbsp;Method</a></strong>
</p>

## Quick Start

[Compare flights in your browser](https://stevenlk.xyz/activebench/#methods) or replay the five-minute **Apartment 1 · D3** recording locally. The replay ships with this repository and runs offline with Python 3.9+ and a browser. No GPU, ROS or Docker is required.

```bash
git clone https://github.com/StevenKuang/ActiveBench.git
cd ActiveBench
python3 scripts/demo.py
```

[![The bundled Web Viewer shows the observed surface, executed camera path, current RGB frame, elapsed time and path length.](docs/assets/apartment-viewer.webp)](docs/VIEWER.md)

[**RAUM**](https://github.com/StevenKuang/RAUM), our reference method, uses RGB + IMU only and plans while it flies. The observed surface on the left comes from the evaluator’s ground-truth (GT) poses, depth and masks. RAUM estimates its own poses and depth.

Select **Top** to follow the orange path. Open **Reconstruction & scores** to compare RAUM’s map at 300 s with the common offline reconstruction. **89.7%** is the final coverage of this recording.

[Viewer guide](docs/VIEWER.md) · [Remote playback](docs/VIEWER.md#on-a-server) · [Recording credits](THIRD_PARTY.md#apartment-replay)

## Run Existing Methods

### Install the CLI

From the repository root, install the CLI once. You can list methods, inspect their inputs and preview the build on a laptop.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[viewer]'
activebench methods
activebench scenes
activebench install activegs --dry-run
```

The CLI supports Python 3.9–3.12. If your Python lacks `venv`, see [Install the CLI](docs/DEPLOYMENT.md#install-the-cli).

### Run ActiveGS in Apartment 1

A new flight requires [Linux, an NVIDIA GPU and Docker or Podman](docs/DEPLOYMENT.md#what-you-need). Start with a 20-second trial. The installer builds missing dependencies in order, and the first run fetches the scene.

```bash
activebench install activegs
activebench run --method activegs \
  --scene apartment_1 --level d1 \
  --seconds 20
activebench view
```

Omit `--seconds 20` to run one 300 s flight. Flights run headless by default. To watch a trial, start `activebench view --live` in a second terminal. Leave the viewer off for timing comparisons.

For [RAUM](https://github.com/StevenKuang/RAUM/blob/main/docs/INSTALL.md), clone the companion repository beside ActiveBench. [MAGICIAN](docker/methods/magician/README.md) needs additional weights and evaluation data.

### Scenes and dynamic levels

ActiveBench contains six indoor scenes—three mesh-based and three 3DGS—each with four levels of dynamic activity of moving people and objects.

[![The same camera path through the supermarket at D0 on the left and D3 on the right.](docs/assets/activity-levels.webp)](https://stevenlk.xyz/activebench/#scenes)

*Supermarket, same camera path. D0 is static (left). D3 adds moving people and objects (right).*

[Explore all six scenes](https://stevenlk.xyz/activebench/#scenes) · [Method inputs](docs/METHODS.md#registered-methods) · [Setup and troubleshooting](docs/DEPLOYMENT.md) · [Campaign editor](docs/CAMPAIGN_EDITOR.md)

## Add Your Own Method

Start with the [minimal RGB agent](examples/minimal_agent/agent.py). Once the [CLI is installed](#install-the-cli), you can keep your code outside this repository and test it without a simulator.

```bash
cp -R examples/minimal_agent ../my_agent
activebench check ../my_agent
```

The check starts a separate Python worker and sends it one synthetic observation. The example turns toward the half of the image with more contrast. Look for `move_rel (camera)` followed by `Worker exited cleanly.`

In `../my_agent/agent.py`, change the return value of `act()` to `AgentAction.hover(0.5)`. Run `activebench check ../my_agent` again. The action should now be `hover (world)`.

<p align="center">
  <img src="docs/assets/activebench_pipeline_flat.png" width="600" alt="ActiveBench sends declared sensor inputs to the method, checks its actions and scores the resulting flight against held-out views.">
</p>

Declare sensors, priors and ground-truth access in `info()`. If your method estimates its own pose, set `pose_access="none"` explicitly.

| Example | Inputs | Where to start |
| --- | --- | --- |
| [Minimal agent](examples/minimal_agent/agent.py) | RGB only | Replace `act()` with your policy. |
| [RGB-D agent](examples/rgbd_agent/agent.py) | RGB, intrinsics, GT pose and depth, start box | Replace `integrate()` or `plan()`. |
| [Streaming agent](examples/streaming_agent/agent.py) | RGB and calibrated IMU | Update state in `perceive()` and choose actions in `plan()`. |

[Use your own Python environment](examples/README.md#use-your-own-python) · [Fly and replay](examples/README.md#fly-and-replay) · [Observation and action API](docs/METHODS.md#read-an-observation-and-return-a-command)

### Benchmark your method

Use `activebench run` for a single trial. By default, `activebench bench` schedules **72 flights per method** across all six scenes, four dynamic levels (D0–D3) and three passes. Each flight has a 300 s budget.

Preview the schedule on your laptop. This step needs no GPU, container or dataset.

```bash
activebench bench --method ../my_agent --dry-run
```

Once your policy is ready, [set up the evaluation data and worker](examples/README.md#evaluate-a-method) on a GPU machine. The following command **starts the full benchmark**. Allow six hours for acquisition alone, plus setup and scoring.

```bash
activebench bench --method ../my_agent --out my-first-run
```

The terminal shows separate flight and evaluation progress bars. Press **Ctrl+C** once to pause after the current job. Continue with `activebench bench --resume my-first-run`.

To [track all 72 flights](docs/VIEWER.md#monitor-a-benchmark), open a second terminal and run `activebench view work/benchmarks/my-first-run --live`. The monitor is optional.

Look in `work/benchmarks/my-first-run/` for the per-flight `results.csv` and the three-pass `summary.json`. [Run a subset or resume a benchmark](examples/README.md#subsets-and-resume).

## Citation

```bibtex
@article{kuang2026activebench,
  title   = {ActiveBench: Benchmarking Indoor Active Reconstruction in a World That Does Not Wait},
  author  = {Kuang, Liming and Velikova, Yordanka and Collorone, Luca and
            Moreau, Arthur and P{\'e}rez-Pellitero, Eduardo and Busam, Benjamin},
  journal = {arXiv preprint arXiv:2612.04350},
  year    = {2026}
}
```

## License

The code of ActiveBench is released under the [MIT license](LICENSE). Scenes, baselines and their weights keep
their own terms, several of them for non-commercial research only ([THIRD_PARTY.md](THIRD_PARTY.md)). ActiveBench
builds on [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) and [Habitat-GS](https://github.com/zju3dv/habitat-gs).
