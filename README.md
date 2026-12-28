<h1 align="center">ActiveBench</h1>

<p align="center"><b>Benchmarking Indoor Active Reconstruction in a World That Does Not Wait</b></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.04350">Paper</a> ·
  <a href="https://stevenlk.xyz/activebench/">Project</a> ·
  <a href="https://stevenlk.xyz/activebench/leaderboard/">Leaderboard</a> ·
  <a href="https://github.com/StevenKuang/RAUM">RAUM</a>
</p>

**What can a flying camera reconstruct in five minutes?** In ActiveBench,
people and objects keep moving while the planner chooses its next view.
Compare nine methods in six indoor scenes under the same wall-clock budget.

**[Quick Start](#quick-start) · [Run Existing Methods](#run-existing-methods) · [Add Your Own Method](#add-your-own-method) · [Reproduce Paper Results](#reproduce-paper-results)**

<p align="center">
  <a href="#quick-start"><img src="docs/assets/apartment-replay.webp" width="90%" alt="Open the Apartment D3 demo instructions. The replay shows the executed camera path, observed surface and RGB feed."></a>
</p>

## Quick Start

Watch RAUM explore Apartment 1 with moving people and objects at D3.
The five-minute recording ships with the checkout. Playback needs Python
3.9+ and a browser. It works offline without a GPU, ROS, Docker or an account.

```bash
git clone https://github.com/StevenKuang/ActiveBench.git
cd ActiveBench
python3 scripts/demo.py
```

Try **Top** to follow the orange path. The left panel uses ground-truth (GT)
pose, depth and masks to show the observed surface. RAUM itself saw RGB and
calibrated IMU measurements. Open **Reconstruction & scores** to compare its
map at 300 s with the common offline reconstruction of the same flight.

[View on a remote machine](docs/VIEWER.md#on-a-server) · [Recording credits](THIRD_PARTY.md#apartment-replay)

## Run Existing Methods

Install the CLI once from this directory. Listing methods, previewing a build
and checking your own agent all work on a laptop.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[viewer]'
activebench methods
activebench install activegs --dry-run
```

For a new flight, use a [Linux machine with an NVIDIA GPU](docs/DEPLOYMENT.md#what-you-need).
Each scene has a static version (D0) and three dynamic levels (D1–D3).
Try a 20 s ActiveGS flight in the same apartment.

```bash
activebench install activegs
activebench run --method activegs --scene apartment_1 --level d1 --seconds 20
activebench view
```

The first install builds missing dependencies. The first run fetches the scene.
Flights run headless by default. To watch one as it happens, start
`activebench view --live` in a second terminal. Leave the viewer off for
timing comparisons.

[Setup and troubleshooting](docs/DEPLOYMENT.md) · [Inputs by method](docs/METHODS.md#registered-methods) · [All scenes](docs/BENCHMARK.md#scenes)

## Add Your Own Method

Start from an RGB-only policy. With the CLI installed, copy the folder anywhere
and try it in a separate worker process.

```bash
cp -R examples/minimal_agent ../my_agent
activebench check ../my_agent
```

Look for `move_rel (camera)` and `Worker exited cleanly.` Edit `act()` in
`../my_agent/agent.py` and repeat the check. It uses a synthetic observation.
No registry edits or simulator setup are required.

| If your method needs… | Start here |
| --- | --- |
| A simple observation → action loop | [RGB camera pan](examples/minimal_agent/agent.py) |
| A mapper and a planner with GT pose and depth | [RGB-D point cloud and waypoints](examples/rgbd_agent/agent.py) |
| Independent perception and planning | [Streaming RGB and IMU](examples/streaming_agent/agent.py) |

[Run and evaluate your agent](examples/README.md) · [Use your own Python](examples/README.md#use-your-own-python) · [Observation and action API](docs/METHODS.md#add-your-own-method)

## Reproduce Paper Results

Recompute Table 1 from the [per-flight measurements](results/paper.csv)
with the Python standard library.

```bash
python3 scripts/paper_results.py
```

The table includes **642 scored flights out of 648**. Six GAVIS entries have
no valid score. The eight baselines receive GT depth and pose. RAUM estimates
both. All methods share a 300 s budget, with [two sensor delivery paths](docs/BENCHMARK.md#how-sensor-data-travels)
in the paper.

The **common** reconstruction compares the views acquired during flight.
The **native** score asks what each method could render at the deadline.
For a new comparison, [freeze a plan and score a flight](docs/REPRODUCE.md)
with the original evaluation cameras.

[Full table](results/README.md) · [Evaluation data](https://huggingface.co/datasets/StevenLKK/activebench-eval) · [Protocol and metrics](docs/BENCHMARK.md) ·
[Campaign editor](docs/CAMPAIGN_EDITOR.md) · [Code map](docs/METHODS.md#code-map)

## Citation

```bibtex
@article{kuang2026activebench,
  title   = {ActiveBench: Benchmarking Indoor Active Reconstruction in a World That Does Not Wait},
  author  = {Kuang, Liming and Velikova, Yordanka and Collorone, Luca and Moreau, Arthur and P{\'e}rez-Pellitero, Eduardo and Busam, Benjamin},
  journal = {arXiv preprint arXiv:2612.04350},
  year    = {2026}
}
```

## License

The code of ActiveBench is released under the [MIT license](LICENSE). Scenes, baselines and their weights keep
their own terms, several of them for non-commercial research only ([THIRD_PARTY.md](THIRD_PARTY.md)). ActiveBench
builds on [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) and Habitat-GS.
