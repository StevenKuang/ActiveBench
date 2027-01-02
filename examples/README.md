# Bring your method to ActiveBench

Each folder is a complete, editable agent. Pick the one closest to your
inputs. You can keep your source outside ActiveBench.

| Starting point | Available inputs | First function to change |
| --- | --- | --- |
| [minimal_agent](minimal_agent/agent.py) | RGB only | `act()` returns a camera-relative turn |
| [rgbd_agent](rgbd_agent/agent.py) | RGB, intrinsics, GT pose, GT depth, start-centered workspace | `integrate()` writes colored points and `plan()` proposes two waypoints |
| [streaming_agent](streaming_agent/agent.py) | RGB and causal IMU with calibration | `perceive()` publishes state and `plan()` uses the requested revision |

The two scan examples intentionally rotate in place. A path length of zero
is expected. Only the RGB-D example asks for ground truth (GT).

## First edit on a laptop

[Install the CLI](../docs/DEPLOYMENT.md#install-the-cli) and start from the
ActiveBench checkout. If you already copied the agent from the README,
skip the copy.

```bash
cp -R examples/minimal_agent ../my_agent
activebench check ../my_agent
```

The check starts a separate worker, sends one synthetic observation, validates
its action and closes the worker. Look for RGB as the only sensor, no privileged
factory inputs and `move_rel (camera)`. No scene, GPU or ROS is needed.

In `../my_agent/agent.py`, change the name in `info()`. To see the effect of
your first edit on the action, replace `act()` with the following method.

```python
def act(self, observation: Observation):
    if observation.rgb is None:
        raise ValueError("This agent requires RGB")
    return AgentAction.hover(0.5)
```

Repeat `activebench check ../my_agent`. The action should now be `hover`.
The clock advances during a hover. Returning `AgentAction.done()` ends the
episode. Restore the original decision rule when you want to test camera
turns again.

## Edit method settings

The example's factory `build(options)` constructs the agent. Pass a YAML
file or an inline JSON object. The CLI reads the file on the host.

```bash
printf 'turn_deg: 15\n' > ../my_agent/options.yaml
activebench check ../my_agent --agent-options @../my_agent/options.yaml
```

A directory selects `agent.py:build`. A single file, `path/to/policy.py:create`
or an installed `my_package.policy:build` also works. Use an installed Python
package if the method imports several of its own modules.

Declare sensors, GT access, priors and services in `info()`. For a method
that estimates its own pose, **set `pose_access="none"` explicitly**.
A constructor that needs the workspace box declares `scene_bbox` in
`build.activebench_factory_inputs` and `workspace_bounds` in `info()`.
See [the input contract](../docs/METHODS.md#what-the-adapter-declares).
The benchmark owns the seed, camera calibration and output paths.

## Use your own Python

On the host, create a separate environment for a planner or mapper.
The CLI supplies the ActiveBench source. Add the dependencies of your
method alongside the [three example packages](requirements.txt).

```bash
python3.12 -m venv work/local-agent
work/local-agent/bin/python -m pip install -r examples/requirements.txt
activebench check examples/rgbd_agent --agent-python work/local-agent/bin/python
activebench check examples/streaming_agent --agent-python work/local-agent/bin/python
```

Pass the environment's own `bin/python`. Resolving its symlink to the
system interpreter loses its packages. The second check should show an
immutable state revision followed by a camera command. The worker is an
ordinary process with file access. Only load trusted code.

### Inside the container

The examples already run in the default flight image. If you need a custom
worker or plan to use [methods.yaml](methods.yaml), create its environment
inside the container. Host virtual environments can depend on incompatible
system libraries.

```bash
docker/activebench.sh ensure core
export ACTIVEBENCH_SRC="$PWD"
ACTIVEBENCH_GPU=0 docker/activebench.sh run /usr/bin/python3 -m venv /work/agent
ACTIVEBENCH_GPU=0 docker/activebench.sh run /work/agent/bin/python -m pip install -r examples/requirements.txt
```

Then use `--agent-python /work/agent/bin/python` on a flight. The ROS bridge
continues to use the simulator's Python. The ROS setup can expose system
packages through `PYTHONPATH`. The host command `activebench check` always
expects a host interpreter.

## Fly and replay

On a [flight machine](../docs/DEPLOYMENT.md#what-you-need), try the RGB-D
example. The first run builds missing simulator dependencies and fetches
the scene. All methods use the same acquisition clock.

```bash
activebench run --method examples/rgbd_agent --agent-options '{"step_m": 0.2}' \
  --scene apartment_1 --level d1 --seconds 4
activebench view
```

To fly your copy, replace the method and its options together.

```bash
activebench run --method ../my_agent --agent-options @../my_agent/options.yaml \
  --scene apartment_1 --level d1 --seconds 4
```

The launcher mounts an external method directory read-only. Specifying
one external file mounts only that file. Keep models separate from the
episode inputs. The [viewer](../docs/VIEWER.md) shows the evaluator's
point cloud. Look in the output directory printed by `run` for the
method's own files.

| File or directory | What to inspect |
| --- | --- |
| `manifest.json` | Delivered inputs, decisions, executed motion and clock |
| `method/points/` | RGB-D example blocks with world `xyz` in metres, byte `rgb` and capture `time` in seconds |
| `method/scan/` | Streaming agent states keyed by revision |
| `runtime_worker/realtime-worker.stderr.log` | Worker errors |

## Connect your planner or mapper

In [rgbd_agent](rgbd_agent/agent.py), replace `plan()` while keeping
`integrate()` to test a planner against the same observations. To use your
own mapper, initialize it in the agent, update it in `act()` and write
outputs under `options["output_dir"]`. The point blocks can include moving
surfaces. Scoring a native map requires an [export available by the deadline](../docs/METHODS.md#map-output-and-evaluation).

In [streaming_agent](streaming_agent/agent.py), keep the queues, state
publication and shutdown logic while replacing `perceive()` or `plan()`.
A plan must use its requested revision and the original camera anchor.
[Streaming contract](../docs/METHODS.md#process-sensors-while-flying)

## Evaluate a method

The standard benchmark tests your agent on **six scenes × four dynamic levels × three passes**. Each pass repeats the same 24 episodes at seed 0. The world keeps moving during computation, so the route can change between passes. Each flight has 300 s of wall time.

From the ActiveBench checkout, preview the schedule without building an image, downloading assets or launching a flight.

```bash
activebench bench --method ../my_agent --dry-run
```

Use the [GPU setup](../docs/DEPLOYMENT.md#what-you-need) with enough storage for the recordings and offline maps. Request [access to the evaluation data](../docs/REPRODUCE.md#evaluation-data) before the first run. If the references are missing, supply a read token for the installer. To prepare all plans without starting a flight, run this in Bash.

```bash
(
  read -rsp 'Hugging Face read token: ' HF_TOKEN
  echo
  export HF_TOKEN
  activebench bench --method ../my_agent --out first --prepare-only
)
```

If the references are already installed, omit the token. The launcher prepares the benchmark image, scenes, evaluator weights and references. Only the data installer receives the token. By default your agent uses the image’s simulator Python in a separate worker process. To use your own [container environment](#inside-the-container), add `--agent-python /work/agent/bin/python`. Both `--agent-options @options.yaml` and inline JSON work as in `activebench check`.

### Subsets and resume

Start the prepared benchmark or continue a paused one by name. The launcher restores the method, Python path, options and selected episodes from its saved plan.

```bash
activebench bench --resume first
```

You can also start a fresh run directly by omitting `--prepare-only` and `--resume` and choosing a new name. A full benchmark budgets six hours for acquisition alone. Flight and scoring jobs run sequentially. To test the full scoring path with a single 300 s flight, use all three filters.

```bash
activebench bench --method ../my_agent --scene apartment_1 \
  --level d1 --passes 1 --out one-flight
```

Each omitted filter keeps its default. For example, `--scene apartment_1` alone still schedules four levels and three passes. The shorter `activebench run --seconds` trial is separate.

The output directory is `work/benchmarks/NAME`, or `$ACTIVEBENCH_WORK_DIR/benchmarks/NAME` if you set a work directory. Default runs create a new timestamped name.

- `plan.yaml` records the method and all scheduled flights. Each `pass-N/` has a frozen campaign per scene with the [standard outputs](../docs/REPRODUCE.md#output-layout).
- `results.csv` keeps a row for every planned flight, including pending and failed flights. Follow the campaign path for diagnostics, regional scores and native-map results where available.
- `summary.json` reports valid counts, observed surface coverage (%) and common-backend PSNR (dB), SSIM and LPIPS. Scores average valid flights within each pass, then weight the available pass means equally. The sample standard deviation needs at least two pass means.

### Watch and pause

The terminal shows how many flights have finished and how many evaluations have completed. Each pass visits one scene at a time. Scores appear when the whole scene group has a report, so the valid count can lag behind evaluation. Redirected logs use plain text.

Press **Ctrl+C once** and wait for `Paused`. The active check, flight or scoring job finishes first. This can take several minutes. The command exits with status 130 and prints the resume command. Keep the same work directory and source files. Finished jobs are skipped, and failed attempts stay in the count. A forced kill can leave unfinished output that the launcher will refuse to overwrite.

To follow all passes in another terminal, run `activebench view work/benchmarks/first --live`. Closing the [monitor](../docs/VIEWER.md#monitor-a-benchmark) leaves the benchmark running. Use a new output name after editing the method or changing settings.

### Coverage on a saved flight

A short flight tests integration. With the [reference data](../docs/REPRODUCE.md#install-the-reference-views)
installed, set `RUN` to an existing Apartment 1 episode directory. The
following command writes `coverage.json` there. Use a copy if you need to
preserve an earlier diagnostic.

```bash
activebench coverage --samples work/export/evaluation/prepared/assets/surface/apartment_1.npz "$RUN"
```

### Manual campaign catalogs

To group several methods in one campaign, prepare [the container worker](#inside-the-container)
and install the reference views. This example freezes three 300 s flights
without starting them.

```bash
export ACTIVEBENCH_SRC="$PWD"
export ACTIVEBENCH_PAPER_METHOD_CONFIG=/opt/activebench/examples/methods.yaml
export ACTIVEBENCH_PAPER_ROOTS=/work/roots/my-methods
docker/activebench.sh paper freeze apartment_1 d1 minimal_agent rgbd_agent streaming_agent
```

To evaluate your own copy, place it in `work/my_agent/` and save a catalog
as `work/my-method.yaml` on the host. A factory filename is relative to the
catalog. A Python path names the interpreter inside the container.

```yaml
schema_version: 1
methods:
  my_agent:
    agent: my_agent/agent.py:build
    python: /work/agent/bin/python
    options: {turn_deg: 15}
```

```bash
export ACTIVEBENCH_SRC="$PWD"
export ACTIVEBENCH_PAPER_METHOD_CONFIG=/work/my-method.yaml
export ACTIVEBENCH_PAPER_ROOTS=/work/roots/my-first-pass
docker/activebench.sh paper freeze apartment_1 d1 my_agent
```

Check the method list, privileges and plan identities. Keep the same
shell settings and follow [fly and score](../docs/REPRODUCE.md#score-and-compare)
using **`apartment_1 d1`**. Give each new method revision a fresh
campaign directory and retain failed attempts.
