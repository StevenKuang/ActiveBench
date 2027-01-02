# Watching a flight

| What you have | Command |
| --- | --- |
| A fresh checkout | `python3 scripts/demo.py` |
| The CLI and the bundled Apartment D3 recording | `activebench demo` |
| A flight running on this machine | `activebench view --live` in another terminal |
| A finished recording | `activebench view` or `activebench view runs/NAME` |
| All passes of an external method | `activebench view work/benchmarks/NAME --live` |
| A scored campaign | `activebench browse work/roots/apartment_1__d0` |

## Monitor a benchmark

After [starting a benchmark](../examples/README.md#evaluate-a-method), use the directory printed by `activebench bench`. For a run named `first`, open another terminal and run

```bash
activebench view work/benchmarks/first --live
```

Each cell is one scene, level and pass. **Flown** means the flight finished. **Done** means valid scores are available. Switch to **Coverage** or **PSNR** to see observed surface coverage (%) or common-backend PSNR (dB). Select a cell for both values or the location of a failure log.

The monitor reads status files and the score table. It refreshes every two seconds while the tab is visible. It runs separately and reads no images or 3D models. Ctrl+C in the viewer terminal closes the monitor. Ctrl+C in the benchmark terminal [requests a pause](../examples/README.md#watch-and-pause).

Omit `--live` for a snapshot. To save it, use `activebench view work/benchmarks/first --output progress.html --no-browser`.

## Read the map

The orange line follows the executed camera path. The arrow shows the camera
heading. When available, a yellow diamond marks the world-space endpoint of
the active command. That endpoint may cover only the next part of a route.

The surface is a display of ground-truth (GT) depth, poses and masks
recorded by the evaluator. It does not go back to the planner. The right
panel shows the camera image, including people and objects that move through
the scene. Choose **Top** for the floor plan, or drag in **3D** to inspect
the point cloud.

On the bundled D3 recording, open **Reconstruction & scores** and switch
between the three viewpoints. The left image is rendered from RAUM's
deadline map. The right image uses the common offline reconstruction.
**Final coverage** describes the entire recording, even when the playback
cursor is near the start.

## Follow a running trial

Launch `activebench view --live` before or during a trial. It waits for the
next published RGB frame or follows the most recent active run. To choose
a run explicitly, give its existing directory.

```bash
activebench view runs/NAME --live
```

The viewer runs in a separate process. It pairs an RGB exposure with its
recorded camera pose and looks for the corresponding evaluator depth and
masks. Missing geometry can leave the map unchanged while the camera
continues. The point count describes the display only. When the viewer
skips an old log prefix to catch up, **Recent path** starts at the retained
part of the trajectory.

The browser requests at most two updates per second and stops polling in a
hidden tab. A late join can miss earlier views. When the recording closes,
the page switches to replay using the full recorded stream. Keep the
terminal open until it loads. Ctrl+C stops the viewer independently of flight.

By default, no viewer, video encoder or browser runs as part of acquisition.
A separate live viewer still shares CPU and storage with the flight. For a
timing comparison leave it closed and use `activebench view` afterwards.
`activebench run … --view` also waits until the run ends.

## Replay a recording

With [the viewer dependencies](DEPLOYMENT.md#install-the-cli) installed,
`activebench view` opens the latest completed flight under `runs/`.
The timeline supports dragging and the space bar toggles playback.
The number of method observations can differ from the number of camera
frames. **Trial** indicates a shortened budget.

For a scored RAUM flight, pass the run directory or its `episode/` child.
The viewer looks for the adjacent `NAME-scores/scores.json`. If the score
folder is elsewhere, use

```bash
activebench view runs/first --scores runs/first-scores
```

The viewer checks the episode, stream and deadline model before showing
a comparison. It pairs renders with the same target pixels. Opening a
recording never trains a model or computes a score. See [scoring RAUM](https://github.com/StevenKuang/RAUM/blob/main/docs/INSTALL.md#score-a-flight)
and [scoring a campaign](REPRODUCE.md#score-and-compare).

## On a server

To transfer a recording, create one local HTML file with a new filename.

```bash
activebench view --no-browser --output flight.html
```

Copy that file to your laptop and open it in a browser. Check the
[media terms](../THIRD_PARTY.md) before sharing any recording.

For live viewing over SSH, forward a port from your laptop with
`ssh -L 8765:127.0.0.1:8765 user@server`. In the remote shell, activate
your CLI environment and run

```bash
activebench view --live --no-browser --port 8765
```

Open the full URL printed by the command on your laptop. The server
listens only on the loopback interface. Keep its temporary URL private.
