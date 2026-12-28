# Campaign editor

The campaign editor is a local browser application for authoring a campaign: the scenes, the drone's start, the
actors and their routes at each level, and the evaluation cameras. It exports an immutable bundle that the
platform flies and scores. The packaged campaigns were authored with it: `configs/campaign/default.yaml` (four
scenes) and `configs/campaign/extension.yaml` (two scenes).

## Start

```bash
source env.sh
campaign-editor --workspace editor-workspace --habitat-python $SIM_PY \
    --gs-python /path/to/habitat-gs/bin/python --open
```

The editor serves <http://127.0.0.1:8770> on this machine only (`--port` changes the port). `campaign-editor` is
installed with ActiveBench (`python -m campaign_editor` is the same). The browser loads three.js and Spark from a
CDN on first use. The interface needs no GPU; previews, validation and reference rendering run as jobs in the
simulator interpreters you name (`--habitat-python` for mesh scenes, `--gs-python` for 3DGS scenes), so
ActiveBench must be installed in those environments too.

A new workspace starts from a copy of `configs/campaign/default.yaml` in `editor-workspace/project.yaml`; Save
never changes the tracked file. `--project PATH` opens another saved project in a new workspace, and
`--starter-project` starts from the installed scenes instead. Jobs, logs and previews stay under
`editor-workspace/jobs/`.

## Edit actors and routes

1. Select a scene in the left panel and a level, D0 to D3. D0 never has actors.
2. **+ Add person** or **+ Add object** opens the model library: the installed Habitat humanoids and ReplicaCAD
   objects. `ACTIVEBENCH_HUMAN_ASSETS` (a path-separated list) adds further humanoid directories.
3. Select an actor in the viewport or the list. Drag a waypoint's handle to move that point; dragging between
   waypoints inserts a point there. **Shift** before a drag moves the whole path. The inspector edits points,
   speed, phase, loop or back-and-forth traversal and scale.
4. Keep the levels nested: **Copy actor & path** in one level, switch to the next level of the same scene, and
   paste. The pasted actor is independent and keeps model, path, speed and phase.
5. Under **Embodiment**, set the drone's start position, heading and pitch, its body radius and contact margin,
   speed and turn rates. A changed radius or margin needs a matching collision proxy.
6. **Validate start & actor sweeps** checks that no actor enters the drone's start during the first seconds.

The timeline plays all actors together (Space: play or pause; drag the slider to seek). Switching levels keeps
the time, so the four levels are easy to compare. **Simulator preview** renders the selected camera at the
current time in the real simulator: dynamic RGB, clean RGB and the occlusion mask side by side.

Viewport navigation: W / A / S / D move, Q / E move down / up, Shift moves faster, right drag looks around, the
wheel flies forward and back, middle drag pans. Escape cancels a drag. Undo and Redo keep up to 60 states. In a
3DGS scene, **Interior view** cuts the splats above a chosen height to show the rooms; it changes only the view.

## Evaluation views

Turn on **Evaluation views** to show the camera catalogs. Each scene has two, shared by its four levels
([BENCHMARK.md](BENCHMARK.md#evaluation-views)):

- **Uniform cube views.** **Sample uniform centers** draws spread, reachable centers; each center has six
  square 90° faces. Centers can be moved by handle or by coordinates.
- **Severe and clean views.** After the routes of D1 to D3 are final, **Generate severe / clean** samples one
  shared catalog and measures every candidate against each level. Severe: the actors' occlusion covers at least
  40 % of the image over the episode. Clean: no actor ever occludes the view. The quotas (`severe_count`,
  `clean_count`, default 20 each) are filled with further candidates, up to 2,000 per scene; a class still short
  is reported, never relaxed. **Remeasure current fixed cameras** classifies the saved cameras again without
  moving them.

A measurement records the routes, cameras and settings it was made with. Editing a route marks it stale; preparing
references needs current measurements and saved regional cameras.

## Save and export

- **Open…** (Ctrl/Cmd+O) opens a project, an exported bundle or a single episode file as a draft.
- **Save** (Ctrl/Cmd+S) writes the current project. If another program changed the file since it was loaded,
  Save refuses; reload it or use **Save as…** (Ctrl/Cmd+Shift+S), which never overwrites an existing file.
- **Export campaign** writes a new, immutable bundle; an existing export name is refused:

```text
editor-workspace/exports/<name>/
  campaign.yaml                 the campaign
  configs/<scene>__dN__sS.yaml  one episode per scene and level
  trajectories/<scene>/dN/      compiled walking routes of the human actors
  evaluation/<scene>/           saved camera centers and poses
  evaluation/prepared/          references, written by the reproduction command
  provenance/                   the project and its manifest
  results/                      campaign output (default of --out-dir)
```

Scene assets, recordings and models are referenced by path and sha256, never copied.

## Reproduce an export

```bash
EXPORT=editor-workspace/exports/NAME
GS_PY=/path/to/habitat-gs/bin/python          # the 3DGS simulator environment; SIM_PY is the mesh simulator's
# inspect: what is validated and prepared
campaign-editor campaign --campaign $EXPORT/campaign.yaml
# check every start and render the saved cameras; references need torch with CUDA (the habitat-gs environment)
campaign-editor campaign --campaign $EXPORT/campaign.yaml --habitat-python $SIM_PY --gs-python $GS_PY \
    --reference-python $GS_PY --validate --prepare-references
# fly, reconstruct and score with campaign-ros (source ROS 2 Jazzy first)
campaign-editor campaign --campaign $EXPORT/campaign.yaml --habitat-python $SIM_PY --gs-python $GS_PY \
    --ros-python $SIM_PY --out-dir runs/my-campaign --execute
```

The output has the layout of [REPRODUCE.md](REPRODUCE.md#output-layout). Preparation renders exactly the saved
cameras and never resamples them.

## Change the packaged campaign

Open `configs/campaign/default.yaml` (or `extension.yaml`) with **Open…**, edit, **Save**, then recompile the
packaged episodes and manifests:

```bash
python scripts/install_scenes.py export-episodes --replace
python scripts/install_scenes.py write-manifests
python scripts/install_scenes.py verify
```

A changed campaign is a new benchmark: its results do not share a table with the paper's. To review changed
routes, `python -m campaign_editor.overview_export --editor-url http://127.0.0.1:8770 --cdp-port-file
CHROMIUM_PROFILE/DevToolsActivePort --output-root editor-workspace/overviews` renders one top-down image per
scene with D1, D2 and D3 side by side (it needs the editor open in Chromium with a DevTools port, and Node.js).
