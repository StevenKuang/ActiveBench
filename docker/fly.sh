#!/bin/bash
# Inside an ActiveBench image: fly one packaged episode the way a cell of the paper's campaign is flown.
#
#   docker/fly.sh SCENE LEVEL [METHOD] [--seconds N] [--out NEW_DIRECTORY] [--agent-options JSON] [--agent-python PATH]
#
#   SCENE   apartment_1 mp3d_17DRP5sb8fy skokloster-castle (meshes), interior_0007 interior_0044 interior_0637
#           (Gaussian scenes; they need the image with the habitat-gs environment)
#   LEVEL   d0 (static), d1, d2, d3 (more people and objects moving)
#   METHOD  a registered name (python -m activebench methods); default random-public-v1, the random walk of
#           the paper's roster, which needs no environment and no weights
#
# A flight takes the episode's 300 s on the wall clock plus set-up and closing. --seconds N flies a shortened
# copy of the episode: a trial, not an episode of the benchmark. The output directory must not exist
# (default /out/METHOD-SCENE-LEVEL-DATE-TIME). Fly one episode at a time on a GPU that does nothing else.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=docker/paper_env.sh
source "$HERE/paper_env.sh"
ROOT=${ACTIVEBENCH_ROOT:-/opt/activebench}
usage() { sed -n '2,14p' "${BASH_SOURCE[0]}"; }
POSITIONAL=(); SECONDS_LIMIT=""; OUT=""; OPTIONS=(); AGENT_PY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --seconds) SECONDS_LIMIT=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --agent-options) OPTIONS=(--agent-options "$2"); shift 2 ;;
    --agent-python) AGENT_PY=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "unknown option $1" >&2; usage >&2; exit 2 ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done
if [ "${#POSITIONAL[@]}" -lt 2 ] || [ "${#POSITIONAL[@]}" -gt 3 ]; then usage >&2; exit 2; fi
SCENE=${POSITIONAL[0]}; LEVEL=${POSITIONAL[1]}; METHOD=${POSITIONAL[2]:-random-public-v1}
LAUNCHER=$(scene_python "$SCENE")
EPISODE="$ROOT/scenes/$SCENE/episodes/${SCENE}__${LEVEL}__s0.yaml"
[ -f "$EPISODE" ] || { echo "no packaged episode $EPISODE (levels: $LEVELS)" >&2; exit 2; }
OUT=${OUT:-/out/$METHOD-$SCENE-$LEVEL-$(date +%Y%m%d-%H%M%S)}
[ ! -e "$OUT" ] || { echo "$OUT exists; a flight needs a new directory" >&2; exit 2; }
mkdir -p "$(dirname "$OUT")"
cd "$ROOT"
# The scene's files and its episodes, before a simulator is started (sizes, sha256, the collision proxy's
# binding to the scene files; a few seconds, no GPU).
"$SIM_PY" scripts/install_scenes.py verify --scenes "$SCENE" > "$OUT.scene-check.txt" 2>&1 || {
  cat "$OUT.scene-check.txt" >&2
  echo "the files of $SCENE are not complete under /data: run 'docker/activebench.sh fetch --scenes $SCENE'" >&2
  exit 1
}
rm -f "$OUT.scene-check.txt"
if [ -n "$SECONDS_LIMIT" ]; then
  SHORT="$OUT.episode.yaml"
  "$SIM_PY" - "$EPISODE" "$SHORT" "$SECONDS_LIMIT" <<'PY'
import sys
import yaml
source, target, seconds = sys.argv[1], sys.argv[2], float(sys.argv[3])
document = yaml.safe_load(open(source))
if not 0 < seconds <= float(document['episode']['max_sim_time']):
    raise SystemExit('--seconds must be positive and at most the episode\'s %s s' % document['episode']['max_sim_time'])
document['episode']['max_sim_time'] = seconds
with open(target, 'w') as handle:
    yaml.safe_dump(document, handle, sort_keys=False)
PY
  EPISODE=$SHORT
  echo "trial flight of $SECONDS_LIMIT s (not an episode of the benchmark): $EPISODE"
fi
# A method without an environment of its own runs in the simulator environment, as in a campaign cell;
# any other method runs in the environment its registration names (present in its method image).
ENVIRONMENT=$("$SIM_PY" -c "import sys; from activebench import registry; print(registry.default_env(sys.argv[1]) or '')" "$METHOD")
AGENT=()
if [ -n "$AGENT_PY" ]; then
  [[ "$METHOD" == *:* ]] || { echo "--agent-python requires an external factory" >&2; exit 2; }
  [ -f "$AGENT_PY" ] && [ -x "$AGENT_PY" ] || { echo "Agent Python is not executable: $AGENT_PY" >&2; exit 2; }
  AGENT=(--agent-python "$AGENT_PY")
elif [ -z "$ENVIRONMENT" ]; then
  AGENT=(--agent-python "$SIM_PY")
elif [ ! -x "${ACTIVEBENCH_ENVS_DIR:-/opt/conda/envs}/$ENVIRONMENT/bin/python" ]; then
  echo "$METHOD runs in the environment '$ENVIRONMENT', which this image does not have: build its method image (docker/README.md)" >&2
  exit 2
fi
echo "flying $METHOD in $SCENE at $LEVEL -> $OUT"
exec "$LAUNCHER" -m activebench run --config "$EPISODE" --agent "$METHOD" --out "$OUT" \
    --realtime-transport ros2_v1 --ros-python "$SIM_PY" --ros-sensor-payloads "${AGENT[@]}" "${OPTIONS[@]}"
