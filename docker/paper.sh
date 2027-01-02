#!/bin/bash
# Inside an ActiveBench image: the paper campaign protocol, one scene per group.
# docs/REPRODUCE.md ("Run the paper's campaign") is the reference; this script only issues its commands.
#
#   docker/paper.sh install [SCENE...]            fetch, check and install the evaluation package into /work
#                                                 (needs HF_TOKEN of an account that accepted the package's terms)
#   docker/paper.sh freeze SCENE LEVEL [METHOD...]  freeze the plan of a group and compare it with the paper's plan
#   docker/paper.sh fly    SCENE LEVEL            fly the cells of the frozen plan, one after the other
#   docker/paper.sh score  SCENE LEVEL            common reconstruction and scoring of the flown cells, then the table
#   docker/paper.sh table  SCENE [LEVEL]          the scores of the group, or of all scored levels of the scene
#   docker/paper.sh all    SCENE LEVEL [METHOD...]  freeze, fly, score
#   docker/paper.sh execute SCENE LEVEL            run a frozen group and score serially (activebench bench)
# LEVEL may also be "all" for D0 through D3 in one campaign at seed 0.
#
# METHOD: names of the paper's roster; default: every roster method whose environment this image has
# (the image built by 'docker/activebench.sh build' has random-public-v1; the campaign image has all eight
# baselines). A group's root is /work/roots/SCENE__LEVEL; a root is frozen once and never changed: move or
# name another one with ACTIVEBENCH_PAPER_ROOTS=/work/other-roots to fly a group again.
# Scoring trains two reconstructions at a time when 12 GiB of GPU memory are free (OFFLINE_JOBS,
# OFFLINE_MIN_FREE_GIB), as the campaign did on 32 GB GPUs; on a smaller GPU set OFFLINE_JOBS=1.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=docker/paper_env.sh
source "$HERE/paper_env.sh"
ROOT=${ACTIVEBENCH_ROOT:-/opt/activebench}
WORK=/work
ROOTS=${ACTIVEBENCH_PAPER_ROOTS:-$WORK/roots}
ENVS=${ACTIVEBENCH_ENVS_DIR:-/opt/conda/envs}
# The roster of the paper's baselines and the environment each runs in (- : the simulator environment).
ROSTER="random-public-v1:- r3con-pano-native-loop-v1:r3con gavis-public-api-v1:gavis fisherrf-public-api-v1:fisherrf
magician-adapter-v3:magician activegs-native-loop-v1:activegs activegamer-adapter-v2:activegamer trace:trace"
usage() { sed -n '2,20p' "${BASH_SOURCE[0]}"; }
die() { echo "$*" >&2; exit 1; }

available_methods() {
  local entry present=() absent=()
  for entry in $ROSTER; do
    if [ "${entry#*:}" = - ] || [ -x "$ENVS/${entry#*:}/bin/python" ]; then present+=("${entry%%:*}")
    else absent+=("${entry%%:*}"); fi
  done
  if [ "${#absent[@]}" -gt 0 ]; then
    echo "not in this image (no environment): ${absent[*]}" >&2
  fi
  echo "${present[*]}"
}

export_of() {   # the installed export that holds a group's episode
  local name="${1}__${2}__s0.yaml"
  if [ -f "$WORK/export/configs/$name" ]; then echo "$WORK/export"
  elif [ -f "$WORK/export-ext/configs/$name" ]; then echo "$WORK/export-ext"
  else die "no episode $name under $WORK/export or $WORK/export-ext: install the evaluation package first (docker/paper.sh install)"
  fi
}

freeze() {
  local scene=$1 level=$2; shift 2
  local -a conditions=("$level") seeds=()
  if [ "$level" = all ]; then
    read -r -a conditions <<< "$LEVELS"
    seeds=(--seeds 0)
  fi
  local methods="$*" export_dir root by_scene name python
  local catalog="${ACTIVEBENCH_PAPER_METHOD_CONFIG:-$ROOT/configs/methods.yaml}"
  if [[ " $methods " == *" raum "* && -z "${ACTIVEBENCH_PAPER_METHOD_CONFIG:-}" ]]; then
    die "Generate the RAUM campaign config with scripts/raum_flight.py --recipe-only --campaign-config and set ACTIVEBENCH_PAPER_METHOD_CONFIG."
  fi
  [ -f "$catalog" ] || die "method configuration is missing: $catalog"
  catalog=$(realpath "$catalog")
  export_dir=$(export_of "$scene" "${conditions[0]}")
  root="$ROOTS/${scene}__${level}"
  [ ! -e "$root" ] || die "$root exists: a frozen root is not changed (fly and score resume it; see --help for another root)"
  [ -n "$methods" ] || methods=$(available_methods)
  [ -x "$ENVS/bencheval/bin/python" ] || echo "note: this image has no evaluator environment ($ENVS/bencheval); the plan freezes, scoring will not run" >&2
  by_scene="{"
  for name in $MESH_SCENES; do by_scene+="\"$name\": \"$SIM_PY\", "; done
  for name in $GS_SCENES; do by_scene+="\"$name\": \"$GS_PY\", "; done
  by_scene="${by_scene%, }}"
  python=$(scene_python "$scene")
  mkdir -p "$ROOTS"
  cd "$ROOT"
  echo "freezing $scene $level: $methods"
  # shellcheck disable=SC2086  # the method names are separate arguments
  "$SIM_PY" -m activebench campaign-ros --configs-dir "$export_dir/configs" \
      --methods $methods --method-config "$catalog" \
      --scenes "$scene" --conditions "${conditions[@]}" "${seeds[@]}" --out-dir "$root" \
      --habitat-python "$SIM_PY" --ros-python "$SIM_PY" --habitat-python-by-scene "$by_scene" \
      --assets-dir "$export_dir/evaluation/prepared/assets" --regional-dir "$export_dir/evaluation/prepared/regional" \
      --offline-backend gsplat --offline-iterations 3000 --offline-resolution 640x480 \
      --native-deadline-policy final_gaussian_v1 --evaluate-native-final \
      --collision-response reject_whole_action_v1 > "$root.freeze.json"
  echo "frozen: $(find "$root/cells" -mindepth 1 -maxdepth 1 -type d | wc -l) cells in $root (simulator of the scene: $python)"
  "$SIM_PY" scripts/install_evaluation.py check-plan "$root/campaign.json" --dest "$WORK"
}

frozen_root() {
  local root="$ROOTS/${1}__${2}"
  [ -f "$root/campaign.json" ] || die "$root is not frozen yet: docker/paper.sh freeze $1 $2"
  echo "$root"
}

fly() {
  local root cells
  root=$(frozen_root "$1" "$2")
  cells=$(find "$root/cells" -mindepth 1 -maxdepth 1 -type d | wc -l)
  cd "$ROOT"
  "$SIM_PY" -m activebench campaign-ros --resume --out-dir "$root" --execute --acquisition-limit "$cells"
}

score() {
  local root
  root=$(frozen_root "$1" "$2")
  [ -x "$ENVS/bencheval/bin/python" ] || die "this image has no evaluator environment ($ENVS/bencheval): score in the image built by 'docker/activebench.sh build'"
  cd "$ROOT"
  "$SIM_PY" -m activebench campaign-ros --resume --out-dir "$root" --execute \
      --offline-jobs "${OFFLINE_JOBS:-2}" --offline-min-free-gib "${OFFLINE_MIN_FREE_GIB:-12}"
  "$SIM_PY" "$HERE/paper_table.py" "$root"
}

COMMAND=${1:-}
if [ $# -gt 0 ]; then shift; fi
case "$COMMAND" in
  install)
    cd "$ROOT"
    if [ $# -gt 0 ]; then
      "$SIM_PY" scripts/install_evaluation.py install --cache "$WORK/downloads" --dest "$WORK" --scenes "$@"
    else
      "$SIM_PY" scripts/install_evaluation.py install --cache "$WORK/downloads" --dest "$WORK"
    fi
    "$SIM_PY" scripts/install_evaluation.py status --dest "$WORK" ;;
  freeze) [ $# -ge 2 ] || { usage >&2; exit 2; }; freeze "$@" ;;
  fly) [ $# -eq 2 ] || { usage >&2; exit 2; }; fly "$@" ;;
  # campaign-ros --resume --execute already acquires pending cells before
  # scoring. Keep the existing lock, interruption and terminal-cell rules.
  execute) [ $# -eq 2 ] || { usage >&2; exit 2; }; OFFLINE_JOBS=1 score "$@" ;;
  score) [ $# -eq 2 ] || { usage >&2; exit 2; }; score "$@" ;;
  all) [ $# -ge 2 ] || { usage >&2; exit 2; }; freeze "$@"; fly "$1" "$2"; score "$1" "$2" ;;
  table)
    [ $# -ge 1 ] && [ $# -le 2 ] || { usage >&2; exit 2; }
    if [ $# -eq 2 ]; then "$SIM_PY" "$HERE/paper_table.py" "$ROOTS/${1}__${2}"
    else
      FOUND=()
      for level in $LEVELS; do
        if [ -f "$ROOTS/${1}__${level}/report/results.csv" ]; then FOUND+=("$ROOTS/${1}__${level}"); fi
      done
      [ "${#FOUND[@]}" -gt 0 ] || die "no scored root of $1 under $ROOTS"
      "$SIM_PY" "$HERE/paper_table.py" "${FOUND[@]}"
    fi ;;
  -h|--help|help) usage ;;
  *) usage >&2; exit 2 ;;
esac
