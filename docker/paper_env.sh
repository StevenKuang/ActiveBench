# shellcheck shell=bash disable=SC2034
# Source from bash inside an ActiveBench image: the environment every cell of the paper's campaign ran with
# (docs/REPRODUCE.md, "Run the paper's campaign"). A value that is already set is kept.
#
#   ACTIVEBENCH_WORKSPACE_BOX_POLICY         no method receives the scene's bounds: a box of 40 m x 40 m x 10 m
#                                            around the start instead ...
#   ACTIVEBENCH_WORKSPACE_BOX_SCENE_METHODS  ... except the two methods that cannot work in it (marked in the paper)
#   ACTIVEBENCH_OWNER_GC_POLICY              no full garbage collection in the process that owns the clock
#   FASTRTPS_DEFAULT_PROFILES_FILE           the same-host DDS profile with large shared-memory segments
export ACTIVEBENCH_WORKSPACE_BOX_POLICY="${ACTIVEBENCH_WORKSPACE_BOX_POLICY:-start_box_40x40x10_v1}"
export ACTIVEBENCH_WORKSPACE_BOX_SCENE_METHODS="${ACTIVEBENCH_WORKSPACE_BOX_SCENE_METHODS:-activegamer-adapter-v2,magician-adapter-v3}"
export ACTIVEBENCH_OWNER_GC_POLICY="${ACTIVEBENCH_OWNER_GC_POLICY:-freeze_no_full_v1}"
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-${ACTIVEBENCH_ROOT:-/opt/activebench}/docker/fastdds-large-shm.xml}"
# The two simulator interpreters of the images: mesh scenes run in the first, Gaussian scenes in the second.
SIM_PY="${ACTIVEBENCH_SIM_PYTHON:-/opt/venvs/habitat-ros312/bin/python}"
GS_PY="${ACTIVEBENCH_GS_PYTHON:-/opt/conda/envs/habitat-gs/bin/python}"
MESH_SCENES="apartment_1 mp3d_17DRP5sb8fy skokloster-castle"
GS_SCENES="interior_0007 interior_0044 interior_0637"
LEVELS="d0 d1 d2 d3"

# scene_python SCENE: the simulator interpreter of a scene, or a message when the image cannot simulate it.
scene_python() {
  case " $MESH_SCENES " in *" $1 "*) echo "$SIM_PY"; return 0 ;; esac
  case " $GS_SCENES " in
    *" $1 "*)
      if [ ! -x "$GS_PY" ]; then
        echo "$1 is a Gaussian scene and this image has no habitat-gs environment ($GS_PY): use the image built by 'docker/activebench.sh build' (not 'build core')" >&2
        return 1
      fi
      echo "$GS_PY"; return 0 ;;
  esac
  echo "unknown scene $1 (scenes: $MESH_SCENES $GS_SCENES)" >&2
  return 1
}
