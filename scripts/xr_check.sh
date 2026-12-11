#!/usr/bin/env bash
# Check VR teleoperation (CloudXR + Meta Quest 3) with Isaac Lab's stock XR demo in the sim image.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
compose=(docker compose --env-file "${repo_root}/docker/versions.env" -f "${repo_root}/docker/docker-compose.yml")
state="${XDG_CACHE_HOME:-${HOME}/.cache}/astra/xr"
client_url="https://nvidia.github.io/IsaacCapture/client/release-1.3.x"
task_repo="${ASTRA_XR_TASK_REPO:-${repo_root}/third_party/task_repo}"
export ASTRA_XR_TASK_REPO="${task_repo}"

usage() {
    cat <<EOF
Usage: scripts/xr_check.sh [--galbot [--profile] [--xr-scale=0.8] [--lead=0.2]]

Runs Isaac Lab's Franka cube-stacking demo (headless) driven by motion controllers
and starts the CloudXR runtime, so a Quest 3 can connect and stream the scene in
stereo. With --galbot, runs scripts/galbot_xr_teleop.py instead: Galbot in the
task scene. With --profile, log loop timings and hand tracking to a CSV.
With --xr-scale, set the XR render resolution multiplier for this run.
With --lead, aim the hands that many seconds ahead to cancel the arm drives' lag.
Ctrl+C stops it. ASTRA_XR_TASK_REPO can point to a populated task repo.

Running it accepts the NVIDIA CloudXR EULA:
https://github.com/NVIDIA/IsaacTeleop/blob/main/deps/cloudxr/CLOUDXR_LICENSE
EOF
}

run='cd /workspace/isaaclab && exec python -u scripts/environments/teleoperation/teleop_se3_agent.py \
    --task Isaac-Stack-Cube-Franka-IK-Abs-v0 --headless --xr'
# shellcheck disable=SC2016  # $PYTHON_BIN expands inside the container
case "${1:-}" in
    "") ;;
    --galbot)
        run='source scripts/runtime_common.sh && exec "$PYTHON_BIN" -u /workspace/astra/galbot_xr_teleop.py'
        shift
        for option in "$@"; do
            case "${option}" in
                --profile) run+=" ${option}" ;;
                --xr-scale=*|--lead=*)
                    if [[ ! ${option#*=} =~ ^[0-9]+([.][0-9]+)?$ ]]; then
                        usage >&2
                        exit 2
                    fi
                    run+=" ${option}"
                    ;;
                *) usage >&2; exit 2 ;;
            esac
        done
        shift "$#"
        if [[ ! -f "${task_repo}/scripts/runtime_common.sh" ]]; then
            echo "Set ASTRA_XR_TASK_REPO to the populated task repo checkout." >&2
            exit 1
        fi
        ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
if [[ $# -gt 0 ]]; then
    usage >&2
    exit 2
fi

# shellcheck source=docker/versions.env
source "${repo_root}/docker/versions.env"
if ! docker image inspect "${SIM_IMAGE}" >/dev/null 2>&1; then
    echo "${SIM_IMAGE} is not built. Run scripts/build_sim.sh first." >&2
    exit 1
fi

# Isaac Lab loads the demo's robot from the asset root in apps/isaaclab.python.kit, which points at
# the Isaac 6.0 asset set; NVIDIA has not published it (404), so use the 5.1 set.
mkdir -p "${state}/home/.cloudxr/run"
docker run --rm --entrypoint cat "${SIM_IMAGE}" /workspace/isaaclab/apps/isaaclab.python.kit \
    | sed 's|\(persistent\.isaac\.asset_root\.cloud *= *"[^"]*/Assets/Isaac/\)6\.0"|\15.1"|' \
    > "${state}/isaaclab.python.kit"
if ! grep -q 'asset_root\.cloud *= *".*/Assets/Isaac/5\.1"' "${state}/isaaclab.python.kit"; then
    echo "Could not set the asset root in isaaclab.python.kit; the image layout changed." >&2
    exit 1
fi

# The CloudXR launcher prompts for its EULA unless this marker exists (as ACCEPT_EULA=Y does for
# Isaac Sim in docker-compose.yml).
echo accepted > "${state}/home/.cloudxr/run/eula_accepted"

host_ip="$(ip route get 1.1.1.1 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}')"
echo "On the headset: open ${client_url}, Server IP ${host_ip:-<IP of this machine>}."

# Headless: Isaac Lab starts the XR session itself; with the Kit window it waits for a click on
# Start XR. HOME is a host directory, so CloudXR's state (EULA marker, logs) persists between runs.
exec "${compose[@]}" run --rm --no-deps \
    -v "${state}/isaaclab.python.kit:/workspace/isaaclab/apps/isaaclab.python.kit:ro" \
    -v "${state}/home:/tmp/xrhome" -e HOME=/tmp/xrhome \
    -v "${repo_root}/scripts/galbot_xr_teleop.py:/workspace/astra/galbot_xr_teleop.py:ro" \
    sim bash -c "${run}"
