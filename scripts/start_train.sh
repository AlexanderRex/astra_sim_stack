#!/usr/bin/env bash
# Run a command in the RL training container (astra/train), e.g. the environment check or training.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
compose=(docker compose --env-file "${repo_root}/docker/versions.env" -f "${repo_root}/docker/docker-compose.yml")

usage() {
    cat <<'EOF'
Usage: scripts/start_train.sh [COMMAND...]

Runs COMMAND (default: bash) in a new astra/train container, in /workspace/src, with Kit's Python
as "python". Mounts: the task repo at /workspace/task, src/ at /workspace/src, the checkpoints
read-only at /workspace/checkpoints, the Hugging Face hub cache read-only at /hf, data/ at
/workspace/data, and the sim service's Kit caches.

  scripts/start_train.sh python -m astra.rl.env_check --num-envs 2

Build the image first with scripts/build_train.sh. SIM_CPUSET pins the container as for the sim;
DATA_DIR replaces data/ (e.g. another checkout's, where the downloads are).
Paths may be symlinks (git worktrees); their targets are mounted.
EOF
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
esac

# shellcheck source=docker/versions.env
source "${repo_root}/docker/versions.env"
docker image inspect "${TRAIN_IMAGE}" >/dev/null 2>&1 || {
    echo "${TRAIN_IMAGE} is not built. Run scripts/build_train.sh first." >&2
    exit 1
}

TRAIN_TASK_REPO="$(realpath "${repo_root}/third_party/task_repo")"
TRAIN_CHECKPOINTS="$(realpath "${repo_root}/src/astra/checkpoints")"
TRAIN_HF_CACHE="$(realpath "${HF_CACHE:-${TRAIN_CHECKPOINTS}/hf_home/hub}")"
TRAIN_DATA="${DATA_DIR:-${repo_root}/data}"
mkdir -p "${TRAIN_DATA}"
TRAIN_DATA="$(realpath "${TRAIN_DATA}")"
export TRAIN_IMAGE TRAIN_TASK_REPO TRAIN_CHECKPOINTS TRAIN_HF_CACHE TRAIN_DATA

(($# > 0)) || set -- bash
# "python" is Kit's Python (the image's /usr/local/bin/python wrapper).
exec "${compose[@]}" run --rm train "$@"
