#!/usr/bin/env bash
# Build astra/train: the sim image plus RLinf and Isaac-GR00T N1.7, for RL post-training only.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=docker/versions.env
source "${repo_root}/docker/versions.env"

fail() {
    echo "$*" >&2
    exit 1
}

command -v docker >/dev/null 2>&1 || fail "Required command is missing: docker"
docker info >/dev/null 2>&1 || fail "Cannot reach the Docker daemon. Start Docker and check socket access."
docker image inspect "${SIM_IMAGE}" >/dev/null 2>&1 \
    || fail "${SIM_IMAGE} is missing; build it first with ./scripts/build_sim.sh"

# The context is docker/ only: the image takes the task repo and its pins from the sim image.
docker build \
    --file "${repo_root}/docker/train.Dockerfile" \
    --build-arg "SIM_IMAGE=${SIM_IMAGE}" \
    --build-arg "RLINF_COMMIT=${RLINF_COMMIT}" \
    --build-arg "RL_GR00T_COMMIT=${RL_GR00T_COMMIT}" \
    --tag "${TRAIN_IMAGE}" \
    "${repo_root}/docker"
