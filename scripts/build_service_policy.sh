#!/usr/bin/env bash
# Build the self-contained image of the camera-guided controller (docker/service.Dockerfile).
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=docker/versions.env
source "${repo_root}/docker/versions.env"

git -C "${repo_root}" submodule update --init third_party/task_repo

docker build \
    --file "${repo_root}/docker/service.Dockerfile" \
    --tag "${SERVICE_POLICY_IMAGE}" \
    "${repo_root}"
