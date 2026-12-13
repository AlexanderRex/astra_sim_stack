#!/usr/bin/env bash
# Build the self-contained GR00T policy image (docker/groot.Dockerfile) with the checkpoint and
# Cosmos-Reason2-2B inside.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=docker/versions.env
source "${repo_root}/docker/versions.env"

fail() {
    echo "$*" >&2
    exit 1
}

checkpoints="${repo_root}/src/astra/checkpoints"
checkpoint="${1:-checkpoint-30000}"
[[ -f "${checkpoints}/${checkpoint}/model.safetensors.index.json" ]] \
    || fail "No GR00T checkpoint at ${checkpoints}/${checkpoint}. Usage: $0 [CHECKPOINT_DIR_NAME]"

# GR00T loads Cosmos-Reason2-2B by name ("main"); a download by revision does not write refs/main.
cosmos="${checkpoints}/hf_home/hub/models--nvidia--Cosmos-Reason2-2B"
[[ -f "${cosmos}/snapshots/${COSMOS_REVISION}/model.safetensors" ]] || fail "Cosmos-Reason2-2B is missing. Download it \
(Hugging Face login with access to the gated model):
  HF_HUB_CACHE=${checkpoints}/hf_home/hub hf download nvidia/Cosmos-Reason2-2B --revision ${COSMOS_REVISION} --exclude '*.png'"
mkdir -p "${cosmos}/refs"
printf %s "${COSMOS_REVISION}" > "${cosmos}/refs/main"

gr00t_src="${repo_root}/third_party/isaac_gr00t"
if [[ ! -d "${gr00t_src}/.git" ]]; then
    git clone --filter=blob:none --no-checkout https://github.com/NVIDIA/Isaac-GR00T.git "${gr00t_src}"
fi
if [[ "$(git -C "${gr00t_src}" rev-parse HEAD 2>/dev/null)" != "${ISAAC_GR00T_COMMIT}" ]] \
    || [[ -z "$(ls -A "${gr00t_src}/gr00t" 2>/dev/null)" ]]; then
    git -C "${gr00t_src}" fetch --quiet origin "${ISAAC_GR00T_COMMIT}"
    GIT_LFS_SKIP_SMUDGE=1 git -C "${gr00t_src}" -c advice.detachedHead=false checkout --quiet "${ISAAC_GR00T_COMMIT}"
fi
[[ -z "$(git -C "${gr00t_src}" status --porcelain --untracked-files=no)" ]] \
    || fail "${gr00t_src} has local changes; the image must use the pinned commit unchanged."

DOCKER_BUILDKIT=1 docker build --network host \
    --file "${repo_root}/docker/groot.Dockerfile" \
    --build-context weights="${checkpoints}" \
    --build-arg GROOT_CHECKPOINT="${checkpoint}" \
    --tag "${GROOT_POLICY_IMAGE}" \
    "${repo_root}"
