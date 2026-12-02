#!/usr/bin/env bash
# Check that the RL training image runs checkpoint-30000 like the eval GR00T image does.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=docker/versions.env
source "${repo_root}/docker/versions.env"
# shellcheck source=scripts/gr00t_common.sh
source "${repo_root}/scripts/gr00t_common.sh"

usage() {
    cat <<'USAGE'
Usage: scripts/rl_parity_test.sh [CHECKPOINT_DIR]

Runs the same seeded observations through CHECKPOINT_DIR (default
src/astra/checkpoints/checkpoint-30000) in the eval GR00T image and, through the copy made by
scripts/prepare_rl_checkpoint.py, in TRAIN_IMAGE (scripts/build_train.sh), then compares the
actions (scripts/rl_parity_test.py). Prints PARITY OK or PARITY FAILED and exits 0 or 1.
Networking is off in both containers. Results go to data/rl_parity/.
USAGE
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
esac
(($# <= 1)) || { usage >&2; exit 2; }

checkpoint="$(realpath "${1:-${repo_root}/src/astra/checkpoints/checkpoint-30000}")"
rl_checkpoint="${checkpoint}-rlinf"
# The repo, task repo and checkpoints may be symlinks (worktrees); mount their real paths.
task_repo="$(realpath "${repo_root}/third_party/task_repo")"
out="${repo_root}/data/rl_parity"
mkdir -p "${out}"
docker image inspect "${TRAIN_IMAGE}" >/dev/null 2>&1 || { echo "${TRAIN_IMAGE} is missing: scripts/build_train.sh" >&2; exit 1; }
python3 "${repo_root}/scripts/prepare_rl_checkpoint.py" "${checkpoint}" "${rl_checkpoint}"
gr00t_prepare "${checkpoint}"  # fills gr00t_run_args (eval image, /ckpt = checkpoint) and checks the hub cache

mounts=(-v "${repo_root}:/astra:ro" -v "${task_repo}:/task:ro" -v "${out}:/out")

echo "=== eval image ${gr00t_image}"
docker run --rm --network none "${gr00t_run_args[@]}" "${mounts[@]}" \
    "${gr00t_image}" python /astra/scripts/rl_parity_test.py dump /out/eval.npz

echo "=== training image ${TRAIN_IMAGE}"
docker run --rm --network none --gpus all --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e HF_HUB_CACHE=/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e GROOT_PATCH_MISTRAL=1 -e NO_ALBUMENTATIONS_UPDATE=1 \
    -v "${hf_cache}:/hf:ro" -v "${rl_checkpoint}:/ckpt:ro" "${mounts[@]}" \
    "${TRAIN_IMAGE}" bash -c '"$PYTHON_BIN" /astra/scripts/rl_parity_test.py dump /out/train.npz'

echo "=== compare"
docker run --rm --network none -v "${repo_root}:/astra:ro" -v "${out}:/out:ro" \
    "${gr00t_image}" python /astra/scripts/rl_parity_test.py compare /out/eval.npz /out/train.npz
