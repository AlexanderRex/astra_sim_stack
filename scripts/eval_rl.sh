#!/usr/bin/env bash
# Evaluation of a GR00T policy (optionally an RL checkpoint) on one task stage, in the training container.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
    cat <<'EOF'
Usage: scripts/eval_rl.sh [CONFIG] [hydra overrides...]

Runs src/astra/rl/evaluate.py with CONFIG (default stage3_ppo_gr00t), rollout model and env.eval
only. Typical overrides:
  runner.ckpt_path=/workspace/data/rl/runs/<exp>/<exp>/checkpoints/global_step_N/actor/model_state_dict/full_weights.pt
  runner.logger.experiment_name=eval_step_N   (results: DATA_DIR/rl/runs/eval_step_N/eval_metrics.json)
  algorithm.eval_rollout_epoch=12             (episodes = env.eval.total_num_envs x this)
Without runner.ckpt_path the untrained checkpoint is evaluated.
EOF
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
esac
config="${1:-stage3_ppo_gr00t}"
(($# == 0)) || shift
[[ -f "${repo_root}/src/astra/rl/config/${config}.yaml" ]] || { echo "no src/astra/rl/config/${config}.yaml" >&2; exit 2; }

# shellcheck disable=SC2016  # $0 and $@ are expanded by the container's bash -c, not the host shell
exec "${repo_root}/scripts/start_train.sh" bash -c '
    set -euo pipefail
    export RLINF_EXT_MODULE=astra.rl.rlinf_env
    # Ray starts inside the container; keep its files on the container disk.
    export RAY_TMPDIR=/tmp/ray
    # Not PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True: RLinf sends the weights to the rollout
    # worker as CUDA IPC handles, which then need pidfd_getfd, not permitted in the container.
    exec python -m astra.rl.evaluate --config-name "$0" "$@"
' "${config}" "$@"
