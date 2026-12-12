#!/usr/bin/env bash
# RL post-training of GR00T on one task stage with RLinf, in the training container.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
    cat <<'EOF'
Usage: scripts/train_rl.sh [CONFIG] [hydra overrides...]

CONFIG names a file in src/astra/rl/config/ without .yaml (default stage3_ppo_gr00t). Overrides
are Hydra's, e.g. runner.max_epochs=5 env.train.total_num_envs=2.

Needs: astra/train (scripts/build_train.sh), the RLinf checkpoint copy
(scripts/prepare_rl_checkpoint.py) and the stage's start states under DATA_DIR/rl/
(scripts/build_rl_start_states.py). DATA_DIR defaults to data/. Logs and checkpoints go to
DATA_DIR/rl/runs/<experiment>/.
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
    # Ray'\''s memory monitor reads the container cgroup, whose usage includes the page cache of the
    # ~24 GB checkpoint being written; at each save it killed workers while the host still had
    # ~6 GB unused (free) and the cache was reclaimable. Leave real shortages to the kernel.
    export RAY_memory_monitor_refresh_ms=0
    # Not PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True: RLinf sends the weights to the rollout
    # worker as CUDA IPC handles, which then need pidfd_getfd, not permitted in the container.
    exec python -m astra.rl.train --config-name "$0" "$@"
' "${config}" "$@"
