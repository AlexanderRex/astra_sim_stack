#!/usr/bin/env bash
# Run one isolated stage through the RGB policy and native scoring interfaces.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
if [[ "${1:-}" == --help || $# == 0 ]]; then
    echo "Usage: scripts/run_standalone_stage.sh STAGE [--trials N] [--output PATH]"
    exit 0
fi
stage="$1"
shift
if [[ ! "$stage" =~ ^[1-6]$ || ! -f "scripts/evaluate_stage_${stage}.py" ]]; then
    echo "This checkout does not provide standalone stage $stage." >&2
    exit 2
fi

compose=(docker compose --env-file docker/versions.env
    -f docker/docker-compose.yml -f docker/standalone-stage.compose.yml)
task="$root/third_party/task_repo"
patch="$root/docker/patches/task-repo-stage-${stage}-standalone.patch"
if [[ ! -e "$task/.git" ]]; then
    echo "Initialize third_party/task_repo before running trials." >&2
    exit 1
fi
if [[ -n "$("${compose[@]}" ps --status running -q sim)" ]]; then
    echo "An evaluation server is already running." >&2
    exit 1
fi

applied=false
if ! git -C "$task" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$task" apply --check "$patch"
    git -C "$task" apply "$patch"
    applied=true
fi
# The EXIT trap calls this function.
# shellcheck disable=SC2329
stop_server() {
    local status=$?
    trap - EXIT
    if ((status != 0)); then
        "${compose[@]}" logs --tail 45 sim >&2 || true
    fi
    "${compose[@]}" rm --stop --force sim >/dev/null 2>&1 || true
    if "$applied"; then
        git -C "$task" apply --reverse "$patch" || status=1
    fi
    exit "$status"
}
trap stop_server EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

SIM_VIZ=none "${compose[@]}" up -d sim
deadline=$((SECONDS + 420))
until "${compose[@]}" logs --no-log-prefix sim 2>&1 | grep -F '[grpc_policy] listening' >/dev/null; do
    if [[ -z "$("${compose[@]}" ps --status running -q sim)" ]] || ((SECONDS >= deadline)); then
        echo "The evaluation server did not become ready." >&2
        exit 1
    fi
    sleep 1
done
"${compose[@]}" run --rm --entrypoint python policy "/workspace/standalone/evaluate_stage_${stage}.py" "$@"
