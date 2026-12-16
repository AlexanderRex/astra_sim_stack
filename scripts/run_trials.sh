#!/usr/bin/env bash
# Score a policy image over many episodes: simulators in parallel, each with its own seed, episodes
# ended early by a wall-clock limit. Prints the summary when done (scripts/trial_summary.py).
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
    cat <<'USAGE'
Usage: scripts/run_trials.sh [-n EPISODES] [-s SIMS] [-t MINUTES] [--seed SEED] IMAGE

Runs IMAGE with its default command, as the evaluator does, against SIMS headless simulators
until EPISODES episodes are scored in total.
  -n EPISODES  scored episodes in total (default 20)
  -s SIMS      simulators in parallel, on ports 50001.. (default 1)
  -t MINUTES   wall-clock limit per episode (default: none, the service's own 300 min). An
               episode cut by it is scored as it stands; pick a limit well above what a successful
               episode takes on this machine, or slow successes are counted as failures.
  --seed SEED  seed of the first simulator; simulator i uses SEED+i (default 42)
Records: third_party/task_repo/eval_result/trials/<UTC time>/ (score, events and videos per
episode, simulator and policy logs, summary.txt).
USAGE
}

episodes=20 sims=1 minutes=300 seed=42
while (($#)); do
    case "$1" in
        -n) episodes="$2"; shift 2 ;;
        -s) sims="$2"; shift 2 ;;
        -t) minutes="$2"; shift 2 ;;
        --seed) seed="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        -*) usage >&2; exit 2 ;;
        *) break ;;
    esac
done
(($# == 1)) || { usage >&2; exit 2; }
image="$1"
[[ "${episodes}" =~ ^[1-9][0-9]*$ && "${sims}" =~ ^[1-9][0-9]*$ && "${seed}" =~ ^[0-9]+$ ]] \
    || { usage >&2; exit 2; }

# shellcheck source=docker/versions.env
source "${repo_root}/docker/versions.env"
for required in "${SIM_IMAGE}" "${image}"; do
    docker image inspect "${required}" >/dev/null 2>&1 || { echo "${required} is not built." >&2; exit 1; }
done

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
run="trials/${stamp}"
out="${repo_root}/third_party/task_repo/eval_result/${run}"
mkdir -p "${out}"
share=$(((episodes + sims - 1) / sims))
caches=()
for volume in cache-kit:/isaac-sim/kit/cache data-kit:/isaac-sim/kit/data logs-kit:/isaac-sim/kit/logs \
    cache-ov:/root/.cache/ov cache-gl:/root/.cache/nvidia/GLCache cache-compute:/root/.nv/ComputeCache \
    logs:/root/.nvidia-omniverse/logs data:/root/.local/share/ov/data cache-hub:/var/cache/hub; do
    caches+=(-v "astra_isaac-${volume}")
done

stop() {
    local i
    for ((i = 0; i < sims; i++)); do
        docker logs "trial-${stamp}-sim${i}" >"${out}/sim${i}.log" 2>&1 || true
        docker logs "trial-${stamp}-policy${i}" >"${out}/policy${i}.log" 2>&1 || true
        docker rm -f "trial-${stamp}-policy${i}" "trial-${stamp}-sim${i}" >/dev/null 2>&1 || true
    done
}
trap stop EXIT
trap 'exit 130' INT TERM

for ((i = 0; i < sims; i++)); do
    python3 -c 'import json, sys; c = json.load(open(sys.argv[1])); c["seed"] = int(sys.argv[2]); print(json.dumps(c))' \
        "${repo_root}/docker/eval_server.json" "$((seed + i))" >"${out}/eval_server${i}.json"
    docker run -d -t --name "trial-${stamp}-sim${i}" --network host --gpus all \
        -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
        -v "${repo_root}/third_party/task_repo:/workspace/task" \
        -v "${out}/eval_server${i}.json:/workspace/eval_server.json:ro" "${caches[@]}" \
        "${SIM_IMAGE}" bash scripts/run_eval_env.sh --viz=none --eval_env_config=/workspace/eval_server.json \
        --ipc_port="$((50001 + i))" --eval_wall_timeout_minutes="${minutes}" \
        --eval_record_dir="./eval_result/${run}/sim${i}" >/dev/null
done

running=()
for ((i = 0; i < sims; i++)); do
    deadline=$((SECONDS + 900))
    until docker logs "trial-${stamp}-sim${i}" 2>&1 | grep -q "\[grpc_policy\] listening"; do
        if [[ -z "$(docker ps -q --filter "name=trial-${stamp}-sim${i}$")" ]] || ((SECONDS >= deadline)); then
            echo "Simulator ${i} did not start; log in ${out}/sim${i}.log" >&2
            exit 1
        fi
        sleep 2
    done
    mkdir -p "${out}/policy${i}"
    docker run -d --name "trial-${stamp}-policy${i}" --network host --user "$(id -u):$(id -g)" -e HOME=/tmp \
        -e ECM27_EVAL_ENDPOINT="127.0.0.1:$((50001 + i))" -v "${out}/policy${i}:/workspace/task/eval_result" \
        "${image}" >/dev/null
    running+=("${i}")
    echo "Simulator ${i} (seed $((seed + i))) running ${image}"
done

while ((${#running[@]})); do
    sleep 20
    still=()
    for i in "${running[@]}"; do
        scored=$(find "${out}/sim${i}" -name score.json 2>/dev/null | wc -l)
        if ((scored >= share)); then
            docker rm -f "trial-${stamp}-policy${i}" >/dev/null
        elif [[ -z "$(docker ps -q --filter "name=trial-${stamp}-sim${i}$")" ]]; then
            echo "Simulator ${i} stopped after ${scored} episodes" >&2
        elif [[ -z "$(docker ps -q --filter "name=trial-${stamp}-policy${i}$")" ]]; then
            echo "Policy ${i} exited after ${scored} episodes; log in ${out}/policy${i}.log" >&2
        else
            still+=("${i}")
        fi
    done
    running=("${still[@]}")
done

stop
trap - EXIT
python3 "${repo_root}/scripts/trial_summary.py" "${out}" | tee "${out}/summary.txt"
