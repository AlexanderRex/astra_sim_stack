#!/usr/bin/env bash
# Download the N smallest episodes of one batch and run them through the full conversion pipeline,
# to check that the batch converts like the ones already in the training set before downloading it all.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
    cat <<'USAGE'
Usage: SIM_DATA_REPO=OWNER/NAME scripts/sample_batch_check.sh [BATCH] [N]

BATCH defaults to batch4, N to 2. Steps:
  1. self-tests of the converter and the stage-flag script (no data)
  2. download the N smallest archives of BATCH (scripts/download_sim_data.py --sample N)
  3. stage flags from the HDF5 states (scripts/compute_stage_flags.py)
  4. LeRobot v2.1 conversion with the stage instructions (scripts/convert_dataset.py)
  5. validation, video frames included (scripts/validate_lerobot_v21.py --check-videos)
  6. a summary: episodes kept or failed, frames, cameras, stage starts per episode

Archives:  data/sim_raw/Roco_ChamberTask/BATCH/        (shared with full downloads)
Dataset:   data/sample_BATCH_lerobot/                  (work files in data/sample_BATCH_lerobot.work/)
Everything under data/ is gitignored. Rerunning skips finished downloads and converted cases.
Needs uv (https://docs.astral.sh/uv/) and ffprobe; log in with "hf auth login" if the dataset needs it.
USAGE
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
esac
(($# <= 2)) || { usage >&2; exit 2; }
batch="${1:-batch4}"
count="${2:-2}"
[[ -n "${SIM_DATA_REPO:-}" ]] || { echo "Set SIM_DATA_REPO to the dataset id." >&2; exit 2; }
command -v uv >/dev/null || { echo "uv is not installed: https://docs.astral.sh/uv/" >&2; exit 1; }
command -v ffprobe >/dev/null || { echo "ffprobe is not installed (ffmpeg package)." >&2; exit 1; }

raw="${repo_root}/data/sim_raw"
input="${raw}/Roco_ChamberTask"
out="${repo_root}/data/sample_${batch}_lerobot"
work="${out}.work"
workers="$(( count < 4 ? count : 4 ))"
cd "${repo_root}"

step() { printf '\n=== %s\n' "$*"; }

step "1/6 self-tests"
uv run scripts/convert_dataset.py --self-test
uv run scripts/compute_stage_flags.py --self-test

step "2/6 download the ${count} smallest archives of ${batch}"
uv run scripts/download_sim_data.py --batches "${batch}" --sample "${count}" --out "${raw}"

step "3/6 stage flags"
uv run scripts/compute_stage_flags.py "${input}" "${work}" --batches "${batch}" --workers "${workers}"

step "4/6 convert to LeRobot v2.1"
uv run scripts/convert_dataset.py "${input}" "${out}" --batches "${batch}" --workers "${workers}"

step "5/6 validate"
status=0
uv run scripts/validate_lerobot_v21.py "${out}" --check-videos || status=$?

step "6/6 summary"
python3 - "${out}" "${work}" <<'EOF'
import json, sys
from pathlib import Path

out, work = Path(sys.argv[1]), Path(sys.argv[2])
conv = json.loads((out / "meta" / "conversion.json").read_text())
info = json.loads((out / "meta" / "info.json").read_text())
print(f"episodes kept: {conv['episodes']}, frames {info.get('total_frames')}, {conv['hours']:.2f} h, "
      f"fps {info.get('fps')}, videos {info.get('total_videos')}")
print("per batch:", json.dumps(conv.get("per_batch")))
for f in conv.get("failed_cases", []):
    print(f"FAILED {f.get('batch')}/{f.get('case')}: {f.get('error')}")
cams = sorted(k for k, v in info.get("features", {}).items() if v.get("dtype") == "video")
print("cameras:", ", ".join(cams) or "none")
for stages in sorted(work.glob("cases/*/*/stages.json")):
    s = json.loads(stages.read_text())
    starts = s.get("stage_starts") or s.get("starts") or s
    print(f"{stages.parent.name}: stage starts {json.dumps(starts)[:200]}")
print(f"full report: {work / 'report.md'}")
EOF
exit "${status}"
