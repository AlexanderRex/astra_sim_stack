#!/usr/bin/env python3
"""File the evaluation service's finished runs under episodes/oracle/ or episodes/non_oracle/.

Usage: scripts/sort_episodes.py [EPISODES_DIR]   (default: third_party/task_repo/eval_result/episodes)

The service records each run in EPISODES_DIR/<run>/env_*/episode_*/. A run goes to oracle/ if any of
its episodes holds astra_oracle.json, which src/astra/orchestrator/sim_stage_oracle.py writes when
the policy advanced on the simulator's own stage flags (a test aid, never a submission). All other
runs go to non_oracle/. Runs with an episode still recording (manifest status "recording") are left
in place while the service is still writing them; one whose files have not changed for STALE_S (a
live run writes every step) was abandoned by a crashed service and is sorted like the rest.
scripts/run_headless.sh calls this after each run; run it by hand after a two-terminal run
(scripts/start_sim.sh + scripts/start_policy.sh) once the service has stopped. Standard library only, so it runs on the host.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

MARKER = "astra_oracle.json"  # same name as sim_stage_oracle.MARKER
GROUPS = ("oracle", "non_oracle")
STALE_S = 3600.0  # a "recording" run with no file written for this long was abandoned


def _last_write(run: Path) -> float:
    return max((p.stat().st_mtime for p in run.rglob("*") if p.is_file()), default=0.0)


def classify(run: Path) -> str | None:
    """'oracle', 'non_oracle', or None while an episode of the run is still recording."""
    manifests = list(run.glob("env_*/episode_*/manifest.json"))
    for manifest in manifests:
        try:
            status = json.loads(manifest.read_text(encoding="utf-8")).get("status")
        except (OSError, json.JSONDecodeError):
            return None  # being rewritten: try again later
        if status == "recording" and time.time() - _last_write(run) < STALE_S:
            return None
    if any(run.glob(f"env_*/episode_*/{MARKER}")):
        return "oracle"
    return "non_oracle"


def main(argv: list[str]) -> int:
    repo = Path(__file__).resolve().parents[1]
    root = Path(argv[1]) if len(argv) > 1 else repo / "third_party/task_repo/eval_result/episodes"
    if not root.is_dir():
        print(f"No episodes directory: {root}", file=sys.stderr)
        return 1
    for run in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in GROUPS):
        if not any(run.glob("env_*")):
            continue  # not a service run
        group = classify(run)
        if group is None:
            print(f"left in place (still recording): {run.name}")
            continue
        target = root / group / run.name
        if target.exists():
            print(f"left in place ({group}/{run.name} already exists): {run.name}", file=sys.stderr)
            continue
        target.parent.mkdir(exist_ok=True)
        run.rename(target)
        print(f"{group}/{run.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
