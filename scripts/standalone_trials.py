"""Run single-stage trials and verify their simulator scores."""

import argparse
import json
from pathlib import Path

import numpy as np

from grpc_runner import GrpcEnv


def finish_episode(env, max_ticks):
    action = np.asarray(env.observation["policy"]["actions"]).copy()
    action[:, 16:] = 0.
    for _ in range(max_ticks):
        _, terminated, truncated = env.step(action)
        if terminated.any() or truncated.any():
            return
    raise RuntimeError("The standalone episode did not reset")


def evaluate(description, stage, max_ticks, run_trial, check_score):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--endpoint", default="127.0.0.1:50000")
    parser.add_argument("--output", type=Path, default=Path(f"eval_result/stage-{stage}"))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")

    env = GrpcEnv(args.endpoint)
    run_dir = max(Path("eval_result/episodes").iterdir(), key=lambda path: path.stat().st_mtime_ns)
    passed = 0
    for trial in range(args.trials):
        print(f"Trial {trial + 1}/{args.trials}", flush=True)
        completed, finished = run_trial(env, str(args.output / str(trial)))
        if not finished:
            finish_episode(env, max_ticks)
        score_path = run_dir / "env_0000" / f"episode_{trial:06d}" / "score.json"
        score = json.loads(score_path.read_text())
        success, detail = check_score(completed, score)
        passed += int(success)
        print(detail, flush=True)
    print(f"Passed {passed}/{args.trials}", flush=True)
    return 0 if passed == args.trials else 1
