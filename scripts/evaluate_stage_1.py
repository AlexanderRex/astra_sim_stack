"""Validate camera-only lid pushes from randomized front starts."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from grpc_runner import GrpcEnv
from stage1_rgb_push import LidPushPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="127.0.0.1:50000")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("eval_result/lid-rgb"))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")

    env = GrpcEnv(args.endpoint)
    settings = {"actions_dim": 19, "env_cfg": {"num_envs": 1}}
    policy = LidPushPolicy(settings)
    run = max(Path("eval_result/episodes").iterdir(), key=lambda path: path.stat().st_mtime_ns)
    passes = 0
    for trial in range(args.trials):
        settings["save_path"] = str(args.output / str(trial))
        policy.reset_model()
        print(f"Trial {trial + 1}/{args.trials}", flush=True)
        camera_verified = policy.eval(env, env.observation, settings, None)
        if not policy.episode_finished:
            last = np.asarray(env.observation["policy"]["actions"]).copy()
            last[:, 16:] = 0.
            for _ in range(4400):
                _, terminated, truncated = env.step(last)
                if terminated.any() or truncated.any():
                    break
            else:
                raise RuntimeError("The front-spawn episode did not reset")
        path = run / "env_0000" / f"episode_{trial:06d}" / "score.json"
        score = json.loads(path.read_text())
        lid = score["points"]
        final_deg = math.degrees(score["lid_opening_at_end_rad"])
        passed = lid["1a_lid_lifted_1cm"] and lid["1b_lid_stable_open"] and final_deg >= 36.
        passes += int(passed)
        print(f"Camera verified={camera_verified}  Stable opening scored={lid['1b_lid_stable_open']}"
              f"  Final angle={final_deg:.1f} deg", flush=True)
    print(f"Passed {passes}/{args.trials}", flush=True)
    return 0 if passes == args.trials else 1


if __name__ == "__main__":
    raise SystemExit(main())
