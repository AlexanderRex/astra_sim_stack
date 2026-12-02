"""Phase 1 check: the task's environment runs in the training image, and saved states restore.

    scripts/start_train.sh python -m astra.rl.env_check [--num-envs N] [--steps S]

1. Builds the environment as the evaluation service does (astra.rl.task_env) with N envs.
2. Checks the observation schema, then steps S control steps with a hold action (the last applied
   action from the observation, or the smoke policy's action when that is not a valid pose).
3. Saves the scene state, steps on, restores it with reset_to and compares the joint positions:
   stage start states for RL depend on this.
4. Prints steps per second, GPU memory and the reward / termination / info the env returns.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np


def hold_action(obs: dict[str, np.ndarray]) -> np.ndarray:
    a = obs["actions"].astype(np.float32).copy()
    bad = (np.linalg.norm(a[:, 3:7], axis=1) < 1e-3) | (np.linalg.norm(a[:, 10:14], axis=1) < 1e-3)
    if bad.any():  # no action applied yet: the smoke policy's identity rotation
        a[bad] = 0.0
        a[np.ix_(bad, [6, 13])] = 1.0
    a[:, 16:19] = 0.0  # base still
    return a


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=100)
    args = ap.parse_args(argv)

    t0 = time.time()
    from astra.rl.task_env import describe, make_task_env, normalize_action, policy_obs

    env, cfg = make_task_env(num_envs=args.num_envs)
    import torch

    print(f"[1] env built in {time.time() - t0:.0f} s: {describe(cfg)}", flush=True)
    raw, info = env.reset()
    obs = policy_obs(raw)
    print("[2] observation:", {k: (v.shape, str(v.dtype)) for k, v in obs.items()})
    print("    reset info keys:", sorted(info) if isinstance(info, dict) else type(info).__name__)
    print("    action at reset:", np.round(obs["actions"][0], 3).tolist())

    action = torch.from_numpy(normalize_action(hold_action(obs)))
    rewards, ends = [], 0
    t1 = time.time()
    for _ in range(args.steps):
        raw, reward, terminated, truncated, info = env.step(action)
        rewards.append(np.asarray(reward.detach().cpu() if hasattr(reward, "detach") else reward, np.float64))
        ends += int(torch.as_tensor(terminated).any() or torch.as_tensor(truncated).any())
    dt = time.time() - t1
    steps = args.steps * args.num_envs
    print(f"[3] {args.steps} steps x {args.num_envs} envs in {dt:.1f} s: {steps / dt:.1f} env-steps/s "
          f"({args.steps / dt:.1f} steps/s per batch); episodes ended {ends}")
    print(f"    reward: shape {rewards[-1].shape}, sum {np.sum(rewards):.3f}; step info keys: "
          f"{sorted(info) if isinstance(info, dict) else type(info).__name__}")
    if isinstance(info, dict):
        for k, v in info.items():
            print(f"      {k}: {type(v).__name__} {json.dumps(v, default=lambda x: str(type(x).__name__))[:200]}")

    scene = env.unwrapped.scene
    state = scene.get_state(is_relative=True)
    robot = scene["robot"]
    saved = robot.data.joint_pos.detach().cpu().numpy().copy()
    moved = action.clone()
    moved[:, 16] = 0.5  # drive the base forward so the state really changes
    for _ in range(50):
        env.step(moved)
    drift = np.abs(robot.data.joint_pos.detach().cpu().numpy() - saved).max()
    env.reset_to(state, None, is_relative=True)
    back = np.abs(robot.data.joint_pos.detach().cpu().numpy() - saved).max()
    root_back = float(np.abs(robot.data.root_pos_w.detach().cpu().numpy()
                             - (state["articulation"]["robot"]["root_pose"][:, :3].detach().cpu().numpy()
                                + scene.env_origins.detach().cpu().numpy())).max())
    print(f"[4] reset_to: joints moved {drift:.4f} rad after 50 steps, {back:.6f} after restore; "
          f"root position error {root_back:.6f} m")
    print("    state groups:", {g: sorted(v) for g, v in state.items()})

    print(f"[5] GPU memory: allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB by torch in this "
          f"process; see nvidia-smi for Kit's share")
    ok = back < 1e-3 and root_back < 1e-3
    print("ENV CHECK", "PASSED" if ok else "FAILED (state did not restore)")
    sys.stdout.flush()
    env.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
