"""Phase 1 check: stage start states plus the task's scorer give a working training episode.

    scripts/start_train.sh python -m astra.rl.stage_check [--starts PATH] [--num-envs N] [--rounds R]

Each round resets every env to a random start of the stage (astra.rl.stage_env) and then
  - replay: sends each env the demonstration's own recorded actions from that start on. The task's
    scorer should credit the stage in most envs: if it does not, the restored state, the hold, or the
    marking of the earlier stages is wrong, and RL could not succeed either;
  - hold (--hold-rounds): sends the hold action only. The stage should not be credited and the carried
    part should not fall: the start must be stable before the policy acts.
Prints the credited share and reward sums per start fraction, and PASSED when replays succeed in at
least --min-success of envs and no hold round credits the stage.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict

import numpy as np


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", default="/workspace/data/rl/stage3_starts.npz")
    ap.add_argument("--stage", type=int, default=3)
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--hold-rounds", type=int, default=1)
    ap.add_argument("--hold-steps", type=int, default=250)
    # Open-loop replay drifts from the recording after a state restore: from the stage-3 starts at
    # fractions 0 and 1/3, 42 of 55 replays (76%) were credited, the rest moved the part most of the way.
    ap.add_argument("--min-success", type=float, default=0.7)
    args = ap.parse_args(argv)

    import torch

    from astra.rl.stage_env import StageEnvConfig, StageTaskEnv

    cfg = StageEnvConfig(stage=args.stage, starts_path=args.starts)
    env = StageTaskEnv(cfg, num_envs=args.num_envs, seed=0)
    data = np.load(args.starts)
    replay, replay_len, frac = data["replay_actions"], data["replay_len"], data["fraction"]
    stg = data["steps_to_goal"]
    print(f"starts: {len(env.start_ids)} usable of {len(frac)}; task scorer {type(env.task).__name__}", flush=True)

    by_frac: dict[float, list[bool]] = defaultdict(list)
    rewards, drops, t0, steps = [], 0, time.time(), 0
    for r in range(args.rounds):
        env.reset(seed=1000 + r)
        ids = env.chosen
        n_steps = int(replay_len[ids].max())
        total = torch.zeros(args.num_envs)
        for t in range(n_steps):
            a = replay[ids, min(t, replay.shape[1] - 1)].copy()
            past = t >= replay_len[ids]
            a[past] = replay[ids[past], replay_len[ids[past]] - 1]  # hold the last recorded command
            _, rew, term, _, info = env.step(torch.as_tensor(a))
            total += rew
            steps += 1
        for i, sid in enumerate(ids):
            by_frac[round(float(frac[sid]), 2)].append(bool(term[i]))
        drops += int(info["dropped"].sum())
        rewards.append(total.numpy())
        print(f"  replay round {r}: credited {term.tolist()}, return {np.round(total.numpy(), 3).tolist()}, "
              f"score {info['process_score'].tolist()}", flush=True)
    rate = time.time() - t0
    ok_all = [x for v in by_frac.values() for x in v]
    print(f"[replay] stage {args.stage} credited in {sum(ok_all)}/{len(ok_all)} envs; per start fraction: "
          + ", ".join(f"{f}: {sum(v)}/{len(v)}" for f, v in sorted(by_frac.items()))
          + f"; drops {drops}; {steps * args.num_envs / rate:.1f} env-steps/s")

    hold_bad = 0
    for r in range(args.hold_rounds):
        env.reset(seed=2000 + r)
        hold = torch.as_tensor(env.hold[env.chosen])
        z0 = env._part_local()[:, 2].clone()
        when = np.full(args.num_envs, -1)
        for t in range(args.hold_steps):
            _, _, term, _, info = env.step(hold)
            when[(when < 0) & term.numpy().astype(bool)] = t
        dz = (env._part_local()[:, 2] - z0).numpy()
        hold_bad += int(term.sum())
        ids = env.chosen
        print(f"[hold] {args.hold_steps} steps of the hold action: credited {term.tolist()} at step {when.tolist()}, "
              f"start fraction {np.round(frac[ids], 2).tolist()}, demo steps to goal {stg[ids].tolist()}, "
              f"part height change {np.round(dz, 3).tolist()} m, dropped {info['dropped'].tolist()}", flush=True)

    share = sum(ok_all) / max(1, len(ok_all))
    ok = share >= args.min_success and hold_bad == 0
    print("STAGE CHECK", "PASSED" if ok else "FAILED", f"(replay success {share:.0%}, hold credits {hold_bad})")
    sys.stdout.flush()
    env.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
