"""Evaluate a GR00T policy on one task stage with RLinf's eval loop (run by scripts/eval_rl.sh).

Same config as training (src/astra/rl/config), but only the rollout model and the env.eval
environment are created: no actor, no optimizer. runner.ckpt_path, when set, is a training
checkpoint's actor/model_state_dict/full_weights.pt, loaded into the rollout model; without it the
untrained checkpoint (actor.model.model_path) is evaluated. Episodes start from the stage's real
start (env.eval.astra.fractions [0.0]) with the eval seed, so every checkpoint sees the same starts.
The episodes run is env.eval.total_num_envs x env.eval.rollout_epoch.

The aggregated metrics (success_once is the stage success rate) are printed and written to
<runner.logger.log_path>/eval_metrics.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import hydra
import torch.multiprocessing as mp
from omegaconf import OmegaConf, open_dict

CONFIG_DIR = str(Path(__file__).resolve().parent / "config")


@hydra.main(version_base="1.1", config_path=CONFIG_DIR, config_name="stage3_ppo_gr00t")
def main(cfg) -> None:
    if os.environ.get("RLINF_EXT_MODULE") != "astra.rl.rlinf_env":
        raise RuntimeError("set RLINF_EXT_MODULE=astra.rl.rlinf_env (scripts/eval_rl.sh does)")
    from astra.rl import rlinf_env

    rlinf_env.register()

    with open_dict(cfg):
        cfg.runner.only_eval = True
        # In eval-only mode RLinf builds the rollout model from rollout.model alone, which in the
        # training config holds just model_path and precision: give it the full actor.model.
        cfg.rollout.model = OmegaConf.merge(cfg.actor.model, cfg.rollout.model)

    from rlinf.config import validate_cfg
    from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
    from rlinf.scheduler import Cluster
    from rlinf.utils.placement import HybridComponentPlacement
    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

    cfg = validate_cfg(cfg)
    ckpt = cfg.runner.get("ckpt_path", None)
    print(f"astra eval: {ckpt or cfg.actor.model.model_path}, "
          f"{cfg.env.eval.total_num_envs} envs x {cfg.env.eval.rollout_epoch} rollout epochs")

    cluster = Cluster(cluster_cfg=cfg.cluster, distributed_log_dir=cfg.runner.per_worker_log_path)
    placement = HybridComponentPlacement(cfg, cluster)
    rollout = MultiStepRolloutWorker.create_group(cfg).launch(
        cluster, name=cfg.rollout.group_name, placement_strategy=placement.get_strategy("rollout"))
    env = EnvWorker.create_group(cfg).launch(
        cluster, name=cfg.env.group_name, placement_strategy=placement.get_strategy("env"))
    runner = EmbodiedEvalRunner(cfg=cfg, rollout=rollout, env=env)
    runner.init_workers()
    metrics = {k: (v.item() if hasattr(v, "item") else v) for k, v in runner.evaluate().items()}
    result = {"checkpoint": ckpt or cfg.actor.model.model_path,
              "episodes": int(cfg.env.eval.total_num_envs * cfg.env.eval.rollout_epoch),
              "seed": int(cfg.env.eval.seed), "fractions": list(cfg.env.eval.astra.fractions),
              "metrics": metrics}
    out = Path(cfg.runner.logger.log_path) / "eval_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print("ASTRA EVAL", json.dumps(result))


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
