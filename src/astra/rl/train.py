"""RLinf PPO or GRPO training entry for Astra's stage environments (run by scripts/train_rl.sh).

The PPO (actor-critic) path of RLinf 0f9ea98 examples/embodiment/train_embodied_agent.py, with the
config directory src/astra/rl/config, plus RLinf's GRPO (algorithm.adv_type grpo, loss_type actor:
group-relative advantages, no value loss). RLINF_EXT_MODULE=astra.rl.rlinf_env must be set (the
launcher does) so every Ray worker registers the Astra environment and converters.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import hydra
import torch.multiprocessing as mp
from omegaconf.omegaconf import OmegaConf

CONFIG_DIR = str(Path(__file__).resolve().parent / "config")


@hydra.main(version_base="1.1", config_path=CONFIG_DIR, config_name="stage3_ppo_gr00t")
def main(cfg) -> None:
    if os.environ.get("RLINF_EXT_MODULE") != "astra.rl.rlinf_env":
        raise RuntimeError("set RLINF_EXT_MODULE=astra.rl.rlinf_env (scripts/train_rl.sh does)")
    from astra.rl import rlinf_env
    from astra.rl.actor import AstraFSDPActor
    from astra.rl.rollout import AstraRolloutWorker

    rlinf_env.register()  # this driver process too

    from rlinf.config import validate_cfg
    from rlinf.runners.embodied_runner import EmbodiedRunner
    from rlinf.scheduler import Cluster
    from rlinf.utils.placement import HybridComponentPlacement
    from rlinf.workers.env.env_worker import EnvWorker

    cfg = validate_cfg(cfg)
    print(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))
    algo = (cfg.algorithm.loss_type, cfg.algorithm.adv_type)
    if algo not in {("actor_critic", "gae"), ("actor", "grpo")}:
        raise ValueError("astra.rl.train runs PPO (algorithm.loss_type actor_critic, adv_type gae) or "
                         f"GRPO (loss_type actor, adv_type grpo), not {algo}")
    if not cfg.actor.model.get("add_value_head", False):
        # GR00T's get_rl_action computes values on every rollout step (compute_values defaults to
        # True), so the head must exist; under GRPO it is never trained or read.
        raise ValueError("actor.model.add_value_head must be True (the rollout computes values)")

    cluster = Cluster(cluster_cfg=cfg.cluster, distributed_log_dir=cfg.runner.per_worker_log_path)
    placement = HybridComponentPlacement(cfg, cluster)
    actor = AstraFSDPActor.create_group(cfg).launch(
        cluster, name=cfg.actor.group_name, placement_strategy=placement.get_strategy("actor"))
    rollout = AstraRolloutWorker.create_group(cfg).launch(
        cluster, name=cfg.rollout.group_name, placement_strategy=placement.get_strategy("rollout"))
    env = EnvWorker.create_group(cfg).launch(
        cluster, name=cfg.env.group_name, placement_strategy=placement.get_strategy("env"))
    runner = EmbodiedRunner(cfg=cfg, actor=actor, rollout=rollout, env=env, reward=None)
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
