"""Offline visual-feature probe for Residual Policy v2.

    scripts/start_train.sh python -m astra.rl.residual_vis_probe [--config stage3_residual_v2_gr00t] [--batches 4]

Rolls out frozen GR00T on stage-3 starts, captures the pooled visual tokens (48 x 2048 bf16) and
privileged part-to-box offsets (dx, dy, z_above_rim), splits train/val strictly by episode, and
fits a fresh SpatialCrossAttentionPool + linear head purely from visual tokens (no robot state /
no right_eef_world) to verify whether the frozen VLM features encode box-relative geometry.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="stage3_residual_v2_gr00t")
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument("--batches", type=int, default=4, help="rollout episodes = batches * num_envs")
    ap.add_argument("--chunks-per-ep", type=int, default=20, help="chunks (20 ticks = 0.4 s) per episode")
    ap.add_argument("--steps", type=int, default=200, help="AdamW steps to train the visual probe")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    from astra.rl import rlinf_env
    from astra.rl.residual import SpatialCrossAttentionPool, from_bits
    from astra.rl.train import CONFIG_DIR

    rlinf_env.register()
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.1"):
        cfg = compose(config_name=args.config, overrides=list(args.overrides))
    from rlinf.config import validate_cfg
    from rlinf.models import get_model

    cfg = validate_cfg(cfg)
    with open_dict(cfg):
        cfg.env.train.total_num_envs = args.num_envs
        cfg.env.train.max_episode_steps = args.chunks_per_ep * int(cfg.actor.model.num_action_chunks)
        cfg.env.train.max_steps_per_rollout_epoch = cfg.env.train.max_episode_steps
        cfg.env.train.astra.episode_steps = cfg.env.train.max_episode_steps
        cfg.env.train.astra.privileged_obs = True
        cfg.env.train.astra.outcome_truncate = False

    t0 = time.time()
    model = get_model(cfg.actor.model).to("cuda:0")
    model.eval()
    print(f"[1] loaded {type(model).__name__} in {time.time() - t0:.0f} s "
          f"(vis_tokens={model.vis_tokens}, vis_dim={model.vis_dim})", flush=True)

    AstraStageEnv = rlinf_env._make_astra_stage_env_class()
    env = AstraStageEnv(cfg.env.train, num_envs=args.num_envs, seed_offset=0, total_num_processes=1, worker_info=None)

    vis_list, priv_list, ep_list = [], [], []
    ep_offset = 0
    t1 = time.time()
    try:
        with torch.no_grad():
            for b_idx in range(args.batches):
                obs, _ = env.reset()
                ep_ids = np.arange(ep_offset, ep_offset + args.num_envs)
                ep_offset += args.num_envs
                alive = np.ones(args.num_envs, dtype=bool)
                for _t in range(args.chunks_per_ep):
                    actions, res = model.predict_action_batch(obs, mode="eval")
                    fi = res["forward_inputs"]
                    vis = fi["vis"].cpu()
                    priv = from_bits(fi["priv"]).cpu()
                    for i in range(args.num_envs):
                        if alive[i]:
                            vis_list.append(vis[i])
                            priv_list.append(priv[i, :3])
                            ep_list.append(int(ep_ids[i]))
                    obs, _rew, term, trunc, _info = env.chunk_step(actions)
                    if isinstance(obs, (list, tuple)):
                        obs = obs[-1]
                    done = (term.bool() | trunc.bool()).reshape(args.num_envs, -1).any(dim=-1).cpu().numpy()
                    alive &= ~done
                    if not alive.any():
                        break
                print(f"    batch {b_idx + 1}/{args.batches}: collected {len(vis_list)} frames", flush=True)
    finally:
        env.close()

    # Release frozen base to leave plenty of GPU headroom for probe fitting
    del model
    torch.cuda.empty_cache()

    V = torch.stack(vis_list)            # (N, vis_tokens, vis_dim) bf16
    Y = torch.stack(priv_list).float()   # (N, 3) [dx, dy, z_above_rim] in m
    ep_arr = np.asarray(ep_list)
    uniq_eps = np.unique(ep_arr)
    rng = np.random.default_rng(args.seed)
    perm_eps = rng.permutation(uniq_eps)
    n_val_eps = max(1, len(perm_eps) // 4)
    val_eps = set(perm_eps[:n_val_eps].tolist())
    val_mask = np.array([e in val_eps for e in ep_arr], dtype=bool)
    tr_mask = ~val_mask

    V_tr, Y_tr = V[tr_mask].to("cuda:0"), Y[tr_mask].to("cuda:0")
    V_va, Y_va = V[val_mask].to("cuda:0"), Y[val_mask].to("cuda:0")
    print(f"[2] collected {len(V)} frames across {len(uniq_eps)} episodes in {time.time() - t1:.1f} s "
          f"(train {len(V_tr)} frames / {len(uniq_eps) - n_val_eps} eps, val {len(V_va)} frames / {n_val_eps} eps)")

    torch.manual_seed(args.seed)
    pool = SpatialCrossAttentionPool(
        vis_dim=V.shape[2],
        vis_tokens=V.shape[1],
        num_queries=int(cfg.actor.model.residual.get("vis_queries", 4)),
        attn_dim=int(cfg.actor.model.residual.get("vis_attn_dim", 64)),
    ).to("cuda:0")
    head = nn.Sequential(nn.Linear(pool.out_dim, 64), nn.Tanh(), nn.Linear(64, 3)).to("cuda:0")
    opt = torch.optim.AdamW(list(pool.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=1e-3)

    bs = min(128, len(V_tr))
    for step in range(args.steps):
        idx = torch.randint(0, len(V_tr), (bs,), device="cuda:0")
        pred = head(pool(V_tr[idx]))
        loss = F.mse_loss(pred, Y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred_tr = head(pool(V_tr)).cpu()
        pred_va = head(pool(V_va)).cpu()
    y_tr_c, y_va_c = Y_tr.cpu(), Y_va.cpu()
    y_mean = y_tr_c.mean(dim=0, keepdim=True)

    def metrics(pred, target):
        ss_res = ((pred - target) ** 2).sum(dim=0)
        ss_tot = ((target - y_mean) ** 2).sum(dim=0).clamp(min=1e-8)
        r2 = 1.0 - ss_res / ss_tot
        mae_cm = (pred - target).abs().mean(dim=0) * 100.0
        xy_err_cm = torch.linalg.norm(pred[:, :2] - target[:, :2], dim=1).mean() * 100.0
        return r2.tolist(), mae_cm.tolist(), float(xy_err_cm)

    r2_tr, mae_tr, xy_tr = metrics(pred_tr, y_tr_c)
    r2_va, mae_va, xy_va = metrics(pred_va, y_va_c)
    _, mae_base, xy_base = metrics(y_mean.expand_as(y_va_c), y_va_c)

    print("[3] Probe results (purely from frozen VLM visual tokens, NO robot state):")
    print(f"    constant-mean val MAE (cm): dx={mae_base[0]:.2f}, dy={mae_base[1]:.2f}, z={mae_base[2]:.2f}, 2D-xy={xy_base:.2f}")
    print(f"    train R2:  dx={r2_tr[0]:.3f}, dy={r2_tr[1]:.3f}, z={r2_tr[2]:.3f} | MAE (cm): "
          f"dx={mae_tr[0]:.2f}, dy={mae_tr[1]:.2f}, z={mae_tr[2]:.2f}, 2D-xy={xy_tr:.2f}")
    print(f"    val   R2:  dx={r2_va[0]:.3f}, dy={r2_va[1]:.3f}, z={r2_va[2]:.3f} | MAE (cm): "
          f"dx={mae_va[0]:.2f}, dy={mae_va[1]:.2f}, z={mae_va[2]:.2f}, 2D-xy={xy_va:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
