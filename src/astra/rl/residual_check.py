"""Residual policy (astra.rl.residual) on the real frozen GR00T, built as RLinf's workers build it.

    scripts/start_train.sh python -m astra.rl.residual_check [--config stage3_residual_gr00t] [--obs NPZ] [hydra overrides...]

Composes the training config, registers Astra's builders and calls rlinf.models.get_model on
actor.model, as the rollout and actor workers do. On saved stage-3 observations (the drift probe's),
packed as AstraStageEnv sends them, privileged tail included:
  1. only the head trains; the base is frozen and FSDP wraps the base's block classes;
  2. eval mode at initialisation returns the base's own chunk, bit for bit, for the same seed;
  3. train mode explores, and after FSDP's bf16 input cast the training forward still reproduces
     the rollout's log-probs, old log-probs and values;
  4. a nonzero residual moves the right hand's position targets by offset_m * tanh(delta) and the
     right gripper by grip_bias * tanh(delta), and nothing else.
Also prints the actor input's scale per part, the base's and the head's time per batch, and peak
GPU memory. Exit status 0 when every check passes.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="stage3_residual_gr00t")
    ap.add_argument("--obs", default="/workspace/data/rl/diag/c25k/probe/stage3_obs.npz")
    ap.add_argument("--n", type=int, default=8, help="observations per batch")
    ap.add_argument("--prompt", default="Pack the old part into the box")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)

    import torch
    from hydra import compose, initialize_config_dir

    from astra.rl import rlinf_env
    from astra.rl.residual import (
        BASE_VEL,
        LEFT_GRIP,
        LEFT_XYZ,
        RESIDUAL_BIMANUAL_DIM,
        RESIDUAL_V2_DIM,
        RIGHT_GRIP,
        RIGHT_XYZ,
        STATE_DIM,
        STATE_WORLD_EEF,
        Gr00tResidualPolicy,
        _base_vel_scale_tensor,
        from_bits,
    )
    from astra.rl.stage_env import PRIVILEGED_DIM
    from astra.rl.train import CONFIG_DIR

    rlinf_env.register()
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.1"):
        cfg = compose(config_name=args.config, overrides=list(args.overrides))
    from rlinf.config import validate_cfg

    cfg = validate_cfg(cfg)
    from rlinf.models import get_model

    checks: dict[str, bool] = {}
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = get_model(cfg.actor.model).to("cuda:0")
    model.eval()
    print(f"[0] built {type(model).__name__} in {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    checks["residual model"] = isinstance(model, Gr00tResidualPolicy)
    if not checks["residual model"]:
        print("MODEL IS NOT THE RESIDUAL: is actor.model.residual set?")
        return 1

    # 1. what trains
    head_n = sum(p.numel() for p in model.head.parameters())
    trainable = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
    frozen = sum(p.numel() for p in model.base.parameters())
    checks["only the head trains"] = (sum(n for _, n in trainable) == head_n
                                      and all(n.startswith("head.") for n, _ in trainable)
                                      and not any(p.requires_grad for p in model.base.parameters()))
    critic = [n for n, _ in trainable if "value_head" in n]
    print(f"[1] trainable {sum(n for _, n in trainable):,} parameters (head; critic {len(critic)} tensors named "
          f"value_head), frozen base {frozen / 1e9:.2f}B; FSDP block classes {model._no_split_modules}; "
          f"head dtype {model.head.log_std.dtype}")
    checks["FSDP block classes"] = bool(model._no_split_modules)

    # observations, packed as AstraStageEnv sends them, with a privileged tail
    d = np.load(args.obs)
    n = min(args.n, len(d["state"]))
    gen = torch.Generator().manual_seed(0)
    priv = torch.randn(n, PRIVILEGED_DIM, generator=gen) * 0.1
    env_obs = {"main_images": torch.from_numpy(d["head"][:n]),
               "extra_view_images": torch.from_numpy(d["wrists"][:n]),
               "states": torch.cat([rlinf_env.pack_state(torch.from_numpy(d["state"][:n])), priv], dim=-1),
               "task_descriptions": [args.prompt] * n}
    env_obs_plain = dict(env_obs, states=rlinf_env.pack_state(torch.from_numpy(d["state"][:n])))

    def f32(a):
        return (a.detach().float().cpu() if torch.is_tensor(a) else torch.from_numpy(np.asarray(a, np.float32)))[:, :20]

    # 2. eval at initialisation = the base, bit for bit
    with torch.no_grad():
        diffs, t_base, t_res = [], 0.0, 0.0
        for seed in (11, 12, 13):
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            t = time.time()
            a_base, _ = model.base.predict_action_batch(env_obs=env_obs_plain, mode="eval")
            torch.cuda.synchronize()
            t_base += time.time() - t
            torch.manual_seed(seed)
            t = time.time()
            a_res, res_eval = model.predict_action_batch(env_obs=env_obs, mode="eval")
            torch.cuda.synchronize()
            t_res += time.time() - t
            diffs.append(float((f32(a_res) - f32(a_base)).abs().max()))
    checks["eval = base at init"] = max(diffs) == 0.0
    print(f"[2] eval mode at init vs the base, same seed: max |diff| {diffs} (3 seeds); time per batch of {n}: "
          f"base {1000 * t_base / 3:.0f} ms, residual (base + head) {1000 * t_res / 3:.0f} ms")

    x = from_bits(res_eval["forward_inputs"]["x"])
    state_w = STATE_DIM - (STATE_WORLD_EEF.stop - STATE_WORLD_EEF.start) if model.drop_world_eef else STATE_DIM
    t_ch = model.num_action_chunks
    parts = {
        "state": slice(0, state_w),
        "10 x planned-now xyz": slice(state_w, state_w + 3 * t_ch),
        "gripper": slice(state_w + 3 * t_ch, state_w + 4 * t_ch),
        "base vel": slice(state_w + 4 * t_ch, state_w + 7 * t_ch),
    }
    if model.include_left:
        off = state_w + 7 * t_ch
        parts["10 x planned-now left xyz"] = slice(off, off + 3 * t_ch)
        parts["left gripper"] = slice(off + 3 * t_ch, off + 4 * t_ch)
        if model.use_time:
            parts["time_frac"] = slice(off + 4 * t_ch, off + 4 * t_ch + 1)
    elif model.use_time:
        parts["time_frac"] = slice(state_w + 7 * t_ch, state_w + 7 * t_ch + 1)
    print("    actor input: " + "; ".join(f"{k} mean|x| {x[:, s].abs().mean():.3f} max {x[:, s].abs().max():.3f}"
                                         for k, s in parts.items()))
    checks["privileged tail read"] = torch.allclose(from_bits(res_eval["forward_inputs"]["priv"]), priv, atol=1e-6)
    if model.use_vision:
        vis = res_eval["forward_inputs"].get("vis")
        checks["visual tokens captured"] = (
            vis is not None
            and tuple(vis.shape) == (n, model.vis_tokens, model.vis_dim)
            and vis.dtype == torch.bfloat16
            and bool(torch.isfinite(vis).all())
            and float(vis.float().abs().mean()) > 0.0
        )
        print(f"    visual tokens: {None if vis is None else tuple(vis.shape)} "
              f"dtype {None if vis is None else vis.dtype} "
              f"mean|v| {0.0 if vis is None else float(vis.float().abs().mean()):.3f}")

    # 3. train mode, then the training forward after FSDP's input cast
    from torch.distributed.utils import _cast_forward_inputs

    with torch.no_grad():
        torch.manual_seed(21)
        a_base, _ = model.base.predict_action_batch(env_obs=env_obs_plain, mode="eval")
        torch.manual_seed(21)
        a_tr, res = model.predict_action_batch(env_obs=env_obs, mode="train")
    lp, val = res["prev_logprobs"], res["prev_values"]
    moved = f32(a_tr) - f32(a_base)
    active_dims = {9, 10, 11, RIGHT_GRIP}
    if model.action_dim == RESIDUAL_V2_DIM:
        active_dims.update((20, 21, 22))
    elif model.action_dim == RESIDUAL_BIMANUAL_DIM:
        active_dims.update((0, 1, 2, LEFT_GRIP))
    other = [i for i in range(23) if i not in active_dims]
    fi = {k: v.to("cuda:0") for k, v in res["forward_inputs"].items()}
    model.train()
    _args, kw = _cast_forward_inputs(torch.bfloat16, forward_inputs=fi, prev_logprobs=lp.to("cuda:0"),
                                     compute_logprobs=True, compute_values=True, compute_entropy=True,
                                     use_cache=False)
    out = model(**kw)
    model.eval()
    d_lp = float((out["logprobs"].detach().cpu() - lp).abs().max())
    d_old = float((out["prev_logprobs"].detach().cpu() - lp).abs().max())
    d_val = float((out["values"].detach().cpu() - val).abs().max())
    checks["train shapes"] = tuple(lp.shape) == (n, model.action_dim) and tuple(val.shape) == (n, 1)
    checks["training forward = rollout"] = d_lp < 1e-5 and d_old == 0.0 and d_val < 1e-5
    checks["exploration only on the residual's dims"] = (float(moved[:, :, other].abs().max()) == 0.0
                                                          and float(moved[:, :, 9:12].abs().max()) > 0.0)
    print(f"[3] train mode (action_dim={model.action_dim}, ramp_ticks={model.ramp_ticks}): "
          f"log-probs {tuple(lp.shape)} (sum per chunk mean {float(lp.sum(1).mean()):.3f}), values "
          f"{tuple(val.shape)}; xyz offsets final tick {1000 * moved[:, -1, 9:12].abs().mean():.1f} mm mean, "
          f"other dims max |diff| {float(moved[:, :, other].abs().max())}; training forward after the bf16 cast: "
          f"|d logp| {d_lp:.2e}, |d old logp| {d_old:.2e}, |d value| {d_val:.2e}")

    # 4. a fixed nonzero residual, in eval mode
    last = model.head.actor.layers[-1]
    if model.action_dim == 4:
        b_vals = [1.0, -1.0, 0.5, -2.0]
    elif model.action_dim == RESIDUAL_V2_DIM:
        b_vals = [1.0, -1.0, 0.5, -2.0, 1.0, -0.5, 0.8]
    else:
        b_vals = [1.0, -1.0, 0.5, -2.0, -0.8, 0.6, -0.4, 1.5]
    b = torch.tensor(b_vals)
    with torch.no_grad():
        saved = last.bias.detach().clone()
        last.bias.copy_(b.to(last.bias.dtype))
        torch.manual_seed(31)
        a_base, _ = model.base.predict_action_batch(env_obs=env_obs_plain, mode="eval")
        torch.manual_seed(31)
        a_off, _ = model.predict_action_batch(env_obs=env_obs, mode="eval")
        last.bias.copy_(saved)
    bb = b.to(last.bias.dtype).float()
    if model.ramp_ticks > 1:
        w = torch.arange(1, t_ch + 1, dtype=torch.float32).div_(float(model.ramp_ticks)).clamp_(max=1.0)
        want_xyz = model.offset_m * w[None, :, None] * torch.tanh(bb[:3])[None, None, :]
    else:
        w = None
        want_xyz = model.offset_m * torch.tanh(bb[:3])[None, None, :]
    got = f32(a_off) - f32(a_base)
    want_grip = (f32(a_base)[:, :, RIGHT_GRIP] + model.grip_bias * torch.tanh(bb[3])).clamp(0, 1)
    e_xyz = float((got[:, :, RIGHT_XYZ] - want_xyz).abs().max())
    e_grip = float((f32(a_off)[:, :, RIGHT_GRIP] - want_grip).abs().max())
    e_extra = 0.0
    if model.action_dim == RESIDUAL_V2_DIM:
        scale = _base_vel_scale_tensor(model.base_vel_scale, torch.device("cpu"), torch.float32)
        want_base = scale[None, None, :] * torch.tanh(bb[4:7])[None, None, :]
        e_extra = float((got[:, :, BASE_VEL] - want_base).abs().max())
    elif model.action_dim == RESIDUAL_BIMANUAL_DIM:
        want_lxyz = (model.offset_m * w[None, :, None] * torch.tanh(bb[4:7])[None, None, :]
                     if w is not None else model.offset_m * torch.tanh(bb[4:7])[None, None, :])
        want_lgrip = (f32(a_base)[:, :, LEFT_GRIP] + model.grip_bias * torch.tanh(bb[7])).clamp(0, 1)
        e_extra = max(float((got[:, :, LEFT_XYZ] - want_lxyz).abs().max()),
                      float((f32(a_off)[:, :, LEFT_GRIP] - want_lgrip).abs().max()))
    checks["nonzero residual"] = (
        e_xyz < 1e-6 and e_grip < 1e-6 and e_extra < 1e-6 and float(got[:, :, other].abs().max()) == 0.0
    )
    print(f"[4] residual delta {b.tolist()}: xyz offset error {e_xyz:.1e} m, "
          f"gripper error {e_grip:.1e}, extra dims error {e_extra:.1e}, "
          f"other dims max |diff| {float(got[:, :, other].abs().max())}")
    print(f"[5] peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    for k, ok in checks.items():
        print(f"    {'ok  ' if ok else 'FAIL'} {k}")
    ok = all(checks.values())
    print("RESIDUAL CHECK", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
