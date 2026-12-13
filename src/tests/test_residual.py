"""astra.rl.residual on a fake frozen base (no GR00T, no RLinf): inputs, the applied residual, the
zero-residual start, log-prob consistency between rollout and training, the privileged tail of the
packed state, and the stage env's privileged values and start exclusion."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from astra.rl.optim import MasterAdamW  # noqa: E402
from astra.rl.residual import (  # noqa: E402
    RESIDUAL_BIMANUAL_DIM,
    RESIDUAL_DIM,
    RESIDUAL_V2_DIM,
    Gr00tResidualPolicy,
    actor_features,
    apply_residual,
    as_bits,
    from_bits,
    pool_visual_tokens,
)
from astra.rl.rlinf_env import pack_state, split_packed_state, unpack_state  # noqa: E402
from astra.rl.stage_env import PRIVILEGED_DIM, StageEnvConfig  # noqa: E402

B, T = 3, 20


def fake_chunk(seed=0):
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(B, T, 23)).astype(np.float32)
    c[:, :, 19] = rng.uniform(0, 1, size=(B, T))  # right gripper p(closed)
    return c


class FakeBase(torch.nn.Module):
    """Returns a fixed chunk; one parameter, so freezing is observable."""

    def __init__(self, chunk):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.chunk = chunk
        self.calls = []

    def predict_action_batch(self, env_obs, mode="train", **kwargs):
        self.calls.append(mode)
        return self.chunk.copy(), {"prev_logprobs": None, "prev_values": None, "forward_inputs": {}}


def env_obs(priv=None, seed=1):
    state = torch.as_tensor(np.random.default_rng(seed).normal(size=(B, 52)), dtype=torch.float32)
    packed = pack_state(state)
    if priv is not None:
        packed = torch.cat([packed, priv], dim=-1)
    return {"states": packed}, state


def make_policy(dtype=torch.float32, **rcfg):
    base = FakeBase(fake_chunk())
    cfg = {"offset_m": 0.08, "grip_bias": 1.0, "priv_dim": PRIVILEGED_DIM, "hidden": [32, 32],
           "init_std": [0.5, 0.5, 0.5, 0.3], **rcfg}
    return Gr00tResidualPolicy(base, cfg, num_action_chunks=T, dtype=dtype), base


def test_actor_features_layout():
    state = torch.zeros(B, 52)
    state[:, 43:46] = torch.tensor([0.1, 0.2, 0.3])
    chunk = torch.zeros(B, T, 23)
    chunk[:, :, 9:12] = torch.tensor([0.15, 0.2, 0.3])
    x = actor_features(state, chunk)
    assert x.shape == (B, 52 + 7 * T)
    rel = x[:, 52:52 + 3 * T].reshape(B, T, 3)
    assert torch.allclose(rel[..., 0], torch.full((B, T), 0.5))  # 10 x 5 cm
    assert torch.allclose(rel[..., 1:], torch.zeros(B, T, 2))


def test_apply_residual_offsets_and_gripper_bias():
    chunk = torch.as_tensor(fake_chunk())
    zero = apply_residual(chunk, torch.zeros(B, RESIDUAL_DIM), 0.08, 1.0)
    assert torch.equal(zero, chunk)
    big = torch.tensor([[20.0, -20.0, 0.0, -20.0]] * B)  # tanh saturates
    out = apply_residual(chunk, big, 0.08, 1.0)
    assert torch.allclose(out[:, :, 9] - chunk[:, :, 9], torch.full((B, T), 0.08))
    assert torch.allclose(out[:, :, 10] - chunk[:, :, 10], torch.full((B, T), -0.08))
    assert torch.equal(out[:, :, 11], chunk[:, :, 11])
    assert torch.all(out[:, :, 19] == 0.0)  # p(closed) - 1, clipped: open
    other = [i for i in range(23) if i not in (9, 10, 11, 19)]
    assert torch.equal(out[:, :, other], chunk[:, :, other])


def test_base_is_frozen_and_eval_returns_the_base_chunk_exactly():
    pol, base = make_policy()
    assert not any(p.requires_grad for p in base.parameters())
    assert all(p.requires_grad for p in pol.head.parameters())
    obs, _state = env_obs()
    actions, result = pol.predict_action_batch(obs, mode="eval")
    assert base.calls == ["eval"]  # the base always runs its own (shipped) sampler
    assert torch.equal(actions, torch.as_tensor(base.chunk))
    assert torch.equal(result["forward_inputs"]["action"], torch.zeros(B, RESIDUAL_DIM))


def test_train_logprobs_match_the_training_forward():
    pol, base = make_policy()
    with torch.no_grad():  # move the actor off zero so the check is not trivial
        for p in pol.head.actor.parameters():
            p.add_(0.05 * torch.randn_like(p))
    obs, _ = env_obs(priv=torch.randn(B, PRIVILEGED_DIM))
    torch.manual_seed(0)
    actions, result = pol.predict_action_batch(obs, mode="train")
    fi = result["forward_inputs"]
    assert from_bits(fi["x"]).shape == (B, 52 + 7 * T) and from_bits(fi["priv"]).shape == (B, PRIVILEGED_DIM)
    assert torch.equal(from_bits(fi["delta"]), fi["action"])
    assert result["prev_logprobs"].shape == (B, RESIDUAL_DIM)
    assert result["prev_values"].shape == (B, 1)
    assert not torch.equal(actions, torch.as_tensor(base.chunk))  # exploration moved it
    out = pol(forward_inputs=fi, compute_logprobs=True, compute_entropy=True, compute_values=True,
              prev_logprobs=result["prev_logprobs"])
    assert torch.allclose(out["logprobs"], result["prev_logprobs"], atol=1e-6)
    assert torch.allclose(out["values"], result["prev_values"], atol=1e-6)
    assert torch.equal(out["prev_logprobs"], result["prev_logprobs"])  # RLinf's old log-probs for GR00T
    # the critic sees the privileged values, the actor does not
    fi2 = dict(fi, priv=as_bits(from_bits(fi["priv"]) + 1.0))
    out2 = pol(forward_inputs=fi2, compute_logprobs=True, compute_values=True)
    assert torch.allclose(out2["logprobs"], out["logprobs"])
    assert not torch.allclose(out2["values"], out["values"])


def test_fsdp_input_cast_changes_nothing():
    """FSDP's mixed precision casts floating-point forward inputs (dicts included) to bf16; the
    cached inputs and old log-probs must come through exactly."""
    from torch.distributed.utils import _cast_forward_inputs

    pol, _ = make_policy(dtype=torch.bfloat16)
    with torch.no_grad():
        for p in pol.head.actor.parameters():
            p.add_(0.05 * torch.randn_like(p))
    obs, _ = env_obs(priv=torch.randn(B, PRIVILEGED_DIM))
    _a, result = pol.predict_action_batch(obs, mode="train")
    kwargs = {"forward_inputs": result["forward_inputs"], "prev_logprobs": result["prev_logprobs"],
              "compute_logprobs": True, "compute_values": True}
    _args, cast = _cast_forward_inputs(torch.bfloat16, **kwargs)
    assert cast["prev_logprobs"].dtype == torch.bfloat16  # the cast does happen
    assert not torch.equal(cast["prev_logprobs"].float(), result["prev_logprobs"])
    out = pol(**cast)
    assert torch.equal(out["prev_logprobs"], result["prev_logprobs"])
    assert torch.allclose(out["logprobs"], result["prev_logprobs"], atol=1e-6)
    assert torch.allclose(out["values"], result["prev_values"], atol=1e-6)


def test_gradients_reach_only_the_head():
    pol, base = make_policy(dtype=torch.bfloat16)
    obs, _ = env_obs()
    _a, result = pol.predict_action_batch(obs, mode="train")
    out = pol(forward_inputs=result["forward_inputs"], compute_logprobs=True, compute_values=True)
    (out["logprobs"].sum() + out["values"].sum()).backward()
    assert base.w.grad is None
    assert pol.head.log_std.grad is not None and pol.head.value_head.layers[0].weight.grad is not None


def test_missing_privileged_values_are_zeros():
    pol, _ = make_policy()
    obs, _ = env_obs(priv=None)
    _a, result = pol.predict_action_batch(obs, mode="eval")
    assert torch.equal(from_bits(result["forward_inputs"]["priv"]), torch.zeros(B, PRIVILEGED_DIM))


def test_packed_state_with_and_without_the_privileged_tail():
    state = torch.as_tensor(np.random.default_rng(3).normal(size=(B, 52)), dtype=torch.float32)
    packed = pack_state(state)
    assert np.allclose(unpack_state(packed), state.numpy(), atol=1e-6)
    priv = torch.randn(B, PRIVILEGED_DIM)
    tailed = torch.cat([packed, priv], dim=-1)
    assert np.allclose(unpack_state(tailed), state.numpy(), atol=1e-6)  # GR00T's view is unchanged
    p, tail = split_packed_state(tailed)
    assert p.shape[-1] == 104 and torch.equal(tail, priv)
    assert split_packed_state(packed)[1] is None


def test_stage_env_privileged_values():
    from test_stage3_reward_v6 import CX, CY, RIM, act, make_env

    cfg = StageEnvConfig(stage=3, reward_version=6, episode_steps=10, privileged_obs=True)
    path = np.array([[[CX + 0.1, CY - 0.2, RIM + 0.3]]] * 4, np.float64)
    e = make_env(cfg, path, path.copy())
    _o, _r, _te, _tr, info = e.step(act(1, np.array([False])))
    priv = info["astra_priv"].numpy()
    assert priv.shape == (1, PRIVILEGED_DIM)
    assert np.allclose(priv[0, :3], [0.1, -0.2, 0.3], atol=1e-6)
    assert priv[0, 3] == 0.0 and np.isclose(priv[0, 4], 0.1)
    _o, _r, _te, _tr, info = e.step(act(1, np.array([True])))
    assert info["astra_priv"][0, 3] == 1.0


def test_exclude_cases_reads_the_trace_cases(tmp_path):
    trace = tmp_path / "eval.jsonl"
    trace.write_text("\n".join(json.dumps({"case": c}) for c in ["batch4/a", "batch4/b"]) + "\n")
    cases = np.array(["batch4/a", "batch4/c", "batch4/b", "batch4/d"])
    excluded = {json.loads(l)["case"] for l in trace.read_text().splitlines() if l.strip()}
    keep = ~np.isin(cases.astype(str), sorted(excluded))
    assert keep.tolist() == [False, True, False, True]


def test_v2_apply_residual_ramp_and_base_vel():
    chunk = torch.as_tensor(fake_chunk())
    delta = torch.tensor([[20.0, -20.0, 0.0, -20.0, 20.0, -20.0, 0.0]] * B)
    out = apply_residual(
        chunk, delta, offset_m=0.10, grip_bias=0.65, base_vel_scale=[0.25, 0.20, 0.15], ramp_ticks=6
    )
    diff = out - chunk
    # Linear ramp over first 6 ticks: w_t = min(1, (t+1)/6)
    expected_w = torch.tensor([min(1.0, (t + 1) / 6.0) for t in range(T)])
    assert torch.allclose(diff[:, :, 9], 0.10 * expected_w[None, :], atol=1e-6)
    assert torch.allclose(diff[:, :, 10], -0.10 * expected_w[None, :], atol=1e-6)
    assert torch.allclose(diff[:, :, 11], torch.zeros(B, T), atol=1e-6)
    assert torch.allclose(out[:, :, 19], (chunk[:, :, 19] - 0.65).clamp(0.0, 1.0), atol=1e-6)
    assert torch.allclose(diff[:, :, 20], torch.full((B, T), 0.25), atol=1e-6)
    assert torch.allclose(diff[:, :, 21], torch.full((B, T), -0.20), atol=1e-6)
    assert torch.allclose(diff[:, :, 22], torch.zeros(B, T), atol=1e-6)
    other = [i for i in range(23) if i not in (9, 10, 11, 19, 20, 21, 22)]
    assert torch.equal(out[:, :, other], chunk[:, :, other])


def test_pool_visual_tokens_2d_and_1d():
    d = 32
    # 3 cameras x 8x8 = 192 visual tokens + 18 text tokens = 210 total
    feats = torch.zeros(B, 210, d)
    mask = torch.zeros(B, 210, dtype=torch.bool)
    mask[:, 5 : 5 + 192] = True
    # Fill each camera with a distinct constant (cam 0 -> 1.0, cam 1 -> 2.0, cam 2 -> 3.0)
    vis = torch.zeros(B, 3, 8, 8, d)
    vis[:, 0] = 1.0
    vis[:, 1] = 2.0
    vis[:, 2] = 3.0
    feats[:, 5 : 5 + 192] = vis.reshape(B, 192, d)
    pooled = pool_visual_tokens(feats, mask, target_tokens=48, num_cameras=3)
    assert pooled.shape == (B, 48, d) and pooled.dtype == torch.bfloat16
    assert torch.allclose(pooled[:, 0:16].float(), torch.full((B, 16, d), 1.0))
    assert torch.allclose(pooled[:, 16:32].float(), torch.full((B, 16, d), 2.0))
    assert torch.allclose(pooled[:, 32:48].float(), torch.full((B, 16, d), 3.0))

    # Non-square visual count -> 1-D adaptive fallback
    mask_1d = torch.zeros(B, 100, dtype=torch.bool)
    mask_1d[:, :75] = True
    pooled_1d = pool_visual_tokens(torch.randn(B, 100, d), mask_1d, target_tokens=48, num_cameras=3)
    assert pooled_1d.shape == (B, 48, d) and pooled_1d.dtype == torch.bfloat16


class FakeVisionBase(torch.nn.Module):
    """Fake base with backbone + action_head.vl_self_attention hooks like Gr00tN1d7."""

    def __init__(self, chunk, vis_dim=32):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.chunk = chunk
        self.vis_dim = vis_dim
        self.backbone = torch.nn.Identity()
        self.action_head = torch.nn.Module()
        self.action_head.vl_self_attention = torch.nn.Identity()
        self.calls = []

    def predict_action_batch(self, env_obs, mode="train", **kwargs):
        self.calls.append(mode)
        b = env_obs["states"].shape[0]
        # 3 cameras x 4x4 = 48 visual tokens + 4 text tokens
        g = torch.Generator().manual_seed(7)
        feats = torch.randn(b, 52, self.vis_dim, generator=g)
        mask = torch.zeros(b, 52, dtype=torch.bool)
        mask[:, 2:50] = True
        self.backbone({"backbone_features": feats, "image_mask": mask})
        self.action_head.vl_self_attention(feats * 0.5)
        return self.chunk.copy(), {"prev_logprobs": None, "prev_values": None, "forward_inputs": {}}


def test_v2_vision_time_7d_and_fsdp_cast():
    from torch.distributed.utils import _cast_forward_inputs

    base = FakeVisionBase(fake_chunk(), vis_dim=32)
    rcfg = {
        "action_dim": RESIDUAL_V2_DIM,
        "offset_m": 0.10,
        "ramp_ticks": 6,
        "grip_bias": 0.65,
        "base_vel_scale": [0.25, 0.25, 0.25],
        "use_vision": True,
        "vis_dim": 32,
        "vis_tokens": 12,  # 3 cameras x 2x2
        "vis_queries": 4,
        "vis_attn_dim": 16,
        "use_time": True,
        "priv_dim": PRIVILEGED_DIM,
        "hidden": [32, 32],
        "init_std": [0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.25],
    }
    pol = Gr00tResidualPolicy(base, rcfg, num_action_chunks=T, dtype=torch.bfloat16)

    # Eval at init with 105-dim non-privileged time tail matches base bit for bit
    obs_eval, _ = env_obs(priv=torch.tensor([[0.2], [0.5], [0.8]]))
    a_eval, res_eval = pol.predict_action_batch(obs_eval, mode="eval")
    assert torch.equal(a_eval, torch.as_tensor(base.chunk))
    assert res_eval["forward_inputs"]["vis"].shape == (B, 12, 32)
    assert res_eval["forward_inputs"]["vis"].dtype == torch.bfloat16
    assert torch.allclose(from_bits(res_eval["forward_inputs"]["x"])[:, -1], torch.tensor([0.2, 0.5, 0.8]))

    # Non-zero actor weights: train rollout vs FSDP bf16 cast training forward
    with torch.no_grad():
        for p in pol.head.actor.parameters():
            p.add_(0.05 * torch.randn_like(p))
    obs_tr, _ = env_obs(priv=torch.randn(B, PRIVILEGED_DIM))
    torch.manual_seed(0)
    a_tr, res_tr = pol.predict_action_batch(obs_tr, mode="train")
    assert res_tr["prev_logprobs"].shape == (B, RESIDUAL_V2_DIM)
    assert not torch.equal(a_tr[:, :, 20:23], torch.as_tensor(base.chunk)[:, :, 20:23])

    _args, cast = _cast_forward_inputs(
        torch.bfloat16,
        forward_inputs=res_tr["forward_inputs"],
        prev_logprobs=res_tr["prev_logprobs"],
        compute_logprobs=True,
        compute_values=True,
        compute_entropy=True,
    )
    out = pol(**cast)
    assert torch.equal(out["prev_logprobs"], res_tr["prev_logprobs"])
    assert torch.allclose(out["logprobs"], res_tr["prev_logprobs"], atol=1e-5)
    assert torch.allclose(out["values"], res_tr["prev_values"], atol=1e-5)
    assert out["entropy"].shape == (B, 1, RESIDUAL_V2_DIM)

    # Vision affects both actor and critic; priv affects only critic
    fi_vis = dict(res_tr["forward_inputs"], vis=res_tr["forward_inputs"]["vis"] + 1.0)
    out_vis = pol(forward_inputs=fi_vis, compute_logprobs=True, compute_values=True)
    assert not torch.allclose(out_vis["logprobs"], out["logprobs"])
    assert not torch.allclose(out_vis["values"], out["values"])

    fi_priv = dict(res_tr["forward_inputs"], priv=as_bits(from_bits(res_tr["forward_inputs"]["priv"]) + 1.0))
    out_priv = pol(forward_inputs=fi_priv, compute_logprobs=True, compute_values=True)
    assert torch.allclose(out_priv["logprobs"], out["logprobs"])
    assert not torch.allclose(out_priv["values"], out["values"])

    # Gradients flow into actor vis_pool, actor, log_std, critic vis_pool, critic mlp; never into base
    (out["logprobs"].sum() + out["values"].sum()).backward()
    assert base.w.grad is None
    assert pol.head.vis_pool.k_proj.weight.grad is not None
    assert pol.head.value_head.vis_pool.k_proj.weight.grad is not None
    assert pol.head.log_std.grad is not None


def test_drop_world_eef_and_eval_time_tail():
    state = torch.as_tensor(np.random.default_rng(4).normal(size=(B, 52)), dtype=torch.float32)
    chunk = torch.as_tensor(fake_chunk())
    x1 = actor_features(state, chunk, time_frac=torch.full((B, 1), 0.25), use_time=True, drop_world_eef=True)
    assert x1.shape == (B, 52 - 18 + 7 * T + 1)
    state2 = state.clone()
    state2[:, 16:34] += 5.0
    x2 = actor_features(state2, chunk, time_frac=torch.full((B, 1), 0.25), use_time=True, drop_world_eef=True)
    assert torch.equal(x1, x2)

    packed = pack_state(state)
    tf = torch.tensor([[0.1], [0.5], [0.9]])
    eval_packed = torch.cat([packed, tf], dim=-1)
    assert eval_packed.shape[-1] == 105
    assert np.allclose(unpack_state(eval_packed), state.numpy(), atol=1e-6)
    p, tail = split_packed_state(eval_packed)
    assert p.shape[-1] == 104 and torch.equal(tail, tf)


def test_master_adamw_skips_zero_lr_group():
    p_actor = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.bfloat16))
    p_critic = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.bfloat16))
    opt = MasterAdamW(
        [
            {"params": [p_actor], "lr": 0.0, "weight_decay": 1e-2},
            {"params": [p_critic], "lr": 1e-2, "weight_decay": 1e-2},
        ]
    )
    p_actor.grad = torch.ones_like(p_actor)
    p_critic.grad = torch.ones_like(p_critic)
    before_actor = p_actor.detach().clone()
    before_critic = p_critic.detach().clone()
    opt.step()
    assert torch.equal(p_actor, before_actor)
    assert p_actor not in opt.state
    assert not torch.equal(p_critic, before_critic)
    assert p_critic in opt.state


def test_v2_bimanual_8d_residual():
    c = fake_chunk()
    c[:, :, 18] = np.clip(c[:, :, 18], 0.0, 1.0)
    chunk = torch.as_tensor(c)
    delta = torch.tensor([[20.0, -20.0, 0.0, -20.0, -20.0, 20.0, 0.0, 20.0]] * B)
    out = apply_residual(chunk, delta, offset_m=0.10, grip_bias=0.65, ramp_ticks=6)
    diff = out - chunk
    expected_w = torch.tensor([min(1.0, (t + 1) / 6.0) for t in range(T)])
    assert torch.allclose(diff[:, :, 9], 0.10 * expected_w[None, :], atol=1e-6)
    assert torch.allclose(diff[:, :, 10], -0.10 * expected_w[None, :], atol=1e-6)
    assert torch.allclose(out[:, :, 19], (chunk[:, :, 19] - 0.65).clamp(0.0, 1.0), atol=1e-6)
    assert torch.allclose(diff[:, :, 0], -0.10 * expected_w[None, :], atol=1e-6)
    assert torch.allclose(diff[:, :, 1], 0.10 * expected_w[None, :], atol=1e-6)
    assert torch.allclose(out[:, :, 18], (chunk[:, :, 18] + 0.65).clamp(0.0, 1.0), atol=1e-6)
    other = [i for i in range(23) if i not in (0, 1, 2, 9, 10, 11, 18, 19)]
    assert torch.equal(out[:, :, other], chunk[:, :, other])

    base = FakeVisionBase(c, vis_dim=32)
    rcfg = {
        "action_dim": RESIDUAL_BIMANUAL_DIM,
        "offset_m": 0.10,
        "ramp_ticks": 6,
        "grip_bias": 0.65,
        "use_vision": True,
        "vis_dim": 32,
        "vis_tokens": 12,
        "vis_queries": 4,
        "vis_attn_dim": 16,
        "use_time": True,
        "priv_dim": PRIVILEGED_DIM,
        "hidden": [32, 32],
        "init_std": [0.35] * 8,
    }
    pol = Gr00tResidualPolicy(base, rcfg, num_action_chunks=T, dtype=torch.bfloat16)
    obs, _ = env_obs(priv=torch.randn(B, PRIVILEGED_DIM))
    a_eval, _ = pol.predict_action_batch(obs, mode="eval")
    assert torch.equal(a_eval, torch.as_tensor(base.chunk))
    a_tr, res = pol.predict_action_batch(obs, mode="train")
    assert res["prev_logprobs"].shape == (B, RESIDUAL_BIMANUAL_DIM)
    assert not torch.equal(a_tr[:, :, 0:3], torch.as_tensor(base.chunk)[:, :, 0:3])
    assert torch.equal(a_tr[:, :, 20:23], torch.as_tensor(base.chunk)[:, :, 20:23])
