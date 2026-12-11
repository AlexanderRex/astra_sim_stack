"""A residual policy on a frozen GR00T: a small Gaussian actor and a critic that correct the base
model's own action chunk, trained with PPO in RLinf (configs stage3_residual_gr00t.yaml and
stage3_residual_v2_gr00t.yaml).

Per chunk (20 control steps), the frozen base runs exactly as shipped: RLinf's eval sampler, 4 Euler
steps from random x_T (rl_head_config.zero_initial_noise False), decoded to the 23-D model action.
The residual then acts on that chunk with one coherent per-chunk decision:
  - v1 (4-D): delta[0:3] right EEF xyz offset (base frame), delta[3] right gripper p(closed) bias.
  - v2 (7-D): adds delta[4:7] base velocity offset [vx, vy, wz] (body frame), a smooth linear ramp
    over the first ``ramp_ticks`` ticks for the EEF offset (staying inside SafetyFilter's per-tick
    step clamp), elapsed episode fraction ``t / max_steps``, and optional visual perception via a
    1-layer spatial cross-attention pooler over the frozen GR00T backbone's visual tokens.

Exploration is Gaussian in delta, so the PPO log-prob is that of 4 or 7 numbers per chunk. The last
actor layer starts at zero, so the mean residual is exactly zero: at initialisation the policy is
the base model (in eval mode, exactly; in training, plus the exploration noise).

The training forward sees exactly what the rollout computed: FSDP's mixed precision casts every
floating-point input of the model's forward to bf16 (astra.rl.actor._keep_old_logprobs_fp32), so the
cached fp32 actor input, decision and log-probs travel as int32 bit patterns (as_bits), while pooled
visual tokens travel as bf16 (unchanged by the bf16 cast) and are promoted to fp32 inside the head.
The model returns the rollout's own fp32 log-probs as the PPO loss's old log-probs, so every ratio
starts at 1.

RLinf builds the model through the gr00t_n1d7 builder (astra.rl.rlinf_env.register overrides it):
with actor.model.residual set, the base is GR00T built from the same config (action_dim
residual.base_action_dim, no value head), frozen, and actor.model.action_dim is the residual's width
(4 or 7; the PPO loss reshapes log-probs by it). The head's parameters share the base's dtype (bf16,
so FSDP keeps one dtype); its math runs in fp32, and astra.rl.optim.MasterAdamW keeps fp32 masters.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STATE_DIM = 52
STATE_WORLD_EEF = slice(16, 34)      # left_eef_world + right_eef_world (18 dims)
LEFT_EEF_BASE_XYZ = slice(34, 37)    # astra.types.STATE_LEFT_EEF_BASE, its position part
RIGHT_EEF_BASE_XYZ = slice(43, 46)   # astra.types.STATE_RIGHT_EEF_BASE, its position part
LEFT_XYZ = slice(0, 3)               # astra.types.MODEL_LEFT_EEF, its position part (base frame)
RIGHT_XYZ = slice(9, 12)             # astra.types.MODEL_RIGHT_EEF, its position part (base frame)
LEFT_GRIP = 18                       # astra.types.MODEL_GRIPPER, left: p(closed) in [0, 1]
RIGHT_GRIP = 19                      # astra.types.MODEL_GRIPPER, right: p(closed) in [0, 1]
BASE_VEL = slice(20, 23)             # astra.types.MODEL_BASE_VEL
RESIDUAL_DIM = 4                     # [right_xyz(3), right_grip(1)]
RESIDUAL_V2_DIM = 7                  # [right_xyz(3), right_grip(1), base_vel(3)]
RESIDUAL_BIMANUAL_DIM = 8            # [right_xyz(3), right_grip(1), left_xyz(3), left_grip(1)]
NUM_CAMERAS = 3


def actor_features(
    state: torch.Tensor,
    chunk: torch.Tensor,
    *,
    time_frac: torch.Tensor | None = None,
    use_time: bool = False,
    drop_world_eef: bool = False,
    include_left: bool = False,
) -> torch.Tensor:
    """(B, 52) state and (B, T, 23) base chunk -> (B, F) actor input, fp32."""
    state, chunk = state.float(), chunk.float()
    rel = chunk[:, :, RIGHT_XYZ] - state[:, None, RIGHT_EEF_BASE_XYZ]      # m, planned vs now
    if drop_world_eef:
        s_feat = torch.cat([state[:, : STATE_WORLD_EEF.start], state[:, STATE_WORLD_EEF.stop :]], dim=1)
    else:
        s_feat = state
    parts = [s_feat, 10.0 * rel.flatten(1), chunk[:, :, RIGHT_GRIP], chunk[:, :, BASE_VEL].flatten(1)]
    if include_left:
        rel_l = chunk[:, :, LEFT_XYZ] - state[:, None, LEFT_EEF_BASE_XYZ]
        parts.extend([10.0 * rel_l.flatten(1), chunk[:, :, LEFT_GRIP]])
    if use_time:
        if time_frac is None:
            tf = torch.zeros(state.shape[0], 1, device=state.device, dtype=torch.float32)
        else:
            tf = time_frac.to(device=state.device, dtype=torch.float32).reshape(state.shape[0], 1)
        parts.append(tf)
    return torch.cat(parts, dim=1)


def as_bits(t: torch.Tensor) -> torch.Tensor:
    """fp32 values -> their int32 bit patterns (FSDP's input cast skips integer tensors)."""
    return t.detach().float().contiguous().view(torch.int32)


def from_bits(t: torch.Tensor) -> torch.Tensor:
    """The inverse of as_bits; a floating-point tensor is taken as is, in fp32."""
    return t.view(torch.float32) if t.dtype == torch.int32 else t.float()


def _parse_base_vel_scale(base_vel_scale: float | Sequence[float] | np.ndarray) -> list[float]:
    if isinstance(base_vel_scale, (Sequence, np.ndarray)) and not isinstance(base_vel_scale, (str, bytes)):
        vals = [float(v) for v in base_vel_scale]
        if len(vals) != 3:
            raise ValueError(f"base_vel_scale sequence must have 3 values [vx, vy, wz], got {vals}")
        return vals
    v = float(base_vel_scale)
    return [v, v, v]


def _base_vel_scale_tensor(base_vel_scale: float | Sequence[float] | np.ndarray, device, dtype) -> torch.Tensor:
    return torch.tensor(_parse_base_vel_scale(base_vel_scale), device=device, dtype=dtype)


def apply_residual(
    chunk: torch.Tensor,
    delta: torch.Tensor,
    offset_m: float,
    grip_bias: float,
    base_vel_scale: float | Sequence[float] | np.ndarray = 0.0,
    ramp_ticks: int = 1,
) -> torch.Tensor:
    """The base chunk (B, T, 23) with the residual (B, 4, 7, or 8) applied (module docstring)."""
    out = chunk.float().clone()
    t = torch.tanh(delta.float())
    T = out.shape[1]
    if ramp_ticks > 1:
        w = torch.arange(1, T + 1, device=out.device, dtype=torch.float32).div_(float(ramp_ticks)).clamp_(max=1.0)
        out[:, :, RIGHT_XYZ] += offset_m * w[None, :, None] * t[:, None, :3]
    else:
        w = None
        out[:, :, RIGHT_XYZ] += offset_m * t[:, None, :3]
    out[:, :, RIGHT_GRIP] = (out[:, :, RIGHT_GRIP] + grip_bias * t[:, 3:4]).clamp(0.0, 1.0)
    if t.shape[-1] == RESIDUAL_BIMANUAL_DIM:
        if w is not None:
            out[:, :, LEFT_XYZ] += offset_m * w[None, :, None] * t[:, None, 4:7]
        else:
            out[:, :, LEFT_XYZ] += offset_m * t[:, None, 4:7]
        out[:, :, LEFT_GRIP] = (out[:, :, LEFT_GRIP] + grip_bias * t[:, 7:8]).clamp(0.0, 1.0)
    elif t.shape[-1] == RESIDUAL_V2_DIM:
        scale = _base_vel_scale_tensor(base_vel_scale, out.device, torch.float32)
        if bool((scale != 0).any()):
            out[:, :, BASE_VEL] += scale[None, None, :] * t[:, None, 4:7]
    return out


def _is_square(n: int) -> bool:
    r = math.isqrt(n)
    return r * r == n


def pool_visual_tokens(
    feats: torch.Tensor,
    image_mask: torch.Tensor | None,
    target_tokens: int,
    num_cameras: int = NUM_CAMERAS,
) -> torch.Tensor:
    """Extract visual tokens from GR00T's (B, L, D) features and pool to (B, target_tokens, D) bf16.

    When image_mask selects an equal number N_vis of visual tokens per sample, prefers 2-D spatial
    average pooling per camera (when N_vis / num_cameras and target_tokens / num_cameras are squares)
    to preserve each camera's spatial layout; otherwise falls back to 1-D adaptive average pooling.
    """
    b, _l, d = feats.shape
    f32 = feats.detach().float()
    vis = None
    if image_mask is not None:
        mask = image_mask.to(device=f32.device, dtype=torch.bool)
        if mask.shape == f32.shape[:2]:
            counts = mask.sum(dim=1)
            n_vis = int(counts[0].item())
            if n_vis > 0 and bool((counts == n_vis).all()):
                vis = f32[mask].reshape(b, n_vis, d)
    if vis is None:
        vis = f32
    n_vis = vis.shape[1]
    if target_tokens <= 0 or n_vis == target_tokens:
        out = vis
    elif (
        n_vis % num_cameras == 0
        and target_tokens % num_cameras == 0
        and _is_square(n_vis // num_cameras)
        and _is_square(target_tokens // num_cameras)
    ):
        g_in = math.isqrt(n_vis // num_cameras)
        g_out = math.isqrt(target_tokens // num_cameras)
        grid = vis.reshape(b * num_cameras, g_in, g_in, d).permute(0, 3, 1, 2)
        pooled = F.adaptive_avg_pool2d(grid, (g_out, g_out))
        out = pooled.permute(0, 2, 3, 1).reshape(b, target_tokens, d)
    else:
        out = F.adaptive_avg_pool1d(vis.transpose(1, 2), target_tokens).transpose(1, 2)
    return out.to(torch.bfloat16).contiguous()


class FP32MLP(nn.Module):
    """tanh MLP whose math runs in fp32 whatever dtype its parameters are stored in."""

    def __init__(self, sizes: list[int], last_init_std: float | None = None):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        for lin in self.layers[:-1]:
            nn.init.orthogonal_(lin.weight, gain=math.sqrt(2))
            nn.init.zeros_(lin.bias)
        last = self.layers[-1]
        if last_init_std is None:
            nn.init.orthogonal_(last.weight, gain=1.0)
        elif last_init_std == 0.0:
            nn.init.zeros_(last.weight)
        else:
            nn.init.orthogonal_(last.weight, gain=last_init_std)
        nn.init.zeros_(last.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            for i, lin in enumerate(self.layers):
                x = F.linear(x, lin.weight.float(), lin.bias.float())
                if i < len(self.layers) - 1:
                    x = torch.tanh(x)
        return x


class SpatialCrossAttentionPool(nn.Module):
    """1-layer learned-query cross-attention over (B, N, vis_dim) visual tokens -> (B, Q * attn_dim).

    Math runs in fp32 whatever dtype parameters are stored in (matches FP32MLP for bf16 FSDP parity).
    """

    def __init__(self, vis_dim: int, vis_tokens: int, num_queries: int = 4, attn_dim: int = 64):
        super().__init__()
        self.vis_dim = int(vis_dim)
        self.vis_tokens = int(vis_tokens)
        self.num_queries = int(num_queries)
        self.attn_dim = int(attn_dim)
        self.out_dim = self.num_queries * self.attn_dim
        self.norm = nn.LayerNorm(self.vis_dim)
        self.k_proj = nn.Linear(self.vis_dim, self.attn_dim)
        self.v_proj = nn.Linear(self.vis_dim, self.attn_dim)
        self.queries = nn.Parameter(torch.randn(self.num_queries, self.attn_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.vis_tokens, self.attn_dim))
        nn.init.orthogonal_(self.k_proj.weight, gain=1.0)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.orthogonal_(self.v_proj.weight, gain=1.0)
        nn.init.zeros_(self.v_proj.bias)

    def forward(self, vis: torch.Tensor) -> torch.Tensor:
        v = vis.float()
        with torch.autocast(device_type=v.device.type, enabled=False):
            v = F.layer_norm(v, (self.vis_dim,), self.norm.weight.float(), self.norm.bias.float(), self.norm.eps)
            k = F.linear(v, self.k_proj.weight.float(), self.k_proj.bias.float())
            val = F.linear(v, self.v_proj.weight.float(), self.v_proj.bias.float())
            if k.shape[1] == self.pos_embed.shape[1]:
                k = k + self.pos_embed.float()
            q = self.queries.float().unsqueeze(0).expand(v.shape[0], -1, -1)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.attn_dim)
            weights = F.softmax(scores, dim=-1)
            pooled = torch.matmul(weights, val)
            return pooled.reshape(v.shape[0], self.out_dim)


class ResidualCritic(nn.Module):
    """Critic head (optional independent visual pooler + FP32MLP); exposes .layers for compatibility."""

    def __init__(self, in_dim: int, priv_dim: int, hidden: list[int], vis_pool: SpatialCrossAttentionPool | None = None):
        super().__init__()
        self.vis_pool = vis_pool
        vis_out = vis_pool.out_dim if vis_pool is not None else 0
        self.mlp = FP32MLP([in_dim + vis_out + priv_dim, *hidden, 1], last_init_std=1.0)

    @property
    def layers(self) -> nn.ModuleList:
        return self.mlp.layers

    def forward(self, x: torch.Tensor, priv: torch.Tensor, vis: torch.Tensor | None = None) -> torch.Tensor:
        parts = [x.float()]
        if self.vis_pool is not None:
            if vis is None:
                raise ValueError("ResidualCritic configured with use_vision=True but vis tensor is None")
            parts.append(self.vis_pool(vis))
        parts.append(priv.float())
        return self.mlp(torch.cat(parts, dim=1))


def gaussian_logprob(x: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """Per-dimension log-density of N(mean, exp(log_std)^2) at x, fp32."""
    x, mean, log_std = x.float(), mean.float(), log_std.float()
    return -0.5 * ((x - mean) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)


class ResidualHead(nn.Module):
    """The trainable part: optional actor visual pooler, actor mean, state-independent log-std,
    and critic (named value_head, so astra.rl.actor gives it actor.optim.value_lr and critic warmup)."""

    def __init__(
        self,
        in_dim: int,
        priv_dim: int,
        hidden: list[int],
        init_std: list[float],
        *,
        action_dim: int = RESIDUAL_DIM,
        use_vision: bool = False,
        vis_dim: int = 2048,
        vis_tokens: int = 48,
        vis_queries: int = 4,
        vis_attn_dim: int = 64,
    ):
        super().__init__()
        if len(init_std) != action_dim:
            raise ValueError(f"residual.init_std needs {action_dim} values, got {init_std}")
        self.action_dim = int(action_dim)
        self.use_vision = bool(use_vision)
        if self.use_vision:
            self.vis_pool: SpatialCrossAttentionPool | None = SpatialCrossAttentionPool(
                vis_dim=vis_dim, vis_tokens=vis_tokens, num_queries=vis_queries, attn_dim=vis_attn_dim
            )
            critic_vis_pool: SpatialCrossAttentionPool | None = SpatialCrossAttentionPool(
                vis_dim=vis_dim, vis_tokens=vis_tokens, num_queries=vis_queries, attn_dim=vis_attn_dim
            )
            vis_out = self.vis_pool.out_dim
        else:
            self.vis_pool = None
            critic_vis_pool = None
            vis_out = 0
        self.actor = FP32MLP([in_dim + vis_out, *hidden, self.action_dim], last_init_std=0.0)
        self.log_std = nn.Parameter(torch.log(torch.tensor(init_std, dtype=torch.float32)))
        self.value_head = ResidualCritic(in_dim, priv_dim, hidden, vis_pool=critic_vis_pool)

    def actor_mean(self, x: torch.Tensor, vis: torch.Tensor | None = None) -> torch.Tensor:
        if self.vis_pool is not None:
            if vis is None:
                raise ValueError("ResidualHead configured with use_vision=True but vis tensor is None")
            x = torch.cat([x.float(), self.vis_pool(vis)], dim=1)
        return self.actor(x)


def _base_cfg(cfg):
    """The base GR00T's model config: the residual's own config without the residual, at the
    checkpoint's action width, without a value head (eval-mode GR00T never computes values)."""
    from omegaconf import OmegaConf, open_dict

    base = copy.deepcopy(cfg)
    with open_dict(base):
        res = base.pop("residual")
        base.action_dim = int(res.get("base_action_dim", 23))
        base.add_value_head = False
        if base.get("rl_head_config") is not None:
            # resolve the ${..add_value_head} interpolation before overriding it
            rl = OmegaConf.to_container(base.rl_head_config, resolve=True)
            rl["add_value_head"] = False
            base.rl_head_config = rl
    return base


def build_residual(cfg, torch_dtype, build_base) -> "Gr00tResidualPolicy":
    base = build_base(_base_cfg(cfg), torch_dtype)
    return Gr00tResidualPolicy(base, cfg.residual, num_action_chunks=int(cfg.num_action_chunks),
                               dtype=torch_dtype)


def _unpack(states, priv_dim: int) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """RLinf's packed states -> (B, 52) fp32 state, (B, priv_dim) priv or None, (B, 1) time_frac or None."""
    from astra.rl.rlinf_env import split_packed_state, unpack_state

    s = states.detach().cpu().float() if hasattr(states, "detach") else torch.as_tensor(np.asarray(states, np.float32))
    packed, tail = split_packed_state(s)
    state = torch.from_numpy(unpack_state(packed))
    if tail is None:
        return state, None, None
    tail = tail.float()
    if tail.shape[-1] == 1:
        return state, None, tail
    if tail.shape[-1] == priv_dim:
        # StageTaskEnv._privileged stores elapsed fraction at index 4 (the last entry)
        time_frac = tail[..., 4:5] if tail.shape[-1] >= 5 else None
        return state, tail, time_frac
    return state, None, None


try:  # RLinf's interface; absent when the unit tests run without RLinf
    from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
except ImportError:  # pragma: no cover
    class BasePolicy:  # type: ignore[no-redef]
        pass

    class ForwardType:  # type: ignore[no-redef]
        DEFAULT = "default"


def _infer_vis_dim(base: nn.Module, rcfg) -> int:
    if rcfg.get("vis_dim", None) is not None:
        return int(rcfg["vis_dim"])
    cfg = getattr(base, "config", None)
    if cfg is not None and getattr(cfg, "backbone_embedding_dim", None):
        return int(cfg.backbone_embedding_dim)
    return 2048


class Gr00tResidualPolicy(nn.Module, BasePolicy):
    def __init__(self, base: nn.Module, rcfg, num_action_chunks: int, dtype=torch.bfloat16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.offset_m = float(rcfg.get("offset_m", 0.08))
        self.grip_bias = float(rcfg.get("grip_bias", 1.0))
        self.base_vel_scale = _parse_base_vel_scale(rcfg.get("base_vel_scale", 0.0))
        self.ramp_ticks = int(rcfg.get("ramp_ticks", 1))
        self.priv_dim = int(rcfg.get("priv_dim", 5))
        self.use_time = bool(rcfg.get("use_time", False))
        self.drop_world_eef = bool(rcfg.get("drop_world_eef", False))
        self.use_vision = bool(rcfg.get("use_vision", False))
        self.vis_tokens = int(rcfg.get("vis_tokens", 48))
        self.vis_dim = _infer_vis_dim(base, rcfg)
        self.vis_queries = int(rcfg.get("vis_queries", 4))
        self.vis_attn_dim = int(rcfg.get("vis_attn_dim", 64))
        self.num_action_chunks = int(num_action_chunks)

        init_std = [float(s) for s in rcfg.get("init_std", [0.5, 0.5, 0.5, 0.3])]
        has_base_vel = any(v != 0.0 for v in self.base_vel_scale)
        inferred_dim = (
            RESIDUAL_BIMANUAL_DIM
            if len(init_std) == RESIDUAL_BIMANUAL_DIM
            else (RESIDUAL_V2_DIM if (has_base_vel or len(init_std) == RESIDUAL_V2_DIM) else RESIDUAL_DIM)
        )
        self.action_dim = int(rcfg.get("action_dim", inferred_dim))
        if self.action_dim not in (RESIDUAL_DIM, RESIDUAL_V2_DIM, RESIDUAL_BIMANUAL_DIM):
            raise ValueError(f"residual.action_dim must be 4, 7, or 8, got {self.action_dim}")
        self.include_left = bool(rcfg.get("include_left", self.action_dim == RESIDUAL_BIMANUAL_DIM))

        state_width = STATE_DIM - (STATE_WORLD_EEF.stop - STATE_WORLD_EEF.start) if self.drop_world_eef else STATE_DIM
        chunk_width = (11 if self.include_left else 7) * self.num_action_chunks
        in_dim = state_width + chunk_width + (1 if self.use_time else 0)
        hidden = [int(h) for h in rcfg.get("hidden", [256, 256])]
        self.head = ResidualHead(
            in_dim,
            self.priv_dim,
            hidden,
            init_std,
            action_dim=self.action_dim,
            use_vision=self.use_vision,
            vis_dim=self.vis_dim,
            vis_tokens=self.vis_tokens,
            vis_queries=self.vis_queries,
            vis_attn_dim=self.vis_attn_dim,
        ).to(dtype)
        # FSDP wraps the base's transformer blocks as before
        self._no_split_modules = getattr(base, "_no_split_modules", None)
        self._vis_cache: dict[str, torch.Tensor | None] = {"feats": None, "image_mask": None}
        self._vis_hooks: list[Any] = []
        if self.use_vision:
            self._install_vision_hooks()

    def _install_vision_hooks(self) -> None:
        """Capture frozen VLM features and image_mask during base.predict_action_batch without extra compute."""
        backbone = getattr(self.base, "backbone", None)
        if backbone is not None and isinstance(backbone, nn.Module):
            def on_backbone(_mod, _inp, output):
                if isinstance(output, dict) or hasattr(output, "get"):
                    if output.get("image_mask") is not None:
                        self._vis_cache["image_mask"] = output["image_mask"].detach()
                    if output.get("backbone_features") is not None:
                        self._vis_cache["feats"] = output["backbone_features"].detach()
                elif torch.is_tensor(output):
                    self._vis_cache["feats"] = output.detach()

            self._vis_hooks.append(backbone.register_forward_hook(on_backbone))

        action_head = getattr(self.base, "action_head", None)
        vl_sa = getattr(action_head, "vl_self_attention", None) if action_head is not None else None
        if vl_sa is not None and isinstance(vl_sa, nn.Module):
            def on_vl_sa(_mod, _inp, output):
                t = output[0] if isinstance(output, tuple) else output
                if torch.is_tensor(t):
                    self._vis_cache["feats"] = t.detach()

            self._vis_hooks.append(vl_sa.register_forward_hook(on_vl_sa))

    def _pop_visual_tokens(self, batch_size: int, device) -> torch.Tensor:
        feats = self._vis_cache["feats"]
        mask = self._vis_cache["image_mask"]
        self._vis_cache["feats"] = None
        self._vis_cache["image_mask"] = None
        if feats is None:
            raise RuntimeError(
                "residual.use_vision is True, but no backbone_features were captured during "
                "base.predict_action_batch (expected base.backbone / base.action_head.vl_self_attention)"
            )
        vis = pool_visual_tokens(feats, mask, self.vis_tokens)
        if vis.shape[0] != batch_size:
            raise RuntimeError(f"captured visual tokens batch {vis.shape[0]} != {batch_size}")
        return vis.to(device=device)

    # the critic must be reachable as <model>.value_head for RLinf's and astra's checks
    @property
    def value_head(self) -> nn.Module:
        return self.head.value_head

    # ------------------------------------------------------------------ rollout
    def _priv(self, priv: torch.Tensor | None, n: int, device) -> torch.Tensor:
        if priv is None or priv.shape[-1] != self.priv_dim:
            return torch.zeros(n, self.priv_dim, device=device)
        return priv.to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def predict_action_batch(self, env_obs: dict[str, Any], mode: str = "train", **kwargs):
        self._vis_cache["feats"] = None
        self._vis_cache["image_mask"] = None
        base_actions, _ = self.base.predict_action_batch(env_obs=env_obs, mode="eval")
        dev = self.head.log_std.device
        chunk = torch.as_tensor(np.asarray(base_actions) if not torch.is_tensor(base_actions) else base_actions)
        chunk = chunk.to(device=dev, dtype=torch.float32)[:, : self.num_action_chunks]
        state, priv, time_frac = _unpack(env_obs["states"], self.priv_dim)
        x = actor_features(
            state.to(dev),
            chunk,
            time_frac=None if time_frac is None else time_frac.to(dev),
            use_time=self.use_time,
            drop_world_eef=self.drop_world_eef,
            include_left=self.include_left,
        )
        vis = self._pop_visual_tokens(x.shape[0], dev) if self.use_vision else None
        priv_t = self._priv(priv, x.shape[0], dev)
        mean = self.head.actor_mean(x, vis)
        log_std = self.head.log_std.float().expand_as(mean)
        if mode == "train":
            delta = mean + log_std.exp() * torch.randn_like(mean)
        else:
            delta = mean
        logp = gaussian_logprob(delta, mean, log_std)
        values = self.head.value_head(x, priv_t, vis)
        actions = apply_residual(
            chunk,
            delta,
            self.offset_m,
            self.grip_bias,
            base_vel_scale=self.base_vel_scale,
            ramp_ticks=self.ramp_ticks,
        )
        forward_inputs = {
            "action": delta.cpu(),  # RLinf's record of the decision; the model reads "delta"
            "x": as_bits(x).cpu(),
            "priv": as_bits(priv_t).cpu(),
            "delta": as_bits(delta).cpu(),
            "logp": as_bits(logp).cpu(),
        }
        if vis is not None:
            forward_inputs["vis"] = vis.cpu()  # already bf16: unchanged by FSDP's bf16 input cast
        result = {
            "prev_logprobs": logp.cpu(),
            "prev_values": values.cpu(),
            "forward_inputs": forward_inputs,
        }
        return actions.cpu(), result

    # ------------------------------------------------------------------ training
    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if forward_type != ForwardType.DEFAULT:
            raise NotImplementedError(f"{type(self).__name__} supports only the default forward")
        return self.default_forward(**kwargs)

    def default_forward(self, forward_inputs, compute_logprobs=True, compute_entropy=False,
                        compute_values=True, prev_logprobs=None, **kwargs):
        x = from_bits(forward_inputs["x"])
        delta = from_bits(forward_inputs["delta"])
        vis = forward_inputs.get("vis") if self.use_vision else None
        mean = self.head.actor_mean(x, vis)
        log_std = self.head.log_std.float().expand_as(mean)
        # RLinf takes the PPO loss's old log-probs from this output for GR00T types: the rollout's
        # own fp32 values, not the bf16 copy FSDP made of the prev_logprobs argument
        old = forward_inputs.get("logp")
        out: dict[str, Any] = {"prev_logprobs": from_bits(old) if old is not None else prev_logprobs}
        if compute_logprobs:
            out["logprobs"] = gaussian_logprob(delta, mean, log_std)
        if compute_entropy:
            # Shape (B, 1, D) so RLinf's chunk_level reshape_entropy (sum over -1) produces (B, 1),
            # matching loss_mask (B, 1) without (B,) * (B, 1) -> (B, B) broadcasting in masked_mean.
            out["entropy"] = (0.5 + 0.5 * math.log(2 * math.pi) + log_std).expand_as(mean).unsqueeze(1)
        if compute_values:
            priv = forward_inputs.get("priv")
            priv_t = self._priv(from_bits(priv) if priv is not None else None, x.shape[0], x.device)
            out["values"] = self.head.value_head(x, priv_t, vis)
        return out

    # The frozen base always runs as shipped: eval mode whatever the wrapper's mode (GR00T's eval()
    # also switches its processor to the eval image transform, and no dropout).
    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def eval(self):
        return self.train(False)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            base = super().__getattr__("base")
            return getattr(base, name)
