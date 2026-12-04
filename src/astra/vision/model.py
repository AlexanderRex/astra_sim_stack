"""Vision event classifier network: frame encoder (L1-L4) and temporal heads (L5-L6).

Architecture of ``diagrams/make_event_vision_model_pdf.py``, first version: the object tokens come
from 8 learned object queries that cross-attend over the image patches, in place of Grounding DINO +
SAM 2 masks (the scene and its objects are fixed). Both modules follow the checkpoint contract of
``astra.orchestrator.vision_event_classifier`` and are exported by ``astra.vision.export``.

FrameEncoder, per frame:
    images (3 cameras, [0, 1]) → ImageNet normalisation → frozen ViT → patches (B, N_cam, C)
    patches → shared projection C → D (+ camera embedding)
      → camera tokens: 8 learned queries per camera, cross-attention        (B, 24, D)
      → object tokens: 8 object queries over all cameras' patches          (B, 8, D)
    proprio (39, normalised with training statistics) → MLP               (B, 1, D)
    [CLS | 24 camera | 8 object | proprio] + token-type embedding → fusion transformer
      → frame_token (B, D), object_tokens (B, 8, D)

TemporalHeads, over a window of T cached frames (oldest first):
    frame tokens → causal transformer → h (B, T, D)
    object tokens → causal transformer, weights shared over the objects → o (B, T, 8, D)
    heads (MLP D → 128 → k) on h and o (the wipe sub-step on h with the sponge and chamber tokens); ``forward`` returns the newest step, ``forward_dense`` every
    step (training supervises all of them).
Time enters as rotary position encoding of the frame times in seconds, so attention depends only
on the time between frames. With causal attention, step i of a training window then computes exactly
what the runtime computes when that frame is the newest one (with the frames before it).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import nn

from astra.adapter.views import VISION_IMAGE_HW
from astra.types import (
    CONTACT_NAMES,
    OBJECT_STATE_CLASSES,
    OUTCOME_CHECKS,
    VISION_OBJECTS,
    VISION_PROPRIO_DIM,
    WIPE_STEPS,
)

from .backbone import FrozenBackbone

CAMERAS: tuple[str, ...] = tuple(VISION_IMAGE_HW)
N_OBJ = len(VISION_OBJECTS)
OBJ = {name: i for i, name in enumerate(VISION_OBJECTS)}
STATE_OBJECTS = tuple(OBJECT_STATE_CLASSES)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class VisionModelConfig:
    """Sizes of the trainable part. Stored in the checkpoint's meta.json (``model``)."""

    backbone: str = "dinov2_vitb14"
    d_model: int = 256
    n_heads: int = 8
    ffn: int = 1024
    dropout: float = 0.0
    n_cam_queries: int = 8
    n_object_layers: int = 2
    n_fusion_layers: int = 4
    n_temporal_layers: int = 2
    head_hidden: int = 128
    window: int = 16
    rate_hz: float = 5.0
    time_min_period_s: float = 0.4    # rotary time encoding: shortest and longest period
    time_max_period_s: float = 12.8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> VisionModelConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


# ------------------------------------------------------------------ building blocks
class MHA(nn.Module):
    """Multi-head attention with separate query and key/value inputs and a boolean mask (True = attend)."""

    def __init__(self, d: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, mask: Optional[torch.Tensor] = None,
                rope: Optional[tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        b, n, d = x.shape
        m = ctx.shape[1]
        h = self.heads
        q = self.q(x).reshape(b, n, h, d // h).transpose(1, 2)
        kv = self.kv(ctx).reshape(b, m, 2, h, d // h).permute(2, 0, 3, 1, 4)
        k = kv[0]
        if rope is not None:       # self-attention over time only
            q, k = apply_rope(q, rope), apply_rope(k, rope)
        y = F.scaled_dot_product_attention(q, k, kv[1], attn_mask=mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(b, n, d))


def apply_rope(x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Rotate channel pairs of x (B, H, T, dh) by the angles whose cos / sin are (B, 1, T, dh / 2)."""
    cos, sin = rope
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class FFN(nn.Module):
    def __init__(self, d: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SelfBlock(nn.Module):
    """Pre-LN transformer block."""

    def __init__(self, cfg: VisionModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MHA(d, cfg.n_heads, cfg.dropout)
        self.ffn = FFN(d, cfg.ffn, cfg.dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                rope: Optional[tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        y = self.n1(x)
        x = x + self.attn(y, y, mask, rope)
        return x + self.ffn(self.n2(x))


class CrossBlock(nn.Module):
    """Pre-LN cross-attention block: queries attend to a context, then an FFN."""

    def __init__(self, cfg: VisionModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.nq, self.nc, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MHA(d, cfg.n_heads, cfg.dropout)
        self.ffn = FFN(d, cfg.ffn, cfg.dropout)

    def forward(self, q: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        q = q + self.attn(self.nq(q), self.nc(ctx))
        return q + self.ffn(self.n2(q))


def mlp(d_in: int, hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, d_out))


# ------------------------------------------------------------------ frame encoder (L1-L4)
class FrameEncoder(nn.Module):
    """One frame of 3 camera images + proprio → frame token and 8 object tokens (checkpoint contract)."""

    def __init__(self, cfg: VisionModelConfig, backbone: FrozenBackbone) -> None:
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.backbone = backbone
        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.register_buffer("proprio_mean", torch.zeros(VISION_PROPRIO_DIM))
        self.register_buffer("proprio_std", torch.ones(VISION_PROPRIO_DIM))
        self.patch_proj = nn.Sequential(nn.Linear(backbone.dim, d), nn.LayerNorm(d))
        self.cam_emb = nn.Parameter(torch.randn(len(CAMERAS), d) * 0.02)
        self.cam_queries = nn.Parameter(torch.randn(cfg.n_cam_queries, d) * 0.02)
        self.cam_pool = CrossBlock(cfg)
        self.obj_queries = nn.Parameter(torch.randn(N_OBJ, d) * 0.02)
        self.obj_layers = nn.ModuleList([CrossBlock(cfg) for _ in range(cfg.n_object_layers)])
        self.proprio = nn.Sequential(nn.Linear(VISION_PROPRIO_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.type_emb = nn.Parameter(torch.randn(4, d) * 0.02)  # cls, camera, object, proprio
        self.fusion = nn.ModuleList([SelfBlock(cfg) for _ in range(cfg.n_fusion_layers)])
        self.norm = nn.LayerNorm(d)

    def set_proprio_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Training statistics of the 39-D proprio input (std floored at 1e-3; constant dims stay 0)."""
        self.proprio_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.proprio_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp(min=1e-3))

    def forward(self, images: dict[str, torch.Tensor], proprio: torch.Tensor) -> dict[str, torch.Tensor]:
        b = proprio.shape[0]
        cam_tokens = []
        patches = []
        for i, cam in enumerate(CAMERAS):
            x = (images[cam] - self.img_mean) / self.img_std
            _, p = self.backbone(x)
            p = self.patch_proj(p) + self.cam_emb[i]
            patches.append(p)
            q = (self.cam_queries + self.cam_emb[i]).expand(b, -1, -1)
            cam_tokens.append(self.cam_pool(q, p))
        cams = torch.cat(cam_tokens, dim=1)
        ctx = torch.cat(patches, dim=1)
        obj = self.obj_queries.expand(b, -1, -1)
        for layer in self.obj_layers:
            obj = layer(obj, ctx)
        prop = self.proprio((proprio - self.proprio_mean) / self.proprio_std)[:, None]
        t = self.type_emb
        tokens = torch.cat([self.cls.expand(b, -1, -1) + t[0], cams + t[1], obj + t[2], prop + t[3]], dim=1)
        for blk in self.fusion:
            tokens = blk(tokens)
        tokens = self.norm(tokens)
        n_cam = cams.shape[1]
        return {"frame_token": tokens[:, 0], "object_tokens": tokens[:, 1 + n_cam:1 + n_cam + N_OBJ]}


# ------------------------------------------------------------------ temporal heads (L5-L6)
def window_mask(valid: torch.Tensor) -> torch.Tensor:
    """(B, 1, T, T) attention mask: causal, valid keys only, and every step always sees itself (a
    padded step otherwise has no key at all and its softmax would be NaN).

    The step indices come from ``valid`` itself (``ones_like``), not from a device argument: a traced
    device argument is a constant, and the exported module would then only run on the device of the trace."""
    step = torch.ones_like(valid[0], dtype=torch.long).cumsum(0)
    causal = step[:, None] >= step[None, :]
    eye = step[:, None] == step[None, :]
    return ((causal[None] & valid[:, None, :]) | eye[None])[:, None]


def repeat_rows(x: torch.Tensor, n: int) -> torch.Tensor:
    """Each row of x repeated n times in place, (B, ...) → (B·n, ...): ``repeat_interleave(n, dim=0)``
    without the index tensor that tracing would record on the device of the trace."""
    return x[:, None].expand(x.shape[0], n, *x.shape[1:]).reshape(x.shape[0] * n, *x.shape[1:])


class RotaryTime(nn.Module):
    """Frame times (B, T) in seconds → rotary (cos, sin), each (B, 1, T, head_dim / 2).

    Periods are geometric between ``time_min_period_s`` and ``time_max_period_s``."""

    def __init__(self, cfg: VisionModelConfig) -> None:
        super().__init__()
        half = cfg.d_model // cfg.n_heads // 2
        periods = torch.logspace(torch.log10(torch.tensor(cfg.time_min_period_s)),
                                 torch.log10(torch.tensor(cfg.time_max_period_s)), half)
        self.register_buffer("omega", 2 * torch.pi / periods)

    def forward(self, times: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = times[:, None, :, None] * self.omega
        return a.cos(), a.sin()


class TemporalHeads(nn.Module):
    """Window of cached frame / object tokens → all head outputs (checkpoint contract)."""

    def __init__(self, cfg: VisionModelConfig) -> None:
        super().__init__()
        d, hh = cfg.d_model, cfg.head_hidden
        self.cfg = cfg
        self.time = RotaryTime(cfg)
        self.scene = nn.ModuleList([SelfBlock(cfg) for _ in range(cfg.n_temporal_layers)])
        self.objects = nn.ModuleList([SelfBlock(cfg) for _ in range(cfg.n_temporal_layers)])
        self.scene_norm, self.obj_norm = nn.LayerNorm(d), nn.LayerNorm(d)
        self.stage = mlp(d, hh, 7)
        self.phase = mlp(d, hh, 5)
        self.progress = mlp(d, hh, 1)
        self.outcome = mlp(d, hh, len(OUTCOME_CHECKS))
        self.lid = mlp(3 * d, hh, 3)                          # angle, log variance, shut logit
        self.obj_state = nn.ModuleList([mlp(d, hh, 4) for _ in STATE_OBJECTS])
        self.xyz = mlp(d, hh, 3)
        self.visible = mlp(d, hh, 1)
        self.hand_emb = nn.Parameter(torch.randn(2, d) * 0.02)
        self.grasp_none = mlp(d, hh, 1)
        self.grasp_obj = mlp(2 * d, hh, 1)
        self.contact = mlp(3 * d, hh, len(CONTACT_NAMES))
        self.wipe_step = mlp(3 * d, hh, len(WIPE_STEPS))         # scene, sponge, chamber

    def encode(self, frame_tokens: torch.Tensor, object_tokens: torch.Tensor, ages: torch.Tensor,
               valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """→ h (B, T, D), o (B, T, 8, D)."""
        b, t, n, d = object_tokens.shape
        mask = window_mask(valid)
        cos, sin = self.time(-ages)                          # newest frame at t = 0
        # Padded steps are zeroed: a masked key still multiplies its value by 0, and 0 · NaN is NaN.
        frame_tokens = torch.where(valid[:, :, None], frame_tokens, torch.zeros_like(frame_tokens))
        object_tokens = torch.where(valid[:, :, None, None], object_tokens, torch.zeros_like(object_tokens))
        h = frame_tokens
        for blk in self.scene:
            h = blk(h, mask, (cos, sin))
        o = object_tokens.permute(0, 2, 1, 3).reshape(b * n, t, d)
        orope = (repeat_rows(cos, n), repeat_rows(sin, n))
        omask = repeat_rows(mask, n)
        for blk in self.objects:
            o = blk(o, omask, orope)
        o = o.reshape(b, n, t, d).permute(0, 2, 1, 3)
        return self.scene_norm(h), self.obj_norm(o)

    def heads(self, h: torch.Tensor, o: torch.Tensor) -> dict[str, torch.Tensor]:
        """Heads on any leading shape: h (..., D), o (..., 8, D)."""
        lid = self.lid(torch.cat([h, o[..., OBJ["chamber"], :], o[..., OBJ["lid_handle"], :]], dim=-1))
        hand = h[..., None, :] + self.hand_emb                                 # (..., 2, D)
        pair = torch.cat([hand[..., :, None, :].expand(*hand.shape[:-1], N_OBJ, hand.shape[-1]),
                          o[..., None, :, :].expand(*hand.shape[:-1], N_OBJ, o.shape[-1])], dim=-1)
        grasped = torch.cat([self.grasp_none(hand), self.grasp_obj(pair).squeeze(-1)], dim=-1)
        return {
            "stage_logits": self.stage(h),
            "phase_logits": self.phase(h),
            "progress": torch.sigmoid(self.progress(h)).squeeze(-1),
            "outcome_logits": self.outcome(h),
            "lid_angle": torch.sigmoid(lid[..., 0]),
            "lid_log_var": lid[..., 1].clamp(-10.0, 4.0),
            "lid_shut_logit": lid[..., 2],
            "object_state_logits": torch.stack(
                [head(o[..., OBJ[name], :]) for head, name in zip(self.obj_state, STATE_OBJECTS)], dim=-2),
            "object_xyz": self.xyz(o),
            "visible_logits": self.visible(o).squeeze(-1),
            "grasped_logits": grasped,
            "contact_logits": self.contact(torch.cat([h, o[..., OBJ["sponge"], :], o[..., OBJ["lid_handle"], :]], -1)),
            "wipe_step_logits": self.wipe_step(torch.cat([h, o[..., OBJ["sponge"], :], o[..., OBJ["chamber"], :]], -1)),
        }

    def forward_dense(self, frame_tokens: torch.Tensor, object_tokens: torch.Tensor, ages: torch.Tensor,
                      valid: torch.Tensor) -> dict[str, torch.Tensor]:
        """Outputs at every window step (B, T, ...), for training."""
        h, o = self.encode(frame_tokens, object_tokens, ages, valid)
        return self.heads(h, o)

    def forward(self, frame_tokens: torch.Tensor, object_tokens: torch.Tensor, ages: torch.Tensor,
                valid: torch.Tensor) -> dict[str, torch.Tensor]:
        """Outputs at the newest step (B, ...): the runtime contract."""
        h, o = self.encode(frame_tokens, object_tokens, ages, valid)
        return self.heads(h[:, -1], o[:, -1])


def count_parameters(module: nn.Module, trainable: bool = True) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable)
