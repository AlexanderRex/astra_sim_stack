"""Frozen image backbone: a DINOv2-compatible ViT that loads the official weight files.

The official DINOv2 hub code is not needed at runtime: this module uses the same parameter names
(``patch_embed.proj``, ``blocks.<i>.attn.qkv``, ``ls1.gamma`` ...), so ``dinov2_vit{s,b}14_pretrain.pth``
loads with ``strict=True``, and the same position-embedding interpolation (bicubic, scale factor
``(n + 0.1) / 37``, no antialias), so the features match the hub model
(``src/tests/test_vision_model.py`` compares them when the hub code is cached). Being plain PyTorch it
traces into the frame encoder checkpoint.

Weights: https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth (ViT-B/14,
86 M parameters); ``dinov2_vits14`` for a lighter 22 M variant.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

# name → (embed dim, depth, heads); all patch 14, trained at 518 px (37 × 37 patches), MLP ratio 4.
BACKBONES: dict[str, tuple[int, int, int]] = {
    "dinov2_vits14": (384, 12, 6),
    "dinov2_vitb14": (768, 12, 12),
    "tiny": (32, 1, 2),  # tests only, random weights
}
PATCH = 14
POS_GRID = 37
INTERPOLATE_OFFSET = 0.1


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class LayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Block(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, dim * 4)
        self.ls2 = LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=PATCH, stride=PATCH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class ViT(nn.Module):
    """DINOv2 ViT/14 without registers. ``forward`` → (CLS (B, C), patches (B, h·w, C)), both layer-normed.

    Input: ImageNet-normalised (B, 3, H, W) with H and W multiples of 14.
    """

    def __init__(self, name: str = "dinov2_vitb14") -> None:
        super().__init__()
        dim, depth, heads = BACKBONES[name]
        self.name = name
        self.dim = dim
        self.patch_embed = PatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + POS_GRID * POS_GRID, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, dim))  # unused; keeps the official keys loadable
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=1e-6)

    def pos_encoding(self, h: int, w: int) -> torch.Tensor:
        """(1, 1 + h·w, C) position embedding for an h × w patch grid, as the official model computes it."""
        pos = self.pos_embed.float()
        patch = pos[:, 1:].reshape(1, POS_GRID, POS_GRID, self.dim).permute(0, 3, 1, 2)
        if h != POS_GRID or w != POS_GRID:
            patch = F.interpolate(
                patch, mode="bicubic", antialias=False,
                scale_factor=((h + INTERPOLATE_OFFSET) / POS_GRID, (w + INTERPOLATE_OFFSET) / POS_GRID),
            )
        patch = patch.permute(0, 2, 3, 1).reshape(1, h * w, self.dim)
        return torch.cat([pos[:, :1], patch], dim=1).to(self.pos_embed.dtype)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = int(x.shape[-2]) // PATCH, int(x.shape[-1]) // PATCH   # fixed camera sizes: constants in a trace
        tokens = self.patch_embed(x)
        tokens = torch.cat([self.cls_token.expand(tokens.shape[0], -1, -1), tokens], dim=1)
        tokens = tokens + self.pos_encoding(h, w)
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)
        return tokens[:, 0], tokens[:, 1:]


class FrozenBackbone(nn.Module):
    """A ViT that never trains: parameters frozen, always in eval mode, run without autograd."""

    def __init__(self, vit: ViT) -> None:
        super().__init__()
        self.vit = vit
        self.dim = vit.dim
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.vit.eval()

    def train(self, mode: bool = True) -> FrozenBackbone:  # noqa: ARG002 - stays in eval mode
        super().train(False)
        return self

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            return self.vit(x)


def load_backbone(name: str, weights: str | Path | None) -> FrozenBackbone:
    """Build backbone ``name`` and load its official weights (``strict=True``); random weights without a file.

    Raises:
        FileNotFoundError: ``weights`` given but missing.
        RuntimeError: the file does not match the architecture.
    """
    vit = ViT(name)
    if weights is not None:
        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(f"backbone weights not found: {path}")
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        vit.load_state_dict(state, strict=True)
    return FrozenBackbone(vit)
