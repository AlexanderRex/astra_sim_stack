"""Export a trained vision event classifier into the runtime checkpoint directory.

Writes ``meta.json``, ``frame_encoder.pt`` and ``temporal_heads.pt`` (TorchScript, traced at the
runtime's fixed shapes: B = 1, the camera sizes of ``VISION_IMAGE_HW``, T = ``cfg.window``), the
layout ``astra.orchestrator.vision_event_classifier`` loads. The traced modules are compared with the
eager ones on random inputs before anything is written.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from astra.adapter.views import VISION_IMAGE_HW
from astra.orchestrator.vision_event_classifier import FORMAT, OUTPUT_SHAPES, check_meta
from astra.types import (
    CONTACT_NAMES,
    OBJECT_STATE_CLASSES,
    OUTCOME_CHECKS,
    VISION_OBJECTS,
    VISION_PROPRIO_DIM,
    WIPE_STEPS,
)

from .model import N_OBJ, FrameEncoder, TemporalHeads


def build_meta(encoder: FrameEncoder, temperatures: dict[str, float] | None = None,
               extra: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = encoder.cfg
    meta = {
        "format": FORMAT,
        "window": cfg.window,
        "rate_hz": cfg.rate_hz,
        "d_model": cfg.d_model,
        "image_hw": {k: list(v) for k, v in VISION_IMAGE_HW.items()},
        "proprio_dim": VISION_PROPRIO_DIM,
        "objects": list(VISION_OBJECTS),
        "outcome_checks": list(OUTCOME_CHECKS),
        "object_state_classes": {k: list(v) for k, v in OBJECT_STATE_CLASSES.items()},
        "contacts": list(CONTACT_NAMES),
        "wipe_steps": list(WIPE_STEPS),
        "temperatures": dict(temperatures or {}),
        "model": cfg.to_dict(),
        **(extra or {}),
    }
    check_meta(meta)
    return meta


def example_inputs(encoder: FrameEncoder, device: torch.device) -> tuple[tuple, tuple]:
    g = torch.Generator().manual_seed(0)
    images = {cam: torch.rand(1, 3, *hw, generator=g).to(device) for cam, hw in VISION_IMAGE_HW.items()}
    proprio = torch.randn(1, VISION_PROPRIO_DIM, generator=g).to(device)
    t, d = encoder.cfg.window, encoder.cfg.d_model
    frames = torch.randn(1, t, d, generator=g).to(device)
    objects = torch.randn(1, t, N_OBJ, d, generator=g).to(device)
    ages = torch.arange(t - 1, -1, -1, dtype=torch.float32).to(device)[None] / encoder.cfg.rate_hz
    valid = torch.ones(1, t, dtype=torch.bool, device=device)
    valid[:, : t // 3] = False                       # padded start: the mask path is traced too
    return (images, proprio), (frames, objects, ages, valid)


def _close(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], name: str, atol: float) -> None:
    for k in a:
        if not torch.allclose(a[k], b[k], atol=atol, rtol=1e-4):
            raise RuntimeError(f"export: traced {name} differs from eager on {k!r}: "
                               f"max |diff| {float((a[k] - b[k]).abs().max()):.3g}")


def export_checkpoint(encoder: FrameEncoder, temporal: TemporalHeads, out_dir: str | Path,
                      temperatures: dict[str, float] | None = None, extra_meta: dict[str, Any] | None = None,
                      atol: float = 1e-4) -> Path:
    """Trace both modules, check them against eager, write the checkpoint directory; returns it."""
    if temporal.cfg != encoder.cfg:
        raise ValueError("export: encoder and temporal heads were built with different configs")
    meta = build_meta(encoder, temperatures, extra_meta)
    out = Path(out_dir)
    device = next(encoder.parameters()).device
    encoder.eval()
    temporal.eval()
    enc_in, tmp_in = example_inputs(encoder, device)
    with torch.no_grad():
        enc_traced = torch.jit.trace(encoder, enc_in, strict=False)
        tmp_traced = torch.jit.trace(temporal, tmp_in, strict=False)
        enc_in2, tmp_in2 = example_inputs(encoder, device)
        enc_in2[1].mul_(2.0)
        tmp_in2[3][:, : encoder.cfg.window // 3] = True
        _close(encoder(*enc_in2), enc_traced(*enc_in2), "frame encoder", atol)
        eager = temporal(*tmp_in2)
        _close(eager, tmp_traced(*tmp_in2), "temporal heads", atol)
    for k, shape in OUTPUT_SHAPES.items():
        if tuple(eager[k].shape[1:]) != shape:
            raise RuntimeError(f"export: {k} has shape {tuple(eager[k].shape[1:])}, contract {shape}")
    out.mkdir(parents=True, exist_ok=True)
    enc_traced.save(str(out / "frame_encoder.pt"))
    tmp_traced.save(str(out / "temporal_heads.pt"))
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out
