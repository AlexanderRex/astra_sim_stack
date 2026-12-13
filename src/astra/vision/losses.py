"""Training losses of the vision event classifier: one term per head, masked where labels are missing.

Labels use the keys and layouts that ``scripts/build_vision_labels.py`` writes, as tensors shaped
(B, T, ...) for a batch of windows; outputs come from ``TemporalHeads.forward_dense``. ``valid``
(B, T) marks real frames (windows are front-padded at the start of an episode). A label key that is
missing skips its head; ``xyz_mask`` / ``visible_mask`` mask single objects.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

DEFAULT_WEIGHTS: dict[str, float] = {
    "stage": 1.0, "phase": 0.5, "progress": 0.5, "outcome": 1.0, "lid_angle": 1.0, "lid_shut": 0.5,
    "object_state": 1.0, "xyz": 1.0, "visible": 0.2, "grasped": 1.0, "contact": 0.5, "wipe_step": 1.0,
}


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(x.dtype)
    while m.dim() < x.dim():
        m = m.unsqueeze(-1)
    m = m.expand_as(x)
    return (x * m).sum() / m.sum().clamp(min=1.0)


def vision_losses(
    out: dict[str, torch.Tensor], labels: dict[str, torch.Tensor], valid: torch.Tensor,
    weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Weighted sum of the head losses and each term (unweighted, detached) for logging."""
    w = dict(DEFAULT_WEIGHTS, **(weights or {}))
    v = valid.bool()
    v_aux = v & labels["aux_valid"].bool() if "aux_valid" in labels else v
    has_aux = bool(v_aux.any())
    terms: dict[str, torch.Tensor] = {}

    def ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1).long(), reduction="none")
        return _masked_mean(loss.reshape(target.shape), mask)

    def bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return _masked_mean(F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none"), mask)

    if "stage" in labels:
        terms["stage"] = ce(out["stage_logits"], labels["stage"], v)
    if "phase" in labels:
        terms["phase"] = ce(out["phase_logits"], labels["phase"], v)
    if "progress" in labels:
        terms["progress"] = _masked_mean((out["progress"] - labels["progress"].float()).abs(), v)
    if "outcome_ok" in labels and has_aux:
        terms["outcome"] = bce(out["outcome_logits"], labels["outcome_ok"], v_aux)
    if "lid_angle" in labels and has_aux:
        log_var = out["lid_log_var"]
        nll = 0.5 * (log_var + (out["lid_angle"] - labels["lid_angle"].float()) ** 2 / log_var.exp())
        terms["lid_angle"] = _masked_mean(nll, v_aux)
    if "lid_shut" in labels and has_aux:
        terms["lid_shut"] = bce(out["lid_shut_logit"], labels["lid_shut"], v_aux)
    if "object_state" in labels and has_aux:
        terms["object_state"] = ce(out["object_state_logits"], labels["object_state"], v_aux[..., None].expand(
            labels["object_state"].shape))
    if "object_xyz" in labels and has_aux:
        m = v_aux[..., None] & labels.get("xyz_mask", torch.ones_like(labels["object_xyz"][..., 0], dtype=torch.bool)).bool()
        if m.any():
            terms["xyz"] = _masked_mean((out["object_xyz"] - labels["object_xyz"].float()).abs().sum(-1), m)
    if "visible" in labels and has_aux:
        m = v_aux[..., None] & labels.get("visible_mask", torch.ones_like(labels["visible"], dtype=torch.bool)).bool()
        if m.any():
            terms["visible"] = bce(out["visible_logits"], labels["visible"], m)
    if "grasped" in labels and has_aux:
        terms["grasped"] = ce(out["grasped_logits"], labels["grasped"], v_aux[..., None].expand(labels["grasped"].shape))
    if "contact" in labels and has_aux:
        terms["contact"] = bce(out["contact_logits"], labels["contact"], v_aux)
    if "wipe_step" in labels:
        terms["wipe_step"] = ce(out["wipe_step_logits"], labels["wipe_step"], v)

    if not terms:
        raise ValueError("vision_losses: no known label keys")
    total = sum(w[k] * t for k, t in terms.items())
    return total, {k: t.detach() for k, t in terms.items()}
