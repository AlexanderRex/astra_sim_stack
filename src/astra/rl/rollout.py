"""RLinf rollout worker that caches GR00T's camera inputs without their duplicated half.

Qwen3-VL (GR00T N1.7's backbone) packs every 16x16 image patch over two time steps, and for a single
frame its image processor fills the second step with a copy of the first. The cached pixel_values
are ~94% of a rollout batch (3 cameras x 256 patches x 1536 bf16 values = 2.25 MiB per sample, 2.1
GiB at 48 episodes per update), and the env worker, the transfer and the actor each hold copies of
that batch at once. With rollout.dedup_temporal_patches the worker caches only the first time step,
as forward_inputs["pixel_values_t0"], and astra.rl.actor rebuilds pixel_values right before the
model reads them. The rebuilt tensor is bit-identical, so training is unchanged and every copy is
half the size. Evaluation caches no inputs and is unaffected.
"""

from __future__ import annotations

import torch
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


PATCH_LAYOUT = (3, 2, 16 * 16)  # one row of pixel_values: channels, temporal steps, pixels per patch
DEDUP_KEY = "pixel_values_t0"


def drop_temporal_copy(pixel_values: torch.Tensor) -> torch.Tensor:
    """[..., 1536] -> [..., 768], the first temporal step of every patch. Raises if the second differs."""
    c, t, n = PATCH_LAYOUT
    if pixel_values.shape[-1] != c * t * n:
        raise ValueError(f"pixel_values rows hold {pixel_values.shape[-1]} values, expected {c * t * n}")
    patches = pixel_values.unflatten(-1, PATCH_LAYOUT)
    first = patches[..., :1, :]
    if not torch.equal(first.expand_as(patches), patches):
        raise RuntimeError("pixel_values: the second temporal step is not a copy of the first; "
                           "set rollout.dedup_temporal_patches False")
    return first.flatten(-3)


def restore_temporal_copy(first: torch.Tensor) -> torch.Tensor:
    """The inverse of drop_temporal_copy: [..., 768] -> [..., 1536]."""
    c, t, n = PATCH_LAYOUT
    return first.unflatten(-1, (c, 1, n)).expand(*first.shape[:-1], c, t, n).flatten(-3)


class AstraRolloutWorker(MultiStepRolloutWorker):
    def _build_rollout_result(self, actions, result, *, final_obs=None):
        inputs = result.get("forward_inputs")
        if self.cfg.rollout.get("dedup_temporal_patches", False) and inputs and "pixel_values" in inputs:
            inputs = dict(inputs)
            inputs[DEDUP_KEY] = drop_temporal_copy(inputs.pop("pixel_values"))
            result = {**result, "forward_inputs": inputs}
        return super()._build_rollout_result(actions, result, final_obs=final_obs)
