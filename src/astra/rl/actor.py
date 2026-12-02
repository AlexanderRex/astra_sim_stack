"""RLinf FSDP actor that offloads only its optimizer state between phases.

RLinf's actor.enable_offload moves both the weights (with gradients) and the optimizer state to
CPU whenever the actor is idle. On one 32 GB GPU with the sim and a 60 GB host neither extreme fits
GR00T N1.7 (3.15B parameters, 1.62B trainable):
  - everything offloaded: the actor holds ~24 GB of host memory, and the weight sync to the rollout
    worker pushes the host past Ray's 95% memory limit;
  - nothing offloaded: the actor keeps ~21 GB on the GPU and the rollout model cannot reload.
With actor.offload_weights False the weights and gradients stay on the GPU (no copy to sync from
host memory) and only the optimizer state, the largest part, goes to CPU. The CUDA cache is
released at the same point, so training activations do not stay reserved during the rollout.

That alone still runs out of GPU memory in the backward pass, so actor.freeze also narrows what is
trained (all of the checkpoint's trainable parameters sit in the action head):
  vl_self_attention: true      the 4 blocks over the backbone features (0.20B)
  dit_blocks_below: N          the lowest N of the 32 DiT blocks (~34M each)
The value head, the encoders, the decoder and the upper DiT blocks stay trainable.

actor.optim.master_weights_fp32 True replaces RLinf's AdamW with astra.rl.optim.MasterAdamW (fp32
master weights and moments on the CPU): with bf16 parameters RLinf's AdamW loses most updates to
rounding. Its state is never moved to the GPU.
"""

from __future__ import annotations

import torch
from rlinf.workers.actor.fsdp_actor_worker import EmbodiedFSDPActor


def freeze_modules(model, freeze) -> tuple[int, int]:
    """Set requires_grad False per the actor.freeze config. Returns (frozen now, trainable left)."""
    head = model.action_head
    frozen = 0
    if freeze.get("vl_self_attention", False):
        for p in head.vl_self_attention.parameters():
            frozen += p.numel() if p.requires_grad else 0
            p.requires_grad = False
    n = int(freeze.get("dit_blocks_below", 0) or 0)
    blocks = head.model.transformer_blocks
    if not 0 <= n <= len(blocks):
        raise ValueError(f"actor.freeze.dit_blocks_below {n} not in [0, {len(blocks)}]")
    for block in list(blocks)[:n]:
        for p in block.parameters():
            frozen += p.numel() if p.requires_grad else 0
            p.requires_grad = False
    return frozen, sum(p.numel() for p in model.parameters() if p.requires_grad)


class AstraFSDPActor(EmbodiedFSDPActor):
    def model_provider_func(self):
        model = super().model_provider_func()
        freeze = self.cfg.actor.get("freeze", None)
        if freeze:
            frozen, left = freeze_modules(model, freeze)
            self.log_info(f"astra: froze {frozen / 1e9:.2f}B parameters, {left / 1e9:.2f}B trainable")
        return model

    def _master_fp32(self) -> bool:
        return bool(self.cfg.actor.optim.get("master_weights_fp32", False))

    def build_optimizer(self, model, enable_critic_warmup: bool = False):
        if not self._master_fp32():
            return super().build_optimizer(model, enable_critic_warmup=enable_critic_warmup)
        if enable_critic_warmup:
            raise ValueError("actor.optim.master_weights_fp32 does not support critic warmup")
        from rlinf.utils.utils import warmup_optimizer_state

        from astra.rl.optim import MasterAdamW

        optim = self.cfg.actor.optim
        betas = (optim.adam_beta1, optim.adam_beta2)
        actor_params, critic_params = [], []
        for name, p in model.named_parameters():
            if p.requires_grad:
                (critic_params if "value_head" in name else actor_params).append(p)
        groups = [{"params": actor_params, "lr": optim.lr, "betas": betas}]
        if critic_params:
            groups.append({"params": critic_params, "lr": optim.value_lr, "betas": betas})
        opt = MasterAdamW(groups, eps=optim.get("adam_eps", 1e-8), weight_decay=optim.get("weight_decay", 1e-2))
        warmup_optimizer_state(opt)  # creates the CPU state (masters, moments) up front, as RLinf does
        n = sum(p.numel() for g in groups for p in g["params"])
        self.log_info(f"astra: MasterAdamW over {n / 1e9:.2f}B parameters, "
                      f"{n * 12 / 2**30:.1f} GiB of fp32 state on the CPU")
        return opt

    def load_optimizer(self, *args, **kwargs) -> None:
        if self._master_fp32():
            self.is_optimizer_offloaded = False  # the state stays on the CPU, where MasterAdamW uses it
            return
        super().load_optimizer(*args, **kwargs)

    def _keep_weights(self) -> bool:
        return not bool(self.cfg.actor.get("offload_weights", True))

    def offload_param_and_grad(self, *args, **kwargs) -> None:
        if self._keep_weights():
            torch.cuda.empty_cache()
            return
        super().offload_param_and_grad(*args, **kwargs)

    def offload_optimizer(self, *args, **kwargs) -> None:
        super().offload_optimizer(*args, **kwargs)
        if self._keep_weights():
            torch.cuda.empty_cache()
