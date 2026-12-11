"""AdamW with fp32 master weights on the CPU for a model trained in bf16.

RLinf trains GR00T with bf16 parameters (actor.model.precision bf16; fp32 does not fit next to the
sim), and torch's AdamW then updates them in bf16. At RL learning rates the update is smaller than
half a bf16 step for almost every weight (|w| ~ 0.02 has a spacing of ~1.2e-4; an Adam step at lr
5e-6 moves it ~5e-6), so it rounds away: after two updates only ~8% of the trainable DiT weights
had changed at all.

MasterAdamW keeps, per trainable parameter, an fp32 master copy and the two moments on the CPU
(12 bytes per parameter of host memory, nothing on the GPU), applies AdamW there with the bf16
gradient promoted to fp32, and copies the result back into the bf16 parameter. Its param_groups
hold the model's own parameters, so RLinf's lr scheduler, gradient clipping, zero_grad and
checkpointing see an ordinary optimizer; the state lives in ``self.state[param]`` with keys step,
master, exp_avg, exp_avg_sq.
"""

from __future__ import annotations

import math

import torch


class MasterAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 1e-2):
        super().__init__(params, {"lr": lr, "betas": tuple(betas), "eps": eps, "weight_decay": weight_decay})

    def load_state_dict(self, state_dict) -> None:
        # torch.optim.Optimizer.load_state_dict casts every floating-point state tensor to the
        # parameter's dtype and device (bf16 on the GPU here), which would round the fp32 masters
        # and stage a copy on the GPU. Keep the state as it was saved: fp32 on the CPU. torch
        # calls the cast through the base class by name, so swap it for the duration of the load.
        base = torch.optim.Optimizer
        orig = base.__dict__["_process_value_according_to_param_policy"]

        def keep_fp32_cpu(param, value, param_id, param_groups, key=None):
            if key in ("step", "master", "exp_avg", "exp_avg_sq"):
                return value.to("cpu", torch.float32)
            return orig.__func__(param, value, param_id, param_groups, key)

        base._process_value_according_to_param_policy = staticmethod(keep_fp32_cpu)
        try:
            super().load_state_dict(state_dict)
        finally:
            base._process_value_according_to_param_policy = orig

    def _init_state(self, p: torch.Tensor) -> dict:
        st = self.state[p]
        if not st:
            master = p.detach().to("cpu", torch.float32, copy=True)
            st["step"] = torch.zeros((), dtype=torch.float32)
            st["master"] = master
            st["exp_avg"] = torch.zeros_like(master)
            st["exp_avg_sq"] = torch.zeros_like(master)
        elif st["master"].dtype != torch.float32 or st["master"].device.type != "cpu":
            # Loading a checkpoint through FSDP's optimizer state dict casts the state to the
            # parameter's dtype and device; bring it back to fp32 on the CPU.
            for k in ("step", "master", "exp_avg", "exp_avg_sq"):
                st[k] = st[k].detach().to("cpu", torch.float32)
        return st

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (b1, b2) = float(group["lr"]), group["betas"]
            if lr == 0.0:
                continue
            eps, wd = float(group["eps"]), float(group["weight_decay"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self._init_state(p)
                st["step"] += 1
                t = float(st["step"])
                g = p.grad.detach().to("cpu", torch.float32)
                master, m1, m2 = st["master"], st["exp_avg"], st["exp_avg_sq"]
                if wd:
                    master.mul_(1.0 - lr * wd)
                m1.lerp_(g, 1.0 - b1)
                m2.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                denom = (m2.sqrt() / math.sqrt(1.0 - b2 ** t)).add_(eps)
                master.addcdiv_(m1, denom, value=-lr / (1.0 - b1 ** t))
                p.copy_(master.to(p.device, p.dtype, non_blocking=True))
        return loss


def _self_test() -> None:
    """MasterAdamW on fp32 params matches torch.optim.AdamW; on bf16 params it keeps small updates."""
    torch.manual_seed(0)
    w0 = torch.randn(64, 32)
    grads = [torch.randn(64, 32) for _ in range(5)]
    ref = torch.nn.Parameter(w0.clone())
    mine = torch.nn.Parameter(w0.clone())
    o_ref = torch.optim.AdamW([ref], lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    o_mine = MasterAdamW([mine], lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    for g in grads:
        ref.grad, mine.grad = g.clone(), g.clone()
        o_ref.step()
        o_mine.step()
    err = float((ref - mine).abs().max())
    assert err < 1e-6, err

    lo = torch.nn.Parameter((torch.randn(1000) * 0.02).to(torch.bfloat16))
    start = lo.detach().clone()
    o_lo = MasterAdamW([lo], lr=5e-6, betas=(0.9, 0.95))
    plain = torch.nn.Parameter(start.clone())
    o_plain = torch.optim.AdamW([plain], lr=5e-6, betas=(0.9, 0.95))
    for _ in range(50):
        g = torch.ones(1000, dtype=torch.bfloat16)
        lo.grad, plain.grad = g.clone(), g.clone()
        o_lo.step()
        o_plain.step()
    moved_master = float((lo.float() != start.float()).float().mean())
    moved_plain = float((plain.float() != start.float()).float().mean())
    drift = float((o_lo.state[lo]["master"] - start.float()).mean())
    assert abs(drift + 50 * 5e-6) < 2e-5, drift   # 50 steps of ~lr each, kept in the master
    assert moved_master > moved_plain, (moved_master, moved_plain)
    print(f"MasterAdamW self-test passed: fp32 max |diff| vs AdamW {err:.1e}; bf16 weights moved after 50 "
          f"steps at lr 5e-6: {moved_master:.0%} (torch AdamW in bf16: {moved_plain:.0%})")


if __name__ == "__main__":
    _self_test()
