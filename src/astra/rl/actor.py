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
        if self.cfg.actor.get("logprob_fp32", False):
            # Gaussian log-density of the denoising step in fp32 (the mean and std still come from
            # the bf16 model): no bf16 rounding of the per-dimension log-probs themselves.
            head = model.action_head
            base = head.get_logprob_norm

            def logprob_fp32(sample, mu, sigma):
                return base(sample.float(), mu.float(), sigma.float())

            head.get_logprob_norm = logprob_fp32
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

    def load_checkpoint(self, *args, **kwargs):
        out = super().load_checkpoint(*args, **kwargs)
        self._release_host_memory("load_checkpoint")
        return out

    def save_checkpoint(self, *args, **kwargs):
        out = super().save_checkpoint(*args, **kwargs)
        self._release_host_memory("save_checkpoint")
        return out

    def _release_host_memory(self, where: str) -> None:
        # Loading and saving stage full copies of the ~17 GiB optimizer state on the host; hand the
        # freed pages back so the next spike does not stack on top of them.
        import ctypes
        import gc

        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass
        with open("/proc/self/status") as f:
            rss = next(int(l.split()[1]) for l in f if l.startswith("VmRSS:"))
        self.log_info(f"astra: after {where}, actor host RSS {rss / 2**20:.1f} GiB")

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

    def run_training(self):
        if self.cfg.actor.get("logprob_check", False):
            return self._logprob_check()
        if self.cfg.actor.get("recompute_old_logprobs", False):
            self._keep_old_logprobs_fp32()
            self._recompute_old_logprobs()
        return super().run_training()

    def _keep_old_logprobs_fp32(self) -> None:
        """Return the old log-probs to the PPO loss in fp32, not cast to bf16 by FSDP.

        For GR00T, train_micro_batch takes the old log-probs from the model's output, which only
        selects them from its prev_logprobs argument; FSDP's mixed precision casts that argument
        to bf16 on the way in, rounding each of the 460 per-dimension values (summed:
        |log ratio| ~0.03-0.1 before any update). This wraps the FSDP module's forward to redo
        the selection from the argument it was given, in fp32. Installed once.
        """
        if getattr(self, "_astra_fp32_prev", False):
            return
        fsdp = self.model
        inner = fsdp.forward

        def forward(*args, **kwargs):
            prev = kwargs.get("prev_logprobs")
            out = inner(*args, **kwargs)
            if prev is not None and isinstance(out, dict) and out.get("prev_logprobs") is not None:
                di = kwargs["forward_inputs"]["denoise_inds"][:, 0].to(prev.device).long()
                sel = prev.float()[torch.arange(prev.shape[0], device=prev.device), di]
                c, d = out["logprobs"].shape[1], out["logprobs"].shape[2]
                out["prev_logprobs"] = sel[:, :c, :d].to(out["logprobs"].device)
            return out

        fsdp.forward = forward
        self._astra_fp32_prev = True

    # ------------------------------------------------------------------ actor.recompute_old_logprobs
    def _recompute_old_logprobs(self) -> None:
        """Replace the rollout worker's log-probs with the actor's own, before any update.

        The rollout worker and the actor run the same weights in bf16 but batch differently (4
        envs vs actor.micro_batch_size), and GR00T's log-probs move with the batch composition:
        summed over the chunk (20 x 23) that put a third of the PPO ratios outside the clip range
        before any update (actor.logprob_check). This recomputes them the way run_training
        will see them: the same shuffle (RLinf seeds it with actor.seed + rank), the same global and
        micro-batch grouping, train mode, the amp context. The forward is deterministic for a given
        batch, so every ratio starts at exactly 1 and later deviations are real policy change.
        One no-grad forward over the rollout per epoch.
        """
        from rlinf.workers.actor import fsdp_actor_worker as W

        if self.cfg.actor.model.rl_head_config.get("joint_logprob", False):
            raise NotImplementedError("actor.recompute_old_logprobs assumes joint_logprob False")
        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)
        rb = self.rollout_batch
        lp = rb["prev_logprobs"]
        n = lp.shape[0] * lp.shape[1]
        g = torch.Generator()
        g.manual_seed(self.cfg.actor.seed + self._rank)
        shuffle_id = torch.randperm(n, generator=g)  # as EmbodiedFSDPActor.run_training
        with torch.no_grad():
            batch = W.process_nested_dict_for_train(rb, shuffle_id)
        flat = lp.reshape(-1, *lp.shape[2:]).float().clone()
        if flat.dim() != 4:
            raise ValueError(f"prev_logprobs {tuple(lp.shape)}: expected (T, E, steps, chunk, dim)")
        before = flat.clone()
        bs = self.cfg.actor.global_batch_size // self._world_size
        mbs = self.cfg.actor.micro_batch_size
        self.model.train()
        pos, sums = 0, []
        for gb in W.split_dict_to_chunk(batch, n // bs):
            for mb in W.split_dict_to_chunk(gb, bs // mbs):
                k = mb["prev_logprobs"].shape[0]
                dev = W.put_tensor_device(mb, self.device)
                # no_grad gives the same log-probs as the training forward (checked), and a grad
                # forward without backward leaves FSDP unsharded: the next weight sync then fails.
                with torch.no_grad(), self.amp_context:
                    out = self.model(forward_inputs=dev["forward_inputs"], compute_logprobs=True,
                                     compute_entropy=False, compute_values=False, use_cache=False,
                                     prev_logprobs=dev["prev_logprobs"])
                new = out["logprobs"].float().cpu()
                idx = shuffle_id[pos:pos + k]
                di = mb["forward_inputs"]["denoise_inds"][:, 0].cpu().long()
                c, d = new.shape[1], new.shape[2]
                sums.append((new - before[idx, di, :c, :d]).reshape(k, -1).sum(1))
                flat[idx, di, :c, :d] = new
                pos += k
                del dev, out
        if pos != n:
            raise RuntimeError(f"recomputed {pos} of {n} samples")
        rb["prev_logprobs"] = flat.reshape(lp.shape)
        lr = torch.cat(sums)
        self.log_info(f"astra: recomputed old log-probs for {n} samples; rollout vs actor log-ratio "
                      f"mean |.| {float(lr.abs().mean()):.3f}, outside clip 0.2 "
                      f"{float(((lr.exp() - 1).abs() > 0.2).float().mean()):.0%}")
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------ actor.logprob_check
    def _logprob_check(self) -> dict:
        """Recompute the rollout's log-probs with the actor's (identical) weights; no update.

        Before the first update the actor's log-prob of each sampled action must equal the rollout
        worker's, so every PPO ratio must be 1. Reports how far they are apart, per action
        dimension and summed over the chunk as the chunk_level PPO ratio uses them, in variants:
        train mode at the training micro-batch (what training did), the same again
        (determinism), eval mode, and micro-batch 1 on the first samples. Writes
        <log_path>/logprob_check.json.
        """
        import json
        import math
        from pathlib import Path

        from rlinf.workers.actor import fsdp_actor_worker as W

        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)
        rb = self.rollout_batch
        n = rb["prev_logprobs"].shape[0] * rb["prev_logprobs"].shape[1]
        with torch.no_grad():
            batch = W.process_nested_dict_for_train(rb, torch.arange(n))

        def take(d, m):
            return {k: (take(v, m) if isinstance(v, dict) else v[:m] if v is not None else None)
                    for k, v in d.items()}

        def run(train_mode: bool, mbs: int, m: int):
            self.model.train(train_mode)
            new, old, ind = [], [], []
            for chunk in W.split_dict_to_chunk(take(batch, m), m // mbs):
                chunk = W.put_tensor_device(chunk, self.device)
                with torch.no_grad(), self.amp_context:
                    out = self.model(forward_inputs=chunk["forward_inputs"], compute_logprobs=True,
                                     compute_entropy=False, compute_values=False, use_cache=False,
                                     prev_logprobs=chunk["prev_logprobs"])
                new.append(out["logprobs"].float().cpu())
                old.append(out["prev_logprobs"].float().cpu())
                ind.append(chunk["forward_inputs"]["denoise_inds"][:, 0].cpu())
            return torch.cat(new), torch.cat(old), torch.cat(ind)

        def stats(new, old, ind=None):
            b = new.shape[0]
            d = (new - old).reshape(b, -1)
            lr = d.sum(1)
            r = lr.exp()
            s = {"samples": b, "elems_per_sample": d.shape[1],
                 "elem_abs_mean": float(d.abs().mean()), "elem_abs_max": float(d.abs().max()),
                 "sample_logratio_abs_mean": float(lr.abs().mean()),
                 "sample_logratio_std": float(lr.std()) if b > 1 else 0.0,
                 "ratio_abs_dev_mean": float((r - 1).abs().mean()),
                 "frac_outside_clip_0.2": float(((r - 1).abs() > 0.2).float().mean()),
                 "approx_kl": float(-lr.mean())}
            if ind is not None:
                per = {}
                for k in sorted(set(ind.tolist())):
                    sel = ind == k
                    lp = float(old.reshape(b, -1)[sel].mean())
                    per[int(k)] = {"samples": int(sel.sum()),
                                   "elem_abs_mean": float(d[sel].abs().mean()),
                                   "sample_logratio_abs_mean": float(lr[sel].abs().mean()),
                                   "frac_outside_clip_0.2": float(((r[sel] - 1).abs() > 0.2).float().mean()),
                                   # mean Gaussian log-density = -0.5 - log(std) - 0.5 log(2 pi)
                                   "implied_noise_std": math.exp(-(lp + 0.5 + 0.5 * math.log(2 * math.pi)))}
                s["per_denoise_index"] = per
            return s

        mbs = int(self.cfg.actor.micro_batch_size)
        m1 = min(n, 32)
        a_new, a_old, a_ind = run(True, mbs, n)
        b_new, _, _ = run(True, mbs, n)
        c_new, _, _ = run(False, mbs, n)
        d_new, d_old, _ = run(True, 1, m1)
        result = {
            "A_train_mode_vs_rollout": stats(a_new, a_old, a_ind),
            "B_repeat_vs_A": stats(b_new, a_new),
            "C_eval_mode_vs_rollout": stats(c_new, a_old),
            "D_microbatch1_vs_rollout": stats(d_new, d_old),
            "D_microbatch1_vs_A": stats(d_new, a_new[:m1]),
            "config": {"micro_batch_size": mbs, "noise_level": float(
                self.cfg.actor.model.rl_head_config.get("noise_level", -1)),
                "precision": str(self.cfg.actor.model.precision)},
        }
        out = Path(self.cfg.runner.logger.log_path) / "logprob_check.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        self.log_info("astra logprob_check: " + json.dumps(result))
        self.model.train()
        return {"logprob_check/ratio_abs_dev_mean": result["A_train_mode_vs_rollout"]["ratio_abs_dev_mean"]}
