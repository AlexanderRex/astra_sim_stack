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

actor.optim.adaptive_lr (enabled: true) sets the actor's learning rate from the measured policy
change after every update (KL-adaptive PPO): an exponential moving average of actor/approx_kl over
about ``window`` updates; above target_kl * high the rate is divided by ``factor``, below
target_kl * low it is multiplied by it, within [min_lr, max_lr], after ``warmup_updates`` updates.
Only the actor group changes (the critic keeps value_lr). The rate is written into the LR
scheduler's base_lrs (RLinf's constant schedule resets the optimizer's lr from them every step) and,
with the average, into adaptive_lr.json beside each checkpoint, so a resume continues from it.
actor/kl_ema and actor/lr_next are added to the update's metrics.

The rollout batch (mostly the cached pixel_values, ~2.3 GiB at 48 episodes per update, half that
with rollout.dedup_temporal_patches, see astra.rl.rollout) is received with as few copies alive as
RLinf's steps allow and dropped after training. RLinf keeps it until the next update's batch
replaces it and holds the received trajectories, their concatenation and its reshaped copy at once,
which ran the 60 GB host out of memory on the second update at 48 episodes.
"""

from __future__ import annotations

import gc
import json
import math
import os

import torch
from rlinf.data.embodied_io_struct import convert_trajectories_to_batch
from rlinf.scheduler import Worker
from rlinf.utils.metric_utils import compute_split_num
from rlinf.utils.utils import clear_memory
from rlinf.workers.actor.fsdp_actor_worker import EmbodiedFSDPActor

from astra.rl.rollout import DEDUP_KEY, restore_temporal_copy


ADAPTIVE_LR_FILE = "adaptive_lr.json"


def adaptive_lr_step(state: dict, kl: float, lr: float, cfg) -> tuple[dict, float]:
    """One KL-adaptive update. state: {"kl_ema": float | None, "n": int}. Returns (state, new lr).

    A non-finite kl leaves both unchanged. The first ``warmup_updates`` updates only build the average.
    """
    if kl is None or not math.isfinite(kl):
        return state, lr
    alpha = 2.0 / (float(cfg.get("window", 5)) + 1.0)
    ema = kl if state.get("kl_ema") is None else (1.0 - alpha) * state["kl_ema"] + alpha * kl
    n = int(state.get("n", 0)) + 1
    target = float(cfg.get("target_kl", 0.01))
    factor = float(cfg.get("factor", 1.5))
    if n > int(cfg.get("warmup_updates", 3)):
        if ema > target * float(cfg.get("high", 2.0)):
            lr = lr / factor
        elif ema < target * float(cfg.get("low", 0.5)):
            lr = lr * factor
    lr = min(max(lr, float(cfg.get("min_lr", 5e-7))), float(cfg.get("max_lr", 6e-6)))
    return {"kl_ema": ema, "n": n}, lr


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


def _flat_tensors(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat_tensors(v, f"{prefix}{k}."))
        elif torch.is_tensor(v):
            out[prefix + k] = v
    return out


def restore_pixel_values(model) -> None:
    """Rebuild pixel_values from the rollout worker's deduplicated cache (astra.rl.rollout) before
    every forward over cached rollout inputs: training, the old log-prob recompute, the check."""
    base = model.default_forward

    def default_forward(forward_inputs, **kwargs):
        if DEDUP_KEY in forward_inputs:
            forward_inputs = dict(forward_inputs)
            forward_inputs["pixel_values"] = restore_temporal_copy(forward_inputs.pop(DEDUP_KEY))
        return base(forward_inputs, **kwargs)

    model.default_forward = default_forward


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
        restore_pixel_values(model)
        return model

    def _master_fp32(self) -> bool:
        return bool(self.cfg.actor.optim.get("master_weights_fp32", False))

    def build_optimizer(self, model, enable_critic_warmup: bool = False):
        if not self._master_fp32():
            return super().build_optimizer(model, enable_critic_warmup=enable_critic_warmup)
        from rlinf.utils.utils import warmup_optimizer_state

        from astra.rl.optim import MasterAdamW

        optim = self.cfg.actor.optim
        betas = (optim.adam_beta1, optim.adam_beta2)
        actor_params, critic_params = [], []
        for name, p in model.named_parameters():
            if p.requires_grad:
                (critic_params if "value_head" in name else actor_params).append(p)
        actor_lr = 0.0 if enable_critic_warmup else optim.lr
        groups = [{"params": actor_params, "lr": actor_lr, "betas": betas}]
        if critic_params:
            groups.append({"params": critic_params, "lr": optim.value_lr, "betas": betas})
        opt = MasterAdamW(groups, eps=optim.get("adam_eps", 1e-8), weight_decay=optim.get("weight_decay", 1e-2))
        warmup_optimizer_state(opt)  # creates the CPU state (masters, moments) up front, as RLinf does
        n = sum(p.numel() for g in groups for p in g["params"])
        self.log_info(f"astra: MasterAdamW over {n / 1e9:.2f}B parameters, "
                      f"{n * 12 / 2**30:.1f} GiB of fp32 state on the CPU"
                      + (" (critic warmup)" if enable_critic_warmup else ""))
        return opt

    def load_optimizer(self, *args, **kwargs) -> None:
        if self._master_fp32():
            self.is_optimizer_offloaded = False  # the state stays on the CPU, where MasterAdamW uses it
            return
        super().load_optimizer(*args, **kwargs)

    def load_checkpoint(self, *args, **kwargs):
        out = super().load_checkpoint(*args, **kwargs)
        self._load_adaptive_state(args[0] if args else kwargs.get("load_path"))
        self._release_host_memory("load_checkpoint")
        return out

    def save_checkpoint(self, save_path: str, step: int = 0):
        # RLinf stages the resumable (DCP) state on the host and, while that copy is still alive,
        # stages the full weights again for model_state_dict/full_weights.pt: two host copies of the
        # 6.3 GB model at once, which ran the host out of memory. Write full_weights.pt here instead,
        # after the DCP copy is freed.
        from omegaconf import open_dict

        self._release_host_memory("before save_checkpoint")
        fsdp_cfg = self._cfg.fsdp_config
        full = bool(fsdp_cfg.get("save_full_model_weights", True))
        with open_dict(fsdp_cfg):
            fsdp_cfg.save_full_model_weights = False
        try:
            out = super().save_checkpoint(save_path, step)
        finally:
            with open_dict(fsdp_cfg):
                fsdp_cfg.save_full_model_weights = full
        self._save_adaptive_state(save_path)
        self._release_host_memory("save_checkpoint (resumable state)")
        if full:
            self._save_full_weights(save_path)
            self._release_host_memory("save_checkpoint (full weights)")
        return out

    def _save_full_weights(self, save_path: str) -> None:
        """model_state_dict/full_weights.pt, as RLinf's FSDPStrategyBase.save_checkpoint writes it."""
        import os

        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
        state = get_model_state_dict(model=self.model, options=opts)
        if torch.distributed.get_rank() == 0:
            path = os.path.join(save_path, "model_state_dict")
            os.makedirs(path, exist_ok=True)
            torch.save(state, os.path.join(path, "full_weights.pt"))
        del state
        torch.distributed.barrier()

    def _release_host_memory(self, where: str) -> None:
        # Loading and saving stage full copies of the ~17 GiB optimizer state on the host; hand the
        # freed pages back so the next spike does not stack on top of them.
        import ctypes
        import gc

        def rss_gib() -> float:
            with open("/proc/self/status") as f:
                return next(int(l.split()[1]) for l in f if l.startswith("VmRSS:")) / 2**20

        before = rss_gib()
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass
        self.log_info(f"astra: after {where}, actor host RSS {rss_gib():.1f} GiB (was {before:.1f})")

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

    def _critic_warmup_updates(self) -> int:
        return max(0, int(self.cfg.actor.optim.get("astra_critic_warmup_updates", 0) or 0))

    def _apply_critic_warmup_lr(self) -> bool:
        """Hold actor LR at 0 during the first astra_critic_warmup_updates so the critic stabilizes
        before moving the actor (works cleanly with MasterAdamW without rebuilding optimizer state)."""
        warmup = self._critic_warmup_updates()
        if warmup <= 0:
            return False
        step = int(getattr(self, "_astra_update_step", 0))
        if step < warmup:
            if not getattr(self, "_astra_warmup_active", False):
                self._astra_saved_actor_lr = float(self.lr_scheduler.base_lrs[0])
                self._astra_warmup_active = True
                self.log_info(f"astra: critic warmup active ({step + 1}/{warmup}); actor lr=0.0")
            self._set_actor_lr(0.0)
            return True
        if getattr(self, "_astra_warmup_active", False):
            lr = float(getattr(self, "_astra_saved_actor_lr", self.cfg.actor.optim.lr))
            self._set_actor_lr(lr)
            self._astra_warmup_active = False
            self.log_info(f"astra: critic warmup complete after {warmup} updates; actor lr restored to {lr:.3g}")
        return False

    def run_training(self):
        if self.cfg.actor.get("logprob_check", False):
            return self._logprob_check()
        if self.cfg.actor.get("recompute_old_logprobs", False):
            self._keep_old_logprobs_fp32()
            self._recompute_old_logprobs()
        self._drift_reference()
        warming = self._apply_critic_warmup_lr()
        out = super().run_training()
        self._astra_update_step = int(getattr(self, "_astra_update_step", 0)) + 1
        if warming:
            # Restore saved LR right after the last warmup update so checkpoints record real LR
            self._apply_critic_warmup_lr()
        else:
            self._adapt_lr(out)
        self._log_drift(out)
        self.rollout_batch = None  # nothing reads it after training
        self._release_host_memory("run_training")
        return out

    # ------------------------------------------------------------------ actor.drift_probe
    # How far each update moves the policy, in the action's own units: the deterministic action
    # (eval sampler; x_T = 0 with rl_head_config.zero_initial_noise, else a fixed seed) on fixed
    # stage-3 observations (data/rl/diag/c25k/probe/stage3_obs.npz), before the first update and
    # after every update. Metrics, averaged over observations and the executed steps:
    #   actor/drift_eef_mm, actor/drift_eef_total_mm   right EEF target change since the previous
    #                                                  update / since the start (mm)
    #   actor/drift_base_mm      change of the base displacement over the chunk (mm)
    #   actor/drift_grip         mean |change| of the right gripper command (0-1)
    # KL values do not carry over between samplers (ANALYSIS.md section 10); these do. A failure
    # disables the probe with a log line, never the training.
    def _drift_cfg(self):
        cfg = self.cfg.actor.get("drift_probe", None)
        return cfg if cfg is not None and cfg.get("obs_path") and not getattr(self, "_drift_failed", False) else None

    def _probe_actions(self):
        import numpy as np

        from astra.rl.rlinf_env import pack_state

        cfg = self._drift_cfg()
        if getattr(self, "_drift_obs", None) is None:
            d = np.load(cfg.obs_path)
            self._drift_obs = {k: d[k] for k in ("head", "wrists", "state")}
        o = self._drift_obs
        n, bs = len(o["state"]), int(cfg.get("batch", 4))
        prompt = str(cfg.get("prompt", "Pack the old part into the box"))
        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)
        module = getattr(self.model, "module", self.model)
        was_training = module.training
        module.eval()
        out = []
        try:
            with torch.no_grad():
                for i in range(0, n, bs):
                    j = min(n, i + bs)
                    env_obs = {"main_images": torch.from_numpy(o["head"][i:j]),
                               "extra_view_images": torch.from_numpy(o["wrists"][i:j]),
                               "states": pack_state(torch.from_numpy(o["state"][i:j])),
                               "task_descriptions": [prompt] * (j - i)}
                    torch.manual_seed(int(cfg.get("seed", 0)) + i)
                    a, _ = module.predict_action_batch(env_obs, mode="eval")
                    a = a.detach().float().cpu().numpy() if hasattr(a, "detach") else np.asarray(a, np.float32)
                    out.append(a)
        finally:
            module.train(was_training)
            torch.cuda.empty_cache()
        return np.concatenate(out)

    def _drift_reference(self) -> None:
        # The starting policy's actions are saved in the run directory (drift_reference.npy), so a
        # resumed run keeps measuring drift_eef_total_mm from the start, not from the resume point.
        import numpy as np

        if self._drift_cfg() is None or getattr(self, "_drift_ref", None) is not None:
            return
        try:
            cur = self._probe_actions()
            path = os.path.join(str(self.cfg.runner.logger.log_path), "drift_reference.npy")
            if os.path.exists(path):
                ref = np.load(path)
                if ref.shape != cur.shape:
                    raise ValueError(f"{path} holds actions {ref.shape}, the probe gives {cur.shape}")
                source = f"loaded from {path}"
            else:
                ref = cur
                if torch.distributed.get_rank() == 0:
                    np.save(path, ref)
                source = f"this policy, saved to {path}"
            self._drift_ref, self._drift_prev = ref, cur
            self.log_info(f"astra: drift probe on {len(cur)} observations, actions {cur.shape}; reference {source}")
        except Exception as exc:  # noqa: BLE001 - diagnostics must not stop training
            self._drift_failed = True
            self.log_info(f"astra: drift probe disabled: {exc!r}")

    def _log_drift(self, metrics) -> None:
        import numpy as np

        if self._drift_cfg() is None or getattr(self, "_drift_ref", None) is None or not isinstance(metrics, dict):
            return
        try:
            a = self._probe_actions()
        except Exception as exc:  # noqa: BLE001
            self._drift_failed = True
            self.log_info(f"astra: drift probe disabled: {exc!r}")
            return
        prev, ref = self._drift_prev, self._drift_ref
        dt = 1.0 / 50.0

        def eef_mm(x, y):
            return float(1000.0 * np.linalg.norm(x[..., 9:12] - y[..., 9:12], axis=-1).mean())

        metrics["actor/drift_eef_mm"] = eef_mm(a, prev)
        metrics["actor/drift_eef_total_mm"] = eef_mm(a, ref)
        metrics["actor/drift_base_mm"] = float(1000.0 * dt * np.linalg.norm(
            (a[..., 20:22] - prev[..., 20:22]).sum(axis=1), axis=-1).mean())
        metrics["actor/drift_grip"] = float(np.abs(a[..., 19] - prev[..., 19]).mean())
        self._drift_prev = a
        self.log_info("astra: drift " + ", ".join(f"{k.split('/')[-1]} {metrics[k]:.2f}" for k in
                                                  ("actor/drift_eef_mm", "actor/drift_eef_total_mm",
                                                   "actor/drift_base_mm", "actor/drift_grip")))

    @Worker.timer("actor/recv_traj")
    async def recv_rollout_trajectories(self, input_channel) -> None:
        # RLinf's steps, with each copy freed as soon as the next one exists (see the module docstring).
        self.rollout_batch = None
        clear_memory(sync=False)
        send_num = self._component_placement.get_world_size("env") * self.stage_num
        split_num = compute_split_num(send_num, self._component_placement.get_world_size("actor"))
        recv_list = []
        for _ in range(split_num):
            recv_list.append(await input_channel.get(async_op=True).async_wait())
        batch = convert_trajectories_to_batch(recv_list)
        del recv_list
        gc.collect()
        self.rollout_batch = self._process_received_rollout_batch(batch)
        del batch
        if not getattr(self, "_astra_batch_logged", False):
            self._astra_batch_logged = True
            sizes = {k: v.nbytes for k, v in _flat_tensors(self.rollout_batch).items()}
            top = ", ".join(f"{k} {b / 2**30:.2f}" for k, b in sorted(sizes.items(), key=lambda kv: -kv[1])[:3])
            self.log_info(f"astra: rollout batch {sum(sizes.values()) / 2**30:.2f} GiB ({top})")
        self._release_host_memory("recv_rollout_trajectories")

    # ------------------------------------------------------------------ adaptive learning rate
    def _adaptive_cfg(self):
        cfg = self.cfg.actor.optim.get("adaptive_lr", None)
        return cfg if cfg is not None and cfg.get("enabled", False) else None

    def _set_actor_lr(self, lr: float) -> None:
        self.lr_scheduler.base_lrs[0] = lr
        group = self.optimizer.param_groups[0]
        group["lr"] = lr
        if "initial_lr" in group:
            group["initial_lr"] = lr

    def _adapt_lr(self, metrics) -> None:
        cfg = self._adaptive_cfg()
        if cfg is None or not isinstance(metrics, dict):
            return
        kl = metrics.get("actor/approx_kl")
        kl = float(kl) if kl is not None else None
        state = getattr(self, "_adaptive_state", None) or {"kl_ema": None, "n": 0}
        lr = float(self.lr_scheduler.base_lrs[0])
        state, new_lr = adaptive_lr_step(state, kl, lr, cfg)
        self._adaptive_state = state
        if new_lr != lr:
            self._set_actor_lr(new_lr)
            self.log_info(f"astra: adaptive lr {lr:.3g} -> {new_lr:.3g} (approx_kl {kl:.4f}, ema {state['kl_ema']:.4f})")
        if state["kl_ema"] is not None:
            metrics["actor/kl_ema"] = state["kl_ema"]
        metrics["actor/lr_next"] = new_lr

    def _save_adaptive_state(self, save_path: str) -> None:
        if (self._adaptive_cfg() is None and self._critic_warmup_updates() <= 0) or torch.distributed.get_rank() != 0:
            return
        state = dict(getattr(self, "_adaptive_state", None) or {"kl_ema": None, "n": 0})
        lr = (
            float(getattr(self, "_astra_saved_actor_lr", self.cfg.actor.optim.lr))
            if getattr(self, "_astra_warmup_active", False)
            else float(self.lr_scheduler.base_lrs[0])
        )
        state["lr"] = lr
        state["update_step"] = int(getattr(self, "_astra_update_step", 0))
        with open(os.path.join(save_path, ADAPTIVE_LR_FILE), "w") as f:
            json.dump(state, f)

    def _load_adaptive_state(self, load_path) -> None:
        if (self._adaptive_cfg() is None and self._critic_warmup_updates() <= 0) or not isinstance(load_path, str):
            return
        path = os.path.join(load_path, ADAPTIVE_LR_FILE)
        if not os.path.isfile(path):
            return
        with open(path) as f:
            state = json.load(f)
        if "update_step" in state:
            self._astra_update_step = int(state["update_step"])
        if self._adaptive_cfg() is not None:
            self._adaptive_state = {"kl_ema": state.get("kl_ema"), "n": int(state.get("n", 0))}
            if state.get("lr") and float(state["lr"]) > 0.0:
                self._set_actor_lr(float(state["lr"]))
            self.log_info(
                f"astra: adaptive lr resumed at {self.lr_scheduler.base_lrs[0]:.3g} "
                f"(update_step={getattr(self, '_astra_update_step', 0)}) from {path}"
            )
        else:
            self.log_info(f"astra: resumed update_step={getattr(self, '_astra_update_step', 0)} from {path}")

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
