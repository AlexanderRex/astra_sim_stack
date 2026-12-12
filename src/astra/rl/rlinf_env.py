"""RLinf integration: the stage environment, GR00T observation/action converters, registration.

RLinf loads this module in every worker when RLINF_EXT_MODULE=astra.rl.rlinf_env and calls register().

Data path, kept identical to evaluation:

    Isaac subprocess (astra.rl.stage_env.StageTaskEnv): env obs {"policy": ...}, 19-D env actions
        ^ step(19-D)                         | obs
    AstraStageEnv (env worker, this module): per env, Astra's ObservationAdapter -> Gr00tView
        (the images and the 52-D state GR00T gets at eval), SafetyFilter + ActionCodec on each
        23-D model action -> 19-D env action
        ^ (B, chunk, 23)                     | main_images, extra_view_images, states, task_descriptions
    GR00T N1.7 in RLinf (rollout / actor workers): convert_obs ("astra") -> processor -> model ->
        decode -> convert_action ("astra")

RLinf rounds ``states`` through bfloat16 before the processor (rlinf .. gr00t_action_model
_prepare_rollout_observation). Our state holds world-frame positions near 1 m, where bf16 steps are
about 4-8 mm, which evaluation does not have. So ``states`` carries the state as [hi, lo] with
hi = bf16(state) and lo = state - hi: hi survives the round trip exactly, lo loses only bits below
2^-16 of the value, and convert_obs adds them back.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

TASK_ID = "Astra-ChamberService-Stage-v0"
CONVERTER = "astra"
VIDEO_KEYS = ("head", "left_wrist", "right_wrist")  # checkpoint modality "video" order
LANGUAGE_KEY = "annotation.human.task_description"
ACTION_GROUPS = ("left_eef", "right_eef", "gripper", "base_vel")  # checkpoint modality "action" order


# ----------------------------------------------------------------------------- state packing
def pack_state(state):
    """(B, D) float32 tensor -> (B, 2D) [hi, lo] that survives RLinf's bf16 round trip."""
    import torch

    s = state.to(torch.float32)
    hi = s.to(torch.bfloat16).to(torch.float32)
    return torch.cat([hi, s - hi], dim=-1)


def split_packed_state(packed):
    """[hi, lo], [hi, lo, time], or [hi, lo, privileged]: (the [hi, lo] part, tail or None).
    The tail is either 1 value (elapsed episode fraction, non-privileged, for eval) or
    PRIVILEGED_DIM values (for a training-only critic in astra.rl.residual); GR00T never sees it."""
    from astra.rl.stage_env import PRIVILEGED_DIM
    from astra.types import STATE_DIM

    base = 2 * STATE_DIM
    if packed.shape[-1] in (base + 1, base + PRIVILEGED_DIM):
        return packed[..., :base], packed[..., base:]
    return packed, None


def unpack_state(packed) -> np.ndarray:
    a = packed.detach().cpu().float().numpy() if hasattr(packed, "detach") else np.asarray(packed, np.float32)
    a, _priv = split_packed_state(a)
    d = a.shape[-1] // 2
    return (a[..., :d].astype(np.float64) + a[..., d:].astype(np.float64)).astype(np.float32)


# ----------------------------------------------------------------------------- converters
def state_slices() -> dict[str, slice]:
    """Every state group the adapter builds. The GR00T processor reads only the checkpoint's own keys
    (checkpoint-30000: the first five; checkpoint-25000 adds the base-frame EEF poses its relative
    actions are decoded against)."""
    from astra.types import (
        STATE_GRIPPER,
        STATE_LEFT_ARM_Q,
        STATE_LEFT_EEF_BASE,
        STATE_LEFT_EEF_WORLD,
        STATE_RIGHT_ARM_Q,
        STATE_RIGHT_EEF_BASE,
        STATE_RIGHT_EEF_WORLD,
    )

    return {"left_arm_q": STATE_LEFT_ARM_Q, "right_arm_q": STATE_RIGHT_ARM_Q, "gripper": STATE_GRIPPER,
            "left_eef_world": STATE_LEFT_EEF_WORLD, "right_eef_world": STATE_RIGHT_EEF_WORLD,
            "left_eef_base": STATE_LEFT_EEF_BASE, "right_eef_base": STATE_RIGHT_EEF_BASE}


def convert_obs(env_obs: dict[str, Any]) -> dict[str, Any]:
    """RLinf env obs -> GR00T observation, the same arrays Gr00tViewBuilder builds at eval."""
    def np_u8(x):
        return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

    main = np_u8(env_obs["main_images"])            # (B, H, W, 3)
    extra = np_u8(env_obs["extra_view_images"])     # (B, 2, h, w, 3)
    state = unpack_state(env_obs["states"])         # (B, 52)
    out = {f"video.{VIDEO_KEYS[0]}": np.ascontiguousarray(main[:, None], dtype=np.uint8)}
    for i, key in enumerate(VIDEO_KEYS[1:]):
        out[f"video.{key}"] = np.ascontiguousarray(extra[:, i, None], dtype=np.uint8)
    for key, sl in state_slices().items():
        out[f"state.{key}"] = np.ascontiguousarray(state[:, None, sl], dtype=np.float32)
    out[LANGUAGE_KEY] = list(env_obs["task_descriptions"])
    return out


def convert_action(action_chunk: dict[str, Any], chunk_size: int = 1) -> np.ndarray:
    """Decoded GR00T groups (B, T, d) -> (B, chunk_size, 23) model actions in Astra's layout,
    grippers clipped to [0, 1] as Gr00tPolicyBackend.predict does."""
    from astra.policies.groot_policy import GROUP_SLICES
    from astra.types import MODEL_ACTION_DIM, MODEL_GRIPPER

    parts = {}
    for name in ACTION_GROUPS:
        v = action_chunk.get(name, action_chunk.get(f"action.{name}"))
        if v is None:
            raise KeyError(f"GR00T output has no {name}; keys {sorted(action_chunk)}")
        v = v.detach().float().cpu().numpy() if hasattr(v, "detach") else np.asarray(v, np.float32)
        parts[name] = v[:, :chunk_size]
    b, t = parts[ACTION_GROUPS[0]].shape[:2]
    out = np.zeros((b, t, MODEL_ACTION_DIM), np.float32)
    for name, v in parts.items():
        out[:, :, GROUP_SLICES[name]] = v
    out[..., MODEL_GRIPPER] = np.clip(out[..., MODEL_GRIPPER], 0.0, 1.0)
    return out


# ----------------------------------------------------------------------------- environment
def _stage_cfg(env_cfg: Any):
    from astra.rl.stage_env import StageEnvConfig

    raw = dict(env_cfg.get("astra", {}) or {})
    return StageEnvConfig(**{k: (list(v) if k == "fractions" else v) for k, v in raw.items()})


def _make_astra_stage_env_class():
    import torch
    from rlinf.envs.isaaclab.isaaclab_env import IsaaclabBaseEnv

    class AstraStageEnv(IsaaclabBaseEnv):
        """One task stage, with Astra's eval-time observation and action processing per env."""

        def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
            self.stage_cfg = _stage_cfg(cfg)
            self._astra = None
            self._last_raw_info = None
            self._prev_chunk = None  # last planned chunk (num_envs, T, 23), for blend_ticks
            self._priv = None        # StageEnvConfig.privileged_obs values of the last sim step
            super().__init__(cfg, num_envs, seed_offset, total_num_processes, worker_info)
            # RLinf drops the sim env's info dict; keep it so _record_metrics can show in_box / part_z
            # on the eval video (video_cfg.extra_info_on_video).
            sim_step = self.env.step
            sim_reset = self.env.reset

            def tapped_step(action):
                result = sim_step(action)
                self._take_privileged(result[4])
                self._last_raw_info = result[4]
                return result

            def tapped_reset(*args, **kwargs):
                result = sim_reset(*args, **kwargs)
                self._take_privileged(result[1])
                return result

            self.env.step = tapped_step
            self.env.reset = tapped_reset

        def _take_privileged(self, info) -> None:
            """StageEnvConfig.privileged_obs: keep the sim's privileged values out of RLinf's info
            (it would log them) and for the next observation."""
            if isinstance(info, dict) and "astra_priv" in info:
                self._priv = info.pop("astra_priv")

        # -- sim side, in RLinf's Isaac subprocess
        def _make_env_function(self):
            stage_cfg, n, seed = self.stage_cfg, self.num_envs, self.seed

            def make_env():
                from astra.rl.stage_env import StageTaskEnv

                env = StageTaskEnv(stage_cfg, num_envs=n, seed=seed)

                class _Closer:
                    def close(self):
                        pass

                return env, _Closer()

            return make_env

        # -- policy side
        def _components(self):
            if self._astra is None:
                from astra.adapter.observation_adapter import ObservationAdapter
                from astra.orchestrator.event_detectors import EventDetectors
                from astra.orchestrator.stage_specs import STAGE_PROMPTS
                from astra.orchestrator.wipe_steps import EVAL_FACE_ORDER, WipeSteps
                from astra.policy import CONFIG_DIR, load_runtime_config
                from astra.postprocess.action_codec import ActionCodec
                from astra.postprocess.safety import SafetyFilter
                from astra.schema import load_schema

                # The RL env takes the service's 19-value action (base velocity, smoothed by the env),
                # whatever form the shipped schema sends at run time.
                schema = dataclasses.replace(load_schema(CONFIG_DIR / "schema.yaml"), sim_action_format="velocity19")
                rt = load_runtime_config(CONFIG_DIR / "runtime.yaml")
                wipe_cfg = dict(((rt.get("orchestrator") or {}).get("wipe_steps")) or {})
                use_wipe = (
                    self.stage_cfg.stage == 4
                    and bool(self.stage_cfg.wipe_steps)
                    and bool(wipe_cfg.get("enabled", True))
                )
                det_cfg = dict(rt.get("detectors") or {})
                adapters, safeties, codecs = [], [], []
                detectors, wipe_trackers = [], []
                for _ in range(self.num_envs):
                    a = ObservationAdapter(schema, dict(rt.get("adapter") or {}), use_stage_conditioning=False)
                    a.load()
                    adapters.append(a)
                    safeties.append(SafetyFilter(dict(rt.get("safety") or {})))
                    codecs.append(ActionCodec(schema))
                    if use_wipe:
                        detectors.append(EventDetectors(det_cfg, schema.control_hz))
                        wipe_trackers.append(
                            WipeSteps(
                                face_order=wipe_cfg.get("face_order", EVAL_FACE_ORDER),
                                pickup_timeout_s=float(wipe_cfg.get("pickup_timeout_s", 15.0)),
                                face_timeout_s=float(wipe_cfg.get("face_timeout_s", 25.0)),
                                control_hz=schema.control_hz,
                            )
                        )
                fmt = codecs[0].select_format([19])
                if fmt != 19:
                    raise ValueError(f"codec produces {fmt}-value actions, the env takes 19")
                for c in codecs[1:]:
                    c.select_format([19])
                self._astra = {
                    "adapters": adapters,
                    "safeties": safeties,
                    "codecs": codecs,
                    "detectors": detectors if use_wipe else None,
                    "wipe_steps": wipe_trackers if use_wipe else None,
                    "last_action": [None] * self.num_envs,
                    "canon": [None] * self.num_envs,
                    "fresh": [True] * self.num_envs,
                    "prompt": STAGE_PROMPTS[self.stage_cfg.stage - 1],
                }
            return self._astra

        def reset(self, seed=None, env_ids=None):
            c = self._components()
            for i in range(self.num_envs):
                c["adapters"][i].reset()
                c["codecs"][i].reset()
                c["fresh"][i] = True
                c["last_action"][i] = None
                if c["detectors"] is not None:
                    c["detectors"][i].reset()
                    c["detectors"][i].start_wipe_count()
                    c["wipe_steps"][i].reset(0)
            self._prev_chunk = None
            return super().reset(seed=seed, env_ids=None)

        def _wrap_obs(self, obs):
            c = self._components()
            policy = obs["policy"]
            heads, wrists, states, prompts = [], [], [], []
            for i in range(self.num_envs):
                raw = {"policy": {k: v[i:i + 1] for k, v in policy.items()}, "embodiment_general_obs": {}}
                canon = c["adapters"][i].process(raw)
                if c["fresh"][i]:
                    c["safeties"][i].reset(canon)
                    c["fresh"][i] = False
                c["canon"][i] = canon
                if c["wipe_steps"] is not None:
                    ev = c["detectors"][i].update(canon, c["last_action"][i])
                    prompt = c["wipe_steps"][i].update(canon.tick, ev)
                else:
                    prompt = c["prompt"]
                prompts.append(prompt)
                view = c["adapters"][i].groot_view(canon, prompt)
                heads.append(view.video[VIDEO_KEYS[0]][0, 0])
                wrists.append(np.stack([view.video[k][0, 0] for k in VIDEO_KEYS[1:]]))
                states.append(np.asarray(canon.state, np.float32))
            packed = pack_state(torch.from_numpy(np.stack(states)))
            if self.stage_cfg.privileged_obs:
                from astra.rl.stage_env import PRIVILEGED_DIM

                priv = self._priv
                if priv is None or tuple(priv.shape) != (self.num_envs, PRIVILEGED_DIM):
                    priv = torch.zeros(self.num_envs, PRIVILEGED_DIM)
                packed = torch.cat([packed, torch.as_tensor(priv, dtype=packed.dtype)], dim=-1)
            elif self.stage_cfg.include_time_obs:
                denom = max(1, int(self.stage_cfg.episode_steps))
                frac = np.array([[min(1.0, c["canon"][i].tick / denom)] for i in range(self.num_envs)], np.float32)
                packed = torch.cat([packed, torch.from_numpy(frac).to(dtype=packed.dtype)], dim=-1)
            return {
                "main_images": torch.from_numpy(np.stack(heads)),
                "extra_view_images": torch.from_numpy(np.stack(wrists)),
                "states": packed,
                "task_descriptions": prompts,
            }

        def step(self, actions=None, auto_reset=True):
            from astra.types import PolicySource, SimAction

            c = self._components()
            a = actions.detach().float().cpu().numpy() if hasattr(actions, "detach") else np.asarray(actions, np.float32)
            env_actions = np.zeros((self.num_envs, 19), np.float32)
            for i in range(self.num_envs):
                canon = c["canon"][i]
                if c["adapters"][i].needs_hold:
                    model_a = c["safeties"][i].hold_action(canon)
                else:
                    model_a = a[i]
                model_a, grip, _clamped = c["safeties"][i].apply(model_a, canon)
                env_actions[i] = c["codecs"][i].decode(model_a, grip)
                if c["detectors"] is not None:
                    c["last_action"][i] = SimAction(
                        vector=env_actions[i].copy(),
                        tick=canon.tick,
                        source=PolicySource.GROOT,
                    )
            return super().step(torch.from_numpy(env_actions), auto_reset=auto_reset)

        def chunk_step(self, chunk_actions):
            k = int(self.stage_cfg.blend_ticks)
            if k > 0:
                chunk_actions = self._blend(chunk_actions, k)
            return super().chunk_step(chunk_actions)

        def _blend(self, chunk_actions, k):
            """Crossfade the first k ticks of a new chunk with the previous chunk, as the runtime's
            ChunkExecutor does (continuous dims; weight (t + 1) / (k + 1) on the new chunk; grippers
            not blended), before the safety filter as at run time.

            The runtime blends with the previous chunk's own steps 20 onward; the env only receives
            the executed steps, so their continuation is extrapolated linearly from the last two.
            """
            from astra.postprocess.chunk_executor import _CONTINUOUS

            a = (chunk_actions.detach().float().cpu().numpy() if hasattr(chunk_actions, "detach")
                 else np.asarray(chunk_actions, np.float32))
            out = a.copy()
            prev = self._prev_chunk
            if prev is not None and prev.shape[1] >= 2:
                last, slope = prev[:, -1], prev[:, -1] - prev[:, -2]
                for t in range(min(k, a.shape[1])):
                    w = (t + 1) / (k + 1)
                    old = last + (t + 1) * slope
                    out[:, t, _CONTINUOUS] = w * a[:, t, _CONTINUOUS] + (1 - w) * old[:, _CONTINUOUS]
            self._prev_chunk = a  # the planned chunk, which the next one blends against
            return torch.from_numpy(out)

        def _record_metrics(self, step_reward, terminations, infos):
            self.returns += step_reward
            self.success_once = self.success_once | terminations.bool()
            raw = self._last_raw_info or {}
            infos["episode"] = {
                # numeric copies for the video overlay (RLinf's overlay skips bool values); the release
                # metrics (astra.rl.stage_env) are latched per episode, and RLinf reads them at its end
                **{k: raw[k].float() for k in ("in_box", "part_z", "release_err_cm", "release_centred",
                                               "p_success_hat") if k in raw},
                "success": self.success_once.float(),
                "success_once": self.success_once.clone(),
                "return": self.returns.clone(),
                "episode_len": self.elapsed_steps.clone(),
                "reward": self.returns.clone() / self.elapsed_steps.clamp(min=1),
            }
            return infos

    return AstraStageEnv


# ----------------------------------------------------------------------------- GR00T batched views
def patch_gr00t_batched_views() -> None:
    """Let GR00T's batched processor take camera views of different sizes, as evaluation does.

    Gr00tN1d7Processor.process_observation (RLinf's path, Isaac-GR00T 1a1837f) stacks all views into
    one tensor before its image transform, so every view must have the same size; ours are 480x640
    (head) and 224x224 (wrists). The single-observation path evaluation uses (__call__ ->
    _get_vlm_inputs) transforms each view on its own. This runs that same deterministic eval
    transform per view first (all come out the same size), then calls the original function with an
    identity transform, so normalisation, tokenisation and masks stay GR00T's own code.
    """
    import albumentations as A
    import torch
    from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as mod
    from PIL import Image

    cls = mod.Gr00tN1d7Processor
    if getattr(cls.process_observation, "_astra_per_view", False):
        return
    original = cls.process_observation

    def process_observation(self, observation, embodiment_tag):
        keys = self.modality_configs[embodiment_tag.value]["video"].modality_keys
        if len({tuple(observation[f"video.{k}"].shape[2:]) for k in keys}) <= 1:
            return original(self, observation, embodiment_tag)
        if not self.use_albumentations:
            raise NotImplementedError("per-view transform implemented for albumentations processors only")
        obs = dict(observation)
        for k in keys:
            v = np.asarray(obs[f"video.{k}"])  # (B, T, H, W, C) uint8
            b, t = v.shape[:2]
            out, _ = mod.apply_with_replay(self.eval_image_transform,
                                           [Image.fromarray(x) for x in v.reshape(b * t, *v.shape[2:])])
            chw = torch.stack(out)  # (B*T, C, H', W')
            obs[f"video.{k}"] = chw.permute(0, 2, 3, 1).reshape(b, t, *chw.shape[2:], chw.shape[1]).numpy()
        saved = self.eval_image_transform
        self.eval_image_transform = A.Compose([])
        try:
            return original(self, obs, embodiment_tag)
        finally:
            self.eval_image_transform = saved

    process_observation._astra_per_view = True
    cls.process_observation = process_observation


# ----------------------------------------------------------------------------- GR00T initial noise
def patch_zero_initial_noise() -> None:
    """Start GR00T's samplers at x_T = 0 when actor.model.rl_head_config.zero_initial_noise.

    Both samplers draw the initial noise with one torch.randn call before their denoising loop:
    RLinf's get_rl_action (training rollouts; the SDE step noise comes from sample_noise,
    torch.normal) and GR00T's own get_action_with_features (RLinf's eval mode, and the sampler the
    runtime's GR00T server runs: 4 deterministic Euler steps). x_T is not in the PPO log-prob, so
    with it fixed the only randomness in a training rollout is the credited step noise, and an eval
    rollout is deterministic given its observations. This zeroes that one draw (the RNG stream is
    consumed as before) and leaves everything else to RLinf's and GR00T's code.
    """
    import torch
    from rlinf.models.embodiment.gr00t.gr00t_n1d7 import gr00t_action_model as GM

    cls = GM.FlowMatchingActionHeadForRLActionPrediction
    for name in ("get_rl_action", "get_action_with_features"):
        original = getattr(cls, name)
        if getattr(original, "_astra_zero_initial_noise", False):
            continue

        def wrapper(self, *args, _original=original, _name=name, **kwargs):
            if not self.rl_config.get("zero_initial_noise", False):
                return _original(self, *args, **kwargs)
            randn = torch.randn
            zeroed = []

            def zero_x_T(*a, **k):
                x = randn(*a, **k)
                if x.dim() == 3 and tuple(x.shape[1:]) == (self.action_horizon, self.model_action_dim):
                    torch.randn = randn
                    zeroed.append(tuple(x.shape))
                    return x.zero_()
                return x

            torch.randn = zero_x_T
            try:
                return _original(self, *args, **kwargs)
            finally:
                torch.randn = randn
                if _name not in _ZERO_X_T_LOGGED:
                    _ZERO_X_T_LOGGED.add(_name)
                    if zeroed:
                        log.info("GR00T %s starts at x_T = 0: zeroed its %s draw (pid %d)",
                                 _name, zeroed[0], os.getpid())
                    else:
                        log.warning("GR00T %s: zero_initial_noise set but no x_T draw of shape "
                                    "(B, %d, %d) seen (pid %d)", _name, self.action_horizon,
                                    self.model_action_dim, os.getpid())

        wrapper._astra_zero_initial_noise = True
        setattr(cls, name, wrapper)


_ZERO_X_T_LOGGED: set[str] = set()


# ----------------------------------------------------------------------------- GR00T step noise
def patch_step_noise() -> None:
    """Where RLinf's flow-SDE sampler injects noise, from actor.model.rl_head_config:

      noise_step: k     the denoising index that gets the SDE noise in every training rollout
                        (RLinf draws it uniformly from 0..num_steps-1 per call). Absent or -1: RLinf's.
      noise_dims: [..]  the model action dims that get it, within the first noise_horizon steps
      noise_horizon: H  (default: the executed chunk, num_action_chunks); everything else follows
                        the deterministic transition. Absent: all dims, all steps.

    The mask multiplies the SDE std of every train-mode transition (sample_mean_var_val), so it
    acts the same in the rollout (get_rl_action) and in the actor's log-prob (forward): RLinf's
    get_logprob_norm gives coordinates with zero std zero log-prob, so the PPO ratio covers exactly
    the noised entries. The mean is left alone: with x_T = 0 and noise_step 0 the train-mode
    mean's extra term (on x0_pred = x_T) is zero, so the masked-out dims follow the deterministic
    transition exactly; otherwise they keep that small term.
    """
    import torch
    from rlinf.models.embodiment.gr00t.gr00t_n1d7 import gr00t_action_model as GM

    cls = GM.FlowMatchingActionHeadForRLActionPrediction
    if getattr(cls.sample_mean_var_val, "_astra_step_noise", False):
        return
    sample_mean_var_val, get_rl_action = cls.sample_mean_var_val, cls.get_rl_action

    def noise_mask(self, like):
        dims = self.rl_config.get("noise_dims", None)
        if dims is None:
            return None
        key = (tuple(int(d) for d in dims), like.shape[-2], like.shape[-1], like.device, like.dtype)
        cache = self.__dict__.setdefault("_astra_noise_mask", {})
        if key not in cache:
            h = int(self.rl_config.get("noise_horizon", 0) or getattr(self, "output_action_chunks", 0) or like.shape[-2])
            m = torch.zeros(like.shape[-2], like.shape[-1], device=like.device, dtype=like.dtype)
            m[:h, list(key[0])] = 1
            cache[key] = m
            log.info("GR00T step noise on dims %s of the first %d of %d steps (pid %d)",
                     list(key[0]), h, like.shape[-2], os.getpid())
        return cache[key]

    def masked_sample_mean_var_val(self, *args, **kwargs):
        mean, std = sample_mean_var_val(self, *args, **kwargs)
        m = noise_mask(self, std)
        return (mean, std) if m is None else (mean, std * m)

    def fixed_step_get_rl_action(self, *args, **kwargs):
        k = self.rl_config.get("noise_step", None)
        if k is None or int(k) < 0:
            return get_rl_action(self, *args, **kwargs)
        k = int(k)
        if not 0 <= k < self.num_inference_timesteps:
            raise ValueError(f"noise_step {k} outside 0..{self.num_inference_timesteps - 1}")
        if "_astra_noise_step_logged" not in self.__dict__:
            self._astra_noise_step_logged = True
            log.info("GR00T step noise at denoising index %d only (pid %d)", k, os.getpid())
        rnd = GM.random

        class _Fixed:
            @staticmethod
            def randint(_a, _b):
                return k

            def __getattr__(self, name):
                return getattr(rnd, name)

        GM.random = _Fixed()
        try:
            return get_rl_action(self, *args, **kwargs)
        finally:
            GM.random = rnd

    masked_sample_mean_var_val._astra_step_noise = True
    fixed_step_get_rl_action._astra_step_noise = True
    # keep patch_zero_initial_noise idempotent over this outer wrapper
    fixed_step_get_rl_action._astra_zero_initial_noise = getattr(get_rl_action, "_astra_zero_initial_noise", False)
    cls.sample_mean_var_val = masked_sample_mean_var_val
    cls.get_rl_action = fixed_step_get_rl_action


# ----------------------------------------------------------------------------- registration
_registered = False


def register_residual_builder() -> None:
    """actor.model.model_type gr00t_n1d7 with actor.model.residual set builds astra.rl.residual's
    policy around the GR00T that RLinf's own builder makes; without it, RLinf's builder unchanged.
    Keeping the model type lets RLinf's rollout and actor take their GR00T code paths (eval/train
    mode, prev_logprobs pass-through)."""
    from rlinf.models import _MODEL_REGISTRY, register_model

    original = _MODEL_REGISTRY["gr00t_n1d7"]
    if getattr(original, "_astra_residual", False):
        return

    def build(cfg, torch_dtype):
        if not cfg.get("residual", None):
            return original(cfg, torch_dtype)
        from astra.rl.residual import build_residual

        return build_residual(cfg, torch_dtype, original)

    build._astra_residual = True
    register_model("gr00t_n1d7", build, category="embodied", force=True)


def register() -> None:
    """Called by RLinf in every worker (RLINF_EXT_MODULE=astra.rl.rlinf_env)."""
    global _registered
    if _registered:
        return
    _registered = True
    from rlinf.models.embodiment.gr00t import simulation_io

    patch_gr00t_batched_views()
    patch_zero_initial_noise()
    patch_step_noise()
    register_residual_builder()
    simulation_io.OBS_CONVERSION[CONVERTER] = convert_obs
    for name in ("ACTION_CONVERSION_N1D5", "ACTION_CONVERSION_N1D6", "ACTION_CONVERSION_N1D7"):
        getattr(simulation_io, name)[CONVERTER] = convert_action
    from rlinf.envs.isaaclab import REGISTER_ISAACLAB_ENVS

    REGISTER_ISAACLAB_ENVS[TASK_ID] = _make_astra_stage_env_class()
    log.info("astra.rl.rlinf_env registered %s and the %r converters (pid %d)", TASK_ID, CONVERTER, os.getpid())
