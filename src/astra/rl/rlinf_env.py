"""RLinf integration: the stage environment, GR00T observation/action converters, registration.

RLinf loads this module in every worker when RLINF_EXT_MODULE=astra.rl.rlinf_env and calls register().

Data path, kept identical to evaluation:

    Isaac subprocess (astra.rl.stage_env.StageTaskEnv): env obs {"policy": ...}, 19-D env actions
        ^ step(19-D)                         | obs
    AstraStageEnv (env worker, this module): per env, Astra's ObservationAdapter -> Gr00tView
        (the images and the 34-D state GR00T gets at eval), SafetyFilter + ActionCodec on each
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


def unpack_state(packed) -> np.ndarray:
    a = packed.detach().cpu().float().numpy() if hasattr(packed, "detach") else np.asarray(packed, np.float32)
    d = a.shape[-1] // 2
    return (a[..., :d].astype(np.float64) + a[..., d:].astype(np.float64)).astype(np.float32)


# ----------------------------------------------------------------------------- converters
def state_slices() -> dict[str, slice]:
    from astra.types import (
        STATE_GRIPPER,
        STATE_LEFT_ARM_Q,
        STATE_LEFT_EEF_WORLD,
        STATE_RIGHT_ARM_Q,
        STATE_RIGHT_EEF_WORLD,
    )

    return {"left_arm_q": STATE_LEFT_ARM_Q, "right_arm_q": STATE_RIGHT_ARM_Q, "gripper": STATE_GRIPPER,
            "left_eef_world": STATE_LEFT_EEF_WORLD, "right_eef_world": STATE_RIGHT_EEF_WORLD}


def convert_obs(env_obs: dict[str, Any]) -> dict[str, Any]:
    """RLinf env obs -> GR00T observation, the same arrays Gr00tViewBuilder builds at eval."""
    def np_u8(x):
        return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

    main = np_u8(env_obs["main_images"])            # (B, H, W, 3)
    extra = np_u8(env_obs["extra_view_images"])     # (B, 2, h, w, 3)
    state = unpack_state(env_obs["states"])         # (B, 34)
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
            super().__init__(cfg, num_envs, seed_offset, total_num_processes, worker_info)
            # RLinf drops the sim env's info dict; keep it so _record_metrics can show in_box / part_z
            # on the eval video (video_cfg.extra_info_on_video).
            sim_step = self.env.step

            def tapped_step(action):
                result = sim_step(action)
                self._last_raw_info = result[4]
                return result

            self.env.step = tapped_step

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
                from astra.orchestrator.stage_specs import STAGE_PROMPTS
                from astra.policy import CONFIG_DIR, load_runtime_config
                from astra.postprocess.action_codec import ActionCodec
                from astra.postprocess.safety import SafetyFilter
                from astra.schema import load_schema

                # The RL env takes the service's 19-value action (base velocity, smoothed by the env),
                # whatever form the shipped schema sends at run time.
                schema = dataclasses.replace(load_schema(CONFIG_DIR / "schema.yaml"), sim_action_format="velocity19")
                rt = load_runtime_config(CONFIG_DIR / "runtime.yaml")
                adapters, safeties, codecs = [], [], []
                for _ in range(self.num_envs):
                    a = ObservationAdapter(schema, dict(rt.get("adapter") or {}), use_stage_conditioning=False)
                    a.load()
                    adapters.append(a)
                    safeties.append(SafetyFilter(dict(rt.get("safety") or {})))
                    codecs.append(ActionCodec(schema))
                fmt = codecs[0].select_format([19])
                if fmt != 19:
                    raise ValueError(f"codec produces {fmt}-value actions, the env takes 19")
                for c in codecs[1:]:
                    c.select_format([19])
                self._astra = {"adapters": adapters, "safeties": safeties, "codecs": codecs, "canon": [None] * self.num_envs,
                               "fresh": [True] * self.num_envs, "prompt": STAGE_PROMPTS[self.stage_cfg.stage - 1]}
            return self._astra

        def reset(self, seed=None, env_ids=None):
            c = self._components()
            for i in range(self.num_envs):
                c["adapters"][i].reset()
                c["codecs"][i].reset()
                c["fresh"][i] = True
            return super().reset(seed=seed, env_ids=None)

        def _wrap_obs(self, obs):
            c = self._components()
            policy = obs["policy"]
            heads, wrists, states = [], [], []
            for i in range(self.num_envs):
                raw = {"policy": {k: v[i:i + 1] for k, v in policy.items()}, "embodiment_general_obs": {}}
                canon = c["adapters"][i].process(raw)
                if c["fresh"][i]:
                    c["safeties"][i].reset(canon)
                    c["fresh"][i] = False
                c["canon"][i] = canon
                view = c["adapters"][i].groot_view(canon, c["prompt"])
                heads.append(view.video[VIDEO_KEYS[0]][0, 0])
                wrists.append(np.stack([view.video[k][0, 0] for k in VIDEO_KEYS[1:]]))
                states.append(np.asarray(canon.state, np.float32))
            return {
                "main_images": torch.from_numpy(np.stack(heads)),
                "extra_view_images": torch.from_numpy(np.stack(wrists)),
                "states": pack_state(torch.from_numpy(np.stack(states))),
                "task_descriptions": [c["prompt"]] * self.num_envs,
            }

        def step(self, actions=None, auto_reset=True):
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
            return super().step(torch.from_numpy(env_actions), auto_reset=auto_reset)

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


# ----------------------------------------------------------------------------- registration
_registered = False


def register() -> None:
    """Called by RLinf in every worker (RLINF_EXT_MODULE=astra.rl.rlinf_env)."""
    global _registered
    if _registered:
        return
    _registered = True
    from rlinf.models.embodiment.gr00t import simulation_io

    patch_gr00t_batched_views()
    simulation_io.OBS_CONVERSION[CONVERTER] = convert_obs
    for name in ("ACTION_CONVERSION_N1D5", "ACTION_CONVERSION_N1D6", "ACTION_CONVERSION_N1D7"):
        getattr(simulation_io, name)[CONVERTER] = convert_action
    from rlinf.envs.isaaclab import REGISTER_ISAACLAB_ENVS

    REGISTER_ISAACLAB_ENVS[TASK_ID] = _make_astra_stage_env_class()
    log.info("astra.rl.rlinf_env registered %s and the %r converters (pid %d)", TASK_ID, CONVERTER, os.getpid())
