"""GR00T N1.7 policy wrapper (Isaac-GR00T ``Gr00tPolicy``).

Purpose
-------
Run a GR00T N1.7 checkpoint fine-tuned with ``EmbodimentTag.NEW_EMBODIMENT`` and return chunks in the
23-D model action space.

What the framework does (configured by galbot_config.py / modality.json, saved in the checkpoint)
-----------------------------------------------------------------------------------------------
- Processor (Gr00tN1d7Processor): images at native aspect ratio (shortest edge 256), state min-max
  normalised and padded to 132, prompt tokenised. It reads only the state groups its modality config
  lists, and this backend sends only those (checkpoint-30000: the first five groups; checkpoint-25000
  also ``left_eef_base`` / ``right_eef_base``).
- Cosmos-Reason2-2B (Qwen3-VL) backbone (first 16 LLM layers kept), flow-matching DiT (32 blocks),
  40-step chunk, 4 denoising steps.
- Un-processor (``decode_action``): slices the used dims per action group, un-normalises, and turns
  RELATIVE groups back into absolute ones with the state it was given. checkpoint-30000: every group
  ABSOLUTE. checkpoint-25000: ``left_eef`` / ``right_eef`` RELATIVE / EEF / xyz+rot6d to the state's
  ``left_eef_base`` / ``right_eef_base`` (arm_link7 in the robot root frame, by FK), gripper and base
  velocity ABSOLUTE. Either way the output arm targets are absolute poses in the robot root frame.

Inputs
------
- ``Gr00tView`` (video (1,1,H,W,3) uint8, state (1,1,D) float32 per group, language [[prompt]]).

Outputs
-------
- ``ActionChunk`` (40, 23): ``action.left_eef`` (40, 9) | ``action.right_eef`` (40, 9) |
  ``action.gripper`` (40, 2, continuous ≈ [0, 1], no logits) | ``action.base_vel`` (40, 3);
  absolute, physical units, fps = data rate (50).

Written against the Isaac-GR00T ``Gr00tPolicy`` API (``gr00t.policy.gr00t_policy``, falling back to
``gr00t.model.policy``); ``get_action`` may return the action dict or ``(action, info)`` and the
group keys with or without the ``action.`` prefix. GR00T is imported only in ``load``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from astra.policies.base import PolicyBackend
from astra.types import (
    DATA_FPS,
    MODEL_ACTION_DIM,
    MODEL_BASE_VEL,
    MODEL_GRIPPER,
    MODEL_LEFT_EEF,
    MODEL_RIGHT_EEF,
    ActionChunk,
    CanonicalObs,
    Gr00tView,
    OrchestratorOutput,
    PolicySource,
)

log = logging.getLogger(__name__)
GROUP_SLICES = {"left_eef": MODEL_LEFT_EEF, "right_eef": MODEL_RIGHT_EEF, "gripper": MODEL_GRIPPER,
                "base_vel": MODEL_BASE_VEL}
# Keys Gr00tViewBuilder produces. The checkpoint's video keys must be these; its state keys must be
# among STATE_KEYS (the schema's state groups), in any number.
VIDEO_KEYS = ("head", "left_wrist", "right_wrist")
STATE_KEYS = ("left_arm_q", "right_arm_q", "gripper", "left_eef_world", "right_eef_world", "left_eef_base",
              "right_eef_base")


def _import_gr00t() -> tuple[Any, Any]:
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    return Gr00tPolicy, EmbodimentTag


def _describe_arm_actions(action_cfg: Any) -> str:
    """How the arm actions are represented: "absolute", or "relative (<group>-><state key>, ...)".

    ``action_configs`` holds ActionConfig objects in process and plain dicts through the server;
    missing (older checkpoints) means every group is absolute.
    """
    configs = getattr(action_cfg, "action_configs", None)
    if configs is None and isinstance(action_cfg, dict):
        configs = action_cfg.get("action_configs")
    if not configs:
        return "absolute"
    keys = getattr(action_cfg, "modality_keys", None)
    if keys is None and isinstance(action_cfg, dict):
        keys = action_cfg.get("modality_keys")
    keys = list(keys or [])
    relative = []
    for key, c in zip(keys, configs):
        get = c.get if isinstance(c, dict) else (lambda name, c=c: getattr(c, name, None))
        rep = get("rep")
        if "relative" in str(getattr(rep, "value", rep)).lower():
            relative.append(f"{key}->{get('state_key')}")
    return f"relative ({', '.join(relative)})" if relative else "absolute"


class Gr00tPolicyBackend(PolicyBackend):
    """GR00T N1.7 chunk producer.

    Attributes:
        checkpoint: fine-tuned checkpoint directory (contains the processor and modality config).
        device: torch device string.
        action_groups: output group order concatenated into the 23-D vector.
        action_horizon: predicted chunk length (40 for N1.7).
        policy: ``gr00t.policy.Gr00tPolicy`` instance, or a ``GrootServerClient`` in server mode;
            None until ``load()``.
        server: ``host:port`` of a GR00T inference server (``scripts/start_groot_server.sh``), or None
            to load ``checkpoint`` in this process (needs ``gr00t`` installed here).
        server_timeout_s / server_wait_s: per-request timeout; how long ``load()`` waits for the
            server to answer (it loads the model before it listens).
        language_key: language modality key the checkpoint was trained with (read on ``load()``;
            Gr00tPolicy looks the prompt up under it, e.g. ``annotation.human.task_description``).
        state_keys: state groups the checkpoint reads (read on ``load()``); ``predict`` sends only these.
        strict: pass ``strict=True`` during development to validate shapes/dtypes.
    """

    source = PolicySource.GROOT
    fps = DATA_FPS

    def __init__(self, checkpoint: str | None, device: str = "cuda:0", strict: bool = True, fps: float = DATA_FPS,
                 server: str | None = None, server_timeout_s: float = 15.0, server_wait_s: float = 300.0) -> None:
        super().__init__()
        self.checkpoint = checkpoint
        self.server = server
        self.server_timeout_s = float(server_timeout_s)
        self.server_wait_s = float(server_wait_s)
        self.device = device
        self.action_groups: tuple[str, ...] = ("left_eef", "right_eef", "gripper", "base_vel")
        self.action_horizon: int = 40
        self.policy: Any = None
        self.language_key: str | None = None
        self.state_keys: tuple[str, ...] | None = None
        self.arm_actions: str = "unknown"
        self.strict = strict
        self.fps = float(fps)

    def load(self) -> None:
        """Connect to the GR00T server, or create ``Gr00tPolicy(model_path, NEW_EMBODIMENT, device, strict)``.

        Functionality:
            Server mode (``server`` set): wait until the server answers, then use it like a local
            policy; the checkpoint is whatever the server loaded. Otherwise lazy import of ``gr00t``
            and run fully offline (HF_HUB_OFFLINE=1, Cosmos-Reason2-2B cached in the image). Either
            way, check ``get_modality_config()`` lists the expected video/action keys and only state
            groups the view provides, and read the state keys, action horizon and language key.

        Raises:
            FileNotFoundError: checkpoint or backbone cache missing (in-process mode).
            TimeoutError: server did not answer within ``server_wait_s`` (server mode).
            ValueError: modality config does not match the schema.
        """
        if self.loaded:
            return
        if self.server:
            from astra.policies.groot_client import GrootServerClient

            self.policy = GrootServerClient(self.server, timeout_s=self.server_timeout_s)
            self.policy.wait_ready(self.server_wait_s)
            self._check_modality()
            self.loaded = True
            log.info("GR00T server %s: horizon %d, language key %r, state %s, arms %s", self.server,
                     self.action_horizon, self.language_key, list(self.state_keys or ()), self.arm_actions)
            return
        if not self.checkpoint or not Path(self.checkpoint).is_dir():
            raise FileNotFoundError(f"GR00T checkpoint directory not found: {self.checkpoint}")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        Gr00tPolicy, EmbodimentTag = _import_gr00t()
        self.policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.NEW_EMBODIMENT, model_path=self.checkpoint,
                                  device=self.device, strict=self.strict)
        self._check_modality()
        self.loaded = True
        log.info("GR00T loaded from %s: horizon %d, state %s, arms %s", self.checkpoint, self.action_horizon,
                 list(self.state_keys or ()), self.arm_actions)

    def _check_modality(self) -> None:
        cfg = self.policy.get_modality_config()
        for modality, want in (("video", VIDEO_KEYS), ("action", self.action_groups)):
            got = list(cfg[modality].modality_keys)
            if got != list(want):
                raise ValueError(f"GR00T {modality} keys {got}, expected {list(want)}")
        state_keys = [str(k) for k in cfg["state"].modality_keys]
        unknown = [k for k in state_keys if k not in STATE_KEYS]
        if unknown:
            raise ValueError(f"GR00T state keys {state_keys}: the runtime does not build {unknown} "
                             f"(it builds {list(STATE_KEYS)})")
        self.state_keys = tuple(state_keys)
        self.arm_actions = _describe_arm_actions(cfg["action"])
        lang_keys = list(cfg["language"].modality_keys)
        if len(lang_keys) != 1:
            raise ValueError(f"GR00T checkpoint has {len(lang_keys)} language keys {lang_keys}, expected one")
        self.language_key = str(lang_keys[0])
        self.action_horizon = len(cfg["action"].delta_indices)

    def reset(self) -> None:
        """No recurrent state in GR00T; clear any cached real-time-chunking context."""
        if self.policy is not None:
            self.policy.reset()

    def predict(self, obs: CanonicalObs, view: Gr00tView, orch: OrchestratorOutput) -> ActionChunk:
        """Call ``policy.get_action(observation)`` and concatenate the groups into (40, 23).

        Args:
            obs: canonical observation (tick → start_tick).
            view: GR00T view of this tick (prompt already inside).
            orch: orchestrator output (stage → chunk.stage).

        Returns:
            ActionChunk (40, 23), source GROOT, fps = data rate.

        Raises:
            RuntimeError: not loaded.
            KeyError: an action group is missing from the output.
            ValueError: group dimensions or lengths do not match.
        """
        if self.policy is None:
            raise RuntimeError("Gr00tPolicyBackend.predict before load()")
        language = view.language
        if self.language_key is not None and self.language_key not in language:
            language = {self.language_key: next(iter(language.values()))}  # the view uses a generic key
        state = view.state if self.state_keys is None else {k: view.state[k] for k in self.state_keys}
        observation = {"video": view.video, "state": state, "language": language}
        action, _info = self.policy.get_action(observation)
        groups: dict[str, np.ndarray] = {}
        for name in self.action_groups:
            if name not in action:
                raise KeyError(f"GR00T output has no {name}; keys {sorted(action)}")
            arr = np.asarray(action[name], dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[0]
            sl = GROUP_SLICES[name]
            if arr.ndim != 2 or arr.shape[1] != sl.stop - sl.start:
                raise ValueError(f"GR00T group {name} has shape {arr.shape}, expected (T, {sl.stop - sl.start})")
            groups[name] = arr
        lengths = {len(v) for v in groups.values()}
        if len(lengths) != 1:
            raise ValueError(f"GR00T groups have different lengths {lengths}")
        T = lengths.pop()
        actions = np.zeros((T, MODEL_ACTION_DIM), dtype=np.float32)
        for name, arr in groups.items():
            actions[:, GROUP_SLICES[name]] = arr
        actions[:, MODEL_GRIPPER] = np.clip(actions[:, MODEL_GRIPPER], 0.0, 1.0)
        return ActionChunk(actions=actions, source=self.source, fps=self.fps, start_tick=obs.tick, stage=orch.stage)
