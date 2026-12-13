"""Vision event classifier: inference wrapper (frame encoder + feature cache + temporal heads).

Purpose
-------
Visual evidence for the orchestrator from a frozen pretrained image backbone with small trained
heads: stage / phase / progress (as the older ``StageClassifier``), one outcome check per stage goal,
the lid angle with its uncertainty, object states, object positions, the object in each hand and
contacts. Proposed architecture: ``diagrams/make_event_vision_model_pdf.py``.

The model is split in two so that each camera frame is encoded only once:

1. **Frame encoder** (per 5 Hz tick, newest frame only): image pre-processing, frozen backbone,
   camera / object / proprio tokens, frame fusion → one frame token and 8 object tokens.
2. **Feature cache** (this wrapper): the tokens of the last ``window`` frames with their ticks.
3. **Temporal heads**: causal transformers over the cached tokens → all head outputs.

The decision layer is here too: temperature scaling per head (fitted offline, in ``meta.json``),
then a three-way result per outcome check (success / failure / unknown) debounced over
``check_debounce`` agreeing inference results. Unknown never counts as success.

Inputs:  ``ObservationAdapter.vision_frame_input()`` (newest frame), or that method itself (then the
         frame is built only on inference ticks).
Outputs: ``StagePrediction`` (stage, phase, progress, lid, ``outcome_ok``) and ``last_events``
         (``VisionEvents``). Runs at ``rate_hz``; between runs the last result is reused.

Checkpoint contract
-------------------
A directory with three files:

``meta.json``::

    {"format": "astra-vision-events/3", "window": 16, "rate_hz": 5.0, "d_model": 256,
     "image_hw": {"head": [224, 308], "left_wrist": [224, 224], "right_wrist": [224, 224]},
     "proprio_dim": 39, "objects": [...VISION_OBJECTS], "outcome_checks": [...OUTCOME_CHECKS],
     "object_state_classes": {...OBJECT_STATE_CLASSES}, "contacts": [...CONTACT_NAMES],
     "wipe_steps": [...WIPE_STEPS],
     "temperatures": {"stage_logits": 1.0, ...}}          # temperatures optional, default 1.0

Format 3 expanded ``wipe_steps`` to 9 classes (matching the 14-instruction dataset:
``sponge_pickup_table``, 5 faces, ``sponge_pickup_chamber``, ``put_sponge_down``).

``frame_encoder.pt`` (TorchScript): ``forward(images: Dict[str, Tensor], proprio: Tensor)
-> Dict[str, Tensor]`` with ``images[camera]`` (1, 3, H, W) float32 in [0, 1] (the module applies
the ImageNet normalisation) and ``proprio`` (1, 39) raw units (the module applies its training
statistics). Returns ``frame_token`` (1, D) and ``object_tokens`` (1, 8, D).

``temporal_heads.pt`` (TorchScript): ``forward(frame_tokens (1, T, D), object_tokens (1, T, 8, D),
ages (1, T) float32 seconds before the newest frame, valid (1, T) bool) -> Dict[str, Tensor]``.
Frames are oldest first; missing frames at the start of an episode are zero-padded at the front with
``valid`` False. Outputs (logits unless stated):

    stage_logits (1, 7) · phase_logits (1, 5) · progress (1,) in [0, 1] · outcome_logits (1, 6)
    lid_angle (1,) in [0, 1] · lid_log_var (1,) · lid_shut_logit (1,)
    object_state_logits (1, 3, 4) · object_xyz (1, 8, 3) base frame · visible_logits (1, 8)
    grasped_logits (1, 2, 9) · contact_logits (1, 3) · wipe_step_logits (1, 9)
"""

from __future__ import annotations

import json
import logging
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from astra.adapter.views import VISION_IMAGE_HW
from astra.orchestrator.stage_classifier import (
    N_PHASES,
    N_STAGE_CLASSES,
    uninformative_prediction,
)
from astra.types import (
    CONTACT_NAMES,
    CONTROL_HZ,
    OBJECT_STATE_CLASSES,
    OUTCOME_CHECKS,
    VISION_OBJECTS,
    VISION_PROPRIO_DIM,
    WIPE_STEPS,
    CheckResult,
    StagePrediction,
    VisionEvents,
)

log = logging.getLogger(__name__)

FORMAT = "astra-vision-events/3"
N_OBJECTS = len(VISION_OBJECTS)
N_STATE_OBJECTS = len(OBJECT_STATE_CLASSES)
N_STATE_CLASSES = 4
# Head output → shape without the batch dimension.
OUTPUT_SHAPES: dict[str, tuple[int, ...]] = {
    "stage_logits": (N_STAGE_CLASSES,),
    "phase_logits": (N_PHASES,),
    "progress": (),
    "outcome_logits": (len(OUTCOME_CHECKS),),
    "lid_angle": (),
    "lid_log_var": (),
    "lid_shut_logit": (),
    "object_state_logits": (N_STATE_OBJECTS, N_STATE_CLASSES),
    "object_xyz": (N_OBJECTS, 3),
    "visible_logits": (N_OBJECTS,),
    "grasped_logits": (2, N_OBJECTS + 1),
    "contact_logits": (len(CONTACT_NAMES),),
    "wipe_step_logits": (len(WIPE_STEPS),),
}
# Heads whose logits are temperature-scaled before the softmax / sigmoid.
CALIBRATED = ("stage_logits", "phase_logits", "outcome_logits", "lid_shut_logit", "object_state_logits",
              "visible_logits", "grasped_logits", "contact_logits", "wipe_step_logits")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))).astype(np.float32)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return (e / e.sum(axis=axis, keepdims=True)).astype(np.float32)


def three_way(p: float, low: float, high: float) -> CheckResult:
    """``p >= high`` → success, ``p <= low`` → failure, otherwise unknown."""
    if p >= high:
        return CheckResult.SUCCESS
    if p <= low:
        return CheckResult.FAILURE
    return CheckResult.UNKNOWN


class CheckDebouncer:
    """Per-check result that changes only after ``n`` agreeing raw results in a row.

    Attributes:
        n: agreeing inference results needed to change a check.
        state: current debounced result per check (starts unknown).
        candidate / count: the raw result waiting to take over and how often it has been seen.
    """

    def __init__(self, n_checks: int, n: int) -> None:
        self.n = max(1, int(n))
        self.n_checks = n_checks
        self.reset()

    def reset(self) -> None:
        self.state = [CheckResult.UNKNOWN] * self.n_checks
        self.candidate = [CheckResult.UNKNOWN] * self.n_checks
        self.count = [0] * self.n_checks

    def update(self, raw: list[CheckResult]) -> tuple[CheckResult, ...]:
        for i, r in enumerate(raw):
            if r == self.state[i]:
                self.count[i] = 0
                continue
            self.count[i] = self.count[i] + 1 if r == self.candidate[i] else 1
            self.candidate[i] = r
            if self.count[i] >= self.n:
                self.state[i], self.count[i] = r, 0
        return tuple(self.state)


def decode_outputs(
    out: dict[str, np.ndarray], temperatures: dict[str, float] | None = None
) -> tuple[StagePrediction, dict[str, Any]]:
    """Head outputs (batch dimension removed) → ``StagePrediction`` and the ``VisionEvents`` fields.

    Applies the temperatures, the softmax / sigmoid and the clipping. ``scene_ok`` is left at 0.5:
    the vision classifier does not know the current stage, and the orchestrator replaces it with
    ``outcome_ok[stage]``.

    Returns:
        (prediction, fields) where ``fields`` holds every ``VisionEvents`` field except ``checks``
        and ``tick``, plus ``outcome_ok`` for the check decision.
    """
    t = temperatures or {}

    def logits(key: str) -> np.ndarray:
        return np.asarray(out[key], dtype=np.float64) / float(t.get(key, 1.0))

    outcome_ok = _sigmoid(logits("outcome_logits")).reshape(-1)
    state_probs = _softmax(logits("object_state_logits").reshape(N_STATE_OBJECTS, N_STATE_CLASSES))
    pred = StagePrediction(
        stage_probs=_softmax(logits("stage_logits").reshape(-1)),
        phase_probs=_softmax(logits("phase_logits").reshape(-1)),
        progress=float(np.clip(np.asarray(out["progress"]).reshape(-1)[0], 0.0, 1.0)),
        scene_ok=0.5,
        lid_open=float(np.clip(np.asarray(out["lid_angle"]).reshape(-1)[0], 0.0, 1.0)),
        outcome_ok=outcome_ok,
        lid_open_sigma=float(np.exp(0.5 * float(np.asarray(out["lid_log_var"]).reshape(-1)[0]))),
        lid_shut=float(_sigmoid(logits("lid_shut_logit")).reshape(-1)[0]),
    )
    fields = {
        "object_state_probs": {name: state_probs[i] for i, name in enumerate(OBJECT_STATE_CLASSES)},
        "object_xyz": np.asarray(out["object_xyz"], dtype=np.float32).reshape(N_OBJECTS, 3),
        "object_visible": _sigmoid(logits("visible_logits")).reshape(N_OBJECTS),
        "grasped_probs": _softmax(logits("grasped_logits").reshape(2, N_OBJECTS + 1)),
        "contact_probs": _sigmoid(logits("contact_logits")).reshape(len(CONTACT_NAMES)),
        "wipe_step_probs": _softmax(logits("wipe_step_logits").reshape(len(WIPE_STEPS))),
        "outcome_ok": outcome_ok,
    }
    return pred, fields


def check_meta(meta: dict[str, Any]) -> None:
    """Raise ValueError when a checkpoint's ``meta.json`` does not match this runtime's contract."""
    if meta.get("format") != FORMAT:
        raise ValueError(f"vision classifier: format {meta.get('format')!r}, expected {FORMAT!r}")
    expected = {
        "objects": list(VISION_OBJECTS),
        "outcome_checks": list(OUTCOME_CHECKS),
        "object_state_classes": {k: list(v) for k, v in OBJECT_STATE_CLASSES.items()},
        "contacts": list(CONTACT_NAMES),
        "wipe_steps": list(WIPE_STEPS),
        "image_hw": {k: list(v) for k, v in VISION_IMAGE_HW.items()},
        "proprio_dim": VISION_PROPRIO_DIM,
    }
    for key, want in expected.items():
        got = meta.get(key)
        if got != want:
            raise ValueError(f"vision classifier: meta.json {key} = {got!r}, this runtime expects {want!r}")
    for key in ("window", "rate_hz", "d_model"):
        if not isinstance(meta.get(key), (int, float)) or meta[key] <= 0:
            raise ValueError(f"vision classifier: meta.json needs a positive {key}")
    unknown = set(meta.get("temperatures") or {}) - set(CALIBRATED)
    if unknown:
        raise ValueError(f"vision classifier: temperatures for unknown heads {sorted(unknown)}")


class FeatureCache:
    """Encoded tokens of the last ``window`` frames, oldest first.

    Attributes:
        window: number of frames kept (T).
        entries: deque of (tick, frame_token (D,), object_tokens (8, D)) torch tensors.
    """

    def __init__(self, window: int) -> None:
        self.window = int(window)
        self.entries: deque[tuple[int, Any, Any]] = deque(maxlen=self.window)

    def __len__(self) -> int:
        return len(self.entries)

    def clear(self) -> None:
        self.entries.clear()

    def push(self, tick: int, frame_token: Any, object_tokens: Any) -> None:
        if self.entries and tick <= self.entries[-1][0]:
            raise ValueError(f"feature cache: tick {tick} not after {self.entries[-1][0]}")
        self.entries.append((int(tick), frame_token, object_tokens))

    def batch(self, control_hz: float) -> tuple[Any, Any, Any, Any]:
        """(frame_tokens (1, T, D), object_tokens (1, T, 8, D), ages (1, T), valid (1, T)), front-padded."""
        import torch

        if not self.entries:
            raise ValueError("feature cache is empty")
        _, f0, o0 = self.entries[-1]
        pad = self.window - len(self.entries)
        frames = torch.zeros((self.window, *f0.shape), dtype=f0.dtype, device=f0.device)
        objects = torch.zeros((self.window, *o0.shape), dtype=o0.dtype, device=o0.device)
        ages = torch.zeros(self.window, dtype=torch.float32, device=f0.device)
        valid = torch.zeros(self.window, dtype=torch.bool, device=f0.device)
        newest = self.entries[-1][0]
        for i, (tick, f, o) in enumerate(self.entries):
            frames[pad + i], objects[pad + i] = f, o
            ages[pad + i] = (newest - tick) / control_hz
            valid[pad + i] = True
        return frames[None], objects[None], ages[None], valid[None]


class VisionEventClassifier:
    """Wrapper around the two checkpoint modules, with the feature cache and the check decision.

    Same interface as ``StageClassifier`` (``enabled``, ``ready``, ``load``, ``reset``, ``predict``),
    plus ``last_events``. ``input_kind`` tells the caller which adapter input to pass.

    Attributes:
        checkpoint: checkpoint directory (``runtime.yaml: checkpoints.vision_classifier``).
        cfg: ``runtime.yaml: vision_classifier`` section (decision thresholds).
        device: torch device string.
        control_hz: control rate; ``every_n_ticks`` comes from it and the checkpoint's ``rate_hz``.
        meta: parsed ``meta.json``; None until ``load()``.
        encoder / temporal: TorchScript modules; None until ``load()``.
        cache: feature cache of the last ``window`` frames.
        check_low / check_high: three-way decision thresholds on the calibrated outcome probabilities.
        debouncer: per-check debouncing.
        last_prediction / last_events: most recent results, reused between inference ticks.
    """

    input_kind = "frame"
    has_wipe_steps = True          # VisionEvents.wipe_step_probs is set (the orchestrator's WipeTracker uses it)

    def __init__(
        self, checkpoint: str | None, cfg: dict[str, Any] | None = None, device: str = "cuda:0",
        control_hz: float = CONTROL_HZ,
    ) -> None:
        cfg = dict(cfg or {})
        self.checkpoint = checkpoint
        self.cfg = cfg
        self.device = device
        self.control_hz = float(control_hz)
        self.enabled = checkpoint is not None
        self.meta: dict[str, Any] | None = None
        self.encoder: Any = None
        self.temporal: Any = None
        self.window = 16
        self.rate_hz = 5.0
        self.every_n_ticks = max(1, int(round(self.control_hz / self.rate_hz)))
        self.temperatures: dict[str, float] = {}
        self.cache = FeatureCache(self.window)
        self.check_low = float(cfg.get("check_low", 0.2))
        self.check_high = float(cfg.get("check_high", 0.8))
        if not 0.0 <= self.check_low < self.check_high <= 1.0:
            raise ValueError(f"vision_classifier: need 0 <= check_low < check_high <= 1, got "
                             f"{self.check_low}, {self.check_high}")
        self.debouncer = CheckDebouncer(len(OUTCOME_CHECKS), int(cfg.get("check_debounce", 3)))
        self.last_prediction: StagePrediction | None = None
        self.last_events: VisionEvents | None = None
        self._checked_outputs = False

    @property
    def ready(self) -> bool:
        """True when both modules are loaded and predictions are real."""
        return bool(self.enabled and self.encoder is not None and self.temporal is not None)

    def load(self) -> None:
        """Read ``meta.json``, check it against this runtime, load both modules onto ``device``.

        Raises:
            FileNotFoundError: checkpoint directory or one of its files missing.
            ValueError: ``meta.json`` does not match the contract.
        """
        if not self.enabled:
            log.info("vision classifier: no checkpoint, the orchestrator uses the detectors only")
            return
        root = Path(str(self.checkpoint))
        files = {name: root / name for name in ("meta.json", "frame_encoder.pt", "temporal_heads.pt")}
        missing = [str(p) for p in files.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"vision classifier checkpoint incomplete, missing: {missing}")
        meta = json.loads(files["meta.json"].read_text(encoding="utf-8"))
        check_meta(meta)
        import torch

        self.meta = meta
        self.window = int(meta["window"])
        self.rate_hz = float(meta["rate_hz"])
        self.every_n_ticks = max(1, int(round(self.control_hz / self.rate_hz)))
        self.temperatures = {k: float(v) for k, v in (meta.get("temperatures") or {}).items()}
        self.cache = FeatureCache(self.window)
        self.encoder = torch.jit.load(str(files["frame_encoder.pt"]), map_location=self.device).eval()
        self.temporal = torch.jit.load(str(files["temporal_heads.pt"]), map_location=self.device).eval()
        log.info("vision classifier: %s, window %d at %.1f Hz", root, self.window, self.rate_hz)

    def reset(self) -> None:
        """Episode start: drop the cached frames, the last results and the check debouncing."""
        self.cache.clear()
        self.debouncer.reset()
        self.last_prediction = None
        self.last_events = None

    def predict(self, tick: int, inputs: dict[str, Any] | Callable[[], dict[str, Any]]) -> StagePrediction:
        """Return the prediction for this tick; on inference ticks encode the frame and run the heads.

        Args:
            tick: current control tick.
            inputs: ``ObservationAdapter.vision_frame_input()`` output, or a callable returning it.

        Returns:
            StagePrediction (uninformative while not ready). ``last_events`` is updated alongside.
        """
        if not self.ready:
            if self.last_prediction is None:
                self.last_prediction = uninformative_prediction()
            return self.last_prediction
        if self.last_prediction is not None and tick % self.every_n_ticks != 0:
            return self.last_prediction
        data = inputs() if callable(inputs) else inputs
        if not data:
            return self.last_prediction or uninformative_prediction()
        import torch

        frame_tick = int(data.get("tick", tick))
        with torch.inference_mode():
            images = {
                cam: torch.from_numpy(np.ascontiguousarray(data[f"images.{cam}"]))[None].to(self.device)
                for cam in VISION_IMAGE_HW
            }
            proprio = torch.from_numpy(np.ascontiguousarray(data["proprio"], dtype=np.float32))[None].to(self.device)
            enc = self.encoder(images, proprio)
            self.cache.push(frame_tick, enc["frame_token"][0], enc["object_tokens"][0])
            out = self.temporal(*self.cache.batch(self.control_hz))
            arrays = {k: out[k].detach().float().cpu().numpy()[0] for k in OUTPUT_SHAPES if k in out}
        self._check_output_shapes(arrays)
        pred, fields = decode_outputs(arrays, self.temperatures)
        outcome_ok = fields.pop("outcome_ok")
        raw = [three_way(float(p), self.check_low, self.check_high) for p in outcome_ok]
        self.last_events = VisionEvents(checks=self.debouncer.update(raw), tick=frame_tick, **fields)
        self.last_prediction = pred
        return pred

    def _check_output_shapes(self, arrays: dict[str, np.ndarray]) -> None:
        if self._checked_outputs:
            return
        for key, shape in OUTPUT_SHAPES.items():
            if key not in arrays:
                raise ValueError(f"vision classifier: temporal module returned no {key!r}")
            if tuple(arrays[key].shape) != shape:
                raise ValueError(f"vision classifier: {key} has shape {arrays[key].shape}, expected {shape}")
        self._checked_outputs = True
