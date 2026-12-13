"""Evaluate the vision event classifier the way the runtime uses it, with metrics per head.

    python3 scripts/eval_vision_classifier.py --cache CACHE --run RUN [--which best] [--split val]
    python3 scripts/eval_vision_classifier.py --cache CACHE --checkpoint RUN/export [--split val]

Both modes run the model over each cached sequence frame by frame, as the runtime does: frame k is the
newest frame of a window that holds the frames before it, front-padded at the sequence start, with ages
taken from the HDF5 steps.

    stream_eager    the training modules (``--run``). Frames are encoded in batches, then the windows
                    run in batches. Used for validation during training and for calibration.
    stream_runtime  an exported checkpoint (``--checkpoint``) through ``VisionEventClassifier`` itself:
                    the TorchScript modules, feature cache, temperatures and check debouncing of the
                    runtime, one frame at a time. This is the artifact the orchestrator loads.

Both give probabilities (after the temperatures) and the debounced three-way checks, and
``compute_metrics`` scores them against the labels. Frames are pooled over the sequences of the split.

    stage, phase         accuracy, macro F1, per-class recall, confusion, ECE (expected calibration
                         error), NLL
    progress             mean absolute error
    outcome (per check)  AUROC, accuracy at 0.5, Brier, ECE. On the debounced checks: false_success_rate
                         (share of label-false frames called success, which makes the orchestrator
                         advance too early), success precision / recall, unknown share, and latency from
                         the label's last rising edge to the first success (edges never detected = missed)
    lid                  angle MAE (normalised and degrees), share of errors inside 1 σ / 2 σ, lid_shut
                         accuracy / F1 / ECE
    object_state         accuracy, macro F1 and confusion per object
    object_xyz           mean distance (m) per object, where the labels have positions
    grasped              accuracy per hand, on frames where the hand holds something, false grasps
    contact              precision / recall / F1 / AUROC per contact
    wipe_step            accuracy, macro F1, per-class recall on the WIPE_CHAMBER frames of the labels
    wipe_tracker         the orchestrator's WipeTracker replayed on those frames: per sub-step, completions
                         before the label's (early: the orchestrator would believe a face is wiped that the
                         task has not credited), missed ones, and the delay after the label
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from astra.adapter.views import hwc_uint8_to_chw_float
from astra.orchestrator.vision_event_classifier import (
    CALIBRATED,
    CheckDebouncer,
    VisionEventClassifier,
    _sigmoid,
    _softmax,
    three_way,
)
from astra.orchestrator.wipe_tracker import SPONGE_CHAMBER_CONTACT, SPONGE_IN_HAND, SUBSTEPS, WipeTracker
from astra.types import (
    CONTACT_NAMES,
    OBJECT_STATE_CLASSES,
    OUTCOME_CHECKS,
    VISION_OBJECTS,
    WIPE_STEPS,
    CheckResult,
    Phase,
    Stage,
)

from .dataset import CAMERAS, CachedSequence, FrameCache

log = logging.getLogger(__name__)

CHECK_CODE = {CheckResult.SUCCESS: 1, CheckResult.UNKNOWN: 0, CheckResult.FAILURE: -1}
# Decision-layer defaults (runtime.yaml: vision_classifier).
CHECK_LOW, CHECK_HIGH, CHECK_DEBOUNCE = 0.2, 0.8, 3
# Calibrated head → (label key, loss kind) for the temperature fit.
CALIBRATION_TARGETS: dict[str, tuple[str, str]] = {
    "stage_logits": ("stage", "ce"), "phase_logits": ("phase", "ce"), "outcome_logits": ("outcome_ok", "bce"),
    "lid_shut_logit": ("lid_shut", "bce"), "object_state_logits": ("object_state", "ce"),
    "visible_logits": ("visible", "bce"), "grasped_logits": ("grasped", "ce"), "contact_logits": ("contact", "bce"),
    "wipe_step_logits": ("wipe_step", "ce"),
}
assert set(CALIBRATION_TARGETS) == set(CALIBRATED)


# ====================================================================== outputs → probabilities
def outputs_to_probs(out: dict[str, np.ndarray], temperatures: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    """Raw head outputs (N, ...) → probabilities, as ``decode_outputs`` computes them for one frame."""
    t = temperatures or {}

    def z(key: str) -> np.ndarray:
        return np.asarray(out[key], dtype=np.float64) / float(t.get(key, 1.0))

    return {
        "stage": _softmax(z("stage_logits")), "phase": _softmax(z("phase_logits")),
        "progress": np.clip(np.asarray(out["progress"], np.float32), 0.0, 1.0),
        "outcome": _sigmoid(z("outcome_logits")),
        "lid_angle": np.clip(np.asarray(out["lid_angle"], np.float32), 0.0, 1.0),
        "lid_sigma": np.exp(0.5 * np.asarray(out["lid_log_var"], np.float64)).astype(np.float32),
        "lid_shut": _sigmoid(z("lid_shut_logit")),
        "object_state": _softmax(z("object_state_logits")),
        "object_xyz": np.asarray(out["object_xyz"], np.float32),
        "visible": _sigmoid(z("visible_logits")),
        "grasped": _softmax(z("grasped_logits")),
        "contact": _sigmoid(z("contact_logits")),
        "wipe_step": _softmax(z("wipe_step_logits")),
    }


def debounced_checks(outcome: np.ndarray, low: float = CHECK_LOW, high: float = CHECK_HIGH,
                     debounce: int = CHECK_DEBOUNCE) -> np.ndarray:
    """(N, 6) outcome probabilities of one sequence → (N, 6) int8 debounced checks: 1 success, 0 unknown,
    -1 failure (runtime ``three_way`` + ``CheckDebouncer``)."""
    deb = CheckDebouncer(outcome.shape[1], debounce)
    out = np.zeros(outcome.shape, dtype=np.int8)
    for k, row in enumerate(outcome):
        out[k] = [CHECK_CODE[r] for r in deb.update([three_way(float(p), low, high) for p in row])]
    return out


# ====================================================================== running the model over sequences
def _autocast(device: Any, amp_dtype: Any) -> Any:
    import contextlib

    import torch

    if amp_dtype is None or torch.device(device).type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=amp_dtype)


def encode_sequence(encoder: Any, seq: CachedSequence, device: Any, amp_dtype: Any = None,
                    batch: int = 32) -> tuple[Any, Any]:
    """Frame encoder over every frame of ``seq`` → frame tokens (N, D), object tokens (N, 8, D), float32."""
    import torch

    fs, os_ = [], []
    with torch.no_grad():
        for a in range(0, len(seq), batch):
            idx = np.arange(a, min(len(seq), a + batch))
            images = {cam: torch.from_numpy(seq.store.get(cam, idx)).to(device).permute(0, 3, 1, 2).float().div_(255.0)
                      for cam in CAMERAS}
            proprio = torch.from_numpy(seq.proprio[idx]).float().to(device)
            with _autocast(device, amp_dtype):
                e = encoder(images, proprio)
            fs.append(e["frame_token"].float())
            os_.append(e["object_tokens"].float())
    return torch.cat(fs), torch.cat(os_)


def stream_eager(encoder: Any, temporal: Any, seq: CachedSequence, window: int, fps: float, device: Any,
                 amp_dtype: Any = None, frame_batch: int = 32, window_batch: int = 256) -> dict[str, np.ndarray]:
    """Raw head outputs (N, ...) for every frame of ``seq`` as the newest frame of its runtime window.

    The modules must be in eval mode (the caller sets it)."""
    import torch

    f, o = encode_sequence(encoder, seq, device, amp_dtype, frame_batch)
    n = len(seq)
    steps = torch.as_tensor(seq.steps, device=device)
    back = torch.arange(window - 1, -1, -1, device=device)
    parts: list[dict[str, np.ndarray]] = []
    with torch.no_grad():
        for a in range(0, n, window_batch):
            k = torch.arange(a, min(n, a + window_batch), device=device)
            idx = k[:, None] - back[None]
            valid = idx >= 0
            idxc = idx.clamp(min=0)
            ages = torch.where(valid, (steps[k][:, None] - steps[idxc]).float() / fps, torch.zeros((), device=device))
            frames = f[idxc] * valid[..., None]
            objects = o[idxc] * valid[..., None, None]
            with _autocast(device, amp_dtype):
                out = temporal(frames, objects, ages, valid)
            parts.append({key: v.float().cpu().numpy() for key, v in out.items()})
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def stream_runtime(clf: VisionEventClassifier, seq: CachedSequence) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Run the runtime wrapper over ``seq`` → (probabilities (N, ...), debounced checks (N, 6) int8).

    Ticks are the HDF5 steps relative to the first frame: every frame is an inference tick, and the
    wrapper computes the ages from the ticks and its ``control_hz`` (pass the cache's fps)."""
    rel = seq.steps - seq.steps[0]
    if np.any(rel % clf.every_n_ticks):
        raise ValueError(f"{seq.name}: frames are not on the classifier's inference ticks "
                         f"(every {clf.every_n_ticks} ticks)")
    clf.reset()
    rows: dict[str, list[Any]] = {k: [] for k in ("stage", "phase", "progress", "outcome", "lid_angle", "lid_sigma",
                                                   "lid_shut", "object_state", "object_xyz", "visible", "grasped",
                                                   "contact", "wipe_step")}
    checks = np.zeros((len(seq), len(OUTCOME_CHECKS)), dtype=np.int8)
    for k in range(len(seq)):
        frame: dict[str, Any] = {f"images.{cam}": hwc_uint8_to_chw_float(seq.store.get(cam, [k])[0]) for cam in CAMERAS}
        frame["proprio"] = seq.proprio[k].astype(np.float32)
        frame["tick"] = np.asarray(int(rel[k]))
        pred = clf.predict(int(rel[k]), frame)
        ev = clf.last_events
        if ev is None:
            raise RuntimeError("vision classifier returned no events (checkpoint not loaded?)")
        rows["stage"].append(pred.stage_probs)
        rows["phase"].append(pred.phase_probs)
        rows["progress"].append(pred.progress)
        rows["outcome"].append(pred.outcome_ok)
        rows["lid_angle"].append(pred.lid_open)
        rows["lid_sigma"].append(pred.lid_open_sigma)
        rows["lid_shut"].append(pred.lid_shut)
        rows["object_state"].append(np.stack([ev.object_state_probs[n] for n in OBJECT_STATE_CLASSES]))
        rows["object_xyz"].append(ev.object_xyz)
        rows["visible"].append(ev.object_visible)
        rows["grasped"].append(ev.grasped_probs)
        rows["contact"].append(ev.contact_probs)
        rows["wipe_step"].append(ev.wipe_step_probs)
        checks[k] = [CHECK_CODE[c] for c in ev.checks]
    return {k: np.asarray(v, dtype=np.float32) for k, v in rows.items()}, checks


@dataclass
class EvalResult:
    """Frames of several sequences, concatenated.

    Attributes:
        names / keys: sequence names and their cases.
        bounds: [start, end) rows of each sequence.
        labels: label arrays (N, ...).
        probs: probabilities (N, ...), see ``outputs_to_probs``.
        checks: (N, 6) int8 debounced checks.
        outputs: raw head outputs (N, ...) (eager runs only; for the temperature fit and the losses).
    """

    names: list[str]
    keys: list[str]
    bounds: list[tuple[int, int]]
    labels: dict[str, np.ndarray]
    probs: dict[str, np.ndarray]
    checks: np.ndarray
    outputs: dict[str, np.ndarray] | None = None


def _concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = set.intersection(*(set(p) for p in parts)) if parts else set()
    return {k: np.concatenate([p[k] for p in parts]) for k in sorted(keys)}


def _bounds(lengths: list[int]) -> list[tuple[int, int]]:
    ends = np.cumsum(lengths).tolist()
    return [(int(e - n), int(e)) for e, n in zip(ends, lengths)]


def evaluate_eager(encoder: Any, temporal: Any, sequences: list[CachedSequence], window: int, fps: float,
                   device: Any, amp_dtype: Any = None, temperatures: dict[str, float] | None = None,
                   check_low: float = CHECK_LOW, check_high: float = CHECK_HIGH,
                   check_debounce: int = CHECK_DEBOUNCE) -> EvalResult:
    """``stream_eager`` over ``sequences`` (modules put in eval mode and restored afterwards)."""
    modes = (encoder.training, temporal.training)
    encoder.eval()
    temporal.eval()
    try:
        outs, checks = [], []
        for s in sequences:
            out = stream_eager(encoder, temporal, s, window, fps, device, amp_dtype)
            outs.append(out)
            checks.append(debounced_checks(outputs_to_probs(out, temperatures)["outcome"], check_low, check_high,
                                           check_debounce))
    finally:
        encoder.train(modes[0])
        temporal.train(modes[1])
    outputs = _concat(outs)
    return EvalResult([s.name for s in sequences], [s.key for s in sequences], _bounds([len(s) for s in sequences]),
                      _concat([s.labels for s in sequences]), outputs_to_probs(outputs, temperatures),
                      np.concatenate(checks) if checks else np.zeros((0, len(OUTCOME_CHECKS)), np.int8), outputs)


def evaluate_runtime(clf: VisionEventClassifier, sequences: list[CachedSequence]) -> EvalResult:
    """``stream_runtime`` over ``sequences`` with a loaded ``VisionEventClassifier``."""
    probs, checks = [], []
    for i, s in enumerate(sequences):
        p, c = stream_runtime(clf, s)
        probs.append(p)
        checks.append(c)
        log.info("[%d/%d] %s: %d frames", i + 1, len(sequences), s.name, len(s))
    return EvalResult([s.name for s in sequences], [s.key for s in sequences], _bounds([len(s) for s in sequences]),
                      _concat([s.labels for s in sequences]), _concat(probs), np.concatenate(checks))


# ====================================================================== temperature scaling
def _nll(z: np.ndarray, y: np.ndarray, kind: str) -> float:
    if kind == "ce":
        z = z - z.max(-1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
        return float(-np.take_along_axis(logp, y[..., None].astype(np.int64), -1).mean())
    return float(np.mean(np.logaddexp(0.0, z) - y * z))       # BCE with logits


def fit_temperature(logits: np.ndarray, target: np.ndarray, kind: str,
                    bounds: tuple[float, float] = (0.05, 20.0)) -> tuple[float, float, float]:
    """Temperature T minimising the NLL of ``logits / T`` → (T, NLL at T = 1, NLL at T).

    Grid in log T, then golden-section refinement around the best grid point (the NLL is unimodal in T)."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(target).astype(np.int64 if kind == "ce" else np.float64)
    if kind == "ce":
        z, y = z.reshape(-1, z.shape[-1]), y.reshape(-1)
    else:
        z, y = z.reshape(-1), y.reshape(-1)
    grid = np.linspace(np.log(bounds[0]), np.log(bounds[1]), 41)
    losses = [_nll(z / np.exp(g), y, kind) for g in grid]
    i = int(np.argmin(losses))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    phi = (np.sqrt(5.0) - 1) / 2
    for _ in range(40):
        a, b = hi - phi * (hi - lo), lo + phi * (hi - lo)
        if _nll(z / np.exp(a), y, kind) < _nll(z / np.exp(b), y, kind):
            hi = b
        else:
            lo = a
    t = float(np.exp((lo + hi) / 2))
    return t, _nll(z, y, kind), _nll(z / t, y, kind)


def fit_temperatures(outputs: dict[str, np.ndarray], labels: dict[str, np.ndarray],
                     min_samples: int = 50) -> tuple[dict[str, float], dict[str, Any]]:
    """One temperature per calibrated head whose labels are present → (temperatures, report).

    Heads with fewer than ``min_samples`` frames or a single class keep T = 1."""
    temps: dict[str, float] = {}
    report: dict[str, Any] = {}
    for head, (key, kind) in CALIBRATION_TARGETS.items():
        if head not in outputs or key not in labels:
            continue
        z, y = outputs[head], labels[key]
        if len(y) < min_samples or len(np.unique(y)) < 2:
            report[head] = {"skipped": f"{len(y)} frames, {len(np.unique(y))} class(es)"}
            continue
        t, before, after = fit_temperature(z, y, kind)
        temps[head] = round(t, 4)
        report[head] = {"temperature": round(t, 4), "nll_before": round(before, 5), "nll_after": round(after, 5)}
    return temps, report


# ====================================================================== metrics
def _acc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(y == p)) if len(y) else float("nan")


def _confusion(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(y.astype(np.int64) * k + p.astype(np.int64), minlength=k * k).reshape(k, k)


def _macro_f1(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(np.float64)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    present = cm.sum(1) > 0                                  # classes that occur in the labels
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)[present])) if present.any() else float("nan")


def _recall(cm: np.ndarray) -> list[float | None]:
    return [float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None for i in range(len(cm))]


def _auroc(score: np.ndarray, y: np.ndarray) -> float | None:
    """Area under the ROC curve (Mann-Whitney, ties averaged); None with one class only."""
    y = np.asarray(y, dtype=bool)
    pos, n = int(y.sum()), len(y)
    if pos == 0 or pos == n:
        return None
    order = np.argsort(score, kind="mergesort")
    _, inv, cnt = np.unique(np.asarray(score)[order], return_inverse=True, return_counts=True)
    ranks = np.empty(n)
    ranks[order] = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((ranks[y].sum() - pos * (pos + 1) / 2.0) / (pos * (n - pos)))


def _ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    if len(conf) == 0:
        return float("nan")
    b = np.minimum((conf * bins).astype(np.int64), bins - 1)
    n = np.bincount(b, minlength=bins)
    gap = np.abs(np.bincount(b, correct.astype(np.float64), bins) - np.bincount(b, conf, bins))
    return float(gap.sum() / max(n.sum(), 1))


def _binary(p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    p, y = np.asarray(p, np.float64).reshape(-1), np.asarray(y, bool).reshape(-1)
    pred = p >= 0.5
    tp, fp, fn = int(np.sum(pred & y)), int(np.sum(pred & ~y)), int(np.sum(~pred & y))
    return {
        "positive_rate": float(y.mean()), "acc": _acc(y, pred), "auroc": _auroc(p, y),
        "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None, "brier": float(np.mean((p - y) ** 2)),
        "ece": _ece(np.where(pred, p, 1 - p), pred == y),
    }


def _multiclass(probs: np.ndarray, y: np.ndarray, names: list[str]) -> dict[str, Any]:
    y = y.astype(np.int64)
    pred = probs.argmax(-1)
    cm = _confusion(y, pred, len(names))
    conf = probs.max(-1)
    p_true = np.take_along_axis(probs, y[..., None], -1)[..., 0]
    return {"acc": _acc(y, pred), "macro_f1": _macro_f1(cm), "nll": float(-np.mean(np.log(np.clip(p_true, 1e-12, 1)))),
            "ece": _ece(conf, pred == y), "recall": dict(zip(names, _recall(cm))), "classes": names,
            "confusion": cm.tolist()}


def _latency(y: np.ndarray, d: np.ndarray, bounds: list[tuple[int, int]], rate_hz: float) -> dict[str, Any]:
    """From the last false → true edge of the label in each sequence to the first debounced success
    during that true run; ``missed`` = edges never answered with a success."""
    lat, missed = [], 0
    for a, b in bounds:
        ys, ds = y[a:b], d[a:b]
        edges = np.flatnonzero(ys[1:] & ~ys[:-1]) + 1
        if edges.size == 0:
            continue
        e = int(edges[-1])
        off = np.flatnonzero(~ys[e:])
        end = e + int(off[0]) if off.size else len(ys)
        hit = np.flatnonzero(ds[e:end] == 1)
        if hit.size:
            lat.append(hit[0] / rate_hz)
        else:
            missed += 1
    return {"edges": len(lat) + missed, "missed": missed,
            "median_s": float(np.median(lat)) if lat else None, "mean_s": float(np.mean(lat)) if lat else None,
            "max_s": float(np.max(lat)) if lat else None}


def wipe_tracker_metrics(res: EvalResult, rate_hz: float, tracker_cfg: dict[str, Any] | None = None,
                         tail_s: float = 2.0) -> dict[str, Any]:
    """Replay the WipeTracker over the WIPE_CHAMBER frames of each sequence (label stage, as the
    orchestrator would be in that stage) and compare its completions with the labels' ``wipe_done``.

    The replay runs ``tail_s`` past the end of the label stage: the label stage ends as soon as the task
    credits the last face, while the orchestrator stays in WIPE_CHAMBER until the tracker's dwell is met."""
    stage, done = res.labels["stage"], res.labels["wipe_done"].astype(bool)
    pw = res.probs["wipe_step"]
    in_hand = res.probs["object_state"][:, list(OBJECT_STATE_CLASSES).index("sponge"), SPONGE_IN_HAND]
    contact = (
        res.probs["contact"][:, SPONGE_CHAMBER_CONTACT]
        if "contact" in res.probs
        else np.ones(len(pw), dtype=np.float32)
    )
    per: dict[str, dict[str, list]] = {s: {"lat": [], "early": [], "missed": []} for s in (*SUBSTEPS, "all")}
    seqs = 0
    for a, b in res.bounds:
        frames = np.flatnonzero(stage[a:b] == int(Stage.WIPE_CHAMBER)) + a
        if frames.size == 0:
            continue
        seqs += 1
        tr = WipeTracker(tracker_cfg, control_hz=rate_hz, rate_hz=rate_hz)       # one tick per frame
        got: dict[str, int] = {}
        end = min(b, int(frames[-1]) + 1 + round(tail_s * rate_hz))
        for k in range(int(frames[0]), end):
            for step in tr.update_probs(k, pw[k], float(in_hand[k]), float(contact[k])):
                got[step] = k
            if tr.all_done and "all" not in got:
                got["all"] = k
        want = {s: (int(np.argmax(done[a:b, i])) + a if done[a:b, i].any() else None) for i, s in enumerate(SUBSTEPS)}
        want["all"] = int(np.argmax(done[a:b].all(1))) + a if done[a:b].all(1).any() else None
        for s, w in want.items():
            g = got.get(s)
            if g is not None and (w is None or g < w):
                per[s]["early"].append((w - g) / rate_hz if w is not None else None)
            elif w is not None and g is None:
                per[s]["missed"].append(1)
            elif g is not None:
                per[s]["lat"].append((g - w) / rate_hz)
    out: dict[str, Any] = {"sequences": seqs}
    for s, r in per.items():
        lat = r["lat"]
        out[s] = {"on_time": len(lat), "early": len(r["early"]), "missed": len(r["missed"]),
                  "early_lead_max_s": max((x for x in r["early"] if x is not None), default=None),
                  "delay_median_s": float(np.median(lat)) if lat else None,
                  "delay_max_s": float(np.max(lat)) if lat else None}
    return out


def compute_metrics(res: EvalResult, rate_hz: float) -> dict[str, Any]:
    """Metrics of every head that has labels (see the module docstring)."""
    lab, pr = res.labels, res.probs
    n = len(res.checks)
    m: dict[str, Any] = {"frames": int(n), "sequences": len(res.bounds), "cases": len(set(res.keys))}
    if n == 0:
        return m
    if "stage" in lab:
        m["stage"] = _multiclass(pr["stage"], lab["stage"], [s.name for s in Stage])
    if "phase" in lab:
        m["phase"] = _multiclass(pr["phase"], lab["phase"], [p.name for p in Phase])
    if "progress" in lab:
        m["progress"] = {"mae": float(np.mean(np.abs(pr["progress"] - lab["progress"])))}
    if "outcome_ok" in lab:
        aux = lab["aux_valid"].astype(bool) if "aux_valid" in lab else np.ones(n, dtype=bool)
        if aux.any():
            out = {}
            for c, name in enumerate(OUTCOME_CHECKS):
                y = lab["outcome_ok"][:, c].astype(bool)
                d = res.checks[:, c]
                r = _binary(pr["outcome"][aux, c], y[aux])
                ya, da = y[aux], d[aux]
                r.update({
                    "false_success_rate": float(np.mean(da[~ya] == 1)) if (~ya).any() else None,
                    "success_precision": float(np.mean(ya[da == 1])) if (da == 1).any() else None,
                    "success_recall": float(np.mean(da[ya] == 1)) if ya.any() else None,
                    "failure_on_true_rate": float(np.mean(da[ya] == -1)) if ya.any() else None,
                    "unknown_rate": float(np.mean(da == 0)),
                    "latency": _latency(y, d, res.bounds, rate_hz),
                })
                out[name] = r
            m["outcome"] = out
    if "lid_angle" in lab:
        aux = lab["aux_valid"].astype(bool) if "aux_valid" in lab else np.ones(n, dtype=bool)
        if aux.any():
            err = np.abs(pr["lid_angle"][aux] - lab["lid_angle"][aux])
            m["lid"] = {"mae": float(err.mean()), "mae_deg": float(err.mean() * 90.0),
                        "rmse": float(np.sqrt(np.mean(err ** 2))),
                        "within_1sigma": float(np.mean(err <= pr["lid_sigma"][aux])),
                        "within_2sigma": float(np.mean(err <= 2 * pr["lid_sigma"][aux]))}
            if "lid_shut" in lab:
                m["lid"]["shut"] = _binary(pr["lid_shut"][aux], lab["lid_shut"][aux])
    if "object_state" in lab:
        aux = lab["aux_valid"].astype(bool) if "aux_valid" in lab else np.ones(n, dtype=bool)
        if aux.any():
            m["object_state"] = {
                name: _multiclass(pr["object_state"][aux, i], lab["object_state"][aux, i], list(classes))
                for i, (name, classes) in enumerate(OBJECT_STATE_CLASSES.items())
            }
    if "object_xyz" in lab:
        aux = lab["aux_valid"].astype(bool) if "aux_valid" in lab else np.ones(n, dtype=bool)
        dist = np.linalg.norm(pr["object_xyz"] - lab["object_xyz"], axis=-1)
        mask = (lab.get("xyz_mask", np.ones(dist.shape, bool)).astype(bool)) & aux[:, None]
        if mask.any():
            per = {name: (float(dist[mask[:, i], i].mean()) if mask[:, i].any() else None)
                   for i, name in enumerate(VISION_OBJECTS)}
            m["object_xyz"] = {"mean_m": float(dist[mask].mean()), "per_object_m": per,
                               "frames_with_positions": int(mask.any(1).sum())}
    if "visible" in lab:
        aux = lab["aux_valid"].astype(bool) if "aux_valid" in lab else np.ones(n, dtype=bool)
        mask = (lab.get("visible_mask", np.ones(lab["visible"].shape, bool)).astype(bool)) & aux[:, None]
        if mask.any():
            m["visible"] = _binary(pr["visible"][mask], lab["visible"][mask])
    if "grasped" in lab:
        aux = lab["aux_valid"].astype(bool) if "aux_valid" in lab else np.ones(n, dtype=bool)
        if aux.any():
            names = ["none", *VISION_OBJECTS]
            g = {}
            for h, hand in enumerate(("left", "right")):
                y = lab["grasped"][aux, h].astype(np.int64)
                pred = pr["grasped"][aux, h].argmax(-1)
                r = _multiclass(pr["grasped"][aux, h], y, names)
                r["acc_holding"] = _acc(y[y > 0], pred[y > 0]) if (y > 0).any() else None
                r["false_grasp_rate"] = float(np.mean(pred[y == 0] > 0)) if (y == 0).any() else None
                g[hand] = r
            m["grasped"] = g
    if "contact" in lab:
        aux = lab["aux_valid"].astype(bool) if "aux_valid" in lab else np.ones(n, dtype=bool)
        if aux.any():
            m["contact"] = {name: _binary(pr["contact"][aux, c], lab["contact"][aux, c]) for c, name in enumerate(CONTACT_NAMES)}
    if "wipe_step" in lab and "wipe_step" in pr and "stage" in lab:
        w = lab["stage"] == int(Stage.WIPE_CHAMBER)
        if w.any():
            m["wipe_step"] = _multiclass(pr["wipe_step"][w], lab["wipe_step"][w], list(WIPE_STEPS))
            m["wipe_step"]["acc_all_frames"] = _acc(lab["wipe_step"].astype(np.int64), pr["wipe_step"].argmax(-1))
            if "wipe_done" in lab and "object_state" in pr:
                m["wipe_tracker"] = wipe_tracker_metrics(res, rate_hz)
        # Combined 14-class instruction metrics (0..13) when using the 9-class WIPE_STEPS vocabulary
        if len(WIPE_STEPS) == 9:
            m["task_14"] = _task14_metrics(pr["stage"], pr["wipe_step"], lab["stage"], lab["wipe_step"])
    return m


def _task14_metrics(stage_probs: np.ndarray, wipe_probs: np.ndarray, stage_true: np.ndarray,
                    wipe_true: np.ndarray) -> dict[str, Any]:
    """Combined 14-class instruction accuracy/F1 (0..13) from (stage_probs, wipe_step_probs)."""
    names = [
        "0_lift_lid", "1_extract", "2_pack", "3_pick_table",
        "4_wipe_left", "5_wipe_right", "6_wipe_floor", "7_wipe_near", "8_wipe_far",
        "9_pick_chamber", "10_put_down", "11_unbox_place", "12_close_lid", "13_done",
    ]
    # WIPE_STEPS indices 1..8 -> dataset task_index:
    # 1:pickup_table->3, 2:x_neg(left)->4, 3:x_pos(right)->5, 4:y_neg(near)->7,
    # 5:y_pos(far)->8, 6:floor->6, 7:pickup_chamber->9, 8:put_down->10
    wipe_to_task = {1: 3, 2: 4, 3: 5, 4: 7, 5: 8, 6: 6, 7: 9, 8: 10}
    n = len(stage_true)
    p14 = np.zeros((n, 14), dtype=np.float64)
    p14[:, 0:3] = stage_probs[:, 0:3]
    p14[:, 11:14] = stage_probs[:, 4:7]
    pw_sub = wipe_probs[:, 1:9].astype(np.float64)
    pw_norm = pw_sub / np.maximum(pw_sub.sum(axis=1, keepdims=True), 1e-12)
    p_wipe = stage_probs[:, 3:4].astype(np.float64)
    for wi, ti in wipe_to_task.items():
        p14[:, ti] = p_wipe[:, 0] * pw_norm[:, wi - 1]

    y14 = np.full(n, -1, dtype=np.int64)
    s = stage_true.astype(np.int64)
    w = wipe_true.astype(np.int64)
    for st, ti in ((0, 0), (1, 1), (2, 2), (4, 11), (5, 12), (6, 13)):
        y14[s == st] = ti
    for wi, ti in wipe_to_task.items():
        y14[(s == 3) & (w == wi)] = ti
    valid = y14 >= 0
    if not valid.any():
        return {}
    return _multiclass(p14[valid], y14[valid], names)


def _mean(xs: list[Any]) -> float | None:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(xs)) if xs else None


def summarize(m: dict[str, Any]) -> dict[str, float | None]:
    """A few headline numbers of ``compute_metrics`` (for logs and model comparison)."""
    s: dict[str, float | None] = {}
    if "stage" in m:
        s["stage_acc"], s["stage_f1"] = m["stage"]["acc"], m["stage"]["macro_f1"]
    if "phase" in m:
        s["phase_acc"] = m["phase"]["acc"]
    if "progress" in m:
        s["progress_mae"] = m["progress"]["mae"]
    if "outcome" in m:
        o = m["outcome"].values()
        s["outcome_auroc"] = _mean([r["auroc"] for r in o])
        s["false_success_max"] = max((r["false_success_rate"] or 0.0) for r in o)
        s["latency_median_s"] = _mean([r["latency"]["median_s"] for r in o])
    if "lid" in m:
        s["lid_mae_deg"] = m["lid"]["mae_deg"]
        if "shut" in m["lid"]:
            s["lid_shut_f1"] = m["lid"]["shut"]["f1"]
    if "object_state" in m:
        s["object_state_acc"] = _mean([r["acc"] for r in m["object_state"].values()])
    if "object_xyz" in m:
        s["xyz_m"] = m["object_xyz"]["mean_m"]
    if "grasped" in m:
        s["grasped_acc"] = _mean([r["acc"] for r in m["grasped"].values()])
    if "contact" in m:
        s["contact_f1"] = _mean([r["f1"] for r in m["contact"].values()])
    if "wipe_step" in m:
        s["wipe_step_acc"], s["wipe_step_f1"] = m["wipe_step"]["acc"], m["wipe_step"]["macro_f1"]
    if "task_14" in m and m["task_14"]:
        s["task14_acc"], s["task14_f1"] = m["task_14"]["acc"], m["task_14"]["macro_f1"]
    if "wipe_tracker" in m:
        t = m["wipe_tracker"]
        s["wipe_early"] = float(sum(t[k]["early"] for k in SUBSTEPS))
        s["wipe_all_missed"] = float(t["all"]["missed"])
        s["wipe_all_delay_s"] = t["all"]["delay_median_s"]
    return s


def _f(x: Any, nd: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def format_report(m: dict[str, Any]) -> str:
    """Readable text of ``compute_metrics``."""
    L = [f"{m['frames']} frames, {m['sequences']} sequences, {m['cases']} cases"]
    for key in ("stage", "phase"):
        if key in m:
            r = m[key]
            L.append(f"{key:<8} acc {_f(r['acc'])}  macro-F1 {_f(r['macro_f1'])}  ECE {_f(r['ece'])}  NLL {_f(r['nll'])}")
            L.append("         recall " + "  ".join(f"{c}={_f(v, 2)}" for c, v in r["recall"].items()))
    if "progress" in m:
        L.append(f"progress MAE {_f(m['progress']['mae'])}")
    if "outcome" in m:
        L.append("outcome checks      AUROC  acc    ECE    false-succ  succ-prec  unknown  latency(med s)  missed")
        for name, r in m["outcome"].items():
            lat = r["latency"]
            L.append(f"  {name:<18}{_f(r['auroc']):>6} {_f(r['acc']):>6} {_f(r['ece']):>6} "
                     f"{_f(r['false_success_rate']):>10} {_f(r['success_precision']):>10} {_f(r['unknown_rate']):>8} "
                     f"{_f(lat['median_s'], 2):>14} {lat['missed']:>4}/{lat['edges']}")
    if "lid" in m:
        r = m["lid"]
        L.append(f"lid      MAE {_f(r['mae_deg'], 2)}°  in 1σ {_f(r['within_1sigma'], 2)}  in 2σ {_f(r['within_2sigma'], 2)}"
                 + (f"  shut F1 {_f(r['shut']['f1'])} acc {_f(r['shut']['acc'])}" if "shut" in r else ""))
    if "object_state" in m:
        L.append("object   " + "  ".join(f"{n} acc {_f(r['acc'])} F1 {_f(r['macro_f1'])}" for n, r in m["object_state"].items()))
    if "object_xyz" in m:
        r = m["object_xyz"]
        L.append(f"xyz      mean {_f(r['mean_m'])} m  " + "  ".join(
            f"{n}={_f(v)}" for n, v in r["per_object_m"].items() if v is not None))
    if "grasped" in m:
        L.append("grasped  " + "  ".join(f"{h} acc {_f(r['acc'])} holding {_f(r['acc_holding'])} false {_f(r['false_grasp_rate'])}"
                                         for h, r in m["grasped"].items()))
    if "contact" in m:
        L.append("contact  " + "  ".join(f"{n} P {_f(r['precision'], 2)} R {_f(r['recall'], 2)} F1 {_f(r['f1'], 2)}"
                                         for n, r in m["contact"].items()))
    if "wipe_step" in m:
        r = m["wipe_step"]
        L.append(f"wipe     acc {_f(r['acc'])}  macro-F1 {_f(r['macro_f1'])}  ECE {_f(r['ece'])} (WIPE_CHAMBER frames)")
        L.append("         recall " + "  ".join(f"{c}={_f(v, 2)}" for c, v in r["recall"].items()))
    if "task_14" in m and m["task_14"]:
        r = m["task_14"]
        L.append(f"task_14  acc {_f(r['acc'])}  macro-F1 {_f(r['macro_f1'])}  ECE {_f(r['ece'])} (all 14 instructions)")
        L.append("         recall " + "  ".join(f"{c}={_f(v, 2)}" for c, v in r["recall"].items()))
    if "wipe_tracker" in m:
        t = m["wipe_tracker"]
        L.append(f"wipe tracker ({t['sequences']} seq)  on-time  early  missed  delay(med s)  delay(max s)")
        for k in (*SUBSTEPS, "all"):
            r = t[k]
            L.append(f"  {k:<16}{r['on_time']:>9}{r['early']:>7}{r['missed']:>8}{_f(r['delay_median_s'], 2):>14}"
                     f"{_f(r['delay_max_s'], 2):>14}")
    return "\n".join(L)


def per_sequence(res: EvalResult, rate_hz: float) -> list[dict[str, Any]]:
    """Headline numbers per sequence (to find the episodes the model gets wrong)."""
    out = []
    for name, key, (a, b) in zip(res.names, res.keys, res.bounds):
        part = EvalResult([name], [key], [(0, b - a)], {k: v[a:b] for k, v in res.labels.items()},
                          {k: v[a:b] for k, v in res.probs.items()}, res.checks[a:b])
        out.append({"sequence": name, "case": key, "frames": b - a, **summarize(compute_metrics(part, rate_hz))})
    return out


# ====================================================================== CLI
def _decision_defaults() -> tuple[float, float, int]:
    """check_low / check_high / check_debounce of runtime.yaml (the values the orchestrator runs with)."""
    try:
        import yaml

        cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "runtime.yaml").read_text())
        v = cfg.get("vision_classifier") or {}
        return float(v.get("check_low", CHECK_LOW)), float(v.get("check_high", CHECK_HIGH)), int(
            v.get("check_debounce", CHECK_DEBOUNCE))
    except Exception:  # noqa: BLE001 - no yaml or no config: the documented defaults
        return CHECK_LOW, CHECK_HIGH, CHECK_DEBOUNCE


def build_parser() -> argparse.ArgumentParser:
    low, high, deb = _decision_defaults()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True, help="frame cache (prepare_vision_dataset.py)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="training run directory (eager modules of --which)")
    src.add_argument("--checkpoint", type=Path, help="exported runtime checkpoint (through VisionEventClassifier)")
    ap.add_argument("--which", default="best", choices=("best", "last"), help="checkpoint of --run")
    ap.add_argument("--split", default="val", choices=("val", "train", "all"),
                    help="cases: the run's split (--run), the val cases in meta.json (--checkpoint), or all")
    ap.add_argument("--no-temperatures", action="store_true",
                    help="--run: ignore RUN/calibration.json (raw probabilities)")
    ap.add_argument("--max-sequences", type=int, default=0, help="evaluate at most this many sequences (0 = all)")
    ap.add_argument("--device", default=None, help="torch device [cuda:0 if available, else cpu]")
    ap.add_argument("--amp", default="off", choices=("off", "bf16", "fp16"),
                    help="--run: autocast dtype (off = float32, as the exported checkpoint runs)")
    ap.add_argument("--check-low", type=float, default=low, help=f"[runtime.yaml: {low}]")
    ap.add_argument("--check-high", type=float, default=high, help=f"[runtime.yaml: {high}]")
    ap.add_argument("--check-debounce", type=int, default=deb, help=f"[runtime.yaml: {deb}]")
    ap.add_argument("--per-sequence", action="store_true", help="also report headline numbers per sequence")
    ap.add_argument("--out", type=Path, help="report JSON [RUN or CHECKPOINT/eval_<split>.json]")
    return ap


def select_cases(cache: FrameCache, split: str, val_cases: list[str] | None,
                 train_cases: list[str] | None = None) -> list[str]:
    all_cases = cache.cases()
    if split == "all":
        return all_cases
    if val_cases is None:
        raise SystemExit(f"--split {split}: no split recorded (use --split all)")
    if split == "val":
        return [c for c in all_cases if c in set(val_cases)]
    return [c for c in all_cases if c in set(train_cases)] if train_cases is not None else \
        [c for c in all_cases if c not in set(val_cases)]


def main(argv: list[str] | None = None) -> dict[str, Any]:
    import torch

    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    cache = FrameCache(args.cache)
    t0 = time.time()
    info: dict[str, Any] = {"cache": str(args.cache), "split": args.split, "device": device,
                            "check_low": args.check_low, "check_high": args.check_high,
                            "check_debounce": args.check_debounce}
    if args.run is not None:
        from .train import load_trained

        path = args.run / f"{args.which}.pt"
        encoder, temporal, ckpt = load_trained(path, device)
        split = ckpt.get("split") or {}
        cases = select_cases(cache, args.split, split.get("val"), split.get("train"))
        temps: dict[str, float] = {}
        calib = args.run / "calibration.json"
        if not args.no_temperatures and calib.is_file():
            temps = json.loads(calib.read_text(encoding="utf-8")).get("temperatures", {})
        seqs = cache.load(cases, args.max_sequences or None)
        if not seqs:
            raise SystemExit("no sequences to evaluate")
        amp = {"off": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.amp]
        res = evaluate_eager(encoder, temporal, seqs, encoder.cfg.window, cache.fps, device, amp, temps,
                             args.check_low, args.check_high, args.check_debounce)
        info.update(source=str(path), mode="eager", temperatures=temps, epoch=ckpt["state"].get("epoch"))
        out_path = args.out or args.run / f"eval_{args.split}.json"
    else:
        meta = json.loads((args.checkpoint / "meta.json").read_text(encoding="utf-8"))
        if float(meta["rate_hz"]) != cache.rate_hz:
            raise SystemExit(f"checkpoint at {meta['rate_hz']} Hz, cache at {cache.rate_hz} Hz")
        training = meta.get("training") or {}
        cases = select_cases(cache, args.split, training.get("val_cases"))
        clf = VisionEventClassifier(str(args.checkpoint), {"check_low": args.check_low, "check_high": args.check_high,
                                                           "check_debounce": args.check_debounce},
                                    device=device, control_hz=cache.fps)
        clf.load()
        if clf.every_n_ticks != cache.stride:
            raise SystemExit(f"classifier runs every {clf.every_n_ticks} ticks, the cache keeps every {cache.stride}")
        seqs = cache.load(cases, args.max_sequences or None)
        if not seqs:
            raise SystemExit("no sequences to evaluate")
        res = evaluate_runtime(clf, seqs)
        info.update(source=str(args.checkpoint), mode="runtime", temperatures=clf.temperatures,
                    export_device=training.get("export_device"))
        out_path = args.out or args.checkpoint / f"eval_{args.split}.json"
    metrics = compute_metrics(res, cache.rate_hz)
    report: dict[str, Any] = {**info, "seconds": round(time.time() - t0, 1), "summary": summarize(metrics),
                              "metrics": metrics}
    if args.per_sequence:
        report["per_sequence"] = per_sequence(res, cache.rate_hz)
    print(format_report(metrics))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"report: {out_path}")
    return report
