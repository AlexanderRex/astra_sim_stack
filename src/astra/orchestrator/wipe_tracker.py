"""WIPE_CHAMBER sub-step tracker: which sub-steps of the wipe are done so far.

Purpose
-------
The task credits the wipe per sub-step (scoring points 4a and 4b): pick up the sponge, then touch each of
the five chamber faces (walls x-, x+, y-, y+ and the floor), in any order, for ≥ 0.5 s in one go. The
stage flag needs all six. The vision event classifier says which sub-step is happening *now*
(``VisionEvents.wipe_step_probs``); it cannot remember a face wiped a minute ago (its window is ~3 s).
This tracker keeps that memory and tells the orchestrator when the wipe is complete.

Rules per classifier result (5 Hz):
    sponge_pickup  done when the sponge is seen in hand (``object_state_probs["sponge"]`` "in_hand"
                   ≥ ``wipe_pickup_prob``) on ``wipe_pickup_frames`` results in a row, or when any face is
                   done (a face cannot be wiped without the sponge).
    each face      done when its probability stays ≥ ``wipe_step_prob`` AND ``contact_probs["sponge_chamber"]``
                   stays ≥ ``wipe_contact_prob`` for ≥ ``wipe_face_dwell_s`` without a gap (each result stands
                   for one classifier period). The contact gate prevents approach/transit frames from starting
                   the dwell timer before the sponge touches the chamber. The task's own timer also restarts
                   when contact breaks; the dwell is set above its 0.5 s for margin.
Done sub-steps stay done for the whole episode, also across retries of the stage: the task latches its
points too. ``reset()`` at episode start.

Inputs:  ``VisionEvents`` of each new classifier result, while the orchestrator is in WIPE_CHAMBER.
Outputs: ``done`` per sub-step, ``all_done``, ``remaining``, ``done_tick``.
Config:  ``runtime.yaml: orchestrator`` keys ``wipe_step_prob``, ``wipe_contact_prob``, ``wipe_face_dwell_s``,
         ``wipe_pickup_prob``, ``wipe_pickup_frames``.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from astra.types import (
    CONTACT_NAMES,
    CONTROL_HZ,
    OBJECT_STATE_CLASSES,
    STATE_LEFT_EEF_WORLD,
    STATE_RIGHT_EEF_WORLD,
    VISION_OBJECTS,
    WIPE_FACES,
    WIPE_STEPS,
    CanonicalObs,
    EventState,
    VisionEvents,
)

log = logging.getLogger(__name__)

SUBSTEPS: tuple[str, ...] = ("sponge_pickup_table", *WIPE_FACES)  # initial table pickup, then the five faces
SPONGE_ON_TABLE = OBJECT_STATE_CLASSES["sponge"].index("on_table")
SPONGE_IN_HAND = OBJECT_STATE_CLASSES["sponge"].index("in_hand")
SPONGE_IN_CHAMBER = OBJECT_STATE_CLASSES["sponge"].index("in_chamber")
SPONGE_CHAMBER_CONTACT = CONTACT_NAMES.index("sponge_chamber")
SPONGE_OBJECT_INDEX = VISION_OBJECTS.index("sponge")
CHAMBER_OBJECT_INDEX = VISION_OBJECTS.index("chamber")

# Language prompts for WIPE_CHAMBER sub-steps (match 14-instruction dataset meta/tasks.jsonl word for word).
WIPE_STEP_PROMPTS: dict[str, str] = {
    "sponge_pickup_table": "Pick up the sponge on table",
    "wall_x_neg": "Wipe left wall",
    "wall_x_pos": "Wipe right wall",
    "wall_y_neg": "Wipe near wall",
    "wall_y_pos": "Wipe far wall",
    "floor": "Wipe floor",
    "sponge_pickup_chamber": "Pick up the sponge in chamber",
    "put_sponge_down": "Put the sponge down",
}

# Chamber cavity geometry in world frame (matches scripts/compute_stage_flags.py & scripts/relabel_dataset_v4.py).
CHAMBER_REF_DEFAULT: tuple[float, float, float] = (-0.52236, -0.24907, 0.98940)
CHAMBER_INNER_HALF_X: float = 0.344
CHAMBER_INNER_HALF_Y: float = 0.347
CHAMBER_FLOOR_BELOW_PART_M: float = 0.183
CHAMBER_INNER_HEIGHT_M: float = 0.30
SPONGE_TOOL_OFFSET_LOCAL: tuple[float, float, float] = (-0.2814, 0.0, 0.0)

DEFAULTS: dict[str, Any] = {
    "wipe_step_prob": 0.7,
    "wipe_contact_prob": 0.5,
    "wipe_face_dwell_s": 1.0,
    "wipe_pickup_prob": 0.8,
    "wipe_pickup_frames": 3,
    "wipe_drop_prob": 0.25,
    "wipe_drop_frames": 2,
    "wipe_side_budget_s": 15.0,
    "wipe_chamber_ref": CHAMBER_REF_DEFAULT,
}


class WipeTracker:
    """Latched completion of the WIPE_CHAMBER sub-steps from the classifier's per-frame sub-step.

    Attributes:
        step_prob: face probability that counts as touching that face.
        contact_prob: ``sponge_chamber`` contact probability required for face dwell (0 disables gate).
        face_dwell_s: continuous touching needed for a face.
        pickup_prob / pickup_frames: sponge-in-hand probability and results in a row for the pickup.
        control_hz: tick rate (ticks → seconds).
        frame_s: classifier period; each result stands for this long.
        done: sub-step → done.
        done_tick: sub-step → control tick of the result that completed it.
        run_start: face → tick of the first result of the current touching run (None when not touching).
        pickup_run: sponge-in-hand results in a row.
        last_tick: tick of the last result used (each result is used once).
    """

    def __init__(self, cfg: dict[str, Any] | None = None, control_hz: float = CONTROL_HZ, rate_hz: float = 5.0) -> None:
        c = {**DEFAULTS, **{k: v for k, v in (cfg or {}).items() if k in DEFAULTS}}
        self.step_prob = float(c["wipe_step_prob"])
        self.contact_prob = float(c["wipe_contact_prob"])
        self.face_dwell_s = float(c["wipe_face_dwell_s"])
        self.pickup_prob = float(c["wipe_pickup_prob"])
        self.pickup_frames = max(1, int(c["wipe_pickup_frames"]))
        self.control_hz = float(control_hz)
        self.frame_s = 1.0 / float(rate_hz)
        self.reset()

    def reset(self) -> None:
        """Episode start: nothing done."""
        self.done: dict[str, bool] = {s: False for s in SUBSTEPS}
        self.done_tick: dict[str, int] = {}
        self.run_start: dict[str, int | None] = {f: None for f in WIPE_FACES}
        self.pickup_run = 0
        self.last_tick: int | None = None

    @property
    def all_done(self) -> bool:
        return all(self.done.values())

    @property
    def all_faces_done(self) -> bool:
        """True once all five chamber sides (four walls + floor) are wiped."""
        return all(self.done[f] for f in WIPE_FACES)

    @property
    def remaining(self) -> list[str]:
        return [s for s in SUBSTEPS if not self.done[s]]

    @property
    def remaining_faces(self) -> list[str]:
        """Unwiped chamber sides (subset of ``WIPE_FACES``)."""
        return [f for f in WIPE_FACES if not self.done[f]]

    def _mark(self, step: str, tick: int, new: list[str]) -> None:
        if not self.done[step]:
            self.done[step] = True
            self.done_tick[step] = tick
            new.append(step)

    def update(self, events: VisionEvents | None) -> list[str]:
        """Use one classifier result (ignored when already used or without the sub-step head).

        Returns:
            the sub-steps this result completed, in ``SUBSTEPS`` order.
        """
        if events is None or events.wipe_step_probs is None or events.tick == self.last_tick:
            return []
        sponge = events.object_state_probs.get("sponge")
        in_hand = float(sponge[SPONGE_IN_HAND]) if sponge is not None else 0.0
        contact = events.contact_probs
        sponge_contact = (
            float(contact[SPONGE_CHAMBER_CONTACT])
            if contact is not None and len(contact) > SPONGE_CHAMBER_CONTACT
            else 0.0
        )
        return self.update_probs(int(events.tick), events.wipe_step_probs, in_hand, sponge_contact)

    def update_probs(
        self,
        tick: int,
        wipe_step_probs: Any,
        sponge_in_hand: float,
        sponge_contact: float = 1.0,
    ) -> list[str]:
        """``update`` on plain values: sub-step probabilities (9,), P(sponge in hand), and P(sponge_chamber contact)."""
        self.last_tick = tick
        p = wipe_step_probs
        new: list[str] = []
        self.pickup_run = self.pickup_run + 1 if sponge_in_hand >= self.pickup_prob else 0
        if self.pickup_run >= self.pickup_frames:
            self._mark("sponge_pickup_table", tick, new)
        in_contact = sponge_contact >= self.contact_prob
        for face in WIPE_FACES:
            if not in_contact or float(p[WIPE_STEPS.index(face)]) < self.step_prob:
                self.run_start[face] = None
                continue
            start = self.run_start[face]
            if start is None:
                start = self.run_start[face] = tick
            if (tick - start) / self.control_hz + self.frame_s >= self.face_dwell_s - 1e-9:
                self._mark("sponge_pickup_table", tick, new)
                self._mark(face, tick, new)
        new.sort(key=SUBSTEPS.index)
        for step in new:
            log.debug("tick %d: wipe sub-step %s done (%d/%d)", tick, step, sum(self.done.values()), len(SUBSTEPS))
        return new

    def summary(self) -> dict[str, Any]:
        """For logging: done sub-steps with their ticks, and what remains."""
        return {"done": {s: self.done_tick[s] for s in SUBSTEPS if self.done[s]}, "remaining": self.remaining}


def _rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray | None:
    """First two columns of a 3x3 rotation matrix (6,) → orthonormal (3, 3), or None if degenerate."""
    r = np.asarray(rot6d, dtype=np.float64).reshape(-1)
    if r.size < 6:
        return None
    a1 = r[:3]
    a2 = r[3:6]
    n1 = float(np.linalg.norm(a1))
    if n1 < 1e-4:
        return None
    b1 = a1 / n1
    a2_orth = a2 - float(np.dot(b1, a2)) * b1
    n2 = float(np.linalg.norm(a2_orth))
    if n2 < 1e-4:
        return None
    b2 = a2_orth / n2
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=1)


def face_distance(rel: np.ndarray, face: str) -> float:
    """Euclidean distance (m) from sponge position ``rel`` (relative to chamber ref) to one cavity face.

    Clamps the in-plane coordinates to the rectangular face bounds so distances are exact perpendicular
    distances inside the cavity and remain non-negative Euclidean distances outside (e.g. from the table).
    """
    x, y, z = float(rel[0]), float(rel[1]), float(rel[2])
    hx, hy = CHAMBER_INNER_HALF_X, CHAMBER_INNER_HALF_Y
    z_lo = -CHAMBER_FLOOR_BELOW_PART_M
    z_hi = z_lo + CHAMBER_INNER_HEIGHT_M
    cx = float(np.clip(x, -hx, hx))
    cy = float(np.clip(y, -hy, hy))
    cz = float(np.clip(z, z_lo, z_hi))
    if face == "wall_x_neg":
        target = np.array([-hx, cy, cz], dtype=np.float64)
    elif face == "wall_x_pos":
        target = np.array([hx, cy, cz], dtype=np.float64)
    elif face == "wall_y_neg":
        target = np.array([cx, -hy, cz], dtype=np.float64)
    elif face == "wall_y_pos":
        target = np.array([cx, hy, cz], dtype=np.float64)
    elif face == "floor":
        target = np.array([cx, cy, z_lo], dtype=np.float64)
    else:
        raise ValueError(f"unknown wipe face {face!r}")
    return float(np.linalg.norm(np.array([x, y, z], dtype=np.float64) - target))


def nearest_unwiped_face(candidates: list[str], rel: np.ndarray | None) -> str:
    """Return the nearest face in ``candidates`` (falls back to ``candidates[0]`` if ``rel`` is unavailable)."""
    if not candidates:
        raise ValueError("candidates must be non-empty")
    if rel is None:
        return candidates[0]
    return min(candidates, key=lambda f: (face_distance(rel, f), WIPE_FACES.index(f)))


def estimate_sponge_rel(
    obs: CanonicalObs | None,
    ev: EventState | None,
    events: VisionEvents | None,
    chamber_ref: tuple[float, float, float] = CHAMBER_REF_DEFAULT,
) -> np.ndarray | None:
    """Estimate sponge position relative to the chamber cavity center ``chamber_ref`` (3,).

    Uses the sponge-holding arm's world EEF pose from ``obs.state`` (with the calibrated sponge tool
    offset when rot6d is populated), falling back to ``events.object_xyz[sponge] - object_xyz[chamber]``
    when world EEF poses are zero (e.g. synthetic tests).
    """
    ref = np.asarray(chamber_ref, dtype=np.float64)
    arm: int | None = None
    if events is not None and events.grasped_probs is not None:
        gp = np.asarray(events.grasped_probs, dtype=np.float64)
        sponge_cls = 1 + SPONGE_OBJECT_INDEX
        if gp.shape[0] >= 2 and gp.shape[1] > sponge_cls:
            p_l, p_r = float(gp[0, sponge_cls]), float(gp[1, sponge_cls])
            if max(p_l, p_r) >= 0.5:
                arm = 0 if p_l > p_r else 1
    if arm is None and ev is not None and ev.active_arm is not None:
        arm = int(ev.active_arm)
    if arm is None:
        arm = 1  # right arm is the standard sponge arm

    if obs is not None and obs.state is not None:
        state = np.asarray(obs.state, dtype=np.float64).reshape(-1)
        if state.size >= 34:
            eef = state[STATE_LEFT_EEF_WORLD] if arm == 0 else state[STATE_RIGHT_EEF_WORLD]
            pos = eef[:3]
            if float(np.linalg.norm(pos)) > 1e-6:
                rot = _rot6d_to_matrix(eef[3:9])
                if rot is not None:
                    pos = pos + rot @ np.asarray(SPONGE_TOOL_OFFSET_LOCAL, dtype=np.float64)
                return pos - ref

    if events is not None and events.object_xyz is not None:
        xyz = np.asarray(events.object_xyz, dtype=np.float64)
        if xyz.shape[0] > max(SPONGE_OBJECT_INDEX, CHAMBER_OBJECT_INDEX):
            spg = xyz[SPONGE_OBJECT_INDEX]
            ch = xyz[CHAMBER_OBJECT_INDEX]
            if float(np.linalg.norm(spg)) > 1e-6 or float(np.linalg.norm(ch)) > 1e-6:
                return spg - ch
    return None


class WipeSubstepController:
    """Dynamic WIPE_CHAMBER sub-step selector driven by the vision classifier and ``WipeTracker``.

    Behaviour:
        - Before pickup (or if dropped back on the table): prompts ``"Pick up the sponge on table"``.
        - If dropped inside the chamber while sides remain (or before putting down): prompts
          ``"Pick up the sponge in chamber"`` and pauses the side budget timer (recovery time is
          excluded from every side's budget).
        - After pickup (from table OR chamber): targets the nearest unwiped chamber side (including
          floor) based on sponge position relative to the chamber cavity.
        - Per-side budget (``wipe_side_budget_s`` in config, scalar or per-face dict): counts only
          ticks actively wiping that side while holding the sponge. If time expires before
          ``WipeTracker`` marks the side done, switches to the nearest other unwiped side (if only
          one unwiped side remains, resets its timer and keeps trying — Stage 4 never advances until
          all 5 sides are wiped).
        - Once all 5 sides are done: prompts ``"Put the sponge down"`` while holding the sponge,
          then signals ``ready_for_next_stage = True`` once released on the table.
    """

    def __init__(self, cfg: dict[str, Any] | None = None, control_hz: float = CONTROL_HZ) -> None:
        c = {**DEFAULTS, **(cfg or {})}
        self.control_hz = float(control_hz)
        self.pickup_prob = float(c.get("wipe_pickup_prob", DEFAULTS["wipe_pickup_prob"]))
        self.pickup_frames = max(1, int(c.get("wipe_pickup_frames", DEFAULTS["wipe_pickup_frames"])))
        self.drop_prob = float(c.get("wipe_drop_prob", DEFAULTS["wipe_drop_prob"]))
        self.drop_frames = max(1, int(c.get("wipe_drop_frames", DEFAULTS["wipe_drop_frames"])))
        raw_ref = c.get("wipe_chamber_ref", CHAMBER_REF_DEFAULT)
        self.chamber_ref: tuple[float, float, float] = (float(raw_ref[0]), float(raw_ref[1]), float(raw_ref[2]))
        raw_budget = c.get("wipe_side_budget_s", DEFAULTS["wipe_side_budget_s"])
        self.side_budgets: dict[str, float] = self._parse_side_budgets(raw_budget)
        self.reset()

    @staticmethod
    def _parse_side_budgets(raw: Any) -> dict[str, float]:
        if raw is None:
            return {f: 0.0 for f in WIPE_FACES}
        if isinstance(raw, dict):
            default = float(raw.get("default", DEFAULTS["wipe_side_budget_s"]))
            out: dict[str, float] = {}
            for f in WIPE_FACES:
                val = raw.get(f, default)
                out[f] = 0.0 if val is None else max(0.0, float(val))
            return out
        val = max(0.0, float(raw))
        return {f: val for f in WIPE_FACES}

    def reset(self) -> None:
        self.substep: str = "sponge_pickup_table"
        self.holding_sponge: bool = False
        self.ever_picked_up: bool = False
        self.active_face: str | None = None
        self.active_face_ticks: int = 0
        self.ready_for_next_stage: bool = False
        self._hold_run: int = 0
        self._drop_run: int = 0
        self._last_vision_tick: int | None = None
        self.last_switch_reason: str = ""

    @property
    def prompt(self) -> str:
        return WIPE_STEP_PROMPTS[self.substep]

    def side_budget_s(self, face: str) -> float:
        return float(self.side_budgets.get(face, 0.0))

    def _update_holding(self, events: VisionEvents | None, tracker: WipeTracker) -> tuple[bool, float, float]:
        """Update debounced ``holding_sponge`` on each new classifier result → (just_picked_up, on_table, in_chamber)."""
        prev = self.holding_sponge
        on_table, in_hand, in_chamber = 1.0, 0.0, 0.0
        if events is not None:
            sp = events.object_state_probs.get("sponge")
            if sp is not None and len(sp) > SPONGE_IN_CHAMBER:
                on_table = float(sp[SPONGE_ON_TABLE])
                in_hand = float(sp[SPONGE_IN_HAND])
                in_chamber = float(sp[SPONGE_IN_CHAMBER])
            if events.tick != self._last_vision_tick:
                self._last_vision_tick = int(events.tick)
                if in_hand >= self.pickup_prob:
                    self._hold_run += 1
                    self._drop_run = 0
                elif in_hand <= self.drop_prob:
                    self._drop_run += 1
                    self._hold_run = 0
                else:
                    self._hold_run = 0
                    self._drop_run = 0
                if not self.holding_sponge and self._hold_run >= self.pickup_frames:
                    self.holding_sponge = True
                    self.ever_picked_up = True
                elif self.holding_sponge and self._drop_run >= self.drop_frames:
                    self.holding_sponge = False
        if not self.holding_sponge and any(tracker.done[f] for f in WIPE_FACES) and in_hand > self.drop_prob:
            # A face completed while sponge is not clearly dropped implies pickup succeeded.
            self.holding_sponge = True
            self.ever_picked_up = True
        return (not prev and self.holding_sponge), on_table, in_chamber

    def update(
        self,
        obs: CanonicalObs | None,
        ev: EventState | None,
        events: VisionEvents | None,
        tracker: WipeTracker,
    ) -> str | None:
        """Advance the wipe sub-step machine by one control tick.

        Returns:
            a human-readable reason string if ``self.substep`` changed on this tick, else None.
        """
        prev_substep = self.substep
        reason = ""
        just_picked_up, on_table, in_chamber = self._update_holding(events, tracker)
        remaining = tracker.remaining_faces
        self.ready_for_next_stage = False

        if not remaining:
            # All 5 chamber sides are wiped: put the sponge back on the table before Stage 5.
            self.active_face = None
            self.active_face_ticks = 0
            if self.holding_sponge:
                self.substep = "put_sponge_down"
                if prev_substep != self.substep:
                    reason = "all 5 chamber sides wiped -> put sponge down"
            elif in_chamber >= 0.5 and on_table < 0.5:
                self.substep = "sponge_pickup_chamber"
                if prev_substep != self.substep:
                    reason = "sponge dropped in chamber after wiping -> pick up in chamber"
            else:
                self.substep = "put_sponge_down"
                self.ready_for_next_stage = True
            if self.substep != prev_substep:
                self.last_switch_reason = reason or f"wipe substep -> {self.substep}"
                return self.last_switch_reason
            return None

        if not self.holding_sponge:
            # Sponge not in hand: pause side budget timer and prompt table or chamber pickup.
            if in_chamber >= on_table or (self.ever_picked_up and on_table < 0.5):
                self.substep = "sponge_pickup_chamber"
                if prev_substep != self.substep:
                    reason = "sponge dropped in chamber -> pick up in chamber (side timer paused)"
            else:
                self.substep = "sponge_pickup_table"
                if prev_substep != self.substep:
                    reason = "sponge on table -> pick up on table"
            if self.substep != prev_substep:
                self.last_switch_reason = reason
                return reason
            return None

        # Sponge is in hand and unwiped chamber sides remain.
        rel = estimate_sponge_rel(obs, ev, events, self.chamber_ref)

        if just_picked_up:
            # After pickup from table OR chamber, target the nearest unwiped side.
            nearest = nearest_unwiped_face(remaining, rel)
            if nearest != self.active_face:
                self.active_face = nearest
                self.active_face_ticks = 0
            self.substep = self.active_face
            reason = f"sponge picked up -> nearest unwiped side {self.active_face}"
        elif self.active_face is None or self.active_face not in remaining:
            # Previous target face was completed (or none chosen yet) -> pick nearest remaining side.
            prev_face = self.active_face
            self.active_face = nearest_unwiped_face(remaining, rel)
            self.active_face_ticks = 0
            self.substep = self.active_face
            reason = (
                f"side {prev_face} done -> nearest unwiped side {self.active_face}"
                if prev_face is not None
                else f"nearest unwiped side {self.active_face}"
            )
        else:
            # Actively wiping self.active_face: tick per-side budget (excludes chamber pickup time).
            self.active_face_ticks += 1
            budget_s = self.side_budget_s(self.active_face)
            if budget_s > 0.0 and self.active_face_ticks / self.control_hz >= budget_s - 1e-9:
                expired = self.active_face
                others = [f for f in remaining if f != expired]
                if others:
                    self.active_face = nearest_unwiped_face(others, rel)
                    self.active_face_ticks = 0
                    reason = f"side {expired} budget ({budget_s:.1f}s) expired -> switching to {self.active_face}"
                else:
                    # Only one unwiped side left: keep trying until wiped (cannot advance early).
                    self.active_face_ticks = 0
                    log.info(
                        "wipe side %s budget (%.1f s) expired with no other unwiped sides; continuing",
                        expired,
                        budget_s,
                    )
            self.substep = self.active_face

        if self.substep != prev_substep:
            self.last_switch_reason = reason or f"wipe substep -> {self.substep}"
            return self.last_switch_reason
        return None
