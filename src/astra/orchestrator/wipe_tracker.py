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

from astra.types import (
    CONTACT_NAMES,
    CONTROL_HZ,
    OBJECT_STATE_CLASSES,
    WIPE_FACES,
    WIPE_STEPS,
    VisionEvents,
)

log = logging.getLogger(__name__)

SUBSTEPS: tuple[str, ...] = ("sponge_pickup_table", *WIPE_FACES)  # initial table pickup, then the five faces
SPONGE_IN_HAND = OBJECT_STATE_CLASSES["sponge"].index("in_hand")
SPONGE_CHAMBER_CONTACT = CONTACT_NAMES.index("sponge_chamber")
DEFAULTS: dict[str, float] = {
    "wipe_step_prob": 0.7,
    "wipe_contact_prob": 0.5,
    "wipe_face_dwell_s": 1.0,
    "wipe_pickup_prob": 0.8,
    "wipe_pickup_frames": 3,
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
    def remaining(self) -> list[str]:
        return [s for s in SUBSTEPS if not self.done[s]]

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
