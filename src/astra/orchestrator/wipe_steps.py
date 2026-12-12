"""Wipe sub-step prompts for GR00T checkpoints trained on the 13-instruction labels.

Purpose
-------
From ``galbot_gr00t_v21`` with 13 instructions on (``checkpoint-25000``), the training data no
longer labels the wipe stage "Wipe the chamber". It splits it into "Pick up the sponge", one
"Wipe <face>" per chamber face, and "Put the sponge down". A model only knows the step from the
prompt, so in WIPE_CHAMBER the orchestrator asks ``WipeSteps`` which of these prompts to send.

Label rule (``WipeSteps`` in the dataset's ``galbot_action_codec.py``), followed here:
    * "Pick up the sponge" until the sponge point (``4a_sponge_picked_up``) is on;
    * then "Wipe <face>": the first face of ``face_order`` whose point is still off;
    * then "Put the sponge down" once all five faces are on, until the stage ends (the labels end
      it RELEASE_MARGIN ticks after the gripper that held the sponge opens, or PUTDOWN_MAX_WAIT
      ticks after the sim's stage flag; ``TaskOrchestrator`` applies that under the sim oracle).
The evaluation order of the faces is the codec's ``EVAL_FACE_ORDER``: right, floor, left, far, near.

Where the points come from
--------------------------
- With the sim stage oracle (test only): the score points the evaluation service has awarded.
- Without it (submissions): proxies. The sponge counts as picked up once a gripper holds something
  in this stage; a face counts as done on each new qualified wipe contact of the detectors.
Either way a step that takes longer than its timeout counts as done, so the prompts keep moving
(in the sim, faces are credited rarely even on demonstration replays). Timeouts are well above the
demos' p90 (pick-up 4.8 s; faces 10.5-24.6 s).
"""

from __future__ import annotations

from collections.abc import Iterable

from astra.types import CONTROL_HZ, EventState

PICK_UP_SPONGE = "Pick up the sponge"
PUT_SPONGE_DOWN = "Put the sponge down"
# "Wipe <face>" prompt -> the task's score point for that face (ChamberServiceTask.POINT_NAMES). The
# robot faces +y at the wipe start: left = x_neg, right = x_pos, near = y_neg, far = y_pos.
WIPE_FACE_POINTS: dict[str, str] = {
    "Wipe left wall": "4b_wipe_wall_x_neg",
    "Wipe right wall": "4b_wipe_wall_x_pos",
    "Wipe floor": "4b_wipe_floor",
    "Wipe near wall": "4b_wipe_wall_y_neg",
    "Wipe far wall": "4b_wipe_wall_y_pos",
}
SPONGE_POINT = "4a_sponge_picked_up"
# galbot_action_codec.EVAL_FACE_ORDER = (5, 6, 4, 8, 7) in STAGE_TASKS indices.
EVAL_FACE_ORDER: tuple[str, ...] = ("Wipe right wall", "Wipe floor", "Wipe left wall", "Wipe far wall",
                                    "Wipe near wall")
# Every instruction of the 13-instruction labels, in meta/tasks.jsonl order (task_index 0..12).
TASKS_V2: tuple[str, ...] = (
    "Lift the chamber top",
    "Extract the old part from the chamber",
    "Pack the old part into the box",
    PICK_UP_SPONGE,
    "Wipe left wall",
    "Wipe right wall",
    "Wipe floor",
    "Wipe near wall",
    "Wipe far wall",
    PUT_SPONGE_DOWN,
    "Unbox the new part and place it in the chamber",
    "Close and lock the chamber",
    "Done",
)
# Label timing of the stage end after the wipe flag (galbot_action_codec RELEASE_MARGIN, PUTDOWN_MAX_WAIT).
RELEASE_MARGIN_TICKS = 15
PUTDOWN_MAX_WAIT_TICKS = 1000


class WipeSteps:
    """Current wipe sub-step prompt, one ``update`` per tick in WIPE_CHAMBER.

    Attributes:
        face_order: the "Wipe <face>" prompts in the order to wipe them.
        pickup_timeout_ticks / face_timeout_ticks: a step this long counts as done.
        sponge: the sponge counts as picked up.
        faces_done: faces that count as wiped (scored, counted or timed out).
        prompt: prompt of the current step.
        step_start_tick: tick the current step began.
        last_wipe_count: the detectors' wipe count already used (proxy mode).
    """

    def __init__(self, face_order: Iterable[str] = EVAL_FACE_ORDER, pickup_timeout_s: float = 15.0,
                 face_timeout_s: float = 25.0, control_hz: float = CONTROL_HZ) -> None:
        self.face_order = tuple(face_order)
        if sorted(self.face_order) != sorted(WIPE_FACE_POINTS):
            raise ValueError(f"face_order must hold each of {sorted(WIPE_FACE_POINTS)} once, got {list(self.face_order)}")
        self.pickup_timeout_ticks = int(round(float(pickup_timeout_s) * control_hz))
        self.face_timeout_ticks = int(round(float(face_timeout_s) * control_hz))
        self.reset()

    def reset(self, tick: int = 0) -> None:
        """Start of the wipe stage: back to "Pick up the sponge"."""
        self.sponge = False
        self.faces_done: set[str] = set()
        self.prompt = PICK_UP_SPONGE
        self.step_start_tick = int(tick)
        self.last_wipe_count = 0

    @property
    def all_faces_done(self) -> bool:
        return len(self.faces_done) == len(self.face_order)

    def finish_faces(self) -> None:
        """Count every face as done (the scripted wipe finished): next prompt is the put-down."""
        self.sponge = True
        self.faces_done = set(self.face_order)

    def update(self, tick: int, ev: EventState, points: Iterable[str] | None = None) -> str:
        """Advance on this tick's evidence and return the prompt to send.

        Args:
            tick: control tick.
            ev: detector events of this tick (holding, wipe_count) for the proxies.
            points: names of the score points the sim has awarded so far (sim oracle), or None to
                use the proxies.

        Returns:
            the prompt of the current step.
        """
        if points is not None:
            scored = set(points)
            self.sponge |= SPONGE_POINT in scored
            self.faces_done |= {face for face, point in WIPE_FACE_POINTS.items() if point in scored}
        elif not self.sponge:
            self.sponge = bool(ev.holding[0] or ev.holding[1])
            self.last_wipe_count = ev.wipe_count  # contacts before the pick-up do not count
        elif ev.wipe_count < self.last_wipe_count:  # the detectors restarted counting (stage retry)
            self.last_wipe_count = ev.wipe_count
        elif ev.wipe_count > self.last_wipe_count and not self.all_faces_done:
            self.faces_done.add(self._next_face())
            self.last_wipe_count = ev.wipe_count
        elapsed = tick - self.step_start_tick
        if self.prompt == PICK_UP_SPONGE and not self.sponge and elapsed >= self.pickup_timeout_ticks:
            self.sponge = True
        elif self.prompt in WIPE_FACE_POINTS and self.prompt not in self.faces_done and elapsed >= self.face_timeout_ticks:
            self.faces_done.add(self.prompt)
        prompt = PICK_UP_SPONGE if not self.sponge else (self._next_face() or PUT_SPONGE_DOWN)
        if prompt != self.prompt:
            self.prompt, self.step_start_tick = prompt, int(tick)
        return self.prompt

    def _next_face(self) -> str | None:
        return next((face for face in self.face_order if face not in self.faces_done), None)
