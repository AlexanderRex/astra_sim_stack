"""WipeTracker: latched WIPE_CHAMBER sub-steps from the vision classifier's per-frame sub-step."""

from __future__ import annotations

import numpy as np

from astra.orchestrator.wipe_tracker import SPONGE_CHAMBER_CONTACT, SUBSTEPS, WipeTracker
from astra.types import WIPE_FACES, WIPE_STEPS, CheckResult, VisionEvents

HZ = 50.0          # control ticks per second; the classifier runs every 10 ticks (5 Hz)
CFG = {"wipe_face_dwell_s": 0.6}   # 3 results at 5 Hz (the default is longer)


def events(
    tick: int,
    step: str = "none",
    p: float = 0.9,
    in_hand: float = 0.0,
    contact: float = 1.0,
    head: bool = True,
) -> VisionEvents:
    probs = np.full(len(WIPE_STEPS), (1.0 - p) / (len(WIPE_STEPS) - 1), np.float32)
    probs[WIPE_STEPS.index(step)] = p
    sponge = np.array([1.0 - in_hand, in_hand, 0.0, 0.0], np.float32)
    cprobs = np.zeros(3, np.float32)
    cprobs[SPONGE_CHAMBER_CONTACT] = contact
    return VisionEvents(
        object_state_probs={"old_part": np.full(4, 0.25), "replacement_part": np.full(4, 0.25), "sponge": sponge},
        object_xyz=np.zeros((8, 3)), object_visible=np.ones(8), grasped_probs=np.zeros((2, 9)),
        contact_probs=cprobs, checks=(CheckResult.UNKNOWN,) * 6, tick=tick,
        wipe_step_probs=probs if head else None)


def feed(tr: WipeTracker, steps: list[str], start: int = 0, **kw) -> list[str]:
    done = []
    for i, s in enumerate(steps):
        done += tr.update(events(start + 10 * i, s, **kw))
    return done


def test_face_needs_continuous_dwell():
    tr = WipeTracker(CFG, HZ)                         # dwell 0.6 s = 3 results at 5 Hz
    assert feed(tr, ["floor", "floor", "none", "floor", "floor"]) == []
    assert not tr.done["floor"]
    assert feed(tr, ["floor"], start=50) == ["sponge_pickup_table", "floor"]     # third in a row; implies the pickup
    assert tr.done_tick["floor"] == 50
    assert feed(tr, ["none", "none"], start=60) == [] and tr.done["floor"]   # latched


def test_low_probability_does_not_count():
    tr = WipeTracker({"wipe_step_prob": 0.6}, HZ)
    feed(tr, ["wall_x_neg"] * 5, p=0.5)
    assert not tr.done["wall_x_neg"]


def test_pickup_from_sponge_in_hand_or_implied_by_a_face():
    tr = WipeTracker(CFG, HZ)
    feed(tr, ["sponge_pickup_table"] * 2, in_hand=0.95)
    assert not tr.done["sponge_pickup_table"]
    assert feed(tr, ["sponge_pickup_table"], start=20, in_hand=0.95) == ["sponge_pickup_table"]
    tr2 = WipeTracker(CFG, HZ)
    assert feed(tr2, ["wall_y_pos"] * 3) == ["sponge_pickup_table", "wall_y_pos"]


def test_all_done_in_any_order_and_remaining():
    tr = WipeTracker(CFG, HZ)
    order = ["floor", "wall_y_neg", "wall_x_pos", "wall_x_neg"]
    feed(tr, [f for f in order for _ in range(3)])
    assert tr.remaining == ["wall_y_pos"] and not tr.all_done
    feed(tr, ["wall_y_pos"] * 3, start=1000)
    assert tr.all_done and tr.remaining == [] and set(tr.summary()["done"]) == set(SUBSTEPS)
    tr.reset()
    assert tr.remaining == list(SUBSTEPS)


def test_each_result_counts_once_and_old_checkpoints_are_ignored():
    tr = WipeTracker(CFG, HZ)
    for _ in range(5):                                # the same classifier result on 5 control ticks
        tr.update(events(0, "floor"))
    assert not tr.done["floor"]
    feed(tr, ["floor"] * 3, start=100, head=False)    # no sub-step head: nothing happens
    assert not any(tr.done.values())


def test_faces_follow_the_task_order():
    assert WIPE_FACES == ("wall_x_neg", "wall_x_pos", "wall_y_neg", "wall_y_pos", "floor")
    assert SUBSTEPS == ("sponge_pickup_table", *WIPE_FACES)


def test_face_requires_sponge_chamber_contact():
    tr = WipeTracker(CFG, HZ)
    # Approach / transit frames with high face prob but no sponge_chamber contact must not trigger dwell
    assert feed(tr, ["wall_x_pos"] * 5, contact=0.1) == []
    assert not tr.done["wall_x_pos"]
    # Contact breaks after 2 frames, resetting dwell timer
    assert feed(tr, ["wall_x_pos"] * 2, start=50, contact=0.9) == []
    assert feed(tr, ["wall_x_pos"], start=70, contact=0.2) == []
    assert feed(tr, ["wall_x_pos"] * 2, start=80, contact=0.9) == []
    assert not tr.done["wall_x_pos"]
    # Third consecutive contact frame completes the face
    assert feed(tr, ["wall_x_pos"], start=100, contact=0.9) == ["sponge_pickup_table", "wall_x_pos"]
    assert tr.done_tick["wall_x_pos"] == 100


def test_contact_gate_can_be_disabled():
    tr = WipeTracker({**CFG, "wipe_contact_prob": 0.0}, HZ)
    assert feed(tr, ["floor"] * 3, contact=0.0) == ["sponge_pickup_table", "floor"]


def _sponge_events(
    tick: int,
    state: str,
    step: str = "none",
    contact: float = 0.0,
    sponge_xyz: tuple[float, float, float] | None = None,
) -> VisionEvents:
    from astra.orchestrator.wipe_tracker import (
        CHAMBER_OBJECT_INDEX,
        SPONGE_OBJECT_INDEX,
    )
    from astra.types import OBJECT_STATE_CLASSES

    probs = np.full(len(WIPE_STEPS), 0.01, np.float32)
    probs[WIPE_STEPS.index(step)] = 0.92
    sp = np.full(4, 0.02, np.float32)
    sp[OBJECT_STATE_CLASSES["sponge"].index(state)] = 0.94
    cprobs = np.zeros(3, np.float32)
    cprobs[SPONGE_CHAMBER_CONTACT] = contact
    xyz = np.zeros((8, 3), np.float32)
    if sponge_xyz is not None:
        xyz[CHAMBER_OBJECT_INDEX] = np.zeros(3, np.float32)
        xyz[SPONGE_OBJECT_INDEX] = np.asarray(sponge_xyz, np.float32)
    return VisionEvents(
        object_state_probs={"old_part": np.full(4, 0.25), "replacement_part": np.full(4, 0.25), "sponge": sp},
        object_xyz=xyz, object_visible=np.ones(8), grasped_probs=np.zeros((2, 9)),
        contact_probs=cprobs, checks=(CheckResult.UNKNOWN,) * 6, tick=tick, wipe_step_probs=probs)


def test_face_distance_and_nearest_unwiped_face():
    from astra.orchestrator.wipe_tracker import nearest_unwiped_face

    all_faces = list(WIPE_FACES)
    # Approaching from table (+X side of chamber) -> right wall (wall_x_pos)
    assert nearest_unwiped_face(all_faces, np.array([0.80, -0.10, 0.05])) == "wall_x_pos"
    # Near chamber floor -> floor
    assert nearest_unwiped_face(all_faces, np.array([0.0, 0.0, -0.16])) == "floor"
    # Floor already done, sponge closer to near wall (-Y) -> wall_y_neg
    assert nearest_unwiped_face([f for f in all_faces if f != "floor"], np.array([0.05, -0.25, -0.10])) == "wall_y_neg"
    # Near left wall (-X) -> wall_x_neg
    assert nearest_unwiped_face(all_faces, np.array([-0.30, 0.0, 0.0])) == "wall_x_neg"
    # Near far wall (+Y) -> wall_y_pos
    assert nearest_unwiped_face(all_faces, np.array([0.0, 0.30, 0.0])) == "wall_y_pos"


def test_wipe_substep_controller_nearest_and_drop_recovery():
    from astra.orchestrator.wipe_tracker import WIPE_STEP_PROMPTS, WipeSubstepController

    cfg = {"wipe_face_dwell_s": 0.6, "wipe_pickup_frames": 2, "wipe_drop_frames": 2, "wipe_side_budget_s": 10.0}
    tr = WipeTracker(cfg, HZ)
    ctrl = WipeSubstepController(cfg, HZ)
    assert ctrl.prompt == "Pick up the sponge on table"

    # Pick up sponge on table (+X side of chamber) -> nearest unwiped side is right wall (wall_x_pos)
    for i in range(2):
        ev = _sponge_events(i * 10, "in_hand", sponge_xyz=(0.65, 0.0, 0.05))
        tr.update(ev)
        ctrl.update(None, None, ev, tr)
    assert ctrl.substep == "wall_x_pos" and ctrl.prompt == WIPE_STEP_PROMPTS["wall_x_pos"]

    # Drop sponge inside chamber -> prompt switches to "Pick up the sponge in chamber"
    for i in range(2, 4):
        ev = _sponge_events(i * 10, "in_chamber", sponge_xyz=(0.0, 0.0, -0.16))
        tr.update(ev)
        ctrl.update(None, None, ev, tr)
    assert ctrl.substep == "sponge_pickup_chamber" and ctrl.prompt == "Pick up the sponge in chamber"

    # Re-pick sponge in chamber near the floor -> nearest unwiped side is now floor
    for i in range(4, 6):
        ev = _sponge_events(i * 10, "in_hand", sponge_xyz=(0.0, 0.0, -0.16))
        tr.update(ev)
        ctrl.update(None, None, ev, tr)
    assert ctrl.substep == "floor" and ctrl.prompt == "Wipe floor"


def test_wipe_side_budget_excludes_chamber_pickup_and_switches_side():
    from astra.orchestrator.wipe_tracker import WipeSubstepController

    cfg = {
        "wipe_face_dwell_s": 0.6,
        "wipe_pickup_frames": 1,
        "wipe_drop_frames": 1,
        "wipe_side_budget_s": {"wall_x_pos": 1.0, "floor": 2.0, "default": 1.5},
    }
    tr = WipeTracker(cfg, HZ)
    ctrl = WipeSubstepController(cfg, HZ)
    tick = 0

    # Pick up near wall_x_pos (second nearest is floor at z=-0.10 -> dist 0.083 vs wall_x_pos 0.044)
    pos_near_xpos = (0.30, 0.0, -0.10)
    ev = _sponge_events(tick, "in_hand", sponge_xyz=pos_near_xpos)
    tr.update(ev)
    ctrl.update(None, None, ev, tr)
    assert ctrl.substep == "wall_x_pos"

    # Wipe wall_x_pos for 0.6 s (30 ticks) without finishing
    for _ in range(30):
        tick += 1
        ctrl.update(None, None, ev, tr)
    assert ctrl.substep == "wall_x_pos" and ctrl.active_face_ticks == 30

    # Drop sponge in chamber for 4.0 s (200 ticks, 4x the 1.0 s budget!) -> timer MUST pause
    ev_drop = _sponge_events(tick + 10, "in_chamber", sponge_xyz=pos_near_xpos)
    for _ in range(200):
        tick += 1
        ctrl.update(None, None, ev_drop, tr)
    assert ctrl.substep == "sponge_pickup_chamber"
    assert ctrl.active_face_ticks == 30  # chamber pickup time strictly excluded from side budget

    # Re-pick at same spot near wall_x_pos -> resumes wall_x_pos with 0.4 s (20 ticks) left
    ev_re = _sponge_events(tick + 10, "in_hand", sponge_xyz=pos_near_xpos)
    ctrl.update(None, None, ev_re, tr)
    assert ctrl.substep == "wall_x_pos" and ctrl.active_face_ticks == 30

    # 19 more ticks -> still wall_x_pos (49/50 ticks)
    for _ in range(19):
        tick += 1
        ctrl.update(None, None, ev_re, tr)
    assert ctrl.substep == "wall_x_pos"

    # 20th tick hits 1.0 s (50 ticks) -> budget expires -> switches to next nearest unwiped side (floor)
    tick += 1
    reason = ctrl.update(None, None, ev_re, tr)
    assert ctrl.substep == "floor" and reason is not None and "expired" in reason
    assert ctrl.active_face_ticks == 0

    # When only 1 unwiped side remains and its budget expires, stay on that side (do not finish early)
    for face in ("wall_x_neg", "wall_x_pos", "wall_y_neg", "wall_y_pos"):
        tr.done[face] = True
    for _ in range(120):  # > 2.0 s floor budget
        tick += 1
        ctrl.update(None, None, ev_re, tr)
    assert ctrl.substep == "floor" and not ctrl.ready_for_next_stage
