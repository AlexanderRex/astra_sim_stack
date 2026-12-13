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
