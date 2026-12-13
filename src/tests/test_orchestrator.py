"""Task orchestrator driven by scripted detector events (no classifier)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from astra.orchestrator.event_detectors import EventDetectors
from astra.orchestrator.stage_classifier import StageClassifier
from astra.orchestrator.stage_specs import build_stage_specs, lid_open_estimate, stage_complete_lift_lid
from astra.orchestrator.task_orchestrator import TaskOrchestrator
from astra.types import CanonicalObs, EventState, OrchestratorEvent, Stage, StagePrediction

CFG = {
    "min_dwell_s": [0.1] * 6,
    "debounce_ticks": 3,
    "lid_stable_s": 0.2,
    "stage_budget_s": [100] * 6,
    "max_retries_per_stage": 2,
}


class ScriptedDetectors(EventDetectors):
    """Returns the queued EventState instead of computing it."""

    def __init__(self):
        super().__init__({}, 50.0)
        self.next: EventState = EventState()

    def update(self, obs, last_action):
        if self.counting_wipes:
            self.wipe_count = self.next.wipe_count
        return self.next


class World:
    """Right-hand pose and holding state, stepped one tick at a time through the orchestrator."""

    def __init__(self, orch: TaskOrchestrator):
        self.orch = orch
        self.det: ScriptedDetectors = orch.detectors  # type: ignore[assignment]
        self.tick = 0
        self.pos = np.array([0.5, -0.2, 1.0])
        self.holding = False
        self.base = EventState()
        self.outputs = []

    def step(self, n=1, move=(0, 0, 0), **ev):
        out = None
        for _ in range(n):
            self.pos = self.pos + np.asarray(move, float) / n
            fields = dict(dataclasses.asdict(self.base))
            fields.update(holding=(False, self.holding), active_arm=1 if self.holding or fields["active_arm"] == 1 else None)
            fields.update(ev)
            self.det.next = EventState(**fields)
            obs = CanonicalObs(
                tick=self.tick, t=self.tick / 50, images={}, state=np.zeros(34, np.float32),
                joint_pos=np.zeros(77, np.float32), joint_vel=np.zeros(77, np.float32),
                gripper_raw=np.zeros(2, np.float32), eef_base_pos=np.stack([[0.5, 0.2, 1.0], self.pos]),
                eef_base_rotmat=np.tile(np.eye(3), (2, 1, 1)), last_action=np.zeros(19, np.float32),
            )
            out = self.orch.update(obs, None, {})
            self.outputs.append(out)
            self.tick += 1
            ev = {k: v for k, v in ev.items() if k not in ("grasp", "release", "drop", "empty_grasp")}
        return out

    def grasp(self):
        self.holding = True
        self.base = dataclasses.replace(self.base, active_arm=1)
        return self.step(grasp=(False, True))

    def release(self):
        self.holding = False
        return self.step(release=(False, True))

    def events(self):
        return [(o.event, o.stage) for o in self.outputs if o.event != OrchestratorEvent.NONE]


def make(cfg=CFG, wipe_script=True):
    det = ScriptedDetectors()
    orch = TaskOrchestrator(cfg, build_stage_specs(cfg), det, StageClassifier(None), 50.0,
                            wipe_script=wipe_script, wipe_target_count=6)
    orch.reset()
    return orch, World(orch)


def drive_to_wipe(orch, w):
    """Stages 1-3: lid, extract (keep queue), pack."""
    # 1 LIFT_LID: grasp the handle, swing to 0.6, release, retract, lid stays open
    w.step(5)
    w.grasp()
    w.base = dataclasses.replace(w.base, lid_angle_kin_peak=0.6)
    w.step(20, lid_tracking=True, lid_angle_kin=0.6)
    w.release()
    out = w.step(30, move=(0.12, 0, 0))
    assert orch.stage == Stage.EXTRACT_COMPONENT, w.events()
    # 2 EXTRACT_COMPONENT: grasp and lift 12 cm → keep queue
    w.base = EventState()
    w.step(3)
    w.grasp()
    w.step(20, move=(0, 0, 0.12))
    assert (OrchestratorEvent.ADVANCE_KEEP_QUEUE, Stage.PACK_COMPONENT) in w.events()
    # 3 PACK_COMPONENT: carry arm inherited, release, retract
    w.step(5)
    w.release()
    w.step(30, move=(0, 0, 0.12))
    assert orch.stage == Stage.WIPE_CHAMBER, w.events()


def test_full_episode_reaches_done():
    orch, w = make()
    drive_to_wipe(orch, w)
    # 4 WIPE_CHAMBER: grasp sponge, contact → script, 6 wipes, script done, put back, retract
    w.step(3)
    w.grasp()
    out = w.step(1, in_contact=True)
    assert out.event == OrchestratorEvent.ENTER_SCRIPT and out.active_arm == 1
    w.step(20, wipe_count=6)
    orch.notify_script_done()
    assert w.step(1, wipe_count=6).event == OrchestratorEvent.EXIT_SCRIPT
    w.base = dataclasses.replace(w.base, wipe_count=6)
    w.step(5)
    w.release()
    w.step(30, move=(0, 0, 0.12))
    assert orch.stage == Stage.PLACE_REPLACEMENT, w.events()
    # 5 PLACE_REPLACEMENT
    w.base = EventState(active_arm=1)
    w.grasp()
    w.step(10)
    w.release()
    w.step(30, move=(0, 0, 0.12))
    assert orch.stage == Stage.CLOSE_LID, w.events()
    # 6 CLOSE_LID: grasp, swing to 0, release, retract, stays shut
    w.grasp()
    w.base = dataclasses.replace(w.base, lid_angle_kin_min=0.0)
    w.step(10, lid_tracking=True, lid_angle_kin=0.0)
    w.release()
    out = w.step(40, move=(0.12, 0, 0))
    assert orch.stage == Stage.DONE and out.stage == Stage.DONE, w.events()
    assert orch.retries == [0] * 6


def test_lift_lid_waits_for_release_and_clearance():
    orch, w = make()
    w.grasp()
    w.base = dataclasses.replace(w.base, lid_angle_kin_peak=0.7)
    w.step(60, lid_tracking=True, lid_angle_kin=0.7)
    assert orch.stage == Stage.LIFT_LID  # still holding the handle
    w.release()
    w.step(30)  # not moved away
    assert orch.stage == Stage.LIFT_LID


def test_failures_trigger_retries_then_stop_flushing():
    orch, w = make()
    out = w.step(1, empty_grasp=(False, True))
    assert out.event == OrchestratorEvent.RETRY and out.retries == 1
    out = w.step(1, empty_grasp=(True, False))
    assert out.event == OrchestratorEvent.RETRY and out.retries == 2
    out = w.step(1, empty_grasp=(True, False))
    assert out.event == OrchestratorEvent.NONE and orch.retries[0] == 2


def test_lid_released_too_early_is_a_failure():
    orch, w = make()
    w.grasp()
    w.base = dataclasses.replace(w.base, lid_angle_kin_peak=0.2)
    w.step(5, lid_tracking=True, lid_angle_kin=0.2)
    out = w.release()
    assert out.event == OrchestratorEvent.RETRY and "released before" in orch.last_reason


def test_budget_exceeded_retries():
    cfg = dict(CFG, stage_budget_s=[0.5] * 6)
    orch, w = make(cfg)
    w.step(30)
    assert (OrchestratorEvent.RETRY, Stage.LIFT_LID) in w.events()
    assert "budget" in orch.last_reason


def test_disabled_orchestrator_is_single_stage():
    orch, w = make(dict(CFG, enabled=False))
    out = w.step(5, empty_grasp=(True, True))
    assert out.stage == Stage.LIFT_LID and out.event == OrchestratorEvent.NONE


def test_lid_estimate_prefers_vision_after_sustained_disagreement():
    ev = EventState(lid_tracking=True, lid_angle_kin=0.6)
    pred = StagePrediction(np.zeros(7), np.zeros(5), 0, 0, lid_open=0.3)
    assert lid_open_estimate(ev, pred, {"vision": True}) == pytest.approx(0.6)
    assert lid_open_estimate(ev, pred, {"vision": True, "lid_disagree_ticks": 10_000}) == pytest.approx(0.3)
    assert lid_open_estimate(ev, pred, {"vision": False}) == pytest.approx(0.6)
    assert lid_open_estimate(EventState(), pred, {"vision": False, "lid_last_estimate": 0.5}) == 0.5
    ctx = {"vision": True, "released_after_grasp": True, "dist_from_handle_m": 0.1, "lid_open_stable_ticks": 50,
           "control_hz": 50, "cfg": {}}
    good = StagePrediction(np.zeros(7), np.zeros(5), 0, 0, lid_open=0.6)
    assert stage_complete_lift_lid(EventState(), good, ctx)
    assert not stage_complete_lift_lid(EventState(), dataclasses.replace(good, lid_open=0.3), ctx)


def test_build_stage_specs_scales_to_total_budget():
    specs = build_stage_specs({"stage_budget_s": [100] * 6, "total_budget_s": 300})
    assert sum(s.budget_s for s in specs) == pytest.approx(300)
    with pytest.raises(ValueError):
        build_stage_specs({"min_dwell_s": [1, 2]})


def test_stage_prompts_match_the_training_labels():
    """GR00T knows the stage only from the prompt: it must be the converter's label for that stage."""
    import importlib.util

    from conftest import REPO

    from astra.orchestrator.stage_specs import STAGE_PROMPTS

    spec = importlib.util.spec_from_file_location("cd", REPO / "scripts" / "convert_dataset.py")
    cd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cd)
    assert list(STAGE_PROMPTS) == list(cd.STAGE_TASKS)
    specs = build_stage_specs(CFG)
    assert [s.stage for s in specs] == list(Stage)[:6]
    assert [s.prompt for s in specs] == list(cd.STAGE_TASKS)


class FakeVision:
    """Vision event classifier stand-in: the test sets the current wipe sub-step and sponge-in-hand."""

    input_kind = "frame"
    has_wipe_steps = True
    rate_hz = 5.0
    ready = True

    def __init__(self):
        self.step, self.in_hand = "none", 0.0
        self.last_events = None

    def reset(self):
        self.last_events = None

    def load(self):
        pass

    def predict(self, tick, inputs):
        from astra.types import WIPE_STEPS, CheckResult, VisionEvents

        if tick % 10 == 0 or self.last_events is None:
            p = np.full(len(WIPE_STEPS), 0.01, np.float32)
            p[WIPE_STEPS.index(self.step)] = 0.94
            sponge = np.array([1 - self.in_hand, self.in_hand, 0, 0], np.float32)
            contact = np.array([0.95 if self.step != "none" else 0.0, 0.0, 0.0], np.float32)
            self.last_events = VisionEvents(
                object_state_probs={"old_part": np.full(4, 0.25), "replacement_part": np.full(4, 0.25),
                                    "sponge": sponge},
                object_xyz=np.zeros((8, 3)), object_visible=np.ones(8), grasped_probs=np.zeros((2, 9)),
                contact_probs=contact, checks=(CheckResult.UNKNOWN,) * 6, tick=tick, wipe_step_probs=p)
        return StagePrediction(stage_probs=np.full(7, 1 / 7), phase_probs=np.full(5, 0.2),
                               progress=min(1.0, tick / 5000), scene_ok=0.5)


def test_wipe_completes_only_when_every_face_is_done():
    det = ScriptedDetectors()
    vision = FakeVision()
    orch = TaskOrchestrator(CFG, build_stage_specs(CFG), det, vision, 50.0, wipe_script=False, wipe_target_count=6)
    orch.reset()
    w = World(orch)
    orch.stage = Stage.WIPE_CHAMBER
    assert orch.wipe_tracking
    w.base = EventState(active_arm=1, wipe_count=99)        # the contact count no longer decides
    w.step(2)
    w.grasp()
    vision.in_hand = 0.95
    w.step(40)
    for face in ("floor", "wall_x_neg", "wall_x_pos", "wall_y_neg"):    # wall_y_pos missing
        vision.step = face
        w.step(60)                                          # > the 1.0 s face dwell
    vision.step = "none"
    w.release()
    vision.in_hand = 0.0
    w.step(40, move=(0, 0, 0.12))
    assert orch.stage == Stage.WIPE_CHAMBER and orch.wipe_tracker.remaining == ["wall_y_pos"]
    # a retry keeps what the task has already credited
    orch._retry("test")
    assert orch.wipe_tracker.remaining == ["wall_y_pos"]
    w.grasp()
    vision.in_hand, vision.step = 0.95, "wall_y_pos"
    w.step(60)
    vision.step = "none"
    w.step(5)
    w.release()
    vision.in_hand = 0.0
    w.step(40, move=(0, 0, 0.12))
    assert orch.stage == Stage.PLACE_REPLACEMENT, w.events()
    assert orch.wipe_tracker.all_done


class RichFakeVision:
    """Configurable VisionEventClassifier stand-in for testing vision-driven orchestration."""

    input_kind = "frame"
    has_wipe_steps = True
    rate_hz = 5.0
    ready = True

    def __init__(self):
        from astra.types import CheckResult

        self.stage_probs = np.full(7, 1 / 7, np.float64)
        self.lid_open = 0.0
        self.checks = [CheckResult.UNKNOWN] * 6
        self.wipe_step = "none"
        self.wipe_contact = 0.0
        self.sponge_state = "on_table"
        self.sponge_rel_xyz = (0.65, 0.0, 0.05)
        self.last_events = None

    def reset(self):
        self.last_events = None

    def load(self):
        pass

    def predict(self, tick, inputs):
        from astra.orchestrator.wipe_tracker import (
            CHAMBER_OBJECT_INDEX,
            SPONGE_CHAMBER_CONTACT,
            SPONGE_OBJECT_INDEX,
        )
        from astra.types import OBJECT_STATE_CLASSES, WIPE_STEPS, VisionEvents

        if tick % 10 == 0 or self.last_events is None:
            wp = np.full(len(WIPE_STEPS), 0.01, np.float32)
            wp[WIPE_STEPS.index(self.wipe_step)] = 0.92
            sp = np.full(4, 0.02, np.float32)
            sp[OBJECT_STATE_CLASSES["sponge"].index(self.sponge_state)] = 0.94
            cprobs = np.zeros(3, np.float32)
            cprobs[SPONGE_CHAMBER_CONTACT] = self.wipe_contact
            xyz = np.zeros((8, 3), np.float32)
            xyz[CHAMBER_OBJECT_INDEX] = np.zeros(3, np.float32)
            xyz[SPONGE_OBJECT_INDEX] = np.asarray(self.sponge_rel_xyz, np.float32)
            self.last_events = VisionEvents(
                object_state_probs={"old_part": np.full(4, 0.25), "replacement_part": np.full(4, 0.25), "sponge": sp},
                object_xyz=xyz, object_visible=np.ones(8), grasped_probs=np.zeros((2, 9)),
                contact_probs=cprobs, checks=tuple(self.checks), tick=tick, wipe_step_probs=wp)
        return StagePrediction(stage_probs=self.stage_probs.copy(), phase_probs=np.full(5, 0.2),
                               progress=0.0, scene_ok=0.5, lid_open=self.lid_open)


def test_vision_driven_forward_only_stages_no_time_limit_and_dynamic_wipe():
    import math

    from astra.types import CheckResult

    cfg = dict(
        CFG,
        stage_budget_s=None,
        stall_seconds=0.0,
        vision_driven=True,
        wipe_side_budget_s=1.0,
        wipe_pickup_frames=2,
        wipe_drop_frames=2,
        wipe_face_dwell_s=0.6,
    )
    det = ScriptedDetectors()
    vision = RichFakeVision()
    orch = TaskOrchestrator(cfg, build_stage_specs(cfg), det, vision, 50.0, wipe_script=False)
    orch.reset()
    w = World(orch)

    # No time limit on dependent stages: staying 2000 ticks (40 s) in LIFT_LID never retries or skips
    w.step(2000)
    assert orch.stage == Stage.LIFT_LID and orch.retries == [0] * 6

    # Stage 1 cannot skip directly to Stage 3 even if vision says Stage 3
    vision.stage_probs = np.array([0.0, 0.0, 0.99, 0.0, 0.0, 0.0, 0.0])
    w.step(20)
    assert orch.stage == Stage.LIFT_LID

    # Stage 1 -> 2 via vision outcome check + lid_open >= target (no proprioceptive grasp needed)
    vision.stage_probs = np.full(7, 1 / 7)
    vision.checks[0] = CheckResult.SUCCESS
    vision.lid_open = 0.65
    out = w.step(15)
    assert orch.stage == Stage.EXTRACT_COMPONENT and out.prompt == "Extract the old part from the chamber"

    # Stage 2 -> 3 via vision check (never goes backward if stage_probs[0] spikes)
    vision.stage_probs = np.array([0.99, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    w.step(20)
    assert orch.stage == Stage.EXTRACT_COMPONENT
    vision.checks[1] = CheckResult.SUCCESS
    out = w.step(15)
    assert orch.stage == Stage.PACK_COMPONENT and out.prompt == "Pack the old part into the box"

    # Stage 3 -> 4 via vision stage_probs[3]
    vision.stage_probs = np.array([0.0, 0.0, 0.0, 0.95, 0.0, 0.0, 0.0])
    out = w.step(15)
    assert orch.stage == Stage.WIPE_CHAMBER and out.prompt == "Pick up the sponge on table"

    # Stage 4: pick up sponge on table (+X side) -> prompts nearest unwiped side ("Wipe right wall")
    vision.stage_probs = np.full(7, 1 / 7)
    vision.sponge_state = "in_hand"
    vision.sponge_rel_xyz = (0.30, 0.0, -0.10)
    out = w.step(25)
    assert out.prompt == "Wipe right wall"

    # Even if vision checks[3]=SUCCESS & stage_probs[4]=0.99, Stage 4 MUST NOT advance until all 5 sides are wiped
    vision.checks[3] = CheckResult.SUCCESS
    vision.stage_probs = np.array([0.0, 0.0, 0.0, 0.0, 0.99, 0.0, 0.0])
    w.step(30)
    assert orch.stage == Stage.WIPE_CHAMBER

    # Side budget expires on right wall (50 ticks) -> switches to nearest other side (floor)
    out = w.step(30)
    assert orch.stage == Stage.WIPE_CHAMBER and out.prompt == "Wipe floor"

    # Complete all 5 faces with contact
    for face in ("floor", "wall_x_pos", "wall_x_neg", "wall_y_neg", "wall_y_pos"):
        vision.wipe_step = face
        vision.wipe_contact = 0.95
        w.step(40)
    vision.wipe_step = "none"
    vision.wipe_contact = 0.0
    out = w.step(10)
    # Still holding sponge -> prompts "Put the sponge down", stays in Stage 4
    assert orch.stage == Stage.WIPE_CHAMBER and out.prompt == "Put the sponge down"

    # Release sponge onto table -> advances to Stage 5
    vision.sponge_state = "on_table"
    out = w.step(40)
    assert orch.stage == Stage.PLACE_REPLACEMENT
    assert out.prompt == "Unbox the new part and place it in the chamber"

    # Stage 5 -> 6 -> DONE via vision checks
    vision.stage_probs = np.full(7, 1 / 7)
    vision.checks[4] = CheckResult.SUCCESS
    out = w.step(15)
    assert orch.stage == Stage.CLOSE_LID and out.prompt == "Close and lock the chamber"

    vision.checks[5] = CheckResult.SUCCESS
    out = w.step(15)
    assert orch.stage == Stage.DONE
    assert all(math.isinf(s.budget_s) for s in orch.specs)
    assert orch.retries == [0] * 6


def test_runtime_yaml_has_unlimited_stages_and_wipe_side_budget():
    import math

    import yaml
    from conftest import SRC

    cfg = yaml.safe_load((SRC / "astra" / "config" / "runtime.yaml").read_text(encoding="utf-8"))
    orch_cfg = cfg["orchestrator"]
    assert orch_cfg["vision_driven"] is True
    assert orch_cfg["wipe_side_budget_s"] > 0
    specs = build_stage_specs(orch_cfg)
    assert all(math.isinf(s.budget_s) for s in specs)
