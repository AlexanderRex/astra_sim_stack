"""Wipe sub-step prompts (13-instruction labels, checkpoint-25000)."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
from test_orchestrator import CFG, ScriptedDetectors, World, drive_to_wipe

from astra.orchestrator.stage_classifier import StageClassifier
from astra.orchestrator.stage_specs import STAGE_PROMPTS, build_stage_specs
from astra.orchestrator.task_orchestrator import TaskOrchestrator
from astra.orchestrator.wipe_steps import (
    EVAL_FACE_ORDER,
    PICK_UP_SPONGE,
    PUT_SPONGE_DOWN,
    SPONGE_POINT,
    TASKS_V2,
    WIPE_FACE_POINTS,
    WipeSteps,
)
from astra.types import CanonicalObs, EventState, OrchestratorEvent, PolicySource, SimAction, Stage

from conftest import REPO

WS_CFG = {**CFG, "wipe_steps": {"enabled": True, "pickup_timeout_s": 15.0, "face_timeout_s": 25.0}}


def test_prompts_are_the_training_instructions():
    """Every prompt the runtime can send is one of the 13 training instructions, word for word."""
    assert [p for p in STAGE_PROMPTS if p != "Wipe the chamber"] == [TASKS_V2[i] for i in (0, 1, 2, 10, 11)]
    assert {PICK_UP_SPONGE, PUT_SPONGE_DOWN, *WIPE_FACE_POINTS} == set(TASKS_V2[3:10])
    assert sorted(EVAL_FACE_ORDER) == sorted(WIPE_FACE_POINTS)
    tasks = REPO / "data" / "galbot_gr00t_v21" / "meta" / "tasks.jsonl"
    if tasks.is_file():  # the dataset is not in the repo (or the test image); check it when present
        rows = [json.loads(line) for line in tasks.read_text().splitlines() if line.strip()]
        assert [r["task"] for r in sorted(rows, key=lambda r: r["task_index"])] == list(TASKS_V2)


def test_steps_follow_the_score_points():
    ws = WipeSteps()
    ev = EventState()
    scored: list[str] = []
    assert ws.update(0, ev, scored) == PICK_UP_SPONGE
    scored.append(SPONGE_POINT)
    assert ws.update(1, ev, scored) == "Wipe right wall"
    scored.append(WIPE_FACE_POINTS["Wipe left wall"])  # out of order: skipped when its turn comes
    assert ws.update(2, ev, scored) == "Wipe right wall"
    for i, face in enumerate(("Wipe right wall", "Wipe floor")):
        scored.append(WIPE_FACE_POINTS[face])
        assert ws.update(3 + i, ev, scored) == ("Wipe floor", "Wipe far wall")[i]
    scored += [WIPE_FACE_POINTS["Wipe far wall"], WIPE_FACE_POINTS["Wipe near wall"]]
    assert ws.update(5, ev, scored) == PUT_SPONGE_DOWN and ws.all_faces_done


def test_steps_from_proxies_and_timeouts():
    ws = WipeSteps(pickup_timeout_s=1.0, face_timeout_s=2.0, control_hz=10.0)
    ev = EventState()
    assert ws.update(0, ev) == PICK_UP_SPONGE
    assert ws.update(5, dataclasses.replace(ev, wipe_count=1)) == PICK_UP_SPONGE  # no wipe before the sponge
    assert ws.update(6, dataclasses.replace(ev, holding=(False, True), wipe_count=1)) == "Wipe right wall"
    held = dataclasses.replace(ev, holding=(False, True))
    assert ws.update(7, dataclasses.replace(held, wipe_count=2)) == "Wipe floor"  # a new qualified contact
    assert ws.update(26, dataclasses.replace(held, wipe_count=2)) == "Wipe floor"
    assert ws.update(27, dataclasses.replace(held, wipe_count=2)) == "Wipe left wall"  # 2 s timeout
    assert ws.update(28, dataclasses.replace(held, wipe_count=0)) == "Wipe left wall"  # counter restarted
    assert ws.update(29, dataclasses.replace(held, wipe_count=1)) == "Wipe far wall"
    ws.finish_faces()
    assert ws.update(30, held) == PUT_SPONGE_DOWN
    ws.reset(40)
    assert ws.update(49, ev) == PICK_UP_SPONGE and ws.update(50, ev) == "Wipe right wall"  # 1 s pick-up timeout
    with pytest.raises(ValueError, match="face_order"):
        WipeSteps(face_order=EVAL_FACE_ORDER[:4])


def test_orchestrator_sends_the_wipe_steps():
    orch = TaskOrchestrator(WS_CFG, build_stage_specs(WS_CFG), ScriptedDetectors(), StageClassifier(None), 50.0,
                            wipe_script=False, wipe_target_count=6)
    orch.reset()
    w = World(orch)
    drive_to_wipe(orch, w)
    entered = [o for o in w.outputs if o.event == OrchestratorEvent.ADVANCE and o.stage == Stage.WIPE_CHAMBER]
    assert len(entered) == 1 and entered[0].prompt == PICK_UP_SPONGE
    w.step(3)
    w.grasp()
    out = w.outputs[-1]
    assert (out.event, out.prompt) == (OrchestratorEvent.NEW_PROMPT, "Wipe right wall")
    for n in range(1, 6):
        out = w.step(2, wipe_count=n)
    assert out.prompt == PUT_SPONGE_DOWN and orch.stage == Stage.WIPE_CHAMBER
    prompts = [o.prompt for o in w.outputs if o.event == OrchestratorEvent.NEW_PROMPT]
    assert prompts == [*EVAL_FACE_ORDER, PUT_SPONGE_DOWN]
    w.base = dataclasses.replace(w.base, wipe_count=5)
    w.step(5)
    w.release()
    w.step(30, move=(0, 0, 0.12))  # five faces, not wipe_target_count (6) contacts, end the stage
    assert orch.stage == Stage.PLACE_REPLACEMENT, w.events()
    assert w.outputs[-1].prompt == "Unbox the new part and place it in the chamber"


def test_wipe_steps_off_sends_the_stage_prompt():
    orch = TaskOrchestrator(CFG, build_stage_specs(CFG), ScriptedDetectors(), StageClassifier(None), 50.0,
                            wipe_script=False, wipe_target_count=6)
    orch.reset()
    w = World(orch)
    drive_to_wipe(orch, w)
    w.grasp()
    w.step(5, wipe_count=3)
    assert {o.prompt for o in w.outputs if o.stage == Stage.WIPE_CHAMBER} == {"Wipe the chamber"}


def test_oracle_keeps_the_put_down_until_the_sponge_is_released(tmp_path):
    """Under the sim oracle the labels' rule ends WIPE_CHAMBER: release + 15 ticks after the flag."""
    from astra.orchestrator.sim_stage_oracle import SimStageOracle

    events = tmp_path / "run0" / "env_0000" / "episode_000000" / "events.jsonl"
    events.parent.mkdir(parents=True)
    f = events.open("w")
    write = lambda **e: (f.write(json.dumps(e) + "\n"), f.flush())  # noqa: E731
    write(type="episode_started")
    oracle = SimStageOracle(tmp_path)
    orch = TaskOrchestrator(WS_CFG, build_stage_specs(WS_CFG), ScriptedDetectors(), StageClassifier(None), 50.0,
                            wipe_script=False, oracle=oracle)
    orch.reset()
    closed = SimAction(np.r_[np.zeros(14), -1.0, -1.0, np.zeros(3)].astype(np.float32), 0, PolicySource.GROOT)
    opened = SimAction(np.r_[np.zeros(14), 1.0, 1.0, np.zeros(3)].astype(np.float32), 0, PolicySource.GROOT)
    outs = []

    def step(n=1, action=None):
        for _ in range(n):
            tick = len(outs)
            obs = CanonicalObs(tick=tick, t=tick / 50, images={}, state=np.zeros(52, np.float32),
                               joint_pos=np.zeros(77, np.float32), joint_vel=np.zeros(77, np.float32),
                               gripper_raw=np.zeros(2, np.float32), eef_base_pos=np.zeros((2, 3)),
                               eef_base_rotmat=np.tile(np.eye(3), (2, 1, 1)), last_action=np.zeros(19, np.float32))
            outs.append(orch.update(obs, action, {}))
        return outs[-1]

    for stage in ("1. Lift off chamber top", "2. Extract large part", "3. Pack part into box"):
        write(type="stage_completed", stage=stage)
    step(3)
    assert orch.stage == Stage.WIPE_CHAMBER and outs[-1].prompt == PICK_UP_SPONGE
    write(type="score_point", point=SPONGE_POINT)
    assert step(1, closed).prompt == "Wipe right wall"
    write(type="score_point", point=WIPE_FACE_POINTS["Wipe right wall"])
    out = step(1, closed)
    assert (out.event, out.prompt) == (OrchestratorEvent.NEW_PROMPT, "Wipe floor")
    for face in EVAL_FACE_ORDER[1:]:
        write(type="score_point", point=WIPE_FACE_POINTS[face])
    write(type="stage_completed", stage="4. Wiping of the chamber")
    out = step(1, closed)
    assert (out.event, out.prompt, orch.stage) == (OrchestratorEvent.NEW_PROMPT, PUT_SPONGE_DOWN, Stage.WIPE_CHAMBER)
    step(100, closed)  # still holding the sponge: the put-down goes on
    assert orch.stage == Stage.WIPE_CHAMBER and outs[-1].prompt == PUT_SPONGE_DOWN
    step(15, opened)  # the labels switch RELEASE_MARGIN (15) ticks after the release tick
    assert orch.stage == Stage.WIPE_CHAMBER
    out = step(1, opened)
    assert out.event == OrchestratorEvent.ADVANCE and orch.stage == Stage.PLACE_REPLACEMENT
    assert "sponge released" in orch.last_reason
    f.close()


def test_router_flushes_groot_on_a_new_prompt():
    from types import SimpleNamespace

    from astra.policies.router import PolicyRouter
    from astra.types import OrchestratorOutput, Phase

    groot = SimpleNamespace(reset=lambda: None)
    r = PolicyRouter({"default_source": "groot", "stage_to_source": ["groot"] * 6}, None, groot, None)
    r.reset()
    new = OrchestratorOutput(Stage.WIPE_CHAMBER, Phase.APPROACH, "Wipe floor", OrchestratorEvent.NEW_PROMPT)
    assert r.select_source(new) == (PolicySource.GROOT, True)
    r.active_source = PolicySource.SCRIPT  # the scripted wipe ignores prompts
    assert r.select_source(new) == (PolicySource.SCRIPT, False)
