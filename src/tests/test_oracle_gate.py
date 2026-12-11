"""The test-only oracle release gate of astra.rl.stage_env (StageEnvConfig.oracle_release_gate), on the
fake sim of test_stage3_reward_v6: the carrying gripper stays closed until the part is within the
gate (near the box centre, not too high), then opens ("trigger") or lets the policy open ("veto"),
and stays open."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from astra.rl.stage_env import StageEnvConfig  # noqa: E402

from test_stage3_reward_v6 import CX, CY, RIM, act, make_env  # noqa: E402


def path_through_gate(T=10):
    """One env: far from the box until step 4, over the centre 4 cm above the rim at steps 4-6,
    over the centre but 20 cm up at step 7, then off to the side."""
    far = np.array([CX - 0.6, CY, RIM + 0.10])
    centre_low = np.array([CX + 0.02, CY - 0.01, RIM + 0.04])
    centre_high = np.array([CX, CY, RIM + 0.20])
    side = np.array([CX + 0.4, CY, RIM + 0.10])
    pts = [far] * 4 + [centre_low] * 3 + [centre_high] + [side] * (T + 1 - 8)
    path = np.array(pts, np.float64)[:, None, :]
    return path, path.copy()


def run_gate(mode, opens):
    cfg = StageEnvConfig(stage=3, reward_version=6, episode_steps=100, oracle_release_gate=mode)
    path, grip = path_through_gate()
    e = make_env(cfg, path, grip)
    e.gate_open = np.zeros(1, dtype=bool)
    sent = []
    sim_step = e.env.step

    def recording_step(a):
        sent.append(float(a[0, 15]))  # 14 + arm 1: the right gripper command the sim receives
        return sim_step(a)

    e.env.step = recording_step
    for t in range(len(opens)):
        e.step(act(1, np.array([opens[t]])))
    return np.array(sent), e


def test_off_by_default_passes_the_policy_command():
    cfg = StageEnvConfig()
    assert cfg.oracle_release_gate == ""


def test_trigger_holds_closed_outside_then_opens_inside_and_stays_open():
    # the policy opens at step 1 (far from the box) and closes again at step 8
    opens = [False, True, True, False, False, False, False, False, False, False]
    sent, e = run_gate("trigger", opens)
    # step t (1-based) acts on the part position before it: steps 1-4 see "far", step 5 the centre
    assert list(sent[:4]) == [0.0, 0.0, 0.0, 0.0]
    assert list(sent[4:]) == [1.0] * 6
    # the release is recorded where the gate opened: over the centre, 4 cm above the rim
    assert e.rel_open[0]
    assert abs(e.rel_point[0, 2] - (RIM + 0.04)) < 1e-6


def test_veto_lets_only_an_opening_inside_the_gate_through():
    # the policy opens far away (steps 1-2: vetoed), keeps closed over the centre at step 5, then
    # opens over the centre at step 6 (let through) and closes again at step 9 (stays open)
    opens = [True, True, False, False, False, True, False, False, False, False]
    sent, _e = run_gate("veto", opens)
    assert list(sent[:5]) == [0.0] * 5
    assert list(sent[5:]) == [1.0] * 5


def test_veto_does_not_open_high_over_the_box():
    # the only opening comes at step 8, when the part is over the centre but 20 cm above the rim
    opens = [False] * 7 + [True] + [False] * 2
    sent, _e = run_gate("veto", opens)
    assert list(sent) == [0.0] * 10


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="oracle_release_gate"):
        StageEnvConfig(oracle_release_gate="always")
