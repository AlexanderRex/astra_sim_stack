import json

import numpy as np
import pytest
from astra.perception.galbot import JOINT_DEFAULT_POS

from stage6_close import (CLOSE_ON_LID, CLOSE_WRIST_AHEAD, LID_HINGE, close_lid, closing_wrist, held_lid_angle, lid_axes,
                          turned_with_lid)
from workcell_motion import WorkcellMotion


@pytest.mark.parametrize("terminated, reason", [(True, "service_success"), (False, "episode_timed_out_during_closing")])
def test_closing_reports_the_terminal_result(tmp_path, terminated, reason):
    observation = {"policy": {
        "first_person_camera_rgb": np.zeros((1, 1, 1, 3), dtype=np.uint8),
        "joint_pos": np.zeros_like(JOINT_DEFAULT_POS)[None],
    }}

    class TerminalEnv:
        steps = 0

        def step(self, action):
            self.steps += 1
            return observation, np.array([terminated]), np.array([not terminated])

    completed, finished = close_lid(TerminalEnv(), observation, tmp_path)

    assert completed is terminated
    assert finished
    assert json.loads((tmp_path / "closing.json").read_text())["reason"] == reason

    env = TerminalEnv()
    motion = WorkcellMotion(env, observation)
    assert not motion.step()
    assert not motion.step()
    assert env.steps == 1


def test_alignment_discards_competing_rim_before_ranking(monkeypatch):
    import stage2_extract as extraction

    # Equal headings, with a longer distractor where the fallback previously jumped.
    segments = np.array([[[0, 0, 200, 0]], [[0, 10, 190, 10]]], dtype=np.float32)

    class Detector:
        def detect(self, gray):
            return (segments,)

    class Camera:
        def pixels_on_plane(self, line, height):
            x, y, width = (.29, .05, .70) if line[0, 1] == 0 else (.47, -.17, .65)
            return np.array([[x, y - width / 2, height], [x, y + width / 2, height]])

    monkeypatch.setattr(extraction.cv2, "createLineSegmentDetector", Detector)
    rgb = np.zeros((16, 210, 3), dtype=np.uint8)
    unrestricted, _ = extraction.open_chamber_anchor(rgb, Camera())
    tracked, _ = extraction.open_chamber_anchor(rgb, Camera(), near=np.array([.82, -.16]))
    np.testing.assert_allclose(unrestricted[:2], [.65, .05])
    np.testing.assert_allclose(tracked[:2], [.83, -.17])


def test_the_hand_on_the_lid_turns_down_with_it():
    np.testing.assert_allclose(lid_axes(37.).T @ lid_axes(37.), np.eye(3), atol=1e-12)
    np.testing.assert_allclose(lid_axes(0.)[:, 2], [0., 0., 1.], atol=1e-12)
    for degrees in (80., 43., 0.):
        np.testing.assert_allclose(closing_wrist(degrees)[0], LID_HINGE + lid_axes(degrees) @ CLOSE_ON_LID, atol=1e-12)
    # Turned about the hinge with the lid, the hand keeps its place on the lid and turns as much as the lid does.
    for start, turn in ((43., -44.), (76., -30.)):
        held = closing_wrist(start)
        moved = turned_with_lid(held, turn)
        np.testing.assert_allclose(moved[0], closing_wrist(start + turn)[0], atol=1e-12)
        assert abs(np.rad2deg((moved[1] * held[1].inv()).magnitude()) - abs(turn)) < 1e-9
    assert turned_with_lid(closing_wrist(43.), -43.)[0][2] < closing_wrist(43.)[0][2]
    # The angle of the lid follows from where the wrist holds it.
    for degrees in (30., 60.):
        assert abs(held_lid_angle(closing_wrist(degrees)[0]) + CLOSE_WRIST_AHEAD - degrees) < .5
