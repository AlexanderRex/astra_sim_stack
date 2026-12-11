import json

import numpy as np
import pytest
from astra.perception.galbot import JOINT_DEFAULT_POS

from stage6_close import close_lid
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
