import json

import numpy as np
import pytest
from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS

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
