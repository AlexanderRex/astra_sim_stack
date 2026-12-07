"""Fake env and observations for the tests."""

from __future__ import annotations

import numpy as np
import torch
from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS

from astra.adapter.rotations import matrix_to_quat, quat_to_matrix

N_JOINTS = 77
LEFT_ARM = [50, 53, 55, 57, 59, 61, 63]
RIGHT_ARM = [51, 54, 56, 58, 60, 62, 64]
GRIPPERS = [65, 69]


def make_raw_obs(
    rng: np.random.Generator,
    joint_pos: np.ndarray | None = None,
    actions: np.ndarray | None = None,
    blank: bool = False,
    image_dtype: str = "uint8",
) -> dict:
    """Raw env observation as the evaluation service returns it, tensors with num_envs = 1.

    ``joint_pos`` is the absolute pose; it is sent relative to ``JOINT_DEFAULT_POS``.
    """
    jp = joint_pos if joint_pos is not None else rng.normal(scale=0.3, size=N_JOINTS)
    act = actions if actions is not None else np.zeros(19)
    eef_pos = np.array([[0.5, 0.3, 1.0], [0.5, -0.3, 1.0]])
    eef_quat = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])

    def img(h, w):
        if blank:
            a = np.zeros((h, w, 3), np.uint8)
        else:
            a = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
        if image_dtype == "float":
            return torch.from_numpy(a.astype(np.float32) / 255.0)[None]
        return torch.from_numpy(a)[None]

    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))[None]  # noqa: E731
    return {
        "policy": {
            "actions": t(act),
            "joint_pos": t(jp - np.asarray(JOINT_DEFAULT_POS)),  # relative to the default pose
            "joint_vel": t(np.zeros(N_JOINTS)),
            "eef_pos": t(eef_pos),
            "eef_quat": t(eef_quat),
            "gripper_pos": t(np.zeros(2)),
            "first_person_camera_rgb": img(480, 640),
            "left_hand_camera_rgb": img(224, 224),
            "right_hand_camera_rgb": img(224, 224),
        },
        "embodiment_general_obs": {},  # empty, as grpc_runner sends it
    }


class FakeEnv:
    """Steps synchronously; reports the last action back; ends after ``max_steps``.

    The arm "tracks" commands: the last commanded pose is echoed in ``actions``. Grippers move to the
    commanded side (closed 1.703, open 0) over a few ticks.
    """

    def __init__(self, rng: np.random.Generator, max_steps: int = 200, three_tuple: bool = True):
        self.rng = rng
        self.max_steps = max_steps
        self.three_tuple = three_tuple
        self.steps = 0
        self.actions: list[np.ndarray] = []
        self.jp = rng.normal(scale=0.3, size=N_JOINTS)
        self.jp[GRIPPERS] = 0.0

    def first_obs(self) -> dict:
        return make_raw_obs(self.rng, self.jp.copy())

    def step(self, action):
        a = action.detach().cpu().numpy()
        assert a.ndim == 2 and a.shape[0] == 1, a.shape
        self.actions.append(a[0].copy())
        for i, col in enumerate((14, 15)):
            target = 1.703 if a[0, col] < 0 else 0.0
            self.jp[GRIPPERS[i]] += np.clip(target - self.jp[GRIPPERS[i]], -0.3, 0.3)
        self.steps += 1
        obs = make_raw_obs(self.rng, self.jp.copy(), actions=a[0])
        done = self.steps >= self.max_steps
        term = torch.tensor([done])
        trunc = torch.tensor([False])
        if self.three_tuple:
            return obs, term, trunc
        return obs, torch.zeros(1), term, trunc, {}


__all__ = ["FakeEnv", "make_raw_obs", "quat_to_matrix", "matrix_to_quat"]
