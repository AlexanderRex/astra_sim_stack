"""Stage-3 reward v6, post-outcome truncation and same-start groups (astra.rl.stage_env), on a fake
sim: the part follows a scripted path, the scorer's stage flag is set by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from astra.rl.stage_env import StageEnvConfig, StageTaskEnv  # noqa: E402

CX, CY, HALF, RIM = 0.70, -0.40, 0.175, 0.80
TARGET = np.array([CX, CY, RIM + 0.05])


class _Robot:
    body_names = ["base", "right_gripper_link"]

    def __init__(self, n):
        self.data = type("D", (), {})()
        self.data.body_pos_w = torch.zeros(n, 2, 3)


class _Scene:
    def __init__(self, n):
        self.env_origins = torch.zeros(n, 3)
        self.robot = _Robot(n)

    def __getitem__(self, name):
        assert name == "robot"
        return self.robot


class _Task:
    def __init__(self, n):
        self._stage_flags = torch.zeros(n, 6, dtype=torch.bool)
        self._process_score = torch.zeros(n)
        self.part = torch.zeros(n, 3)

    def _box_geometry(self):
        return CX, CY, HALF, RIM

    def _asset_pos_w(self, _u, _name):
        return self.part.clone()

    def _part_inside_box(self, _u, pos):
        return ((pos[:, :2] - torch.tensor([CX, CY])).abs().max(dim=1).values <= HALF) & (pos[:, 2] < RIM)


class _Sim:
    """Each step moves the part (and the gripper body) to the next scripted position."""

    def __init__(self, env, path, grip):
        self.e, self.path, self.grip, self.t = env, path, grip, 0

    def step(self, _action):
        self.t += 1
        self.e.task.part = torch.as_tensor(self.path[self.t], dtype=torch.float32)
        self.e.unwrapped.scene.robot.data.body_pos_w[:, 1] = torch.as_tensor(self.grip[self.t], dtype=torch.float32)
        return None, None, None, None, {}


def make_env(cfg, path, grip):
    e = StageTaskEnv.__new__(StageTaskEnv)
    n = path.shape[1]
    e.cfg, e.num_envs, e._torch, e.device = cfg, n, torch, "cpu"
    e.task = _Task(n)
    e.unwrapped = type("U", (), {"step_dt": 0.02, "scene": _Scene(n)})()
    e.env = _Sim(e, path, grip)
    e.task.part = torch.as_tensor(path[0], dtype=torch.float32)
    e.unwrapped.scene.robot.data.body_pos_w[:, 1] = torch.as_tensor(grip[0], dtype=torch.float32)
    e.done = torch.zeros(n, dtype=torch.bool)
    e.dropped = torch.zeros(n, dtype=torch.bool)
    e.arm = np.ones(n, dtype=np.int64)       # right arm carries
    e.cmd0 = np.zeros(n)                     # gripper command at the start (closed = 0 here)
    e.released = np.zeros(n, dtype=bool)
    e.t_ep, e._grip_ids, e.trace = 0, None, None
    e._reset_release_tracking()
    e.prev_phi = e._potential()
    return e


def act(n, open_mask):
    a = np.zeros((n, 19), np.float32)
    a[:, 3] = a[:, 10] = 1.0                  # unit quaternions for both arm targets
    a[:, 15] = np.where(open_mask, 1.0, 0.0)  # 14 + arm 1: the right gripper command
    return a


def phi(p):
    return -float(np.linalg.norm(np.asarray(p) - TARGET))


def run(cfg, path, grip, opens, success_at=None):
    e = make_env(cfg, path, grip)
    T, n = path.shape[0] - 1, path.shape[1]
    rewards, terms, truncs = [], [], []
    for t in range(1, T + 1):
        if success_at is not None:
            for i, s in enumerate(success_at):
                if s is not None and t >= s:
                    e.task._stage_flags[i, 2] = True
        _o, r, term, trunc, _info = e.step(act(n, opens[t - 1]))
        rewards.append(r.numpy().copy())
        terms.append(term.numpy().copy())
        truncs.append(trunc.numpy().copy())
    return e, np.array(rewards), np.array(terms), np.array(truncs)


def scripted(T=12):
    """4 envs: 0 released over the box centre then success; 1 released outside; 2 never released;
    3 released over the box, falls through it to the floor inside the footprint."""
    n = 4
    start = np.array([CX - 1.0, CY - 0.3, RIM + 0.10])
    path = np.tile(start, (T + 1, n, 1)).astype(np.float64)
    grip = path.copy()
    over = np.array([CX + 0.03, CY, RIM + 0.04])
    outside = np.array([CX - 0.5, CY, RIM + 0.04])
    for t in range(1, T + 1):
        f = min(1.0, t / 4)
        path[t, 0] = grip[t, 0] = start + f * (over - start)
        path[t, 1] = grip[t, 1] = start + f * (outside - start)
        path[t, 2] = grip[t, 2] = start + f * (over - start)
        path[t, 3] = grip[t, 3] = start + f * (over - start)
    opens = np.zeros((T, n), bool)
    opens[4:, 0] = opens[4:, 1] = opens[4:, 3] = True    # commanded open from step 5
    for t in range(6, T + 1):                             # the part leaves the gripper at step 6
        grip[t, 0] = grip[t, 1] = grip[t, 3] = grip[5, 0] + np.array([0, 0, 0.2])
        path[t, 0] = [CX + 0.03, CY, RIM - 0.01]          # rests in the box
        path[t, 1] = [CX - 0.5, CY, 0.76]                 # rests on the table
        path[t, 3] = [CX + 0.03, CY, 0.05]                # fell through: floor, inside the footprint
    grip[6:, 1] = path[5, 1] + np.array([0, 0, 0.2])
    grip[6:, 3] = path[5, 3] + np.array([0, 0, 0.2])
    return path, grip, opens


def cfg6(**kw):
    base = dict(stage=3, reward_version=6, drop_penalty=0.5, episode_steps=12, outcome_truncate=True,
                outcome_after_release_s=0.1)  # 5 steps at 20 ms
    base.update(kw)
    return StageEnvConfig(**base)


def test_v6_returns_order_and_terms():
    path, grip, opens = scripted()
    e, R, term, trunc = run(cfg6(), path, grip, opens, success_at=[8, None, None, None])
    ret = R.sum(axis=0)
    # env 0: potential gain to the success step, release score over the box (3 cm, 4 cm above the
    # rim), success; nothing after the success (stage done)
    d0, z0 = 0.03, 0.04
    rel0 = 0.5 * math.exp(-d0 / 0.12) - 0.2 * min(1.0, z0 / 0.08)
    exp0 = phi(path[8, 0]) - phi(path[0, 0]) + rel0 + 1.0
    assert ret[0] == pytest.approx(exp0, abs=1e-4)
    # env 1: released outside: -0.2; the potential follows the part to the table
    exp1 = phi(path[-1, 1]) - phi(path[0, 1]) - 0.2
    assert ret[1] == pytest.approx(exp1, abs=1e-4)
    # env 2: never released: -0.3 on the last step only
    assert R[-1, 2] == pytest.approx(phi(path[-1, 2]) - phi(path[-2, 2]) - 0.3, abs=1e-4)
    assert R[:-1, 2].sum() == pytest.approx(phi(path[-2, 2]) - phi(path[0, 2]), abs=1e-4)
    # env 3: fell through the box: no drop; the potential counts it at 1 cm below the rim
    assert not e.dropped[3]
    floor = np.array([CX + 0.03, CY, RIM - 0.01])
    assert ret[3] == pytest.approx(phi(floor) - phi(path[0, 3]) + rel0, abs=1e-4)
    assert ret[0] > ret[3] > ret[2] > ret[1]


def test_outcome_truncation():
    path, grip, opens = scripted()
    _e, _R, term, trunc = run(cfg6(), path, grip, opens, success_at=[8, None, None, None])
    # success terminates env 0 from step 8; the release counts at step 6 for envs 1 and 3, which are
    # truncated 5 steps later (step 11) and stay so; env 2 never
    assert term[:7, 0].sum() == 0 and term[7:, 0].all()
    first = lambda col: int(np.argmax(col)) + 1 if col.any() else None  # noqa: E731
    assert first(trunc[:, 1]) == 11 and trunc[10:, 1].all()
    assert first(trunc[:, 3]) == 11
    assert not trunc[:, 2].any()


def test_drop_outside_the_footprint_still_counts():
    path, grip, opens = scripted()
    path[6:, 1] = [CX - 0.5, CY, 0.05]   # outside release falls off the table
    e, R, _term, trunc = run(cfg6(), path, grip, opens)
    assert e.dropped[1]
    assert R[:, 1].min() < -0.5 + 1e-6 or R[:, 1].sum() < -0.2
    assert trunc[5:, 1].all()            # truncated from the drop on


def test_v5_and_no_truncation_unchanged():
    path, grip, opens = scripted()
    cfg = StageEnvConfig(stage=3, reward_version=5, drop_penalty=1.0, episode_steps=12)
    e, R, _term, trunc = run(cfg, path, grip, opens, success_at=[8, None, None, None])
    assert not trunc.any()
    assert e.dropped[3]                   # v5 still flags the fall-through as a drop
    assert R[:, 1].sum() == pytest.approx(-0.2, abs=1e-6)   # v5: no shaping, outside release -0.2
    assert R[:, 2].sum() == pytest.approx(0.0, abs=1e-6)    # v5: no no-release cost


def test_same_start_groups():
    e = StageTaskEnv.__new__(StageTaskEnv)
    e.num_envs, e.start_ids = 4, np.arange(10, 300)
    e.cfg = StageEnvConfig(start_group_size=1)
    e.rng = np.random.default_rng(100)
    plain = np.random.default_rng(100).choice(e.start_ids, size=4, replace=True)
    assert (e._choose_starts() == plain).all()       # unchanged draws without groups
    e.cfg = StageEnvConfig(start_group_size=4)
    for _ in range(5):
        s = e._choose_starts()
        assert len(set(s.tolist())) == 1
    e.cfg = StageEnvConfig(start_group_size=2)
    s = e._choose_starts()
    assert s[0] == s[1] and s[2] == s[3]
    e.cfg = StageEnvConfig(start_group_size=3)
    with pytest.raises(ValueError):
        e._choose_starts()
