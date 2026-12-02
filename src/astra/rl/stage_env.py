"""The task's environment, restricted to one stage: episodes start from recorded stage-start states.

Runs where Kit runs (RLinf's Isaac subprocess, or a test script); the policy side is
astra.rl.rlinf_env. Gym-style: ``reset()`` and ``step(action)`` on a (num_envs, 19) batch of env actions.

reset (all envs together; partial resets would step envs that are mid-episode):
  1. pick one start per env from the start-state file (scripts/build_rl_start_states.py), at
     random among the starts whose ``fraction`` is in the allowed set (curriculum);
  2. ``reset_to`` that scene state (env-relative), then hold the demonstration's arm and gripper
     command for ``hold_steps`` so the IK targets and the grippers (closed on a carried part) match
     the restored pose and the cameras show it;
  3. tell the task's scorer that every earlier stage is done, with the part's resting reference and
     resting heights from the recording, so the task's own checks credit this stage. This comes after
     the hold steps, because the scorer clears an env's state on its first two steps after a reset.

step: the service's action checks and normalisation, one env step, then the training reward:
  - +success_reward once, on the step the task credits the stage (its own _check_success);
  - stage 3 only: a potential-based shaping term, shaping_scale * (phi_t - phi_{t-1}) with
    phi = -|part - point above the box centre| (m), while the stage is open;
  - -drop_penalty once if the part is lost: below drop_z (env-local, m, off the table), further than
    max_part_dist from the shaping target (a physics blow-up flings it away), or not finite. Shaping
    stops once the part is lost, and its distance is capped at max_part_dist.
``terminated`` is the latched stage-done flag; the episode keeps running (RLinf ignores
terminations and resets every env at the start of each rollout).

The reward reads privileged sim state and exists only in training; the policy sees only what the
evaluation service sends.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

PART = "Chamber002"  # the original part


@dataclass
class StageEnvConfig:
    stage: int = 3                       # 1-based task stage
    starts_path: str = "/workspace/data/rl/stage3_starts.npz"
    # Allowed start fractions. 2/3 is excluded for stage 3: holding still from those starts lets the
    # part settle into the box and credits the stage in most envs (stage_check --hold-rounds).
    fractions: list[float] = field(default_factory=lambda: [0.0, 1 / 3])
    hold_steps: int = 10
    success_reward: float = 1.0
    shaping_scale: float = 1.0
    drop_penalty: float = 0.5
    drop_z: float = 0.5                  # env-local z below which the part has fallen off the table
    box_target_above_rim: float = 0.05   # shaping target: this far above the box rim, over its centre
    max_part_dist: float = 3.0           # m from the shaping target (the part starts ~1.3 m away): beyond it, lost
    seed: int = 0


def find_task(env: Any) -> Any:
    """The ChamberServiceTask instance whose _check_success scores this env."""
    u = env.unwrapped
    arena = getattr(u.cfg, "isaaclab_arena_env", None)
    for cand in (getattr(getattr(arena, "orchestrator", None), "task", None), getattr(arena, "task", None)):
        if cand is not None and hasattr(cand, "_check_success") and hasattr(cand, "STAGE_POINT_SLICES"):
            return cand
    raise RuntimeError("cannot find the task's scorer (isaaclab_arena_env.orchestrator.task)")


def nest_state(flat: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """{"articulation/robot/joint_position": x} -> {"articulation": {"robot": {"joint_position": x}}}."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for key, value in flat.items():
        group, asset, name = key.split("/")
        out.setdefault(group, {}).setdefault(asset, {})[name] = value
    return out


class StageTaskEnv:
    def __init__(self, cfg: StageEnvConfig, num_envs: int, seed: int | None = None) -> None:
        import torch

        from astra.rl.task_env import make_task_env

        self.cfg = cfg
        self.env, self.env_cfg = make_task_env(num_envs=num_envs, seed=seed)
        self.unwrapped = self.env.unwrapped
        self.num_envs = int(num_envs)
        self.device = self.unwrapped.device
        self.task = find_task(self.env)
        self.rng = np.random.default_rng(cfg.seed if seed is None else seed)
        self._torch = torch

        data = np.load(cfg.starts_path)
        frac = data["fraction"]
        keep = np.zeros(len(frac), bool)
        for f in cfg.fractions:
            keep |= np.isclose(frac, f, atol=1e-3)
        if not keep.any():
            raise ValueError(f"no start in {cfg.starts_path} has a fraction in {cfg.fractions}")
        self.start_ids = np.flatnonzero(keep)
        self.states = {k[len("state/"):]: data[k] for k in data.files if k.startswith("state/")}
        self.hold = data["hold_action"].astype(np.float32)
        self.ref = data["old_part_ref"].astype(np.float32)
        self.new_min_z = data["new_part_min_z"].astype(np.float32)
        self.sponge_min_z = data["sponge_min_z"].astype(np.float32)
        self.case = data["case"]
        self.start_step = data["step"]

        n = self.num_envs
        self.done = torch.zeros(n, dtype=torch.bool)
        self.dropped = torch.zeros(n, dtype=torch.bool)
        self.prev_phi = torch.zeros(n)
        self.chosen = np.zeros(n, dtype=np.int64)

    # ------------------------------------------------------------------ gym API
    def reset(self, seed: int | None = None, env_ids: Any = None) -> tuple[dict[str, Any], dict[str, Any]]:
        torch = self._torch
        if env_ids is not None and len(env_ids) != self.num_envs:
            raise NotImplementedError("StageTaskEnv resets all envs together")
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.chosen = self.rng.choice(self.start_ids, size=self.num_envs, replace=True)
        state = nest_state({k: torch.as_tensor(v[self.chosen], device=self.device)
                            for k, v in self.states.items()})
        self.env.reset_to(state, None, is_relative=True)
        hold = torch.as_tensor(self.hold[self.chosen], device=self.device)
        obs = None
        for _ in range(max(2, self.cfg.hold_steps)):
            obs, *_ = self.env.step(hold)
        self._mark_earlier_stages_done()
        self.done[:] = False
        self.dropped[:] = False
        self.prev_phi = self._potential()
        info = {"start_case": [str(c) for c in self.case[self.chosen]],
                "start_step": self.start_step[self.chosen].tolist()}
        return obs, info

    def step(self, action: Any) -> tuple[dict[str, Any], Any, Any, Any, dict[str, Any]]:
        from astra.rl.task_env import normalize_action

        torch = self._torch
        a = action.detach().cpu().numpy() if hasattr(action, "detach") else np.asarray(action)
        a = torch.as_tensor(normalize_action(a), device=self.device)
        obs, _r, _term, _trunc, _info = self.env.step(a)

        stage_flags = self.task._stage_flags[:, self.cfg.stage - 1].detach().cpu()
        newly = stage_flags & ~self.done
        reward = self.cfg.success_reward * newly.float()
        open_ = ~self.done & ~newly
        if self.cfg.stage == 3:
            phi = self._potential()
            shaping = open_ & ~self.dropped
            reward += self.cfg.shaping_scale * (phi - self.prev_phi) * shaping.float()
            self.prev_phi = phi
            part = self._part_local()
            lost = ((part[:, 2] < self.cfg.drop_z) | (self._dist(part) >= self.cfg.max_part_dist)
                    | ~torch.isfinite(part).all(dim=1))
            fell = lost & ~self.dropped & open_
            reward -= self.cfg.drop_penalty * fell.float()
            self.dropped |= fell
        self.done |= stage_flags
        out_info = {"stage_done": self.done.clone(), "dropped": self.dropped.clone(),
                    "process_score": self.task._process_score.detach().cpu().clone()}
        terminated = self.done.clone()
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        return obs, reward, terminated, truncated, out_info

    def close(self) -> None:
        self.env.close()

    # ------------------------------------------------------------------ helpers
    def _part_local(self):
        u = self.unwrapped
        pos = self.task._asset_pos_w(u, PART) - u.scene.env_origins.to(dtype=self._torch.float32)
        return pos.detach().cpu()

    def _potential(self):
        torch = self._torch
        if self.cfg.stage != 3:
            return torch.zeros(self.num_envs)
        return -self._dist(self._part_local()).clamp(max=self.cfg.max_part_dist)

    def _dist(self, part):
        """Distance (m) from the part to the shaping target; non-finite positions count as max_part_dist."""
        torch = self._torch
        cx, cy, _half, rim_z = self.task._box_geometry()
        target = torch.tensor([cx, cy, rim_z + self.cfg.box_target_above_rim])
        d = torch.linalg.vector_norm(part - target, dim=1)
        return torch.where(torch.isfinite(d), d, torch.full_like(d, self.cfg.max_part_dist))

    def _mark_earlier_stages_done(self) -> None:
        """Credit every point of the stages before cfg.stage, as if this episode had done them."""
        torch = self._torch
        t, u = self.task, self.unwrapped
        dev = t._point_flags.device
        origins = u.scene.env_origins.to(device=dev, dtype=torch.float32)
        last = t.STAGE_POINT_SLICES[self.cfg.stage - 2][1] if self.cfg.stage > 1 else 0
        t._point_flags[:] = False
        t._point_flags[:, :last] = True
        t._hold_time[:] = 0.0
        t._face_time[:] = 0.0
        t._ref_valid[:] = True
        t._old_part_ref[:] = torch.as_tensor(self.ref[self.chosen], device=dev) + origins
        t._new_part_min_z[:] = torch.as_tensor(self.new_min_z[self.chosen], device=dev) + origins[:, 2]
        t._sponge_min_z[:] = torch.as_tensor(self.sponge_min_z[self.chosen], device=dev) + origins[:, 2]
        t._prev_valid[:] = False
        settle = round(t.REFERENCE_SETTLE_S / float(u.step_dt)) + 1
        t._score_steps[:] = torch.clamp(t._score_steps, min=settle)
        for i in range(t._stage_flags.shape[1]):
            t._stage_flags[:, i] = t._stage_points_done(i) if i < self.cfg.stage - 1 else False
