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
  - stage 3 only: a potential-based shaping term, shaping_scale * (phi_t - phi_{t-1}), while the
    stage is open. reward_version 1: phi = -|part - point box_target_above_rim above the box centre|
    (m). reward_version 2 (from the failure traces: releases centred over the box and below the rim
    succeed, off-centre ones rest on the rim, 40% of releases miss the box):
      phi = -w_xy * d_xy + w_near * max(0, 1 - d_xy / near_radius) - w_z * |z - z_target(d_xy)|
            + w_hold * min(hold, 1 s)
    with d_xy the part's horizontal distance to the box centre, z_target lowering smoothly from
    clear_above_rim above the rim (d_xy >= lower_radius) to seat_depth below it (centred), and hold
    the task's own in-box-and-still timer for this stage; plus, once per episode, on the step the
    carrying arm's gripper command first flips from its start value (the release): over the box,
    +release_bonus scaled from 1 (within release_full_radius of the centre) to 0 (at
    release_zero_radius) and +release_below_rim_bonus if the part is below the rim; outside the box,
    -release_outside_penalty. Shaping and the release term stop once the stage is done or the part
    is lost. reward_version 3 (from the v2 traces: releases below the rim succeed 92%, those 0-3 cm
    above it 28%, and the additive v2 bonus paid centred releases above the rim): the v2 potential
    with the height weight rising from w_z to w_z_near as the part closes in (same smoothstep as
    z_target) and a fine centring term w_fine * max(0, 1 - d_xy / fine_radius); the release pays
    release_bonus * centred only below the rim, -release_above_rim_penalty over the box but above it,
    -release_outside_penalty outside it;
  - reward_version 4 (from the r3 traces: failures end 10-17.5 cm off centre with the part resting
    on the rim, often still gripped; successes end a median 4.4 cm off centre): v3's height term,
    hold timer and release term, with the pull -w_xy * d_xy - w_log * log((d_xy + log_floor) / log_d0)
    in place of the near and fine terms (its slope grows as ~1/d_xy, so the signal narrows as the
    part closes in, at every scale down to about log_floor), minus w_lip in the potential while the
    part is over the box's outer band (beyond lip_inner) at rim height (0 to lip_height above it,
    resting on the rim; carrying it higher is not penalised); plus a per-step
    -late_hold_cost in the last late_hold_s while the carrying gripper has not opened over the box;
  - reward_version 5 (from the r4/r5 traces: success is 93% for releases within 4 cm of the box
    centre, 86% at 4-6 cm, under 50% beyond 6 cm and about 5% beyond 12 cm, and r5 learned to avoid
    v4's potential terms instead of centring): no per-step shaping, only the success reward, the drop
    penalty and one release term, paid once at the counted release (below): over the box
    +release_score * sigmoid((release_score_mid - d_xy) / release_score_width), outside it
    -release_score_outside;
  - reward_version 6 (from the c25k traces: v5 pays nothing for carrying the part, so for a weak
    policy drops outweigh every success, and holding costs less than releasing outside): version 1's
    potential (dense approach to the point box_target_above_rim over the box centre), the success
    reward, and at the counted release over the box
    +release_score6 * exp(-d_xy / release_scale6) - release_height_penalty * clip(z / release_height_scale, 0, 1)
    (z above the rim), outside it -release_score_outside; -no_release_cost at the episode's last step
    if the part was never released, and the drop penalty. Inside the box footprint the part counts as
    no lower than footprint_floor_below_rim below the rim, for the potential and the drop check
    (parts that fall through the box rest on the floor inside the footprint, and the task credits
    them). Replayed on the c25k traces (data/rl/diag/c25k/v6_replay.py), the class means order as
    intended: success 2.2 > released over the box 1.2 > held over it 0.7 ~ released outside 0.5 >
    dropped -0.1;
  - -drop_penalty once if the part is lost: below drop_z (env-local, m, off the table), further than
    max_part_dist from the shaping target (a physics blow-up flings it away), or not finite. Shaping
    stops once the part is lost, and its distance is capped at max_part_dist.
Release tracking (stage 3, every reward version): the release point is where the part was when the
carrying arm's gripper was last commanded open (its command flipped from the start value). The
release counts once per episode, when the part has moved release_sep_margin further from the nearest
gripper body than at the start (it left the gripper, so opening and closing again on the part counts
nothing), or when the task credits the stage first. Each step's info carries, per env:
  release_err_cm   horizontal distance from the box centre at the counted release, capped at 25 cm;
                   25 when released outside the box footprint or not released (yet)
  release_centred  1 when released over the box within 6 cm of its centre, else 0
  p_success_hat    the success rate the r4/r5 traces give for that release distance (linear between
                   bin edges); actual success below it means the failures happen after the release
RLinf reads these at the episode's last step and averages them like success.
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

# Release metrics (module docstring). Success by horizontal release distance in the r4/r5 traces
# (192 episodes: 0-4 cm 93%, 4-6 cm 86%, 6-8 48%, 8-10 33%, 10-12 29%, 12-14 4%, beyond 5%), as knots
# at the bin edges for linear interpolation.
RELEASE_ERR_CAP_M = 0.25
RELEASE_CENTRED_M = 0.06
P_SUCCESS_KNOTS_CM = (0.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 25.0)
P_SUCCESS_VALUES = (0.93, 0.93, 0.86, 0.48, 0.33, 0.29, 0.04, 0.05)


PRIVILEGED_DIM = 5  # StageEnvConfig.privileged_obs: dx, dy, z above the rim, gripper open, time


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
    # Stage 3 only: if set, append one JSON line per finished episode with where the part went
    # (astra.rl.stage_env.Stage3Trace); for failure analysis, off in training.
    diag_path: str = ""
    diag_episode_steps: int = 0          # steps per episode, so the last episode is written without a reset
    # Stage-3 reward version 2 (see the module docstring); version 1 keeps the original shaping.
    reward_version: int = 1
    w_xy: float = 1.0                    # per m of horizontal distance to the box centre
    w_near: float = 0.5                  # extra potential gained over the last near_radius
    near_radius: float = 0.20
    w_z: float = 1.0                     # per m from the height target
    clear_above_rim: float = 0.05        # height target (part centre) while not over the centre
    seat_depth: float = 0.03             # height target below the rim once centred
    lower_radius: float = 0.10           # horizontal distance below which the target lowers fully
    w_hold: float = 0.5                  # per second of the task's in-box-and-still timer (capped at 1 s)
    release_bonus: float = 0.5
    release_full_radius: float = 0.03
    release_zero_radius: float = 0.10
    release_below_rim_bonus: float = 0.2
    release_outside_penalty: float = 0.5
    # Version 3 additions (see the module docstring).
    w_z_near: float = 5.0                # height weight once over the centre (within lower_radius)
    w_fine: float = 0.5                  # extra potential gained over the last fine_radius
    fine_radius: float = 0.03
    release_above_rim_penalty: float = 0.3
    # Version 4 additions (see the module docstring).
    w_log: float = 0.3                   # log pull: -w_log * log((d_xy + log_floor) / log_d0)
    log_floor: float = 0.01              # m; the pull stops growing below about this distance
    log_d0: float = 0.20                 # m; reference distance (the log term is 0 here)
    w_lip: float = 0.3                   # potential lost while over the box's outer band and not below the rim
    lip_inner: float = 0.10              # m (max |dx|, |dy| from the box centre) where the outer band starts
    lip_height: float = 0.02             # m above the rim counted as resting on it (carrying higher is not)
    late_hold_cost: float = 0.005        # per step, carrying gripper still closed over the box late in the episode
    late_hold_s: float = 2.0             # "late": the last this many seconds of the episode
    episode_steps: int = 400             # episode length the late window counts back from
    # Version 5 (see the module docstring).
    release_score: float = 0.5           # score for a release at the box centre (sigmoid's top)
    release_score_mid: float = 0.075     # m from the box centre where the score is half of release_score
    release_score_width: float = 0.015   # m, the sigmoid's width
    release_score_outside: float = 0.2   # paid (negative) instead when released outside the box footprint
    # Version 6 (see the module docstring); the potential is version 1's, the drop penalty drop_penalty.
    release_score6: float = 0.5          # over the box: release_score6 * exp(-d_xy / release_scale6) ...
    release_scale6: float = 0.12         # m
    release_height_penalty: float = 0.2  # ... - release_height_penalty * clip(z / release_height_scale, 0, 1),
    release_height_scale: float = 0.08   # m; z the part's height above the rim at the release
    no_release_cost: float = 0.3         # at the episode's last step (episode_steps) if never released
    # Inside the box footprint, depth below the rim beyond this (m) neither lowers the potential nor
    # counts as a drop: parts that fall through the box (no continuous collision detection) rest on
    # the floor inside the footprint, and the task credits them.
    footprint_floor_below_rim: float = 0.01
    # Same-start groups (GRPO): consecutive envs, in groups of this size, start from the same state.
    start_group_size: int = 1
    # Post-outcome masking: once a drop happens, or outcome_after_release_s after the counted
    # release, every later step is truncated (latched), so RLinf masks the later chunks (with
    # env.ignore_terminations False; a success already terminates). Release to success takes up to
    # 2.6 s in the traces, so 1.5 s would cut a fifth of the successes.
    outcome_truncate: bool = False
    outcome_after_release_s: float = 3.0
    # Release tracking, every version: how much further (m) from the nearest gripper body than at the
    # start the part must be to count as released (Stage3Trace's release_step uses the same 5 cm).
    release_sep_margin: float = 0.05
    # Skip starts whose robot base is tilted more than this from upright (degrees; 0 keeps all).
    max_start_robot_tilt_deg: float = 0.0
    # Execution, matched to the runtime when set:
    # the task env's base-velocity smoothing per tick (0.1: the service's for 19-value actions; 1.0:
    # none, as the runtime's 20-value wheel actions get), and the crossfade (ticks) of each new chunk
    # with the previous one (runtime.yaml executor.blend_ticks; 0: none, read by astra.rl.rlinf_env).
    wheel_smoothing_alpha: float = 0.1
    blend_ticks: int = 0
    # Stage 3, test only: an oracle on the carrying gripper from privileged sim state, to measure what
    # release timing alone is worth (never in training or the runtime). The gripper is held closed until
    # the part is within oracle_gate_radius (m, horizontal) of the box centre and at most
    # oracle_gate_max_z (m) above the rim. Then "trigger" opens it at once, and "veto" lets only the
    # policy's own opening through. Once open, it stays open for the rest of the episode. "": off.
    oracle_release_gate: str = ""
    oracle_gate_radius: float = 0.06
    oracle_gate_max_z: float = 0.08
    # Training only (astra.rl.residual's critic): each step's info carries "astra_priv", per env the
    # part's dx, dy from the box centre and z above the rim (m), whether the carrying gripper is
    # commanded open, and the episode's elapsed fraction; astra.rl.rlinf_env appends them to the
    # packed state, where GR00T never reads them.
    privileged_obs: bool = False
    # Non-privileged elapsed episode fraction (tick / episode_steps) appended to packed states for
    # residual policies when privileged_obs is False (e.g. eval); GR00T never reads it.
    include_time_obs: bool = False
    # Stage 4: follow runtime.yaml's orchestrator.wipe_steps sub-step prompts ("Pick up the sponge",
    # "Wipe <face>" x5, "Put the sponge down") via EventDetectors, matching deployment for 13-label
    # checkpoints (checkpoint-25000 / checkpoint-50000). Set False for legacy "Wipe the chamber".
    wipe_steps: bool = True
    # Starts whose case appears in this trace file (Stage3Trace jsonl, e.g. the evaluation's own
    # starts) are never drawn, so an evaluation on those starts measures unseen ones.
    exclude_cases_from: str = ""

    def __post_init__(self) -> None:
        if self.oracle_release_gate not in ("", "trigger", "veto"):
            raise ValueError(f"oracle_release_gate must be '', 'trigger' or 'veto', not {self.oracle_release_gate!r}")


def start_robot_tilt_deg(root_pose: np.ndarray) -> np.ndarray:
    """Degrees between the robot base's up axis (body y) and vertical, from (N, 7) pos + quat wxyz."""
    w, x, y, z = (np.asarray(root_pose, np.float64)[:, 3 + i] for i in range(4))
    return np.degrees(np.arccos(np.clip(2.0 * (y * z + w * x), -1.0, 1.0)))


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
        self.env, self.env_cfg = make_task_env(num_envs=num_envs, seed=seed,
                                               wheel_smoothing_alpha=cfg.wheel_smoothing_alpha)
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
        if cfg.max_start_robot_tilt_deg > 0:
            keep &= start_robot_tilt_deg(data["state/articulation/robot/root_pose"]) <= cfg.max_start_robot_tilt_deg
        if cfg.exclude_cases_from:
            import json

            with open(cfg.exclude_cases_from) as f:
                excluded = {json.loads(line)["case"] for line in f if line.strip()}
            before = int(keep.sum())
            keep &= ~np.isin(data["case"].astype(str), sorted(excluded))
            print(f"astra: stage {cfg.stage} starts: {int(keep.sum())} of {before} after excluding the "
                  f"{len(excluded)} cases in {cfg.exclude_cases_from}", flush=True)
        if not keep.any():
            raise ValueError(f"no start in {cfg.starts_path} has a fraction in {cfg.fractions}"
                             f" and robot tilt <= {cfg.max_start_robot_tilt_deg} deg"
                             + (f" outside the cases of {cfg.exclude_cases_from}" if cfg.exclude_cases_from else ""))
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
        pf = getattr(self.task, "_point_flags", None)
        self.prev_points = pf.detach().cpu().clone() if pf is not None else None
        self._last_obs: dict[str, Any] | None = None
        self.chosen = np.zeros(n, dtype=np.int64)
        self.arm = np.ones(n, dtype=np.int64)
        self.cmd0 = np.zeros(n)
        self.released = np.zeros(n, dtype=bool)
        self.gate_open = np.zeros(n, dtype=bool)  # oracle_release_gate has opened the carrying gripper
        self.t_ep = 0  # steps since the last reset (v4 late-hold window)
        self._grip_ids: list[int] | None = None  # robot bodies named *gripper* (release tracking)
        self.trace = Stage3Trace(self, cfg.diag_path) if cfg.diag_path and cfg.stage == 3 else None

    # ------------------------------------------------------------------ gym API
    def reset(self, seed: int | None = None, env_ids: Any = None) -> tuple[dict[str, Any], dict[str, Any]]:
        torch = self._torch
        if env_ids is not None and len(env_ids) != self.num_envs:
            raise NotImplementedError("StageTaskEnv resets all envs together")
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.trace is not None:
            self.trace.flush()
        self.chosen = self._choose_starts()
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
        self.t_ep = 0
        self._last_obs = obs
        pf = getattr(self.task, "_point_flags", None)
        self.prev_points = pf.detach().cpu().clone() if pf is not None else None
        self._find_carrying_arm(obs)
        self.gate_open[:] = False
        if self.cfg.stage == 3:
            self._reset_release_tracking()
        self.prev_phi = self._potential()
        if self.trace is not None:
            self.trace.start(obs)
        info = {"start_case": [str(c) for c in self.case[self.chosen]],
                "start_step": self.start_step[self.chosen].tolist()}
        if self.cfg.privileged_obs:
            info["astra_priv"] = self._privileged()
        return obs, info

    def step(self, action: Any) -> tuple[dict[str, Any], Any, Any, Any, dict[str, Any]]:
        from astra.rl.task_env import normalize_action

        torch = self._torch
        a = action.detach().cpu().numpy() if hasattr(action, "detach") else np.asarray(action)
        a = torch.as_tensor(normalize_action(a), device=self.device)
        if self.cfg.oracle_release_gate and self.cfg.stage == 3:
            a = self._oracle_gate(a)
        obs, _r, _term, _trunc, _info = self.env.step(a)
        self.t_ep += 1
        self._last_obs = obs

        stage_flags = self.task._stage_flags[:, self.cfg.stage - 1].detach().cpu()
        if self.cfg.stage == 6 and _term is not None:
            # Completing stage 6 triggers Isaac Lab's success termination and clears _stage_flags
            # inside env.step before we read it; credit _term directly so stage-6 RL sees success.
            env_term = (_term.detach().cpu() if hasattr(_term, "detach") else torch.as_tensor(_term)).bool().reshape(-1)
            stage_flags = stage_flags | env_term
        newly = stage_flags & ~self.done
        reward = self.cfg.success_reward * newly.float()
        open_ = ~self.done & ~newly
        if self.cfg.stage == 3:
            phi = self._potential()
            shaping = open_ & ~self.dropped
            reward += self.cfg.shaping_scale * (phi - self.prev_phi) * shaping.float()
            self.prev_phi = phi
            part = self._part_local()
            low = part[:, 2] < self.cfg.drop_z
            if self.cfg.reward_version >= 6:
                low &= ~self._in_footprint(part)
            lost = low | (self._dist(part) >= self.cfg.max_part_dist) | ~torch.isfinite(part).all(dim=1)
            fell = lost & ~self.dropped & open_
            reward -= self.cfg.drop_penalty * fell.float()
            self.dropped |= fell
            if 2 <= self.cfg.reward_version <= 4:
                reward += self._release_reward(a.detach().cpu().numpy(), part, open_ & ~self.dropped)
            if self.cfg.reward_version == 4:
                reward -= self._late_hold_cost(part, open_ & ~self.dropped)
            counted = self._track_release(a.detach().cpu().numpy(), part, (~self.dropped).numpy(), newly.numpy())
            if self.cfg.reward_version == 5:
                reward += self._release_score(counted)
            if self.cfg.reward_version >= 6:
                reward += self._release_score6(counted)
                if self.t_ep == self.cfg.episode_steps:
                    never = ~self.rel_counted & ~(self.done | newly).numpy() & ~self.dropped.numpy()
                    reward -= self.cfg.no_release_cost * torch.as_tensor(never, dtype=torch.float32)
        else:
            if self.cfg.shaping_scale != 0.0:
                phi = self._potential()
                shaping = open_ & ~self.dropped
                reward += self.cfg.shaping_scale * (phi - self.prev_phi) * shaping.float()
                self.prev_phi = phi
            reward += self._stage_milestone_bonus(open_ | newly)
            if self.cfg.stage in (4, 5):
                asset = "spongebody" if self.cfg.stage == 4 else "Chamber002_01"
                pos = self._asset_local(asset)
                lost = (pos[:, 2] < self.cfg.drop_z) | ~torch.isfinite(pos).all(dim=1)
                fell = lost & ~self.dropped & open_
                reward -= self.cfg.drop_penalty * fell.float()
                self.dropped |= fell
        pf = getattr(self.task, "_point_flags", None)
        if pf is not None:
            self.prev_points = pf.detach().cpu().clone()
        self.done |= stage_flags
        if self.trace is not None:
            self.trace.step(a.detach().cpu().numpy(), obs)
        out_info = {"stage_done": self.done.clone(), "dropped": self.dropped.clone(),
                    "process_score": self.task._process_score.detach().cpu().clone()}
        if self.cfg.stage == 3:
            u = self.unwrapped
            in_box = self.task._part_inside_box(u, self.task._asset_pos_w(u, PART))
            out_info["in_box"] = in_box.detach().cpu().clone()
            out_info["part_z"] = self._part_local()[:, 2].clone()
            out_info.update(self._release_metrics())
        if self.cfg.privileged_obs:
            out_info["astra_priv"] = self._privileged()
        terminated = self.done.clone()
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        if self.cfg.stage == 3 and self.cfg.outcome_truncate:
            window = int(round(self.cfg.outcome_after_release_s / float(self.unwrapped.step_dt)))
            settled = self.rel_counted & (self.t_ep - self.rel_t >= window)
            truncated = self.dropped.clone() | torch.as_tensor(settled)
        return obs, reward, terminated, truncated, out_info

    def close(self) -> None:
        if self.trace is not None:
            self.trace.flush()
        self.env.close()

    # ------------------------------------------------------------------ helpers
    def _choose_starts(self) -> np.ndarray:
        """One start per env, at random among the allowed ones; consecutive envs in groups of
        start_group_size share theirs (with 1, the same draws as before groups existed)."""
        g = max(1, int(self.cfg.start_group_size))
        if self.num_envs % g:
            raise ValueError(f"start_group_size {g} does not divide num_envs {self.num_envs}")
        return np.repeat(self.rng.choice(self.start_ids, size=self.num_envs // g, replace=True), g)

    def _asset_local(self, name: str):
        u = self.unwrapped
        pos = self.task._asset_pos_w(u, name) - u.scene.env_origins.to(dtype=self._torch.float32)
        return pos.detach().cpu()

    def _ref_local(self):
        u = self.unwrapped
        pos = self.task._old_part_ref - u.scene.env_origins.to(device=self.task._old_part_ref.device,
                                                             dtype=self._torch.float32)
        return pos.detach().cpu()

    def _right_eef_local(self):
        torch = self._torch
        obs = self._last_obs
        if obs is None or "policy" not in obs or "eef_pos" not in obs["policy"]:
            return torch.zeros(self.num_envs, 3)
        pos = obs["policy"]["eef_pos"]
        pos = pos.detach().cpu().float() if hasattr(pos, "detach") else torch.as_tensor(pos, dtype=torch.float32)
        return pos.reshape(self.num_envs, 2, 3)[:, 1, :]

    def _part_local(self):
        return self._asset_local(PART)

    def _stage_milestone_bonus(self, active):
        """One-time sub-point bonuses for multi-point stages (1, 4, 5)."""
        torch = self._torch
        out = torch.zeros(self.num_envs)
        s = self.cfg.stage
        if s not in (1, 4, 5):
            return out
        cur = getattr(self.task, "_point_flags", None)
        if cur is None or getattr(self, "prev_points", None) is None:
            return out
        cur = cur.detach().cpu()
        newly_pts = cur & ~self.prev_points & active[:, None]
        if s == 1:
            out += 0.3 * newly_pts[:, 0].float()        # 1a_lid_lifted_1cm
        elif s == 4:
            out += 0.4 * newly_pts[:, 4].float()        # 4a_sponge_picked_up
            out += 0.5 * newly_pts[:, 5:10].float().sum(dim=1)  # 5 cavity faces
        elif s == 5:
            out += 0.4 * newly_pts[:, 10].float()       # 5a_new_part_lifted_1cm
        return out

    def _potential(self):
        torch = self._torch
        s = self.cfg.stage
        if s == 1:
            lid_norm, _ = self.task._lid_state(self.unwrapped)
            lid_norm = lid_norm.detach().cpu().float()
            hold = self.task._hold_time[:, 0].detach().cpu().float().clamp(0.0, 1.0)
            return (lid_norm.clamp(0.0, 0.5) / 0.5) + 0.5 * hold
        if s == 2:
            part = self._part_local()
            ref = self._ref_local()
            eef = self._right_eef_local()
            d_hand = torch.linalg.vector_norm(eef - part, dim=1)
            d_hand = torch.where(torch.isfinite(d_hand), d_hand, torch.full_like(d_hand, 1.5)).clamp(max=1.5)
            lift = (part[:, 2] - ref[:, 2]).clamp(0.0, 0.05)
            return -0.5 * d_hand + 4.0 * lift
        if s == 4:
            sponge = self._asset_local("spongebody")
            ref = self._ref_local()
            eef = self._right_eef_local()
            picked = self.task._point_flags[:, 4].detach().cpu()
            d_hand = torch.linalg.vector_norm(eef - sponge, dim=1).clamp(max=1.5)
            d_cav = torch.linalg.vector_norm(sponge - ref, dim=1).clamp(max=1.5)
            d_hand = torch.where(torch.isfinite(d_hand), d_hand, torch.full_like(d_hand, 1.5))
            d_cav = torch.where(torch.isfinite(d_cav), d_cav, torch.full_like(d_cav, 1.5))
            return torch.where(picked, -0.5 * d_cav, -0.5 * d_hand)
        if s == 5:
            new_p = self._asset_local("Chamber002_01")
            ref = self._ref_local()
            eef = self._right_eef_local()
            lifted = self.task._point_flags[:, 10].detach().cpu()
            d_hand = torch.linalg.vector_norm(eef - new_p, dim=1).clamp(max=1.5)
            d_goal = torch.linalg.vector_norm(new_p - ref, dim=1).clamp(max=2.0)
            d_hand = torch.where(torch.isfinite(d_hand), d_hand, torch.full_like(d_hand, 1.5))
            d_goal = torch.where(torch.isfinite(d_goal), d_goal, torch.full_like(d_goal, 2.0))
            hold = self.task._hold_time[:, 2].detach().cpu().float().clamp(0.0, 1.0)
            return torch.where(lifted, -d_goal + 0.5 * hold, -0.5 * d_hand - 1.5)
        if s == 6:
            lid_norm, _ = self.task._lid_state(self.unwrapped)
            lid_norm = lid_norm.detach().cpu().float()
            hold = self.task._hold_time[:, 3].detach().cpu().float().clamp(0.0, 1.0)
            return -lid_norm.clamp(0.0, 1.0) + 0.5 * hold
        if s != 3:
            return torch.zeros(self.num_envs)
        if self.cfg.reward_version < 2:
            return -self._dist(self._part_local()).clamp(max=self.cfg.max_part_dist)
        if self.cfg.reward_version >= 6:
            return -self._dist(self._part_local(), footprint_floor=True).clamp(max=self.cfg.max_part_dist)
        if self.cfg.reward_version == 5:
            return torch.zeros(self.num_envs)  # no per-step shaping
        c = self.cfg
        part = self._part_local()
        cx, cy, _half, rim = self.task._box_geometry()
        dxy = torch.linalg.vector_norm(part[:, :2] - torch.tensor([cx, cy]), dim=1)
        dxy = torch.where(torch.isfinite(dxy), dxy, torch.full_like(dxy, c.max_part_dist)).clamp(max=c.max_part_dist)
        s = (dxy / c.lower_radius).clamp(0.0, 1.0)
        s = s * s * (3.0 - 2.0 * s)
        z_target = rim - c.seat_depth + (c.clear_above_rim + c.seat_depth) * s
        dz = (part[:, 2] - z_target).abs()
        dz = torch.where(torch.isfinite(dz), dz, torch.full_like(dz, c.max_part_dist)).clamp(max=c.max_part_dist)
        hold = self.task._hold_time[:, 1].detach().cpu().float().clamp(0.0, 1.0)
        w_z = c.w_z if c.reward_version < 3 else c.w_z_near + (c.w_z - c.w_z_near) * s
        if c.reward_version >= 4:
            off = (part[:, :2] - torch.tensor([cx, cy])).abs().max(dim=1).values
            above = part[:, 2] - rim
            lip = ((off <= _half) & (off > c.lip_inner) & (above >= 0.0) & (above <= c.lip_height)).float()
            return (-c.w_xy * dxy - c.w_log * torch.log((dxy + c.log_floor) / c.log_d0)
                    - w_z * dz + c.w_hold * hold - c.w_lip * lip)
        phi = (-c.w_xy * dxy + c.w_near * (1.0 - dxy / c.near_radius).clamp(min=0.0)
               - w_z * dz + c.w_hold * hold)
        if c.reward_version >= 3:
            phi = phi + c.w_fine * (1.0 - dxy / c.fine_radius).clamp(min=0.0)
        return phi

    def _find_carrying_arm(self, obs) -> None:
        """The arm whose end effector is nearest the part, and its gripper command at the start."""
        pos = obs["policy"]["eef_pos"]
        pos = np.asarray(pos.detach().cpu() if hasattr(pos, "detach") else pos, np.float64).reshape(-1, 2, 3)
        part = self._part_local().numpy().astype(np.float64)
        self.arm = np.linalg.norm(pos - part[:, None, :], axis=2).argmin(axis=1)
        self.cmd0 = self.hold[self.chosen, 14 + self.arm].astype(np.float64)
        self.released[:] = False

    def _privileged(self):
        """privileged_obs (StageEnvConfig): (num_envs, PRIVILEGED_DIM) float32 for stages 1-6."""
        torch = self._torch
        s = self.cfg.stage
        frac = np.full(self.num_envs, self.t_ep / max(1, int(self.cfg.episode_steps)), np.float64)
        if s == 3:
            p = self._part_local().numpy().astype(np.float64)
            cx, cy, _half, rim = self.task._box_geometry()
            rel = np.stack([p[:, 0] - cx, p[:, 1] - cy, p[:, 2] - rim], axis=1)
            rel = np.clip(np.nan_to_num(rel, nan=3.0, posinf=3.0, neginf=-3.0), -3.0, 3.0)
            opened = np.asarray(getattr(self, "rel_open", np.zeros(self.num_envs, bool)), np.float64)
            return torch.as_tensor(np.concatenate([rel, opened[:, None], frac[:, None]], axis=1), dtype=torch.float32)
        if s in (1, 6):
            lid_norm, lid_ang = self.task._lid_state(self.unwrapped)
            ln = lid_norm.detach().cpu().numpy().astype(np.float64)
            la = lid_ang.detach().cpu().numpy().astype(np.float64)
            hold_idx = 0 if s == 1 else 3
            ht = self.task._hold_time[:, hold_idx].detach().cpu().numpy().astype(np.float64)
            pt0 = self.task._point_flags[:, 0].detach().cpu().numpy().astype(np.float64) if s == 1 else np.zeros(self.num_envs)
            arr = np.stack([ln, la, pt0, np.clip(ht, 0.0, 1.0), frac], axis=1)
            return torch.as_tensor(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0), dtype=torch.float32)
        if s == 2:
            part = self._part_local().numpy().astype(np.float64)
            ref = self._ref_local().numpy().astype(np.float64)
            eef = self._right_eef_local().numpy().astype(np.float64)
            rel = np.clip(np.nan_to_num(eef - part, nan=1.5), -3.0, 3.0)
            lift = np.clip(np.nan_to_num(part[:, 2] - ref[:, 2], nan=0.0), -0.5, 0.5)
            return torch.as_tensor(np.concatenate([rel, lift[:, None], frac[:, None]], axis=1), dtype=torch.float32)
        if s == 4:
            sponge = self._asset_local("spongebody").numpy().astype(np.float64)
            ref = self._ref_local().numpy().astype(np.float64)
            rel = np.clip(np.nan_to_num(sponge - ref, nan=1.5), -3.0, 3.0)
            faces = self.task._point_flags[:, 5:10].detach().cpu().numpy().sum(axis=1).astype(np.float64) / 5.0
            return torch.as_tensor(np.concatenate([rel, faces[:, None], frac[:, None]], axis=1), dtype=torch.float32)
        if s == 5:
            new_p = self._asset_local("Chamber002_01").numpy().astype(np.float64)
            ref = self._ref_local().numpy().astype(np.float64)
            rel = np.clip(np.nan_to_num(new_p - ref, nan=2.0), -3.0, 3.0)
            lifted = self.task._point_flags[:, 10].detach().cpu().numpy().astype(np.float64)
            return torch.as_tensor(np.concatenate([rel, lifted[:, None], frac[:, None]], axis=1), dtype=torch.float32)
        return torch.as_tensor(np.concatenate([np.zeros((self.num_envs, 4)), frac[:, None]], axis=1), dtype=torch.float32)

    def _oracle_gate(self, a):
        """oracle_release_gate (StageEnvConfig): the carrying gripper's command in the (num_envs, 19)
        env action, overwritten from the part's position relative to the box. The release tracking,
        reward and trace then see the command the sim executed."""
        torch, c = self._torch, self.cfg
        part = self._part_local().numpy().astype(np.float64)
        cx, cy, _half, rim = self.task._box_geometry()
        inside = ((np.hypot(part[:, 0] - cx, part[:, 1] - cy) <= c.oracle_gate_radius)
                  & (part[:, 2] - rim <= c.oracle_gate_max_z))  # NaN positions compare False
        rows = torch.arange(self.num_envs, device=a.device)
        cols = torch.as_tensor(14 + self.arm, device=a.device)
        cmd = a[rows, cols].detach().cpu().numpy().astype(np.float64)
        wants_open = np.abs(cmd - self.cmd0) > 0.5
        self.gate_open |= inside if c.oracle_release_gate == "trigger" else inside & wants_open
        # open is GRIPPER_OPEN (+1); until then the start command (the gripper closed on the part)
        new = np.where(self.gate_open, 1.0, self.cmd0)
        a = a.clone()
        a[rows, cols] = torch.as_tensor(new, dtype=a.dtype, device=a.device)
        return a

    def _release_reward(self, action: np.ndarray, part, active):
        """Once per episode, when the carrying arm's gripper command first flips: centring and height."""
        torch, c = self._torch, self.cfg
        cmd = action[np.arange(self.num_envs), 14 + self.arm]
        now = (np.abs(cmd - self.cmd0) > 0.5) & ~self.released & active.numpy()
        self.released |= np.abs(cmd - self.cmd0) > 0.5
        out = torch.zeros(self.num_envs)
        if not now.any():
            return out
        cx, cy, half, rim = self.task._box_geometry()
        p = part.numpy()
        off = np.maximum(np.abs(p[:, 0] - cx), np.abs(p[:, 1] - cy))
        over = off <= half
        centred = np.clip((c.release_zero_radius - off) / (c.release_zero_radius - c.release_full_radius), 0.0, 1.0)
        below = p[:, 2] < rim
        if c.reward_version >= 3:
            r = np.where(over, np.where(below, c.release_bonus * centred, -c.release_above_rim_penalty),
                         -c.release_outside_penalty)
        else:
            r = np.where(over, c.release_bonus * centred + c.release_below_rim_bonus * below,
                         -c.release_outside_penalty)
        return torch.as_tensor(np.where(now, r, 0.0), dtype=torch.float32)

    def _late_hold_cost(self, part, active):
        """v4: per step in the last late_hold_s, while the carrying gripper has not opened over the box."""
        torch, c = self._torch, self.cfg
        late_from = c.episode_steps - int(round(c.late_hold_s / float(self.unwrapped.step_dt)))
        if self.t_ep <= late_from:
            return torch.zeros(self.num_envs)
        cx, cy, half, _rim = self.task._box_geometry()
        over = (part[:, :2] - torch.tensor([cx, cy])).abs().max(dim=1).values <= half
        holding = torch.as_tensor(~self.released)
        return c.late_hold_cost * (over & holding & active).float()

    def _grip_dist(self, part):
        """Per env, metres from the part centre to the nearest robot body named *gripper*."""
        torch = self._torch
        u = self.unwrapped
        robot = u.scene["robot"]
        if self._grip_ids is None:
            import re

            self._grip_ids = [i for i, name in enumerate(robot.body_names) if re.search(r"gripper", name)]
            if not self._grip_ids and self.cfg.reward_version >= 5:
                raise RuntimeError("no robot body named *gripper*: reward v5 cannot tell when the part is released")
        if not self._grip_ids:
            return torch.full((part.shape[0],), float("nan"))
        bodies = robot.data.body_pos_w[:, self._grip_ids, :].detach().cpu()
        bodies = bodies - u.scene.env_origins.detach().cpu().to(bodies.dtype)[:, None, :]
        return torch.linalg.vector_norm(bodies - part[:, None, :], dim=2).min(dim=1).values

    def _reset_release_tracking(self) -> None:
        n = self.num_envs
        self.rel_open = np.zeros(n, dtype=bool)        # carrying gripper commanded open on the last step
        self.rel_point = np.full((n, 3), np.nan)       # part position when it was last commanded open
        self.rel_counted = np.zeros(n, dtype=bool)
        self.rel_d = np.full(n, np.nan)                # horizontal distance to the box centre at the release
        self.rel_z = np.full(n, np.nan)                # height above the rim at the release
        self.rel_over = np.zeros(n, dtype=bool)        # released over the box footprint
        self.rel_t = np.zeros(n, dtype=np.int64)       # t_ep when the release counted
        self.grip_d0 = self._grip_dist(self._part_local()).numpy().astype(np.float64)

    def _track_release(self, action: np.ndarray, part, active: np.ndarray, credited: np.ndarray) -> np.ndarray:
        """Count each env's release once (module docstring); returns the envs counted on this step."""
        n = self.num_envs
        p = part.numpy().astype(np.float64)
        cmd = action[np.arange(n), 14 + self.arm]
        is_open = np.abs(cmd - self.cmd0) > 0.5
        newly_open = is_open & ~self.rel_open
        self.rel_point[newly_open] = p[newly_open]
        self.rel_open = is_open
        opened = np.isfinite(self.rel_point[:, 0])
        separated = self._grip_dist(part).numpy() > self.grip_d0 + self.cfg.release_sep_margin
        now = ~self.rel_counted & active & ((opened & separated) | credited)
        if now.any():
            point = np.where(opened[:, None], self.rel_point, p)
            cx, cy, half, rim = self.task._box_geometry()
            dx, dy = point[:, 0] - cx, point[:, 1] - cy
            self.rel_d = np.where(now, np.hypot(dx, dy), self.rel_d)
            self.rel_z = np.where(now, point[:, 2] - rim, self.rel_z)
            self.rel_over = np.where(now, np.maximum(np.abs(dx), np.abs(dy)) <= half, self.rel_over)
            self.rel_t = np.where(now, self.t_ep, self.rel_t)
            self.rel_counted |= now
        return now

    def _release_score6(self, counted: np.ndarray):
        """v6, at the counted release: over the box a broad centring score less a mild height cost,
        outside it -release_score_outside."""
        c = self.cfg
        d = np.nan_to_num(self.rel_d, nan=RELEASE_ERR_CAP_M)
        high = np.clip(np.nan_to_num(self.rel_z, nan=0.0) / c.release_height_scale, 0.0, 1.0)
        over = c.release_score6 * np.exp(-d / c.release_scale6) - c.release_height_penalty * high
        r = np.where(self.rel_over, over, -c.release_score_outside)
        return self._torch.as_tensor(np.where(counted, r, 0.0), dtype=self._torch.float32)

    def _release_score(self, counted: np.ndarray):
        """v5, at the counted release: over the box the centring score, outside it -release_score_outside."""
        c = self.cfg
        d = np.nan_to_num(self.rel_d, nan=RELEASE_ERR_CAP_M)
        z = np.clip((c.release_score_mid - d) / c.release_score_width, -50.0, 50.0)
        r = np.where(self.rel_over, c.release_score / (1.0 + np.exp(-z)), -c.release_score_outside)
        return self._torch.as_tensor(np.where(counted, r, 0.0), dtype=self._torch.float32)

    def _release_metrics(self) -> dict[str, Any]:
        """release_err_cm, release_centred, p_success_hat per env (module docstring)."""
        torch = self._torch
        ok = self.rel_counted & self.rel_over & np.isfinite(self.rel_d)
        err_cm = 100.0 * np.where(ok, np.minimum(np.nan_to_num(self.rel_d), RELEASE_ERR_CAP_M), RELEASE_ERR_CAP_M)
        centred = ok & (np.nan_to_num(self.rel_d, nan=1.0) < RELEASE_CENTRED_M)
        p_hat = np.interp(err_cm, P_SUCCESS_KNOTS_CM, P_SUCCESS_VALUES)
        return {k: torch.as_tensor(np.asarray(v, dtype=np.float32))
                for k, v in (("release_err_cm", err_cm), ("release_centred", centred), ("p_success_hat", p_hat))}

    def _dist(self, part, footprint_floor: bool = False):
        """Distance (m) from the part to the shaping target; non-finite positions count as max_part_dist.

        footprint_floor (v6): inside the box footprint, the part counts as no lower than
        footprint_floor_below_rim below the rim (see StageEnvConfig).
        """
        torch = self._torch
        cx, cy, _half, rim_z = self.task._box_geometry()
        target = torch.tensor([cx, cy, rim_z + self.cfg.box_target_above_rim])
        if footprint_floor:
            floor = rim_z - self.cfg.footprint_floor_below_rim
            z = torch.where(self._in_footprint(part), part[:, 2].clamp(min=floor), part[:, 2])
            part = torch.cat([part[:, :2], z[:, None]], dim=1)
        d = torch.linalg.vector_norm(part - target, dim=1)
        return torch.where(torch.isfinite(d), d, torch.full_like(d, self.cfg.max_part_dist))

    def _in_footprint(self, part):
        """Per env, the part centre is inside the box footprint (any height)."""
        cx, cy, half, _rim = self.task._box_geometry()
        return (part[:, :2] - self._torch.tensor([cx, cy])).abs().max(dim=1).values <= half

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


class Stage3Trace:
    """Per-episode record of where the original part went in a stage-3 episode (failure analysis).

    One JSON line per env per episode, written when the next reset or close() ends it:
      success_step      first step the task credited the stage (None if never)
      first_over_step   first step the part centre was inside the box footprint (any height)
      first_in_step     first step it was inside the footprint and below the rim
      in_box_steps      steps inside the footprint and below the rim
      best_still_run_s  longest continuous time inside, below the rim and slower than the task's limit
      min_box_dx/dy     closest the part centre came to the box centre (m, per axis, at one step)
      min_xy_excess     closest approach to the footprint: max(|dx|, |dy|) - half size (<= 0: over the box)
      max_z_above_rim   highest the part got relative to the rim
      grip_dist_start / grip_dist_max / release_step   part-centre to nearest gripper body: at the
                        start, the largest, and the first step it exceeded the start by 5 cm
      final_*           part relative to the box centre and rim, speed and grip distance at the end
      dropped           the env's drop flag (part below the table or far away)
      arm               the arm whose end effector was nearest the part at the start (0 left, 1 right)
      rel_*             at the first step that arm's gripper command flips from its start value (the
                        commanded release): part relative to the box centre and rim, its speed and
                        tilt, the end effector's height above the rim, and its tilt (axis x, and
                        whichever axis is most vertical, from world vertical; as in the dataset's
                        world-frame EEF state)
      max_speed_after_release   highest part speed after the commanded release (impact)
      *_part_tilt_deg   angle between the part's own z axis and world vertical (up or down)
      com_offset_local  centre of mass minus root origin in the part frame: the scorer measures the
                        centre of mass, the recorded scene states the root
      base_*, rel_base_*, final_base_*   robot base (root) position relative to the box centre (m, env
                        frame) and heading (deg, the root body's x axis, which is horizontal; the
                        root body's y axis is vertical): at the start, the commanded release, the end
      rel_eef_dx/dy     that arm's end effector relative to the box centre at the commanded release
    """

    RELEASE_MARGIN_M = 0.05

    def __init__(self, env: "StageTaskEnv", path: str) -> None:
        import json
        import re

        self._json = json
        self.env = env
        self.path = path
        robot = env.unwrapped.scene["robot"]
        self.grip_ids = [i for i, name in enumerate(robot.body_names) if re.search(r"gripper", name)]
        self.box = env.task._box_geometry()
        self.dt = float(env.unwrapped.step_dt)
        self.vmax = float(env.task.STABLE_LIN_VEL)
        self.rec: list[dict] | None = None

    def _grip_dist(self, part):
        torch = self.env._torch
        if not self.grip_ids:
            return torch.full((part.shape[0],), float("nan"))
        u = self.env.unwrapped
        bodies = u.scene["robot"].data.body_pos_w[:, self.grip_ids, :].detach().cpu()
        bodies = bodies - u.scene.env_origins.detach().cpu().to(bodies.dtype)[:, None, :]
        return torch.linalg.vector_norm(bodies - part[:, None, :], dim=2).min(dim=1).values

    @staticmethod
    def _eef(obs):
        pol = obs["policy"]
        pos = np.asarray(pol["eef_pos"].detach().cpu() if hasattr(pol["eef_pos"], "detach") else pol["eef_pos"],
                         np.float64).reshape(-1, 2, 3)
        q = pol["eef_quat"]
        q = np.asarray(q.detach().cpu() if hasattr(q, "detach") else q, np.float64).reshape(-1, 2, 4)
        return pos, q

    def _part_pose(self):
        """Part root position (env-local) and rotation matrix, from the scene (quaternion wxyz)."""
        from astra.adapter.rotations import quat_to_matrix

        u = self.env.unwrapped
        data = u.scene[PART].data
        root = (data.root_pos_w - u.scene.env_origins).detach().cpu().numpy().astype(np.float64)
        rot = quat_to_matrix(data.root_quat_w.detach().cpu().numpy(), "wxyz")
        return root, rot

    def _robot_tilt(self) -> np.ndarray:
        """Per env, degrees between the robot base's up axis and vertical (root quaternion wxyz)."""
        q = self.env.unwrapped.scene["robot"].data.root_quat_w.detach().cpu().numpy().astype(np.float64)
        x, y = q[:, 1], q[:, 2]
        return np.degrees(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)))

    def _base(self):
        """Per env: base (root) x, y relative to the box centre (env frame) and heading in degrees."""
        from astra.adapter.rotations import quat_to_matrix

        data = self.env.unwrapped.scene["robot"].data
        pos = (data.root_pos_w - self.env.unwrapped.scene.env_origins).detach().cpu().numpy().astype(np.float64)
        rot = quat_to_matrix(data.root_quat_w.detach().cpu().numpy().astype(np.float64), "wxyz")
        yaw = np.degrees(np.arctan2(rot[:, 1, 0], rot[:, 0, 0]))
        return pos[:, 0] - self.box[0], pos[:, 1] - self.box[1], yaw

    @staticmethod
    def _tilt(rot) -> float:
        return float(np.degrees(np.arccos(np.clip(abs(rot[2, 2]), 0.0, 1.0))))

    def start(self, obs) -> None:
        e = self.env
        part = e._part_local()
        g = self._grip_dist(part)
        eef_pos, _ = self._eef(obs)
        root, rot = self._part_pose()
        com = part.numpy().astype(np.float64)
        self.arm = np.linalg.norm(eef_pos - com[:, None, :], axis=2).argmin(axis=1)
        self.cmd0 = e.hold[e.chosen, 14 + self.arm].astype(np.float64)
        self.prev = part.clone()
        self.t = 0
        tilt = self._robot_tilt()
        bx, by, byaw = self._base()
        self.rec = [{
            "env": i, "robot_tilt_start_deg": round(float(tilt[i]), 2), "robot_tilt_max_deg": round(float(tilt[i]), 2),
            "arm": int(self.arm[i]), "grip_cmd_start": float(self.cmd0[i]),
            "com_offset_local": [round(float(v), 4) for v in rot[i].T @ (com[i] - root[i])],
            "start_part_tilt_deg": self._tilt(rot[i]), "max_speed_after_release": None,
            "case": str(e.case[e.chosen[i]]), "start_step": int(e.start_step[e.chosen[i]]),
            "success_step": None, "first_over_step": None, "first_in_step": None, "in_box_steps": 0,
            "best_still_run_s": 0.0, "_run": 0, "min_xy_excess": 1e9, "min_box_dx": None, "min_box_dy": None,
            "max_z_above_rim": -1e9, "grip_dist_start": float(g[i]), "grip_dist_max": float(g[i]),
            "release_step": None, "rel_cmd_step": None, "drop_step": None,
            "base_dx": round(float(bx[i]), 4), "base_dy": round(float(by[i]), 4), "base_yaw_deg": round(float(byaw[i]), 2),
        } for i in range(e.num_envs)]

    def step(self, action: np.ndarray, obs) -> None:
        if self.rec is None:
            return
        from astra.adapter.rotations import quat_to_matrix

        e = self.env
        eef_pos, eef_q = self._eef(obs)
        root, rot = self._part_pose()
        cx, cy, half, rim = self.box
        part = e._part_local()
        speed = ((part - self.prev).norm(dim=1) / self.dt).tolist()
        self.prev = part.clone()
        g = self._grip_dist(part).tolist()
        done = e.done.tolist()
        tilt = self._robot_tilt()
        bx, by, byaw = self._base()
        self.t += 1
        for i, r in enumerate(self.rec):
            r["robot_tilt_max_deg"] = max(r["robot_tilt_max_deg"], round(float(tilt[i]), 2))
            x, y, z = (float(v) for v in part[i])
            dx, dy = x - cx, y - cy
            excess = max(abs(dx), abs(dy)) - half
            over, below = excess <= 0.0, z < rim
            if excess < r["min_xy_excess"]:
                r["min_xy_excess"], r["min_box_dx"], r["min_box_dy"] = excess, dx, dy
            r["max_z_above_rim"] = max(r["max_z_above_rim"], z - rim)
            if over and r["first_over_step"] is None:
                r["first_over_step"] = self.t
            if over and below:
                r["in_box_steps"] += 1
                if r["first_in_step"] is None:
                    r["first_in_step"] = self.t
            r["_run"] = r["_run"] + 1 if (over and below and speed[i] <= self.vmax) else 0
            r["best_still_run_s"] = max(r["best_still_run_s"], r["_run"] * self.dt)
            r["grip_dist_max"] = max(r["grip_dist_max"], g[i])
            if r["release_step"] is None and g[i] > r["grip_dist_start"] + self.RELEASE_MARGIN_M:
                r["release_step"] = self.t
            if done[i] and r["success_step"] is None:
                r["success_step"] = self.t
            arm = int(self.arm[i])
            if r["rel_cmd_step"] is None and abs(float(action[i, 14 + arm]) - self.cmd0[i]) > 0.5:
                er = quat_to_matrix(eef_q[i, arm], "xyzw")
                r.update(rel_cmd_step=self.t, rel_dx=dx, rel_dy=dy, rel_z_above_rim=z - rim, rel_speed=speed[i],
                         rel_part_tilt_deg=self._tilt(rot[i]),
                         rel_eef_z_above_rim=float(eef_pos[i, arm, 2]) - rim,
                         rel_eef_tilt_x_deg=float(np.degrees(np.arccos(np.clip(er[2, 0], -1.0, 1.0)))),
                         rel_eef_tilt_vert_deg=float(np.degrees(np.arccos(np.clip(np.abs(er[2]).max(), 0.0, 1.0)))),
                         max_speed_after_release=0.0,
                         rel_eef_dx=float(eef_pos[i, arm, 0]) - cx, rel_eef_dy=float(eef_pos[i, arm, 1]) - cy,
                         rel_base_dx=float(bx[i]), rel_base_dy=float(by[i]), rel_base_yaw_deg=float(byaw[i]))
            elif r["rel_cmd_step"] is not None:
                r["max_speed_after_release"] = max(r["max_speed_after_release"], speed[i])
            r.update(final_dx=dx, final_dy=dy, final_z_above_rim=z - rim, final_speed=speed[i],
                     final_grip_dist=g[i], steps=self.t, dropped=bool(e.dropped[i]),
                     final_part_tilt_deg=self._tilt(rot[i]), final_base_dx=float(bx[i]), final_base_dy=float(by[i]),
                     final_base_yaw_deg=float(byaw[i]))
            if r["dropped"] and r["drop_step"] is None:
                r["drop_step"] = self.t  # so a trace can be classified at an earlier cut
        if e.cfg.diag_episode_steps and self.t >= e.cfg.diag_episode_steps:
            self.flush()

    def flush(self) -> None:
        if not self.rec or self.t == 0:
            self.rec = None
            return
        with open(self.path, "a") as f:
            for r in self.rec:
                r.pop("_run", None)
                f.write(self._json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                          for k, v in r.items()}) + "\n")
        self.rec = None
