"""Build the task's environment in-process, the way the evaluation service builds it.

The evaluation service (task repo, robofinals/applications/eval/entrypoints/env_server.py) starts Kit,
compiles the environment from the evaluator's JSON config and serves it over gRPC. RL training steps
the same environment directly, without gRPC, so this module reuses the service's own builder:

- ``env_server.make_env``: AppLauncher (headless, cameras on, one CPU thread for USD), the
  compatibility layer, ``EnvironmentFactory`` from the JSON config, the lifecycle wrapper and the
  rendering warm-up. Importing the module parses its command line, so ``sys.argv`` is swapped while
  it is imported.
- ``ROBOFINALS_GALBOT_WHEEL_SMOOTHING_ALPHA=0.1``, which the service sets in gRPC mode.
- ``normalize_action``: the service's numerical checks and quaternion normalisation on every action.

Only ``num_envs`` and ``seed`` may differ from the evaluator's config (more envs per process for
throughput). Everything here needs Kit, so call it only in the training image's Python.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

TASK_ROOT = Path(os.environ.get("ASTRA_TASK_ROOT", "/workspace/task"))
EVAL_CONFIG = Path(os.environ.get("ASTRA_EVAL_CONFIG", "/workspace/eval_server.json"))
ACTION_DIM = 19
CONTROL_DT = 0.02  # the service refuses any other control step


def _import_env_server(eval_config: Path) -> Any:
    """Import the service entry point with the command line the service gets (headless)."""
    for path in (str(TASK_ROOT), str(TASK_ROOT / "vendor" / "isaaclab_arena")):
        if path not in sys.path:
            sys.path.insert(0, path)
    argv = sys.argv
    sys.argv = ["env_server", "--viz=none", "--enable_cameras", f"--eval_env_config={eval_config}"]
    try:
        from robofinals.applications.eval.entrypoints import env_server
    finally:
        sys.argv = argv
    return env_server


def make_task_env(num_envs: int | None = None, seed: int | None = None,
                  eval_config: Path = EVAL_CONFIG) -> tuple[Any, dict[str, Any]]:
    """Start Kit and build the environment; return (env, the config used).

    ``env`` is the task repo's ``RolloutApplication`` (gym-style ``reset``, ``step``, ``reset_to``,
    ``unwrapped``), exactly what the service steps. Kit starts once per process.
    """
    env_server = _import_env_server(eval_config)  # also puts the task repo on sys.path
    from robofinals.distributed.eval_config import load_eval_config

    cfg = load_eval_config(eval_config)
    if num_envs is not None:
        cfg.num_envs = int(num_envs)
    if seed is not None:
        cfg.seed = int(seed)
    os.environ["ROBOFINALS_GALBOT_WHEEL_SMOOTHING_ALPHA"] = "0.1"
    env = env_server.make_env(cfg, env_server.app_launcher_args)
    check_contract(env, cfg.num_envs)
    return env, dict(vars(cfg))


def check_contract(env: Any, num_envs: int) -> None:
    """The service's own checks on the environment (grpc_policy.GrpcPolicyServer.serve)."""
    if int(env.num_envs) != num_envs:
        raise ValueError(f"env has {env.num_envs} envs, asked for {num_envs}")
    if int(env.action_space.shape[-1]) != ACTION_DIM:
        raise ValueError(f"env action has {env.action_space.shape[-1]} values, the contract has {ACTION_DIM}")
    if abs(float(env.unwrapped.step_dt) - CONTROL_DT) > 1e-8:
        raise ValueError(f"control step {env.unwrapped.step_dt}, the contract has {CONTROL_DT}")


def normalize_action(action: np.ndarray) -> np.ndarray:
    """The service's checks and normalisation of a (num_envs, 19) action batch.

    Raises ValueError where the service would answer INVALID_ARGUMENT; the RL env treats that as a
    policy fault instead of stepping the simulator with it.
    """
    a = np.asarray(action, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != ACTION_DIM:
        raise ValueError(f"action batch must be (num_envs, {ACTION_DIM}), got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("action contains non-finite values")
    if np.any(np.abs(a[:, (0, 1, 2, 7, 8, 9)]) > 10.0):
        raise ValueError("arm target coordinates must be within +/-10 metres")
    if np.any(np.abs(a[:, 16:19]) > 10.0):
        raise ValueError("base velocity components must be within +/-10")
    out = a.copy()
    for part in (slice(3, 7), slice(10, 14)):
        norms = np.linalg.norm(a[:, part].astype(np.float64), axis=1)
        if np.any(norms < 1e-6):
            raise ValueError("arm target quaternion norm must be at least 1e-6")
        out[:, part] = a[:, part] / norms[:, None]
    return out


def policy_obs(observation: dict[str, Any]) -> dict[str, np.ndarray]:
    """The policy observation group as numpy, schema-checked like the service does before sending."""
    from robofinals.distributed.chamber_schema import OBSERVATION_SCHEMA

    group = observation["policy"]
    out = {}
    for name, dtype, trailing in OBSERVATION_SCHEMA:
        value = group[name]
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        arr = np.asarray(value)
        if arr.shape[1:] != tuple(trailing) or str(arr.dtype) != dtype:
            raise ValueError(f"observation {name}: {arr.shape}/{arr.dtype}, schema {trailing}/{dtype}")
        out[name] = arr
    return out


def describe(config: dict[str, Any]) -> str:
    keys = ("task", "robot", "num_envs", "seed", "device", "physics_backend")
    return json.dumps({k: config.get(k) for k in keys})
