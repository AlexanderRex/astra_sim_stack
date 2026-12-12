#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["h5py", "numpy"]
# ///
"""Start states for RL on one stage, taken from the recorded demonstrations.

    uv run scripts/build_rl_start_states.py INPUT_DIR OUT.npz [--stage 3] [--batches batch4] [--workers 8]
    uv run scripts/build_rl_start_states.py --self-test

INPUT_DIR is the folder with batch1/ batch2/ ... (as for compute_stage_flags.py). The recordings
hold the full scene state at every step, in the layout of Isaac Lab's scene.get_state(is_relative=True)
(robot, lid articulation, parts, table, sponge), and the task env restores it exactly with reset_to
(astra.rl.env_check). So an RL episode on stage S can start where a demonstration entered stage S.

Where a stage starts comes from the task's own scorer (compute_stage_flags.task_points, a NumPy copy
of ChamberServiceTask._check_success): stage S starts on the step the last point of stage S - 1 is
credited, and ends on the step its own last point is. Per demonstration, starts are written at the
fractions --fractions of the way from the start to the end (default 0, 1/3, 2/3: the later ones are
easier and serve as a curriculum).

Per start, OUT.npz holds (N starts):
    state/<group>/<asset>/<field>   (N, ...) the scene state at that step, env-relative
    hold_action      (N, 19)  the demonstration's arm and gripper command at that step, base still
                              (recordings use the 20-value wheel form; the wheels are dropped)
    old_part_ref     (N, 3)   the original part's resting position, as the task latches it 0.5 s
                              after reset (needed by stages 2 and 5)
    new_part_min_z, sponge_min_z (N,)  resting heights the task tracks, as of that step
    case, step, fraction, steps_to_goal (N,)  provenance; fraction is the nominal --fractions value
                              the start was taken for; steps_to_goal = demo steps to the stage's end
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPLAY_MARGIN = 100  # recorded steps kept after the stage's end, so a replay can be scored
REPLAY_MAX = 1500    # cap on a replay window (30 s)


def load_csf():
    spec = importlib.util.spec_from_file_location("compute_stage_flags", HERE / "compute_stage_flags.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["compute_stage_flags"] = mod
    spec.loader.exec_module(mod)
    return mod


def hold_action(action: np.ndarray) -> np.ndarray:
    """20-value recorded action (or 19) -> 19-value env action: arms and grippers kept, base still."""
    a = np.asarray(action, dtype=np.float32).reshape(-1)
    if a.shape[0] not in (19, 20):
        raise ValueError(f"recorded action has {a.shape[0]} values")
    out = np.zeros(19, dtype=np.float32)
    out[:16] = a[:16]
    return out


def env_actions(actions: np.ndarray) -> np.ndarray:
    """(T, 20) recorded actions (wheel form) or (T, 19) -> (T, 19) env actions, the base as
    [vx, vy, wz] by the evaluation service's own wheel conversion (grpc_policy.py)."""
    a = np.asarray(actions, dtype=np.float32)
    if a.shape[1] == 19:
        return a.copy()
    if a.shape[1] != 20:
        raise ValueError(f"recorded actions have {a.shape[1]} values")
    w1, w2, w3, w4 = a[:, 16:20].astype(np.float64).T
    base = np.stack(((w1 + w2 + w3 + w4) / 4, (-w1 + w2 + w3 - w4) / 4, (-w1 + w2 - w3 + w4) / 4), axis=1)
    return np.concatenate([a[:, :16], base.astype(np.float32)], axis=1)


def stage_window(points: np.ndarray, stage: int, slices) -> tuple[int, int] | None:
    """(first step with stage `stage` open, first step with it complete), 1-based stage."""
    def done_at(s):  # first step where every point of stage s (0-based) is credited
        lo, hi = slices[s]
        ok = points[:, lo:hi].all(axis=1)
        return int(np.argmax(ok)) if ok.any() else None
    start = 0 if stage == 1 else done_at(stage - 2)
    end = done_at(stage - 1)
    if start is None or end is None or end <= start:
        return None
    return start, end


def starts_of_case(path: str, stage: int, fractions: list[float], lid_joint: int, tmp_root: str) -> dict:
    import h5py

    csf = load_csf()
    tmp = Path(tempfile.mkdtemp(dir=tmp_root))
    try:
        h5 = csf.hdf5_of_case(Path(path), tmp)
        st = csf.load_states(h5, lid_joint)
        points, _, ref = csf.task_points(st["lid"], st["old"], st["new"], st["sponge"])
        window = stage_window(points, stage, csf.STAGE_POINT_SLICES)
        if window is None:
            return {"status": "skip", "reason": f"stage {stage} not completed in the recording"}
        s0, s1 = window
        by_step = {}  # step -> nominal fraction (the first one asking for that step)
        for f in sorted(fractions):
            by_step.setdefault(min(s1 - 1, s0 + round(f * (s1 - s0))), f)
        steps = sorted(by_step)
        with h5py.File(h5, "r") as f:
            data = f["data"]
            demos = [k for k in data if "actions" in data[k]]
            g = data[max(demos, key=lambda k: data[k]["actions"].shape[0])]
            states = {}
            g["states"].visititems(lambda name, obj: states.__setitem__(name, obj[()])
                                   if isinstance(obj, h5py.Dataset) else None)
            actions = g["actions"][()]
        new, sponge = (np.asarray(st[k], np.float32)[:, :3] for k in ("new", "sponge"))
        end = min(len(actions), s1 + REPLAY_MARGIN)
        replay = np.zeros((len(steps), REPLAY_MAX, 19), np.float32)
        replay_len = np.zeros(len(steps), np.int32)
        for i, s in enumerate(steps):
            seq = env_actions(actions[s:end])[:REPLAY_MAX]
            replay[i, : len(seq)], replay_len[i] = seq, len(seq)
        out = {"state": {k: np.stack([v[s] for s in steps]) for k, v in states.items()},
               "hold_action": np.stack([hold_action(actions[s]) for s in steps]),
               "replay_actions": replay, "replay_len": replay_len,
               "old_part_ref": np.stack([np.asarray(ref, np.float32)[:3]] * len(steps)),
               "new_part_min_z": np.array([new[: s + 1, 2].min() for s in steps], np.float32),
               "sponge_min_z": np.array([sponge[: s + 1, 2].min() for s in steps], np.float32),
               "step": np.array(steps, np.int32),
               "fraction": np.array([by_step[s] for s in steps], np.float32),
               "steps_to_goal": np.array([s1 - s for s in steps], np.int32)}
        return {"status": "ok", "window": [s0, s1], "starts": out}
    except Exception as exc:  # noqa: BLE001 - one bad case must not stop the batch
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def merge(results: list[tuple[str, dict]]) -> dict[str, np.ndarray]:
    ok = [(cid, r["starts"]) for cid, r in results if r["status"] == "ok"]
    if not ok:
        raise ValueError("no case produced a start state")
    keys = set(ok[0][1]["state"])
    for cid, s in ok:
        if set(s["state"]) != keys:
            raise ValueError(f"{cid}: state groups differ from the first case's")
    out = {f"state/{k}": np.concatenate([s["state"][k] for _, s in ok]) for k in sorted(keys)}
    for k in ("hold_action", "replay_actions", "replay_len", "old_part_ref", "new_part_min_z", "sponge_min_z",
              "step", "fraction", "steps_to_goal"):
        out[k] = np.concatenate([s[k] for _, s in ok])
    out["case"] = np.concatenate([np.array([cid] * len(s["step"])) for cid, s in ok])
    return out


def self_test() -> int:
    csf = load_csf()
    a20 = np.arange(20, dtype=np.float32)
    h = hold_action(a20)
    assert h.shape == (19,) and (h[:16] == a20[:16]).all() and not h[16:].any()
    pts = np.zeros((10, 13), bool)
    pts[2:, 0:2] = True   # stage 1 done at step 2
    pts[5:, 2] = True     # stage 2 done at step 5
    pts[8:, 3] = True     # stage 3 done at step 8
    assert stage_window(pts, 3, csf.STAGE_POINT_SLICES) == (5, 8)
    assert stage_window(pts, 2, csf.STAGE_POINT_SLICES) == (2, 5)
    assert stage_window(pts, 1, csf.STAGE_POINT_SLICES) == (0, 2)
    assert stage_window(pts, 4, csf.STAGE_POINT_SLICES) is None
    wheels = np.zeros((1, 20), np.float32)
    wheels[0, 16:20] = [1, 1, 1, 1]  # all wheels forward: pure vx
    assert np.allclose(env_actions(wheels)[0, 16:], [1, 0, 0]) and env_actions(wheels).shape == (1, 19)
    r = {"status": "ok", "starts": {"state": {"a/b": np.zeros((2, 3))}, "hold_action": np.zeros((2, 19)),
                                    "replay_actions": np.zeros((2, 4, 19)), "replay_len": np.ones(2),
                                    "old_part_ref": np.zeros((2, 3)), "new_part_min_z": np.zeros(2),
                                    "sponge_min_z": np.zeros(2), "step": np.array([1, 2]),
                                    "fraction": np.zeros(2), "steps_to_goal": np.ones(2)}}
    m = merge([("c1", r), ("c2", r), ("c3", {"status": "skip"})])
    assert m["state/a/b"].shape == (4, 3) and list(m["case"]) == ["c1", "c1", "c2", "c2"]
    print("self-test passed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?", type=Path)
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--stage", type=int, default=3, choices=range(1, 7))
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.0, 1 / 3, 2 / 3])
    ap.add_argument("--batches", nargs="*", default=["batch4"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tmp", type=Path, default=None, help="where archives are unpacked (default: next to OUT)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.input is None or args.out is None:
        ap.error("INPUT_DIR and OUT.npz are required")

    csf = load_csf()
    cases = csf.find_cases(args.input, args.batches)
    if not cases:
        print(f"no cases under {args.input} for {args.batches}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = args.tmp or args.out.parent / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        futs = {pool.submit(starts_of_case, str(p), args.stage, args.fractions, csf.LID_JOINT, str(tmp_root)):
                f"{b}/{cid}" for b, cid, p in cases}
        for i, fut in enumerate(as_completed(futs), 1):
            cid, r = futs[fut], fut.result()
            results.append((cid, r))
            note = f"window {r['window']}" if r["status"] == "ok" else r.get("reason", "")
            print(f"[{i}/{len(cases)}] {cid}: {r['status']} {note}", flush=True)
    results.sort()
    merged = merge(results)
    np.savez_compressed(args.out, **merged)
    summary = {"stage": args.stage, "fractions": args.fractions, "starts": len(merged["step"]),
               "cases": {s: sum(r["status"] == s for _, r in results) for s in ("ok", "skip", "error")},
               "steps_to_goal_from_stage_start": {
                   "median": float(np.median(merged["steps_to_goal"][merged["fraction"] == 0])),
                   "p90": float(np.percentile(merged["steps_to_goal"][merged["fraction"] == 0], 90))},
               "not_ok": {cid: r.get("reason") for cid, r in results if r["status"] != "ok"}}
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "not_ok"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
