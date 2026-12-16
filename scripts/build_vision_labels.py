# /// script
# requires-python = ">=3.10"
# dependencies = ["h5py", "numpy", "pyarrow"]
# ///
"""Per-step training labels for the vision event classifier, from each case's HDF5 (no simulator).

    uv run scripts/build_vision_labels.py INPUT_DIR OUT_DIR [--workers 4]
    uv run scripts/build_vision_labels.py --self-test
    uv run scripts/build_vision_labels.py --upgrade OUT_DIR     # add the version-2 keys to version-1 labels

INPUT_DIR  the folder with batch1/ batch2/ ... (as for the converter and compute_stage_flags.py)
OUT_DIR    labels go to OUT_DIR/<batch>/<case>.npz (+ <case>.json), a summary to OUT_DIR/summary.json
           and the vocabularies to OUT_DIR/meta.json.

One row per HDF5 step (50 Hz), so row t is frame t of the converted LeRobot episode; the training
loader samples frames at 5 Hz. The recordings hold the privileged state the runtime never sees:
    lid joint, old part, new part, sponge   (STATE_KEYS of compute_stage_flags.py)
    robot root pose                         states/articulation/robot/root_pose (optional)
    actions, joint positions, EEF poses     (as the converter reads them)
The task's own stage checks come from compute_stage_flags.task_points and the stage boundaries from
the converter's LabelFlags + StageTracker, so these labels agree with the policy training data.

Written per case (T = steps; heads of diagrams/make_event_vision_model_pdf.py):
    stage           (T,)      int8   0..5 = Stage, 6 = DONE (label flag 6 on); converter boundaries
    progress        (T,)      f32    time fraction inside the current stage segment (DONE: 1)
    phase           (T,)      int8   Phase from the gripper commands, see phase_labels()
    outcome_ok      (T, 6)    bool   each stage goal holds *now* (wipe: all five faces done so far)
    lid_angle       (T,)      f32    normalised lid opening, 0 closed ... 1 = 90 deg
    lid_shut        (T,)      bool   lid_angle <= 0.005 (the task's closed threshold)
    object_state    (T, 3)    int8   OBJECT_STATE_CLASSES index for old part, replacement, sponge
    grasped         (T, 2)    int8   per hand (left, right): 0 none, 1 + VISION_OBJECTS index
    contact         (T, 3)    bool   CONTACT_NAMES: sponge-chamber stand-in, hand on the lid handle x2
    wipe_step       (T,)      int8   WIPE_STEPS: the WIPE_CHAMBER sub-step happening now, see wipe_labels()
    wipe_done       (T, 6)    bool   WIPE_STEPS[1:] done so far (the task's latched points 4a and 4b)
    object_xyz      (T, 8, 3) f32    VISION_OBJECTS positions, base frame when the root pose is recorded
    xyz_mask        (T, 8)    bool   False where a position is unknown (lid handle, table)
    proprio         (T, 39)   f32    state 34 | gripper commands 2 | base velocity 3, of step t - 1's
                                     action (what the runtime's vision_proprio sees at step t)
    task_flags      (T, 6)    bool   the task's latched stage flags (reference)

What the recordings cannot give (left for later): object visibility in the cameras (no projection
here), the real sponge contact sensor (the face-distance stand-in of compute_stage_flags is used),
finger-link contacts (the grasped object comes from which object moves during a holding interval).

--upgrade adds what a newer label version introduced to existing label files, without the HDF5 files
(version 1 → 2: wipe_step and wipe_done). The sponge position in the env frame comes back from the stored
base-frame positions: the chamber, the empty box (fixed in the env) and the full box (fixed per episode)
give the base pose of every step.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LABEL_VERSION = "3"

# Must match src/astra/types.py (the self-test compares them when the package is importable).
VISION_OBJECTS = ("chamber", "lid_handle", "old_part", "empty_box", "full_box", "sponge", "replacement_part", "table")
OBJECT_STATE_CLASSES = {
    "old_part": ("in_chamber", "in_hand", "in_box", "elsewhere"),
    "replacement_part": ("in_box", "in_hand", "seated", "elsewhere"),
    "sponge": ("on_table", "in_hand", "in_chamber", "elsewhere"),
}
OUTCOME_CHECKS = ("lid_open", "part_out", "part_in_box", "chamber_wiped", "replacement_seated", "lid_shut")
CONTACT_NAMES = ("sponge_chamber", "left_hand_lid_handle", "right_hand_lid_handle")
PHASES = ("APPROACH", "GRASP", "TRANSPORT", "PLACE", "RETRACT")
WIPE_STEPS = (
    "none",
    "sponge_pickup_table",
    "wall_x_neg",
    "wall_x_pos",
    "wall_y_neg",
    "wall_y_pos",
    "floor",
    "sponge_pickup_chamber",
    "put_sponge_down",
)
WIPE_SUBSTEPS = ("sponge_pickup_table", "wall_x_neg", "wall_x_pos", "wall_y_neg", "wall_y_pos", "floor")
WIPE_STAGE = 3             # Stage.WIPE_CHAMBER
# 14-instruction dataset task_index -> (main Stage 0..6, WIPE_STEPS index 0..8)
TASK14_TO_STAGE = (0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 6)
TASK14_TO_WIPE = (0, 0, 0, 1, 2, 3, 6, 4, 5, 7, 8, 0, 0, 0)
OBJ = {name: i for i, name in enumerate(VISION_OBJECTS)}
ROBOT_ROOT_KEY = "states/articulation/robot/root_pose"

# Labelling rules (seconds at 50 Hz unless stated)
GRASP_S = 0.4              # phase GRASP: first part of a close command
PLACE_S = 0.6              # phase PLACE: last part before the gripper opens
HOLDING_MARGIN_RAD = 0.08  # holding = measured gripper below fully closed - margin (as the runtime detectors)
HOLDING_MIN_RAD = 0.10     # ... and above this (fingers closed on something)
MOVED_M = 0.03             # an object moved this far during a holding interval → it is the one in hand
LID_MOVED = 0.05           # normalised lid change during a holding interval → the hand holds the lid handle
NEAR_REST_M = 0.05         # "at rest position" tolerance (old part in the chamber, sponge on the table)
CLOSED_RAD = 1.703         # GRIPPER_CLOSED_RAD


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


csf = _load("compute_stage_flags", HERE / "compute_stage_flags.py")


# =========================================================================== geometry helpers
def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def to_base(points: np.ndarray, root_pose: np.ndarray | None) -> np.ndarray:
    """(T, N, 3) env-frame points → robot base frame with the per-step root pose (T, 7: xyz + xyzw)."""
    if root_pose is None:
        return points
    R = quat_xyzw_to_matrix(root_pose[:, 3:7])                      # (T, 3, 3) base → env
    return np.einsum("tji,tnj->tni", R, points - root_pose[:, None, :3])


def intervals(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) runs of True."""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    d = np.flatnonzero(np.diff(m.astype(np.int8)))
    return list(zip(d[::2].tolist(), d[1::2].tolist()))


def in_cavity(p: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Centre inside the chamber cavity (the task's wipe geometry, relative to the old part's rest position)."""
    rel = p - ref
    height = rel[:, 2] + csf.CHAMBER_FLOOR_BELOW_PART_M
    tol = csf.WIPE_FACE_OUTSIDE_TOLERANCE_M
    return ((np.abs(rel[:, 0]) <= csf.CHAMBER_INNER_HALF_X + tol) & (np.abs(rel[:, 1]) <= csf.CHAMBER_INNER_HALF_Y + tol)
            & (height >= -tol) & (height <= csf.CHAMBER_INNER_HEIGHT_M))


def sponge_face_distance(sponge: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """(T,) distance of the sponge centre from the nearest cavity face (walls, floor)."""
    rel = sponge - ref
    height = rel[:, 2] + csf.CHAMBER_FLOOR_BELOW_PART_M
    d = np.stack([rel[:, 0] + csf.CHAMBER_INNER_HALF_X, csf.CHAMBER_INNER_HALF_X - rel[:, 0],
                  rel[:, 1] + csf.CHAMBER_INNER_HALF_Y, csf.CHAMBER_INNER_HALF_Y - rel[:, 1], height], 1)
    return d.min(1)


def in_footprint(p: np.ndarray, center_xy, half: float, top_z: float) -> np.ndarray:
    return (np.abs(p[:, 0] - center_xy[0]) <= half) & (np.abs(p[:, 1] - center_xy[1]) <= half) & (p[:, 2] < top_z)


def speed(p: np.ndarray, dt: float) -> np.ndarray:
    v = np.zeros(len(p))
    v[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1) / dt
    v[0] = np.inf
    return v


# =========================================================================== labels
def stage_labels(label_flags: np.ndarray, closed: np.ndarray, conv) -> tuple[np.ndarray, np.ndarray]:
    """Converter stage per step (StageTracker on LabelFlags), DONE where label flag 6 is on; progress."""
    T = len(label_flags)
    tracker = conv.StageTracker()
    stage = np.zeros(T, dtype=np.int8)
    prev = np.zeros(2, dtype=bool)
    for t in range(T):
        stage[t] = tracker.update(label_flags[t], prev)
        prev = closed[t]
    stage[label_flags[:, 5]] = 6
    progress = np.ones(T, dtype=np.float32)
    for s in range(6):
        idx = np.flatnonzero(stage == s)
        if idx.size:
            a, b = idx[0], idx[-1] + 1
            progress[a:b] = (np.arange(b - a) / max(b - a - 1, 1)).astype(np.float32)
    return stage, progress


def phase_labels(stage: np.ndarray, closed: np.ndarray, fps: float) -> np.ndarray:
    """Phase from the gripper commands (either hand), over the whole episode so that a grasp carried
    across a stage boundary keeps its phase: first GRASP_S of a close → GRASP, last PLACE_S before
    the open → PLACE, rest of the close → TRANSPORT. With the gripper open: APPROACH if the next
    close starts in the same stage, else RETRACT."""
    T = len(stage)
    phase = np.full(T, 4, dtype=np.int8)
    g, p = int(round(GRASP_S * fps)), int(round(PLACE_S * fps))
    runs = intervals(closed.any(1))
    prev_end = 0
    for c0, c1 in runs:
        gap = np.arange(prev_end, c0)
        phase[gap] = np.where(stage[gap] == stage[c0], 0, 4)
        phase[c0:c1] = 2
        phase[max(c0, c1 - p):c1] = 3
        phase[c0:min(c1, c0 + g)] = 1
        prev_end = c1
    return phase


def grasp_labels(closed: np.ndarray, grip_q: np.ndarray, movers: dict[str, np.ndarray], lid: np.ndarray) -> np.ndarray:
    """(T, 2) object in each hand: 0 none, 1 + VISION_OBJECTS index.

    For each closed-command interval of a hand, the holding steps are those where the measured gripper
    stopped short of fully closed. The object is the movable one that moved most (> MOVED_M) during the
    holding steps; with none moving, the lid handle if the lid turned (> LID_MOVED); else none (empty
    grasp, or an object that did not move)."""
    T = len(closed)
    out = np.zeros((T, 2), dtype=np.int8)
    holding = (grip_q < CLOSED_RAD - HOLDING_MARGIN_RAD) & (grip_q > HOLDING_MIN_RAD) & closed
    for h in range(2):
        for c0, c1 in intervals(closed[:, h]):
            steps = np.flatnonzero(holding[c0:c1, h]) + c0
            if steps.size == 0:
                continue
            moved = {name: float(np.linalg.norm(p[steps] - p[steps[0]], axis=1).max()) for name, p in movers.items()}
            best = max(moved, key=moved.get)
            if moved[best] > MOVED_M:
                label = 1 + OBJ[best]
            elif float(np.ptp(lid[steps])) > LID_MOVED:
                label = 1 + OBJ["lid_handle"]
            else:
                continue
            out[steps, h] = label
    return out


def wipe_labels(rel: np.ndarray, ref_z: float, packed: np.ndarray, stage: np.ndarray, dt: float = csf.DT,
                contact_dist: float = csf.WIPE_CONTACT_DIST) -> tuple[np.ndarray, np.ndarray]:
    """WIPE_CHAMBER sub-steps, with the task's wipe rules (compute_stage_flags.task_points, stage 4).

    rel (T, 3) sponge minus the old part's rest position, env frame; packed (T,) the task's stage-3 flag;
    stage (T,) the label stage. Returns:
        wipe_step (T,) int8, WIPE_STEPS index: "sponge_pickup" in the WIPE_CHAMBER stage until the sponge
            is lifted (point 4a); a face while the sponge touches it (the contact stand-in: centre inside
            the cavity, within contact_dist of that face; counted once 4a is on, as the task counts it);
            else "none".
        wipe_done (T, 6) bool, WIPE_STEPS[1:]: point 4a and each face's point 4b (touched ≥ 0.5 s in one go),
            latched. The faces equal points[:, 5:10] of task_points.
    """
    rel = np.asarray(rel, dtype=np.float32)
    T = len(rel)
    f32 = np.float32
    sponge_z = rel[:, 2] + f32(ref_z)
    touch = np.full(T, -1, dtype=np.int8)
    done = np.zeros((T, 6), dtype=bool)
    face_time = np.zeros(5, dtype=f32)
    sponge_min, lifted = f32(np.inf), False
    latched = np.zeros(5, dtype=bool)
    for t in range(T):
        sponge_min = min(sponge_min, sponge_z[t])
        lifted |= bool(packed[t]) and bool(sponge_z[t] >= sponge_min + f32(csf.SPONGE_LIFT_HEIGHT_M))
        r = rel[t]
        height = r[2] + f32(csf.CHAMBER_FLOOR_BELOW_PART_M)
        d = np.array([r[0] + csf.CHAMBER_INNER_HALF_X, csf.CHAMBER_INNER_HALF_X - r[0],
                      r[1] + csf.CHAMBER_INNER_HALF_Y, csf.CHAMBER_INNER_HALF_Y - r[1], height], dtype=f32)
        face = int(np.argmin(d))
        in_cavity = d[face] >= -csf.WIPE_FACE_OUTSIDE_TOLERANCE_M and height <= csf.CHAMBER_INNER_HEIGHT_M
        touching = (bool(packed[t]) and lifted and d[face] <= contact_dist and in_cavity
                    and d[face] <= csf.WIPE_FACE_MAX_DISTANCE_M)
        mask = np.zeros(5, dtype=bool)
        mask[face] = touching
        face_time = np.where(mask, face_time + f32(dt), f32(0.0)).astype(f32)
        latched |= mask & (face_time >= csf.SPONGE_CHAMBER_CONTACT_DURATION_S)
        if touching:
            touch[t] = face
        done[t, 0], done[t, 1:] = lifted, latched
    step = np.zeros(T, dtype=np.int8)
    step[(np.asarray(stage) == WIPE_STAGE) & ~done[:, 0]] = WIPE_STEPS.index("sponge_pickup_table")
    on = touch >= 0
    step[on] = 2 + touch[on]
    return step, done


def label_arrays(s: dict, conv, fps: float = csf.FPS, lid_span: float = csf.LID_SPAN,
                 contact_dist: float = csf.WIPE_CONTACT_DIST) -> dict:
    """All labels of one recording. ``s``: lid (T,), old/new/sponge (T, 7), actions (T, 20),
    joint_pos (T, 77) absolute, eef_pos (T, 2, 3), eef_quat (T, 2, 4), robot_root (T, 7) or None."""
    dt = 1.0 / fps
    T = len(s["lid"])
    old, new, sponge = (np.asarray(s[k], dtype=np.float64)[:, :3] for k in ("old", "new", "sponge"))
    points, task_flags, ref = csf.task_points(s["lid"], old, new, sponge, dt=dt, lid_span=lid_span,
                                              contact_dist=contact_dist)
    ref = np.asarray(ref, dtype=np.float64)
    label_flags = csf.label_flags(task_flags, old, conv.LabelFlags)
    actions = np.asarray(s["actions"], dtype=np.float64)
    closed = actions[:, 14:16] < 0
    stage, progress = stage_labels(label_flags, closed, conv)
    phase = phase_labels(stage, closed, fps)

    lid_q = np.asarray(s["lid"], dtype=np.float64)
    lid = np.clip(np.abs(lid_q - lid_q[0]) / lid_span, 0.0, 1.0).astype(np.float32)
    lid_shut = lid <= csf.LID_CLOSED_THRESHOLD

    q = np.asarray(s["joint_pos"], dtype=np.float64)
    grip_q = q[:, [conv.GRIPPER_JOINTS["left"], conv.GRIPPER_JOINTS["right"]]]
    grasped = grasp_labels(closed, grip_q, {"old_part": old, "replacement_part": new, "sponge": sponge}, lid)
    in_hand = {name: (grasped == 1 + OBJ[name]).any(1) for name in ("old_part", "replacement_part", "sponge")}

    # object states (first match wins: in hand, then the class order below)
    box = (csf.BOX_CENTER_XY, csf.BOX_HALF_SIZE_XY, csf.BOX_TOP_Z)
    full_box_xy, full_box_top = new[0, :2], new[0, 2] + NEAR_REST_M      # the replacement starts in the full box
    old_in_chamber = in_cavity(old, ref) & (np.abs(old[:, 2] - ref[2]) <= NEAR_REST_M)
    old_in_box = in_footprint(old, *box)
    seated = np.linalg.norm(new - ref, axis=1) <= csf.NEW_PART_PLACE_DISTANCE_M
    new_in_box = in_footprint(new, full_box_xy, csf.BOX_HALF_SIZE_XY, full_box_top)
    sponge_in_chamber = in_cavity(sponge, ref)
    sponge_on_table = (np.abs(sponge[:, 2] - sponge[0, 2]) <= NEAR_REST_M) & ~sponge_in_chamber

    def classes(conds: list[np.ndarray]) -> np.ndarray:        # conds in class order, last = elsewhere
        out = np.full(T, len(conds), dtype=np.int8)
        for i in reversed(range(len(conds))):
            out[conds[i]] = i
        return out

    object_state = np.stack([
        classes([old_in_chamber & ~in_hand["old_part"], in_hand["old_part"], old_in_box & ~in_hand["old_part"]]),
        classes([new_in_box & ~in_hand["replacement_part"], in_hand["replacement_part"],
                 seated & ~in_hand["replacement_part"]]),
        classes([sponge_on_table & ~in_hand["sponge"], in_hand["sponge"], sponge_in_chamber & ~in_hand["sponge"]]),
    ], 1)

    # outcome checks: the goal state now (the wipe has no instantaneous state: faces done so far)
    rel_old = np.abs(old[:, :2] - ref[:2])
    part_out = (rel_old[:, 0] > csf.CHAMBER_INNER_HALF_X) | (rel_old[:, 1] > csf.CHAMBER_INNER_HALF_Y)
    old_still = speed(old, dt) <= csf.STABLE_LIN_VEL
    new_still = speed(new, dt) <= csf.STABLE_LIN_VEL
    outcome_ok = np.stack([
        lid >= csf.LID_OPEN_THRESHOLD,
        part_out,
        old_in_box & old_still & ~in_hand["old_part"],
        points[:, 5:10].all(1),
        seated & new_still & ~in_hand["replacement_part"],
        lid_shut,
    ], 1)

    lid_handle = 1 + OBJ["lid_handle"]
    contact = np.stack([
        sponge_in_chamber & (sponge_face_distance(sponge, ref) <= contact_dist),
        grasped[:, 0] == lid_handle,
        grasped[:, 1] == lid_handle,
    ], 1)

    wipe_step, wipe_done = wipe_labels(sponge - ref, float(ref[2]), task_flags[:, 2], stage, dt, contact_dist)

    xyz = np.zeros((T, len(VISION_OBJECTS), 3))
    mask = np.ones((T, len(VISION_OBJECTS)), dtype=bool)
    xyz[:, OBJ["chamber"]] = ref
    xyz[:, OBJ["old_part"]] = old
    xyz[:, OBJ["empty_box"]] = [csf.BOX_CENTER_XY[0], csf.BOX_CENTER_XY[1], csf.BOX_TOP_Z]
    xyz[:, OBJ["full_box"]] = [full_box_xy[0], full_box_xy[1], new[0, 2]]
    xyz[:, OBJ["sponge"]] = sponge
    xyz[:, OBJ["replacement_part"]] = new
    mask[:, [OBJ["lid_handle"], OBJ["table"]]] = False
    root = s.get("robot_root")
    xyz = to_base(xyz, None if root is None else np.asarray(root, dtype=np.float64))

    state = conv.build_state(s["eef_pos"], s["eef_quat"], q)
    act = conv.build_action(actions)                                  # (T, 23): grip 18:20, base 20:23
    prev = np.zeros((T, 5), dtype=np.float32)
    prev[1:] = act[:-1, 18:23]
    proprio = np.concatenate([state, prev], 1).astype(np.float32)

    return {
        "stage": stage, "progress": progress, "phase": phase, "outcome_ok": outcome_ok,
        "lid_angle": lid, "lid_shut": lid_shut, "object_state": object_state, "grasped": grasped,
        "contact": contact, "wipe_step": wipe_step, "wipe_done": wipe_done, "object_xyz": xyz.astype(np.float32),
        "xyz_mask": mask, "proprio": proprio, "task_flags": task_flags, "_points": points,
        "_info": {"xyz_frame": "base" if root is not None else "env", "old_part_ref": ref.tolist()},
    }


# =========================================================================== reading a case
def load_case(h5: Path, lid_joint: int) -> dict:
    import h5py

    with h5py.File(h5, "r") as f:
        data = f["data"]
        demos = [k for k in data if "actions" in data[k]]
        if not demos:
            raise ValueError("no demo with actions")
        g = data[max(demos, key=lambda k: data[k]["actions"].shape[0])]   # the converter's choice
        keys = dict(csf.STATE_KEYS, actions="actions", joint_pos="states/articulation/robot/joint_position",
                    eef_pos="obs/eef_pos", eef_quat="obs/eef_quat")
        out = {}
        for k, key in keys.items():
            if key not in g:
                raise KeyError(f"missing {key}")
            out[k] = g[key][()]
        out["robot_root"] = g[ROBOT_ROOT_KEY][()] if ROBOT_ROOT_KEY in g else None
    T = len(out["actions"])
    for k, v in out.items():
        if v is not None and len(v) != T:
            raise ValueError(f"{k} has {len(v)} rows, actions {T}")
    if out["actions"].shape[1] != 20:
        raise ValueError(f"expected 20-value actions, got {out['actions'].shape[1]}")
    out["lid"] = out["lid"][:, lid_joint]
    out["eef_pos"] = out["eef_pos"].reshape(T, 2, 3)
    out["eef_quat"] = out["eef_quat"].reshape(T, 2, 4)
    return out


def wipe_first_steps(done: np.ndarray) -> dict:
    return {n: (int(np.argmax(done[:, i])) if done[:, i].any() else None) for i, n in enumerate(WIPE_SUBSTEPS)}


def summarize(lab: dict) -> dict:
    stage = lab["stage"]
    return {
        "steps": int(len(stage)),
        "stage_first_step": [int(np.argmax(stage == s)) if (stage == s).any() else None for s in range(7)],
        "grasps": {h: sorted({VISION_OBJECTS[v - 1] for v in np.unique(lab["grasped"][:, i]) if v > 0})
                   for i, h in enumerate(("left", "right"))},
        "outcome_first_step": {n: (int(np.argmax(lab["outcome_ok"][:, i])) if lab["outcome_ok"][:, i].any() else None)
                               for i, n in enumerate(OUTCOME_CHECKS)},
        "wipe_done_first_step": wipe_first_steps(lab["wipe_done"]),
        **lab["_info"],
    }


def label_case(batch, cid, path, out_dir, opts_d, converter_path):
    opts = argparse.Namespace(**opts_d)
    t0 = time.time()
    rec = {"batch": batch, "case": cid, "status": "failed"}
    tmp = Path(tempfile.mkdtemp(prefix=f"{cid}_", dir=opts.tmp))
    try:
        conv = csf.load_converter(converter_path)
        s = load_case(csf.hdf5_of_case(Path(path), tmp), opts.lid_joint)
        lab = label_arrays(s, conv, lid_span=opts.lid_span, contact_dist=opts.wipe_contact_dist)
        out = Path(out_dir) / batch
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"{cid}.npz", **{k: v for k, v in lab.items() if not k.startswith("_")})
        rec.update(status="ok", **summarize(lab))
        (out / f"{cid}.json").write_text(json.dumps(rec, indent=1))
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc(limit=3)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def meta() -> dict:
    return {"label_version": LABEL_VERSION, "fps": csf.FPS, "objects": list(VISION_OBJECTS),
            "object_state_classes": {k: list(v) for k, v in OBJECT_STATE_CLASSES.items()},
            "outcome_checks": list(OUTCOME_CHECKS), "contacts": list(CONTACT_NAMES), "phases": list(PHASES),
            "wipe_steps": list(WIPE_STEPS),
            "stages": ["LIFT_LID", "EXTRACT_COMPONENT", "PACK_COMPONENT", "WIPE_CHAMBER", "PLACE_REPLACEMENT",
                       "CLOSE_LID", "DONE"]}


# =========================================================================== self-test
def synthetic_robot(T: int) -> dict:
    """Gripper commands / joints for csf.synthetic_case: right hand on the lid (twice), the old part,
    the sponge and the replacement; one empty grasp with the left hand."""
    actions = np.zeros((T, 20))
    actions[:, 14:16] = 1.0
    q = np.zeros((T, 77))
    holds = [(150, 240), (380, 660), (730, 1150), (1480, 1660), (2770, 2830)]
    for a, b in holds:
        actions[a:b, 15] = -1.0
        q[a:b, 69] = np.minimum(np.arange(b - a) * 0.12, 1.2)       # settles short of closed: holding
    actions[300:340, 14] = -1.0
    q[300:340, 65] = np.minimum(np.arange(40) * 0.2, CLOSED_RAD)    # closes fully: empty grasp
    actions[:, 16:20] = 0.2
    eef_quat = np.tile([0.0, 0.0, 0.0, 1.0], (T, 2, 1))
    return {"actions": actions, "joint_pos": q, "eef_pos": np.zeros((T, 2, 3)), "eef_quat": eef_quat}


def self_test(converter_path: Path) -> None:
    conv = csf.load_converter(converter_path)
    lid, old, new, sponge = csf.synthetic_case()
    T = len(lid)
    pose = lambda p: np.concatenate([p, np.tile([0, 0, 0, 1.0], (len(p), 1))], 1)   # noqa: E731
    s = dict(lid=lid, old=pose(old), new=pose(new), sponge=pose(sponge), robot_root=None, **synthetic_robot(T))
    lab = label_arrays(s, conv)
    n = lambda name: 1 + OBJ[name]                                                    # noqa: E731
    g = lab["grasped"]
    assert (g[:, 0] == 0).all(), "empty left grasp must not label an object"
    assert g[160, 1] == n("lid_handle") and g[500, 1] == n("old_part") and g[900, 1] == n("sponge"), g[[160, 500, 900], 1]
    assert g[1550, 1] == n("replacement_part") and g[2800, 1] == n("lid_handle") and g[1300, 1] == 0
    st = lab["stage"]
    assert st[0] == 0 and st[-1] == 6 and (np.diff(st.astype(int)) >= 0).all(), "stages must be monotone"
    assert int(np.argmax(st == 6)) == 2870, int(np.argmax(st == 6))                  # flag 6 at 2870
    assert lab["progress"][0] == 0.0 and lab["progress"][-1] == 1.0
    o = lab["object_state"]
    oi = lambda obj, cls: OBJECT_STATE_CLASSES[obj].index(cls)                       # noqa: E731
    assert o[100, 0] == oi("old_part", "in_chamber") and o[500, 0] == oi("old_part", "in_hand")
    assert o[700, 0] == oi("old_part", "in_box")
    assert o[100, 1] == oi("replacement_part", "in_box") and o[1550, 1] == oi("replacement_part", "in_hand")
    assert o[2000, 1] == oi("replacement_part", "seated")
    assert o[100, 2] == oi("sponge", "on_table") and o[900, 2] == oi("sponge", "in_hand")
    assert o[1300, 2] == oi("sponge", "on_table")
    ok = lab["outcome_ok"]
    c = {name: i for i, name in enumerate(OUTCOME_CHECKS)}
    assert not ok[100, c["lid_open"]] and ok[1000, c["lid_open"]] and not ok[2900, c["lid_open"]]
    assert ok[2900, c["lid_shut"]] and not ok[1000, c["lid_shut"]]
    assert not ok[100, c["part_out"]] and ok[1000, c["part_out"]]
    assert ok[1000, c["part_in_box"]] and not ok[500, c["part_in_box"]]
    assert not ok[100, c["chamber_wiped"]] and ok[2000, c["chamber_wiped"]]
    assert ok[2000, c["replacement_seated"]] and not ok[1000, c["replacement_seated"]]
    ph = lab["phase"]
    assert ph[500] == PHASES.index("TRANSPORT") and ph[385] == PHASES.index("GRASP") and ph[655] == PHASES.index("PLACE")
    assert lab["contact"][900, 0] and not lab["contact"][100, 0] and lab["contact"][200, 2]
    # wipe sub-steps: done flags are the task's points 4a / 4b; faces visited in csf.synthetic_case order
    np.testing.assert_array_equal(lab["wipe_done"], lab["_points"][:, 4:10])
    ws, wi = lab["wipe_step"], WIPE_STEPS.index
    first_wipe = int(np.argmax(st == WIPE_STAGE))
    assert ws[first_wipe] == wi("sponge_pickup_table") and ws[100] == wi("none") and ws[1400] == wi("none")
    for k, face in enumerate(WIPE_STEPS[2:7]):
        assert ws[830 + 60 * k] == wi(face), (face, ws[830 + 60 * k])
    # upgrade path: env-frame wipe labels back from base-frame positions, with a tilted, turning base
    ang = np.linspace(0, 0.6, T)
    tilt = 0.15 * np.sin(np.linspace(0, 9, T))
    q = np.stack([np.sin(tilt / 2) * np.cos(ang / 2), np.sin(tilt / 2) * np.sin(ang / 2),
                  np.cos(tilt / 2) * np.sin(ang / 2), np.cos(tilt / 2) * np.cos(ang / 2)], 1)
    root = np.concatenate([np.stack([1.0 + 0.1 * ang, -0.2 * ang, 0.02 * tilt], 1), q], 1)
    lab_t = label_arrays(dict(s, robot_root=root), conv)
    up_step, up_done, _ = upgrade_arrays({k: lab_t[k] for k in ("object_xyz", "task_flags", "stage")},
                                         {"xyz_frame": "base", "old_part_ref": lab_t["_info"]["old_part_ref"]})
    np.testing.assert_array_equal(up_step, lab["wipe_step"])
    np.testing.assert_array_equal(up_done, lab["wipe_done"])
    assert lab["proprio"].shape == (T, 39) and not lab["proprio"][0, 34:].any()
    assert lab["proprio"][151, 35] == 1.0 and lab["proprio"][150, 35] == 0.0          # step t sees action t - 1
    np.testing.assert_allclose(lab["proprio"][1, 36:39], [0.2, 0, 0], atol=1e-6)      # equal wheels → vx
    xyz = lab["object_xyz"]
    np.testing.assert_allclose(xyz[500, OBJ["old_part"]], old[500], atol=1e-5)
    # base frame: robot at (1, 0, 0) turned 90 deg about z
    root = np.tile([1.0, 0.0, 0.0, 0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)], (T, 1))
    lab_b = label_arrays(dict(s, robot_root=root), conv)
    p = old[500] - [1.0, 0.0, 0.0]
    np.testing.assert_allclose(lab_b["object_xyz"][500, OBJ["old_part"]], [p[1], -p[0], p[2]], atol=1e-5)
    assert lab_b["_info"]["xyz_frame"] == "base" and not lab["xyz_mask"][:, OBJ["table"]].any()

    try:   # vocabularies must equal the runtime's
        sys.path.insert(0, str(HERE.parent / "src"))
        import astra.types as at
    except Exception as exc:  # noqa: BLE001
        print(f"  (astra package not importable, vocabulary check skipped: {exc})")
    else:
        assert at.VISION_OBJECTS == VISION_OBJECTS and at.OUTCOME_CHECKS == OUTCOME_CHECKS
        assert at.OBJECT_STATE_CLASSES == OBJECT_STATE_CLASSES and at.CONTACT_NAMES == CONTACT_NAMES
        assert tuple(p.name for p in at.Phase) == PHASES and at.WIPE_STEPS == WIPE_STEPS

    try:
        import h5py
    except ImportError:
        print("  (h5py missing, HDF5 round trip skipped)")
    else:
        with tempfile.TemporaryDirectory() as d:
            case = Path(d) / "in" / "b1" / "ChamberServiceTask_1"
            case.mkdir(parents=True)
            with h5py.File(case / "galbot_success.hdf5", "w") as f:
                grp = f.create_group("data/demo_0")
                grp["actions"] = s["actions"]
                grp["states/articulation/robot/joint_position"] = s["joint_pos"]
                grp["obs/eef_pos"], grp["obs/eef_quat"] = s["eef_pos"], s["eef_quat"]
                grp[csf.STATE_KEYS["lid"]] = lid[:, None]
                for k in ("old", "new", "sponge"):
                    grp[csf.STATE_KEYS[k]] = s[k]
            opts = dict(lid_joint=0, lid_span=csf.LID_SPAN, wipe_contact_dist=csf.WIPE_CONTACT_DIST, tmp=d)
            rec = label_case("b1", "ChamberServiceTask_1", str(case), str(Path(d) / "out"), opts, str(converter_path))
            assert rec["status"] == "ok", rec
            z = np.load(Path(d) / "out" / "b1" / "ChamberServiceTask_1.npz")
            assert np.array_equal(z["grasped"], lab["grasped"]) and z["object_xyz"].shape == (T, 8, 3)
    print("self-test passed")


# =========================================================================== upgrade (no HDF5)
def _frame(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(..., 3, 3) orthonormal frame with columns along a, then b's part normal to a, then a × b."""
    e1 = a / np.linalg.norm(a, axis=-1, keepdims=True)
    e3 = np.cross(a, b)
    e3 = e3 / np.linalg.norm(e3, axis=-1, keepdims=True)
    return np.stack([e1, np.cross(e3, e1), e3], -1)


def sponge_env_rel(xyz: np.ndarray, ref: np.ndarray, xyz_frame: str) -> np.ndarray:
    """(T, 3) sponge minus the old part's rest position in the env frame, from stored object_xyz.

    Env-frame labels: a difference. Base-frame labels: the base rotation of each step from two vectors
    known in both frames, chamber → empty box (box fixed in the env) and chamber → full box (fixed per
    episode; its env offset is taken on the steps where the base is level, from the yaw alone)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    ch = xyz[:, OBJ["chamber"]]
    rel_b = xyz[:, OBJ["sponge"]] - ch
    if xyz_frame != "base":
        return rel_b
    box_e = np.array([*csf.BOX_CENTER_XY, csf.BOX_TOP_Z]) - np.asarray(ref, dtype=np.float64)
    box_b, full_b = xyz[:, OBJ["empty_box"]] - ch, xyz[:, OBJ["full_box"]] - ch
    level = np.abs(box_b[:, 2] - box_e[2]) < 0.002
    if not level.any():
        level = np.abs(box_b[:, 2] - box_e[2]) <= np.abs(box_b[:, 2] - box_e[2]).min() + 1e-6
    yaw = np.arctan2(box_e[1], box_e[0]) - np.arctan2(box_b[level, 1], box_b[level, 0])
    c, s_ = np.cos(yaw), np.sin(yaw)
    f = full_b[level]
    full_e = np.median(np.stack([c * f[:, 0] - s_ * f[:, 1], s_ * f[:, 0] + c * f[:, 1], f[:, 2]], 1), 0)
    R = _frame(np.broadcast_to(box_e, box_b.shape), np.broadcast_to(full_e, full_b.shape)) @ \
        np.swapaxes(_frame(box_b, full_b), -1, -2)
    return np.einsum("tij,tj->ti", R, rel_b)


def upgrade_arrays(lab: dict, info: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """wipe_step, wipe_done from stored label arrays (object_xyz, task_flags, stage) and the case json;
    plus the number of steps where the faces disagree with the stored chamber_wiped check."""
    ref = np.asarray(info["old_part_ref"], dtype=np.float64)
    rel = sponge_env_rel(lab["object_xyz"], ref, info.get("xyz_frame", "env"))
    step, done = wipe_labels(rel, float(ref[2]), lab["task_flags"][:, 2], lab["stage"])
    wiped = lab.get("outcome_ok")
    mismatch = int((done[:, 1:].all(1) != wiped[:, OUTCOME_CHECKS.index("chamber_wiped")]).sum()) if wiped is not None else 0
    return step, done, mismatch


def upgrade_case(npz: str) -> dict:
    path = Path(npz)
    rec = {"case": path.stem, "status": "failed"}
    try:
        info = json.loads(path.with_suffix(".json").read_text())
        with np.load(path) as z:
            lab = {k: z[k] for k in z.files}
        step, done, mismatch = upgrade_arrays(lab, info)
        lab.update(wipe_step=step, wipe_done=done)
        tmp = path.with_name(f".{path.stem}.tmp.npz")
        np.savez_compressed(tmp, **lab)
        tmp.replace(path)
        info["wipe_done_first_step"] = wipe_first_steps(done)
        info["upgraded_to"] = LABEL_VERSION
        path.with_suffix(".json").write_text(json.dumps(info, indent=1))
        rec.update(status="ok", mismatch_steps=mismatch, faces_done=int(done[-1, 1:].sum()),
                   pickup=bool(done[-1, 0]))
    except Exception as exc:  # noqa: BLE001 - reported per case
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def upgrade(out_dir: Path, workers: int) -> None:
    meta_path = out_dir / "meta.json"
    old = json.loads(meta_path.read_text())
    if old.get("label_version") == LABEL_VERSION:
        print(f"{out_dir} is already label version {LABEL_VERSION}")
        return
    if old.get("label_version") != "1":
        raise SystemExit(f"cannot upgrade label version {old.get('label_version')!r}")
    files = sorted(str(p) for p in out_dir.glob("*/*.npz") if not p.name.startswith("."))
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(upgrade_case, files), 1):
            recs.append(r)
            if r["status"] != "ok" or i % 50 == 0:
                print(f"[{i}/{len(files)}] {r['case']}: {r['status']} {r.get('error', '')}", flush=True)
    bad = [r for r in recs if r["status"] != "ok"]
    if bad:
        raise SystemExit(f"{len(bad)} cases failed, meta.json left at version 1")
    meta_path.write_text(json.dumps({**old, **meta()}, indent=1))
    mism = [r["mismatch_steps"] for r in recs]
    print(f"{len(recs)} cases upgraded to label version {LABEL_VERSION}; all five faces done in "
          f"{sum(r['faces_done'] == 5 for r in recs)}, pickup in {sum(r['pickup'] for r in recs)}; "
          f"faces vs stored chamber_wiped: {sum(m > 0 for m in mism)} cases differ, at most {max(mism)} steps")


# =========================================================================== build from 14-label LeRobot dataset
def _dataset_episode_worker(args: tuple[str, str, str, str, int, str, str | None]) -> dict:
    import pyarrow.parquet as pq

    pq_path_s, out_dir_s, dst_batch, src_batch, ep, cid, aux_dir_s = args
    t0 = time.time()
    rec: dict = {"batch": dst_batch, "case": cid, "episode": ep, "status": "failed"}
    try:
        table = pq.read_table(pq_path_s, columns=["observation.state", "action", "task_index"])
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        ti = table["task_index"].to_numpy(zero_copy_only=False).astype(np.int64)
        T = len(ti)
        if ti.min() < 0 or ti.max() >= len(TASK14_TO_STAGE):
            raise ValueError(f"task_index out of 0..13 range: [{ti.min()}, {ti.max()}]")

        stage_lut = np.asarray(TASK14_TO_STAGE, dtype=np.int8)
        wipe_lut = np.asarray(TASK14_TO_WIPE, dtype=np.int8)
        stage = stage_lut[ti]
        wipe_step = wipe_lut[ti]

        # Recompute stage progress on the updated last-time stage boundaries
        progress = np.ones(T, dtype=np.float32)
        for s_idx in range(6):
            idx = np.flatnonzero(stage == s_idx)
            if idx.size:
                a, b = int(idx[0]), int(idx[-1]) + 1
                progress[a:b] = (np.arange(b - a) / max(b - a - 1, 1)).astype(np.float32)

        closed = action[:, 18:20] > 0.5
        phase = phase_labels(stage, closed, csf.FPS)

        # Exact 39-D runtime proprio: 34-D state | previous step's gripper commands (2) + base_vel (3)
        prev = np.zeros((T, 5), dtype=np.float32)
        if T > 1:
            prev[1:] = action[:-1, 18:23]
        proprio = np.concatenate([state[:, :34], prev], axis=1).astype(np.float32)

        # Latched wipe_done (6,): [sponge_pickup_table, wall_x_neg, wall_x_pos, wall_y_neg, wall_y_pos, floor]
        wipe_done = np.zeros((T, 6), dtype=bool)
        if (stage >= WIPE_STAGE).any():
            # Pickup done once wipe leaves sponge_pickup_table (or stage > WIPE_STAGE)
            picked = ((stage == WIPE_STAGE) & (wipe_step >= 2)) | (stage > WIPE_STAGE)
            wipe_done[:, 0] = np.maximum.accumulate(picked)
            for fi, wi in enumerate((2, 3, 4, 5, 6)):
                # Face credited after 0.5 s (25 steps) of continuous wiping on that face (or after put_sponge_down)
                on = wipe_step == wi
                run = 0
                latched = False
                for t in range(T):
                    if on[t]:
                        run += 1
                        if run >= int(round(csf.SPONGE_CHAMBER_CONTACT_DURATION_S * csf.FPS)):
                            latched = True
                    else:
                        run = 0
                    wipe_done[t, 1 + fi] = latched

        # Merge full HDF5 auxiliary labels when available (e.g. data/vision_labels_b4/batch4/<case>.npz)
        aux_npz = (Path(aux_dir_s) / src_batch / f"{cid}.npz") if aux_dir_s else None
        aux_json = aux_npz.with_suffix(".json") if aux_npz else None
        has_aux = bool(aux_npz and aux_npz.is_file())
        xyz_frame = "none"
        old_part_ref = None
        if has_aux:
            with np.load(aux_npz) as z:
                aux = {k: z[k] for k in z.files}
            if len(aux["lid_angle"]) != T:
                has_aux = False
        if has_aux:
            outcome_ok = aux["outcome_ok"].astype(bool).copy()
            # Keep chamber_wiped check aligned with updated last-time wipe completion (put_sponge_down / stage >= 4)
            outcome_ok[:, OUTCOME_CHECKS.index("chamber_wiped")] = (
                ((stage == WIPE_STAGE) & (wipe_step == WIPE_STEPS.index("put_sponge_down"))) | (stage > WIPE_STAGE)
            )
            lid_angle = aux["lid_angle"].astype(np.float32)
            lid_shut = aux["lid_shut"].astype(bool)
            object_state = aux["object_state"].astype(np.int8)
            grasped = aux["grasped"].astype(np.int8)
            contact = aux["contact"].astype(bool)
            object_xyz = aux["object_xyz"].astype(np.float32)
            xyz_mask = aux["xyz_mask"].astype(bool)
            task_flags = aux["task_flags"].astype(bool)
            aux_valid = np.ones(T, dtype=bool)
            if aux_json and aux_json.is_file():
                aj = json.loads(aux_json.read_text())
                xyz_frame = aj.get("xyz_frame", "base")
                old_part_ref = aj.get("old_part_ref")
                if "old_part_ref" in aj and "object_xyz" in aux:
                    # Use exact HDF5 wipe_done from upgrade_arrays for WipeTracker ground-truth reference
                    _, hdf5_done, _ = upgrade_arrays(
                        {"object_xyz": aux["object_xyz"], "task_flags": aux["task_flags"], "stage": stage}, aj
                    )
                    wipe_done = hdf5_done
        else:
            outcome_ok = np.zeros((T, len(OUTCOME_CHECKS)), dtype=bool)
            lid_angle = np.zeros(T, dtype=np.float32)
            lid_shut = np.zeros(T, dtype=bool)
            object_state = np.zeros((T, len(OBJECT_STATE_CLASSES)), dtype=np.int8)
            grasped = np.zeros((T, 2), dtype=np.int8)
            contact = np.zeros((T, len(CONTACT_NAMES)), dtype=bool)
            object_xyz = np.zeros((T, len(VISION_OBJECTS), 3), dtype=np.float32)
            xyz_mask = np.zeros((T, len(VISION_OBJECTS)), dtype=bool)
            task_flags = np.zeros((T, 6), dtype=bool)
            aux_valid = np.zeros(T, dtype=bool)

        lab = dict(
            stage=stage, progress=progress, phase=phase, outcome_ok=outcome_ok,
            lid_angle=lid_angle, lid_shut=lid_shut, object_state=object_state,
            grasped=grasped, contact=contact, wipe_step=wipe_step, wipe_done=wipe_done,
            object_xyz=object_xyz, xyz_mask=xyz_mask, proprio=proprio,
            task_flags=task_flags, aux_valid=aux_valid,
            _info={"xyz_frame": xyz_frame, "old_part_ref": old_part_ref},
        )
        out = Path(out_dir_s) / dst_batch
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"{cid}.npz", **{k: v for k, v in lab.items() if not k.startswith("_")})
        rec.update(status="ok", has_aux=has_aux, **summarize(lab))
        (out / f"{cid}.json").write_text(json.dumps(rec, indent=1))
    except Exception as exc:  # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc(limit=3)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def build_from_dataset(dataset: Path, out_dir: Path, aux_labels: Path | None, workers: int,
                       batch_override: str | None = None) -> None:
    info = json.loads((dataset / "meta" / "info.json").read_text())
    conv = json.loads((dataset / "meta" / "conversion.json").read_text())
    if int(info["total_tasks"]) != 14:
        raise SystemExit(f"{dataset}: expected 14 tasks (v4 relabeled dataset), got {info['total_tasks']}")
    chunks = int(info.get("chunks_size", 1000))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(meta(), indent=1))
    jobs = []
    for em in conv["episodes_map"]:
        ep, src_batch, cid = int(em["episode_index"]), str(em["batch"]), str(em["case"])
        dst_batch = batch_override or src_batch
        pq_path = dataset / info["data_path"].format(episode_chunk=ep // chunks, episode_index=ep)
        jobs.append((str(pq_path), str(out_dir), dst_batch, src_batch, ep, cid,
                     str(aux_labels) if aux_labels else None))
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(_dataset_episode_worker, jobs), 1):
            recs.append(r)
            if r["status"] != "ok" or i % 100 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {r['batch']}/{r['case']}: {r['status']} aux={r.get('has_aux')} {r.get('error', '')}",
                      flush=True)
    bad = [r for r in recs if r["status"] != "ok"]
    with_aux = sum(1 for r in recs if r.get("has_aux"))
    print(f"Built {len(recs) - len(bad)}/{len(jobs)} v{LABEL_VERSION} label files ({with_aux} with full HDF5 aux) -> {out_dir}")
    if bad:
        raise SystemExit(f"{len(bad)} episodes failed")


# =========================================================================== main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", type=Path)
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batches", nargs="*")
    ap.add_argument("--lid-joint", type=int, default=csf.LID_JOINT)
    ap.add_argument("--lid-span", type=float, default=csf.LID_SPAN)
    ap.add_argument("--wipe-contact-dist", type=float, default=csf.WIPE_CONTACT_DIST)
    ap.add_argument("--converter", type=Path, help="convert_dataset.py (default: next to this script)")
    ap.add_argument("--tmp", type=Path, default=None, help="where archives are unpacked (default: system temp)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--upgrade", type=Path, metavar="OUT_DIR", help="add the current version's keys to older labels")
    ap.add_argument("--from-dataset", type=Path, metavar="DATASET",
                    help="build v3 vision labels directly from a 14-label LeRobot v2.1 dataset")
    ap.add_argument("--aux-labels", type=Path, default=None,
                    help="optional HDF5 vision labels dir (e.g. data/vision_labels_b4) to merge full aux targets")
    ap.add_argument("--batch-override", default=None,
                    help="store output labels under this batch name (e.g. val_batch4)")
    a = ap.parse_args()
    converter = a.converter or csf.default_converter()
    if a.self_test:
        self_test(converter)
        return
    if a.upgrade is not None:
        upgrade(a.upgrade, a.workers)
        return
    if a.from_dataset is not None:
        out_dir = a.out or a.input
        if out_dir is None:
            ap.error("OUT_DIR is required with --from-dataset")
        build_from_dataset(a.from_dataset.resolve(), out_dir.resolve(),
                           a.aux_labels.resolve() if a.aux_labels else None, a.workers, a.batch_override)
        return
    if a.input is None or a.out is None:
        ap.error("INPUT_DIR and OUT_DIR are required (or --self-test)")
    cases = csf.find_cases(a.input, a.batches)
    if not cases:
        raise SystemExit(f"no ChamberServiceTask_* cases under {a.input}")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "meta.json").write_text(json.dumps(meta(), indent=1))
    opts = dict(lid_joint=a.lid_joint, lid_span=a.lid_span, wipe_contact_dist=a.wipe_contact_dist,
                tmp=str(a.tmp) if a.tmp else None)
    recs = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(label_case, b, c, str(p), str(a.out), opts, str(converter)) for b, c, p in cases]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            recs.append(r)
            msg = f"stage starts {r['stage_first_step']}" if r["status"] == "ok" else r["error"]
            print(f"[{i}/{len(cases)}] {r['batch']}/{r['case']}: {r['status']} {msg}", flush=True)
    recs.sort(key=lambda r: (r["batch"], r["case"]))
    (a.out / "summary.json").write_text(json.dumps(recs, indent=1))
    bad = [r for r in recs if r["status"] != "ok"]
    print(f"{len(recs) - len(bad)} labelled, {len(bad)} failed; summary in {a.out / 'summary.json'}")


if __name__ == "__main__":
    main()
