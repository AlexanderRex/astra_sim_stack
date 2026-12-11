# /// script
# requires-python = ">=3.10"
# dependencies = ["h5py", "numpy", "pyarrow", "av"]
# ///
"""Convert the task dataset (one recorded case per archive or folder) into one LeRobot v2.1 dataset
for GR00T fine-tuning, with one language instruction per task stage.

    uv run scripts/convert_dataset.py INPUT_DIR OUTPUT_DIR [--workers 4] [--flags-dir DIR]
    uv run scripts/convert_dataset.py INPUT_DIR OUTPUT_DIR --merge-only     # relabel only
    uv run scripts/convert_dataset.py --self-test

INPUT_DIR   the folder that holds batch1/ batch2/ ... with one archive or folder per case
OUTPUT_DIR  the LeRobot v2.1 dataset to write (meta/ data/ videos/); created if missing.
            Work files go to OUTPUT_DIR.work next to it (or --work-dir), so a rerun only converts
            new cases.

Instructions (STAGE_TASKS, task_index 0..12), grouped by the task's main stages (MAIN_STAGE):
    main 0   0 "Lift the chamber top"
    main 1   1 "Extract the old part from the chamber"
    main 2   2 "Pack the old part into the box"
    main 3   3 "Pick up the sponge"
             4 "Wipe left wall"     (scoring point 4b_wipe_wall_x_neg)
             5 "Wipe right wall"    (4b_wipe_wall_x_pos)
             6 "Wipe floor"         (4b_wipe_floor)
             7 "Wipe near wall"     (4b_wipe_wall_y_neg)
             8 "Wipe far wall"      (4b_wipe_wall_y_pos)
             9 "Put the sponge down"
    main 4  10 "Unbox the new part and place it in the chamber"
    main 5  11 "Close and lock the chamber"
    main 6  12 "Done"            (the task is complete: from the end of stage 5 to the end)
  Left/right/near/far are seen from the robot, which stands on the chamber's -y side facing +y.
  Every frame gets the instruction of the step it belongs to, in two passes:
  1. Main stages, from the task's own stage flags (ChamberServiceTask.get_success_stage_flags())
     passed through LabelFlags, which makes flag 2 "the old part has left the chamber".
     StageTracker turns flags into main stages: stage 2 ends the moment its flag comes on
     (STAGE_END_AT_FLAG); any other stage k ends when flag k is on AND a gripper that was closed when
     it came on opens again, plus RELEASE_MARGIN steps; at once if flag k+1 comes on first; after
     MAX_WAIT steps at the latest (PUTDOWN_MAX_WAIT for the wipe stage, whose release is the sponge
     being put down, 8 s after the fifth face in the median demo); RELEASE_MARGIN steps after the
     flag if no gripper is closed. After stage 5 (the last flag) comes "Done" (main 6), which lasts
     to the end of the episode.
  2. The wipe stage (main 3) is split by the task's scoring points (WipeSteps): "Pick up the sponge"
     until 4a_sponge_picked_up is on, then "Wipe <face>" for the face to wipe next until all five
     faces are on, then "Put the sponge down" until main stage 3 ends. The face to wipe next is the
     first face of a face order whose point is still off. The demonstrations wipe the faces in many
     orders, so the labels use each demonstration's own order (the order its faces came on); the
     evaluation uses EVAL_FACE_ORDER.
  compute_stage_flags.py computes flags and points from the HDF5 states without the simulator; a
  sim replay can write the same files:
    FLAGS_DIR/<batch>/<case>.npz  (or FLAGS_DIR/<case>.npz)  [FLAGS_DIR default: WORK_DIR/flags]
      flags      (T, 6) bool   flags[t] = the six label flags on the state of HDF5 row t, i.e. read
                               before action t is applied (T+1 rows are accepted; the last is dropped)
      points     (T, 13) bool  the task's 13 scoring points (POINT_NAMES of compute_stage_flags.py),
                               on the same rows as flags
      joint_pos  (T, 77)       optional: replayed absolute joint positions, to measure replay drift
  Both passes only use what a controller has at evaluation (the flags, the scoring points, the old
  part's position and the previous gripper command), and galbot_action_codec.py carries the same
  classes, so training labels and the instruction switches at evaluation follow one rule.
  Labels are applied at merge time: changing the rule or the flags needs only --merge-only (no video
  is encoded again). Cases without usable flags are dropped (--unlabeled drop) or kept with the
  full-task instruction as task_index 13 (--unlabeled full). Cases whose video frames go back in
  HDF5 steps (a stray galbot.zip row matched before the start) are always dropped at merge.

What goes in:
  * Source of truth is the cleaned galbot_success.hdf5 of every case.
  * Cases whose HDF5 holds the camera frames: they are encoded to H.264.
  * Cases without cameras in the HDF5: video comes from galbot.zip. Its rows are matched to HDF5
    steps by action (exact); unmatched rows (an extra block before the cleaned demo) are dropped,
    and the zip's observation.state is ignored (it is frozen).
  * One episode per case at 50 Hz: every HDF5 row is one control step (20 ms). The zip is labelled
    30 fps, which is wrong; convert_case checks the step length against the joint velocities.

observation.state (52 values; only what the policy also receives at evaluation time):
    0:7    left_arm_q       7 absolute joint angles of the left arm (joint_pos[LEFT_ARM_JOINTS])
    7:14   right_arm_q
   14:16   gripper          left, right gripper joint: 0 open ... 1.703 closed (joint_pos[GRIPPER_JOINTS])
   16:25   left_eef_world   obs/eef_pos[left] (world frame, xyz) + rot6d of obs/eef_quat[left]
   25:34   right_eef_world
   34:43   left_eef_base    arm_link7 pose in the robot root frame, xyz + rot6d (the action layout), by
   43:52   right_eef_base   forward kinematics of the arm joints with the torso at its default pose
                            (GalbotCalibration chains of src/astra/perception/galbot_calibration.json)
  The arm angles say where the hands are relative to the robot. The two *_eef_world groups say
  where they are in the room, which is the only hint of where the robot stands; they are separate
  groups so that a model can be trained without them. The *_eef_base groups are what the arm
  actions are relative to; they are not taken from the world eef pose, whose rotation is flipped.
  Cases converted before these groups existed hold 34 values; the merge adds the two groups from
  the arm joints, so they need no new conversion.
action (23):
    0:9    left_eef      target xyz + rot6d of the target quaternion (robot root frame, absolute;
                         galbot_config.py makes GR00T learn it RELATIVE to left_eef_base)
    9:18   right_eef
   18:20   gripper       left, right: 0 open / 1 closed
   20:23   base_vel      vx, vy, wz in the body frame (m/s, m/s, rad/s), from the recorded wheel values
The same layout as src/astra/types.py; --self-test compares the two when that package is present.
rot6d = first two rows of the rotation matrix (GR00T's convention); no quaternion sign flips.
galbot_action_codec.py (written next to the dataset) turns model output back into the env's
20-value (or 19-value) action and builds the state from evaluation observations. It is generated from the
functions of this file, so training and evaluation use the same code.

Held-out episodes (--holdout N, default 25, of --holdout-batch, default batch4): chosen once and kept
in WORK_DIR/holdout.json, left out of OUTPUT_DIR and written as their own dataset OUTPUT_DIR.holdout
(same layout, config and codec) for the open-loop check. --holdout 0 puts every episode in OUTPUT_DIR.

Also written to OUTPUT_DIR: meta/modality.json, galbot_config.py (GR00T modality config),
galbot_action_codec.py, meta/conversion.json (case -> episode, checks, stage starts) and
OUTPUT_DIR.work/report.md; WORK_DIR/cases/<batch>/<case>/stages.json holds each case's labels. GR00T computes meta/stats.json itself on the first training run.
meta/episodes_stats.jsonl (required by LeRobot v2.1 loaders and the v2.1 -> v3.0 converter) is
written at merge time: numeric columns over all frames, cameras per RGB channel on keyframes
(cached per case in WORK_DIR, so a rerun of --merge-only is fast).
"""
from __future__ import annotations

import argparse
import inspect
import io
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
import traceback
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

FPS = 50   # one HDF5 row per control step: physics 200 Hz, decimation 4
CASE_RE = re.compile(r"ChamberServiceTask_\d+")
STAGE_TASKS = [   # the instructions (task_index); MAIN_STAGE says which main stage each belongs to
    "Lift the chamber top",
    "Extract the old part from the chamber",
    "Pack the old part into the box",
    "Pick up the sponge",
    "Wipe left wall",
    "Wipe right wall",
    "Wipe floor",
    "Wipe near wall",
    "Wipe far wall",
    "Put the sponge down",
    "Unbox the new part and place it in the chamber",
    "Close and lock the chamber",
    "Done",
]
N_FLAGS = 6   # stage flags, in the order of get_success_stage_flags(); main stage k ends with flag k
N_MAIN = N_FLAGS + 1   # main stages: one per flag, then "Done" once the last flag is on
MAIN_STAGE = (0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 4, 5, 6)   # STAGE_TASKS index -> main stage
WIPE_STAGE = 3                  # the main stage that WipeSteps splits
PICK_UP_SPONGE, PUT_SPONGE_DOWN = 3, 9   # STAGE_TASKS indices
N_POINTS = 13                   # ChamberServiceTask scoring points (POINT_NAMES of compute_stage_flags.py)
SPONGE_POINT = 4                # 4a_sponge_picked_up
WIPE_FACE_POINTS = {4: 5, 5: 6, 6: 9, 7: 7, 8: 8}   # "Wipe <face>" index -> its scoring point:
                                # left 4b_wipe_wall_x_neg, right 4b_wipe_wall_x_pos, floor 4b_wipe_floor,
                                # near 4b_wipe_wall_y_neg, far 4b_wipe_wall_y_pos
EVAL_FACE_ORDER = (5, 6, 4, 8, 7)   # evaluation: right, floor, left, far, near (most demos start right/floor)
# Full-task instruction, used only for cases kept without stage labels (--unlabeled full).
DEFAULT_TASK = ("Lift the chamber top, extract the old part from the chamber, pack the old part into the box, "
                "wipe the chamber, unbox the new part and place it in the chamber, then close and lock the chamber.")
RELEASE_MARGIN = 15   # steps (0.3 s) kept in a stage after the gripper lets go
MAX_WAIT = 150        # steps (3 s) a stage may last after its flag came on, without a release
PUTDOWN_MAX_WAIT = 1000   # steps (20 s) for the wipe stage: the sponge is put down a median 406 steps
                          # (95th percentile 729) after the fifth face is done
MAX_DRIFT = 0.05      # rad: largest allowed gap between replayed and recorded arm joints
# Stages that end the moment their flag comes on, without waiting for a release. Stage 2 (extract)
# ends when the old part has left the chamber: its own flag ("lifted 1 cm") comes on at the start
# of the carry, and the carry to the box belongs to stage 3 (pack).
STAGE_END_AT_FLAG = (False, True, False, False, False, False)
STAGE_MAX_WAIT = {WIPE_STAGE: PUTDOWN_MAX_WAIT}   # main stages with their own MAX_WAIT
# Chamber cavity half sizes (ChamberServiceTask.CHAMBER_INNER_HALF_X/Y), relative to the old part's
# resting position: the part has left the chamber when its centre is outside them.
CHAMBER_INNER_HALF_XY = (0.344, 0.347)
LABEL_VERSION = "3"   # labels are made at merge time; VERSION below is for the per-case files
CAMERAS = {  # LeRobot video key -> (HDF5 obs key, GR00T video key)
    "observation.images.first_person_camera_rgb": ("obs/first_person_camera_rgb", "head"),
    "observation.images.left_hand_camera_rgb": ("obs/left_hand_camera_rgb", "left_wrist"),
    "observation.images.right_hand_camera_rgb": ("obs/right_hand_camera_rgb", "right_wrist"),
}
N_JOINTS = 77
# joint_pos indices, measured in the sim. Arms: one arm moved at a time; joints 1-4 also matched to
# the default pose by name. Grippers: one closed at a time; left moves 65, 66, 67, 74 (to +1.703)
# and 68, 73, right 69, 70, 71, 76 and 72, 75.
LEFT_ARM_JOINTS = [50, 53, 55, 57, 59, 61, 63]    # left_arm_joint1..7
RIGHT_ARM_JOINTS = [51, 54, 56, 58, 60, 62, 64]   # right_arm_joint1..7
GRIPPER_JOINTS = {"left": 65, "right": 69}
STATE_GROUPS = {"left_arm_q": (0, 7), "right_arm_q": (7, 14), "gripper": (14, 16),
                "left_eef_world": (16, 25), "right_eef_world": (25, 34),
                "left_eef_base": (34, 43), "right_eef_base": (43, 52)}
STATE_DIM = 52
STATE_DIM_RECORDED = 34   # groups up to right_eef_world: what per-case files written before the
                          # *_eef_base groups hold; the merge adds those groups from the arm joints
# Forward kinematics for the *_eef_base groups: the arm_link7 pose in the robot root frame, from the
# chains of GalbotCalibration (src/astra/perception/galbot.py, ported to numpy here) with the torso
# (leg_joint1..5) at its default pose, as in the env, where the torso is not commanded.
CALIBRATION_JSON = Path(__file__).resolve().parents[1] / "src" / "astra" / "perception" / "galbot_calibration.json"
# JOINT_DEFAULT_POS of robofinals/distributed/chamber_schema.py at the leg joints' joint_pos indices
TORSO_DEFAULTS = {0: 0.9300000071525574, 5: 2.5, 46: 1.559999942779541, 47: 0.0, 48: 0.0}


def load_fk_chains(path: Path = CALIBRATION_JSON) -> dict:
    """{"left"|"right": [[joint_pos index, [x, y, z], [qx, qy, qz, qw]], ...]}, base -> arm_link7,
    from the chains left_wrist / right_wrist of the calibration file."""
    data = json.loads(Path(path).read_text())
    return {side: [list(data["joints"][j]) for j in data["chains"][f"{side}_wrist"]] for side in ("left", "right")}


FK_CHAINS = load_fk_chains() if CALIBRATION_JSON.is_file() else None   # the codec holds a copy
ACTION_GROUPS = {"left_eef": (0, 9), "right_eef": (9, 18), "gripper": (18, 20), "base_vel": (20, 23)}
ACTION_DIM = 23
# The env's own mapping between the four wheel values and the base velocity [vx, vy, wz].
WHEELS_FROM_BASE_VEL = [[1, -1, -1], [1, 1, 1], [1, 1, -1], [1, -1, 1]]
BASE_VEL_FROM_WHEELS = [[0.25, 0.25, 0.25, 0.25], [-0.25, 0.25, 0.25, -0.25], [-0.25, 0.25, -0.25, 0.25]]
RAW_GRIPPER_COLS = {"left": 14, "right": 15}   # in the recorded 20-value action
ACTION_QUAT_ORDER = "xyzw"   # galbot.py preprocess_device_action: arm_action[3:7] is quat_xyzw
STATE_QUAT_ORDER = "xyzw"    # FrameTransformer target_quat_w in the pinned Isaac Lab
STATE_TOL = 1e-4


# =========================================================================== math
def quat_to_mat(q: np.ndarray, order: str) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if order == "xyzw":
        x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    else:
        w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    n = np.where(n < 1e-12, 1.0, n)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def mat_to_rot6d(R: np.ndarray) -> np.ndarray:
    """GR00T convention (pose.py _matrix_to_rot6d): first two rows, flattened."""
    return R[..., :2, :].reshape(*R.shape[:-2], 6)


def pose_to_xyz_rot6d(pos: np.ndarray, quat: np.ndarray, order: str) -> np.ndarray:
    return np.concatenate([pos, mat_to_rot6d(quat_to_mat(quat, order))], axis=-1)


def rot6d_to_mat(r6: np.ndarray) -> np.ndarray:
    r6 = np.asarray(r6, dtype=np.float64).reshape(-1, 2, 3)
    a = r6[:, 0] / np.linalg.norm(r6[:, 0], axis=-1, keepdims=True)
    b = r6[:, 1] - (a * r6[:, 1]).sum(-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], axis=1)


def mat_to_quat(R: np.ndarray, order: str) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    q = np.empty((len(R), 4))  # w, x, y, z
    for i, (m, t) in enumerate(zip(R, tr)):
        if t > 0:
            s = np.sqrt(t + 1.0) * 2
            q[i] = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            q[i] = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            q[i] = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            q[i] = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return q[:, [1, 2, 3, 0]] if order == "xyzw" else q


def eef_base_from_arm_q(arm_q) -> np.ndarray:
    """(T, 14) absolute arm joints (left_arm_joint1..7, right_arm_joint1..7, as state 0:14) -> (T, 18):
    the left and right arm_link7 pose in the robot root frame, each xyz + rot6d (the action layout).
    Forward kinematics along FK_CHAINS (GalbotCalibration: every joint turns about its local z), with
    the torso joints at TORSO_DEFAULTS."""
    if FK_CHAINS is None:
        raise RuntimeError(f"no arm kinematics: {CALIBRATION_JSON} not found")
    q = np.asarray(arm_q, dtype=np.float64).reshape(-1, 14)
    col = {j: i for i, j in enumerate(LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS)}
    out = []
    for side in ("left", "right"):
        T = np.tile(np.eye(4), (len(q), 1, 1))
        for index, trans, quat in FK_CHAINS[side]:
            P = np.eye(4)
            P[:3, :3] = quat_to_mat(np.asarray(quat, dtype=np.float64), "xyzw")
            P[:3, 3] = trans
            T = T @ P
            if index in TORSO_DEFAULTS:
                a = np.full(len(q), TORSO_DEFAULTS[index])
            elif index in col:
                a = q[:, col[index]]
            else:
                raise ValueError(f"FK chain joint at joint_pos[{index}] is neither a torso nor an arm joint")
            c, s = np.cos(a), np.sin(a)
            Rz = np.zeros((len(q), 3, 3))
            Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
            T[:, :3, :3] = T[:, :3, :3] @ Rz
        out.append(np.concatenate([T[:, :3, 3], mat_to_rot6d(T[:, :3, :3])], axis=1))
    return np.concatenate(out, axis=1)


def add_eef_base(state) -> np.ndarray:
    """(T, 34) or (T, 52) state rows -> (T, 52): the first 34 values, then left_eef_base and
    right_eef_base computed from the arm joints in state 0:14."""
    s = np.asarray(state, dtype=np.float32)
    s = s.reshape(-1, s.shape[-1])
    if s.shape[1] not in (STATE_DIM_RECORDED, STATE_DIM):
        raise ValueError(f"state rows have {s.shape[1]} values, expected {STATE_DIM_RECORDED} or {STATE_DIM}")
    s = s[:, :STATE_DIM_RECORDED]
    return np.concatenate([s, eef_base_from_arm_q(s[:, 0:14])], axis=1).astype(np.float32)


def build_state(eef_pos, eef_quat, joint_pos) -> np.ndarray:
    """Observations of T steps (or of one step) -> (T, 52) state rows, as stored in the dataset.
    joint_pos holds the 77 ABSOLUTE joint positions. The *_eef_base groups come from forward
    kinematics of the arm joints (add_eef_base), not from eef_pos / eef_quat."""
    pos = np.asarray(eef_pos, dtype=np.float64).reshape(-1, 2, 3)
    quat = np.asarray(eef_quat, dtype=np.float64).reshape(-1, 2, 4)
    q = np.asarray(joint_pos, dtype=np.float64).reshape(len(pos), -1)
    eef = [pose_to_xyz_rot6d(pos[:, i], quat[:, i], STATE_QUAT_ORDER) for i in range(2)]
    grip = q[:, [GRIPPER_JOINTS["left"], GRIPPER_JOINTS["right"]]]
    recorded = np.concatenate([q[:, LEFT_ARM_JOINTS], q[:, RIGHT_ARM_JOINTS], grip] + eef, axis=1).astype(np.float32)
    return add_eef_base(recorded)


def build_action(a: np.ndarray) -> np.ndarray:
    """Recorded env actions (T, 20) -> dataset actions (T, 23)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 20)
    left = pose_to_xyz_rot6d(a[:, 0:3], a[:, 3:7], ACTION_QUAT_ORDER)
    right = pose_to_xyz_rot6d(a[:, 7:10], a[:, 10:14], ACTION_QUAT_ORDER)
    grip = (a[:, 14:16] < 0).astype(np.float64)   # the env closes a gripper below zero
    base = a[:, 16:20] @ np.asarray(BASE_VEL_FROM_WHEELS).T
    return np.concatenate([left, right, grip, base], axis=1).astype(np.float32)


def action_to_env(action, wheels: bool = True) -> np.ndarray:
    """Model output -> env actions: [left xyz quat | right xyz quat | lgrip | rgrip | base].
    wheels=True gives the 20-value form (four wheel values, which the env applies as is; the form of
    the recordings). wheels=False gives the 19-value form ([vx, vy, wz], which the env smooths).
    `action` is a dict of groups (each (T, d)) or a (T, 23) array in dataset order."""
    if isinstance(action, dict):
        action = np.concatenate([np.asarray(action[k], dtype=np.float64).reshape(len(np.asarray(action[k])), -1)
                                 for k in ("left_eef", "right_eef", "gripper", "base_vel")], 1)
    a = np.asarray(action, dtype=np.float64).reshape(-1, 23)
    out = []
    for p in (0, 9):
        out += [a[:, p:p + 3], mat_to_quat(rot6d_to_mat(a[:, p + 3:p + 9]), ACTION_QUAT_ORDER)]
    grip = np.where(a[:, 18:20] > 0.5, -1.0, 1.0)   # 1 = closed in the dataset; the env closes below zero
    base = a[:, 20:23] @ np.asarray(WHEELS_FROM_BASE_VEL).T if wheels else a[:, 20:23]
    return np.concatenate(out + [grip, base], 1).astype(np.float32)


class StageTracker:
    """Which main stage (0..N_MAIN-1) the robot is in, one call per control step.

    update(flags, closed_prev): flags = the six stage flags read on the current state (a sequence
    of bools, or a dict in stage order); closed_prev = (left, right) True where the gripper command
    applied at the previous step was "close" (all False at the first step). Flags count from the
    first step they are on, so flags that turn off again do not matter.

    Stage k ends at the first of:
      * flag k coming on, for the stages marked in STAGE_END_AT_FLAG,
      * RELEASE_MARGIN steps after a gripper that was closed when flag k came on opens
        (RELEASE_MARGIN steps after flag k if no gripper was closed then),
      * flag k+1 coming on,
      * MAX_WAIT steps after flag k came on (STAGE_MAX_WAIT[k] for the stages listed there).
    After the last flag's stage comes "Done" (main stage N_FLAGS), which lasts to the end.
    A new tracker is needed for every episode.
    Feed it the flags of LabelFlags, not the task's own flags. WipeSteps turns the main stage into
    the instruction index.
    """

    def __init__(self, margin: int = RELEASE_MARGIN, max_wait: int = MAX_WAIT, end_at_flag=STAGE_END_AT_FLAG,
                 stage_max_wait=STAGE_MAX_WAIT):
        self.margin = int(margin)
        self.max_waits = [int(stage_max_wait.get(k, max_wait)) for k in range(N_FLAGS)]
        self.end_at_flag = tuple(bool(x) for x in end_at_flag)
        self.stage, self.t = 0, -1
        self.seen = np.zeros(N_FLAGS, dtype=bool)
        self.events = []   # (step, new stage, reason)
        self._reset()

    def _reset(self):
        self._flag_t, self._held, self._switch_at = None, None, None

    def update(self, flags, closed_prev) -> int:
        self.t += 1
        f = np.asarray(list(flags.values()) if isinstance(flags, dict) else flags, dtype=bool).ravel()
        if f.size != N_FLAGS:
            raise ValueError(f"expected {N_FLAGS} stage flags, got {f.size}")
        self.seen |= f
        c = np.asarray(closed_prev, dtype=bool).ravel()
        s = self.stage
        if s == N_MAIN - 1:
            return s
        if s < len(self.end_at_flag) and self.end_at_flag[s] and self.seen[s]:
            self.stage += 1
            self.events.append((self.t, self.stage, "flag"))
            self._reset()
            return self.stage
        if self._flag_t is None and self.seen[s]:
            self._flag_t, self._held = self.t, c.copy()
            if not c.any():
                self._switch_at, self._why = self.t + self.margin, "flag, no gripper closed"
        if self._flag_t is not None:
            if self._switch_at is None and (self._held & ~c).any():
                self._switch_at, self._why = self.t + self.margin, "release"
            reason = None
            if s + 1 < N_FLAGS and self.seen[s + 1]:
                reason = "next flag"
            elif self._switch_at is not None and self.t >= self._switch_at:
                reason = self._why
            elif self.t >= self._flag_t + self.max_waits[s]:
                reason = "timeout"
            if reason:
                self.stage += 1
                self.events.append((self.t, self.stage, reason))
                self._reset()
        return self.stage


class WipeSteps:
    """Main stage + scoring points -> instruction index (into STAGE_TASKS), one call per control step.

    update(main_stage, points): main_stage = StageTracker.update(...) of this step; points = the
    task's 13 scoring points on the current state (ChamberServiceTask._point_flags of the env, in
    POINT_NAMES order). Points count from the first step they are on.
    Outside the wipe stage (WIPE_STAGE) it returns the main stage's instruction. In it:
      * PICK_UP_SPONGE until the sponge point (SPONGE_POINT) is on,
      * then "Wipe <face>": the first face of face_order whose point is still off,
      * then PUT_SPONGE_DOWN once all five faces are on, until the main stage ends.
    face_order: the "Wipe <face>" indices (keys of WIPE_FACE_POINTS) in the order to wipe them.
    The training labels pass the order the demonstration wiped them in; the evaluation passes
    EVAL_FACE_ORDER (the default). A new instance is needed for every episode.
    """

    def __init__(self, face_order=EVAL_FACE_ORDER):
        self.face_order = tuple(int(k) for k in face_order)
        if sorted(self.face_order) != sorted(WIPE_FACE_POINTS):
            raise ValueError(f"face_order must hold each of {sorted(WIPE_FACE_POINTS)} once, got {self.face_order}")
        self.seen = np.zeros(N_POINTS, dtype=bool)

    def update(self, main_stage, points) -> int:
        p = np.asarray(list(points.values()) if isinstance(points, dict) else points, dtype=bool).ravel()
        if p.size != N_POINTS:
            raise ValueError(f"expected {N_POINTS} scoring points, got {p.size}")
        self.seen |= p
        m = int(main_stage)
        if m != WIPE_STAGE:
            return MAIN_STAGE.index(m)
        if not self.seen[SPONGE_POINT]:
            return PICK_UP_SPONGE
        for k in self.face_order:
            if not self.seen[WIPE_FACE_POINTS[k]]:
                return k
        return PUT_SPONGE_DOWN


class LabelFlags:
    """The task's six stage flags -> the six flags the stage labels use, one call per control step.

    __call__(task_flags, old_part_pos, old_part_ref): task_flags = get_success_stage_flags();
    old_part_pos = the old part's position (Chamber002) and old_part_ref = its resting position
    (ChamberServiceTask._old_part_ref), both (3,) in the same frame. Flag 2 becomes "stage 2 done and
    the old part has left the chamber" (its centre outside the cavity walls); the others are the
    task's own. Flags stay on once on. A new instance is needed for every episode.
    """

    def __init__(self):
        self._out = False

    def __call__(self, task_flags, old_part_pos, old_part_ref):
        f = np.asarray(list(task_flags.values()) if isinstance(task_flags, dict) else task_flags, dtype=bool).ravel().copy()
        d = np.abs(np.asarray(old_part_pos, dtype=np.float64)[:2] - np.asarray(old_part_ref, dtype=np.float64)[:2])
        self._out |= bool(f[1]) and bool(d[0] > CHAMBER_INNER_HALF_XY[0] or d[1] > CHAMBER_INNER_HALF_XY[1])
        f[1] = self._out
        return f


# =========================================================================== reading a case
def find_cases(root: Path, batches: list[str] | None) -> list[tuple[str, str, Path]]:
    """[(batch, case_id, path)] for archives (.tar/.tar.gz/.tgz) or folders named ChamberServiceTask_<id>."""
    out = []
    for b in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if batches and b.name not in batches:
            continue
        seen = set()
        for p in sorted(b.iterdir()):
            m = CASE_RE.search(p.name)
            if not m or m.group(0) in seen:
                continue
            if p.is_dir() or p.name.endswith((".tar", ".tar.gz", ".tgz")):
                seen.add(m.group(0))
                out.append((b.name, m.group(0), p))
    return out


def read_case(path: Path, tmp: Path) -> dict:
    """One streaming pass: HDF5 -> temp file, galbot.zip -> bytes, running_args.json -> dict."""
    out = {"hdf5": None, "zip": None, "args": None}

    def take(name, opener):
        base = name.rsplit("/", 1)[-1]
        if base.endswith((".hdf5", ".h5")) and out["hdf5"] is None:
            dest = tmp / base
            with opener() as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst, 16 * 2**20)
            out["hdf5"] = dest
        elif base.endswith(".zip") and out["zip"] is None:
            with opener() as src:
                out["zip"] = src.read()
        elif base == "running_args.json":
            with opener() as src:
                out["args"] = json.loads(src.read())

    if path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.is_file():
                if p.suffix in (".hdf5", ".h5"):   # no copy needed for folders
                    out["hdf5"] = out["hdf5"] or p
                else:
                    take(p.name, lambda p=p: open(p, "rb"))
    else:
        with tarfile.open(path, "r|*") as tf:
            for m in tf:
                if m.isfile():
                    take(m.name, lambda m=m: tf.extractfile(m))
    return out


def load_hdf5(path: Path) -> dict:
    """Low-dimensional arrays of the demo with actions (the cleaned files hold one)."""
    import h5py

    with h5py.File(path, "r") as f:
        data = f["data"]
        demos = [k for k in data if "actions" in data[k]]
        if not demos:
            raise ValueError("no demo with actions")
        name = max(demos, key=lambda k: data[k]["actions"].shape[0])
        g = data[name]
        need = {"actions": "actions", "eef_pos": "obs/eef_pos", "eef_quat": "obs/eef_quat",
                "joint_pos": "states/articulation/robot/joint_position",
                "joint_vel": "states/articulation/robot/joint_velocity"}
        out = {"demo": name, "n_demos": len(demos)}
        for k, key in need.items():
            if key not in g:
                raise KeyError(f"{name}: missing {key}")
            out[k] = g[key][()].astype(np.float64)
        out["cameras"] = {lk: hk for lk, (hk, _) in CAMERAS.items() if hk in g}
        out["env_args"] = data.attrs.get("env_args")
    T = len(out["actions"])
    for k in ("eef_pos", "eef_quat", "joint_pos", "joint_vel"):
        if len(out[k]) != T:
            raise ValueError(f"{k} has {len(out[k])} rows, actions {T}")
    if out["joint_pos"].shape[1] != N_JOINTS or out["actions"].shape[1] != 20:
        raise ValueError(f"unexpected layout: joints {out['joint_pos'].shape[1]}, action {out['actions'].shape[1]}")
    return out


# --------------------------------------------------------------------------- batch2 zip
def read_zip(data: bytes) -> dict:
    """LeRobot v3/v2.1 dataset in a zip: actions in row order and the mp4 members per camera."""
    import pyarrow.parquet as pq

    z = zipfile.ZipFile(io.BytesIO(data))
    names = z.namelist()
    info_name = next(n for n in names if n.endswith("meta/info.json"))
    root = info_name[: -len("meta/info.json")]
    parts = []
    for n in sorted(x for x in names if x.startswith(root + "data/") and x.endswith(".parquet")):
        t = pq.read_table(io.BytesIO(z.read(n)), columns=["episode_index", "frame_index", "action"])
        col = t.column("action").combine_chunks()
        act = col.flatten().to_numpy(zero_copy_only=False).reshape(len(col), -1)
        parts.append((t.column("episode_index").to_numpy(), t.column("frame_index").to_numpy(), act))
    ep = np.concatenate([p[0] for p in parts])
    fr = np.concatenate([p[1] for p in parts])
    act = np.concatenate([p[2] for p in parts]).astype(np.float64)
    order = np.lexsort((fr, ep))          # rows in (episode, frame) order = video order
    videos = defaultdict(list)
    for n in sorted(names):
        if n.endswith(".mp4") and "videos/" in n:
            videos[n.split("videos/", 1)[1].split("/", 1)[0]].append(n)
    return {"zip": z, "actions": act[order], "episodes": int(len(np.unique(ep))), "videos": dict(videos)}


def align(lr: np.ndarray, h5: np.ndarray, tol: float = STATE_TOL) -> np.ndarray:
    """For each LeRobot row the HDF5 step with the same action (-1 if none); ties resolved
    towards the previous match + 1, then a backward pass."""
    A, B = lr.astype(np.float64), h5.astype(np.float64)
    b2 = (B * B).sum(1)
    match = np.full(len(A), -1, dtype=np.int64)
    ambiguous: dict[int, set] = {}
    prev = -1
    for i0 in range(0, len(A), 512):
        a = A[i0:i0 + 512]
        d2 = np.maximum((a * a).sum(1)[:, None] + b2[None, :] - 2.0 * a @ B.T, 0.0)
        for k, row in enumerate(d2):
            cands = np.flatnonzero(row <= tol * tol)
            if cands.size:
                j = int(cands[np.argmin(np.abs(cands - (prev + 1)))])
                match[i0 + k], prev = j, j
                if cands.size > 1:
                    ambiguous[i0 + k] = set(cands.tolist())
    for i in range(len(A) - 2, -1, -1):
        if i in ambiguous and match[i + 1] >= 0 and (match[i + 1] - 1) in ambiguous[i]:
            match[i] = match[i + 1] - 1
    return match


# =========================================================================== video
class Encoder:
    def __init__(self, path: Path, width: int, height: int, crf: int, preset: str, gop: int):
        import av

        self.c = av.open(str(path), "w")
        codec = "libx264" if "libx264" in av.codecs_available else "h264"
        self.s = self.c.add_stream(codec, rate=FPS)
        self.s.width, self.s.height, self.s.pix_fmt = width, height, "yuv420p"
        self.s.codec_context.gop_size = gop
        self.s.options = {"crf": str(crf), "preset": preset}
        self.n = 0

    def add(self, rgb: np.ndarray) -> None:
        import av

        f = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
        for p in self.s.encode(f):
            self.c.mux(p)
        self.n += 1

    def close(self) -> int:
        for p in self.s.encode():
            self.c.mux(p)
        self.c.close()
        return self.n


class FrameStats:
    """Cheap per-frame features: blank frames, repeats of the previous frame, motion signal."""

    def __init__(self):
        self.prev = None
        self.motion, self.black, self.repeat = [], 0, 0

    def add(self, rgb: np.ndarray) -> None:
        k = max(1, min(rgb.shape[0], rgb.shape[1]) // 32)
        th = rgb[::k, ::k].astype(np.float32).mean(-1)
        if th.mean() < 3:
            self.black += 1
        if self.prev is not None:
            d = float(np.abs(th - self.prev).mean())
            self.motion.append(d)
            self.repeat += d < 0.25
        else:
            self.motion.append(np.nan)
        self.prev = th

    def summary(self, n: int) -> dict:
        return {"frames": n, "black": self.black, "repeated": self.repeat}


def encode_from_hdf5(path: Path, cam_key: str, out: Path, opts) -> tuple[int, dict, np.ndarray]:
    """Encode every frame of one camera of the demo, in step order."""
    import h5py

    st = FrameStats()
    with h5py.File(path, "r") as f:
        g = f["data"]
        demo = max((k for k in g if "actions" in g[k]), key=lambda k: g[k]["actions"].shape[0])
        ds = g[demo][cam_key]
        _, h, w, _ = ds.shape
        enc = Encoder(out, w, h, opts.crf, opts.preset, opts.gop)
        for b0 in range(0, len(ds), 128):
            for fr in ds[b0:b0 + 128]:
                enc.add(fr)
                st.add(fr)
        n = enc.close()
    return n, st.summary(n), np.array(st.motion)


def encode_from_zip(z: zipfile.ZipFile, members: list[str], rows: np.ndarray, out: Path, tmp: Path, opts
                    ) -> tuple[int, int, dict, np.ndarray]:
    """Decode the zip video and keep frames at `rows` (sorted). Returns (kept, total decoded, stats, motion)."""
    import av

    st = FrameStats()
    enc, total = None, 0
    want = set(rows.tolist())
    for m in members:
        src = tmp / Path(m).name
        src.write_bytes(z.read(m))
        try:
            with av.open(str(src)) as c:
                vs = c.streams.video[0]
                vs.thread_type = "AUTO"
                for fr in c.decode(vs):
                    if total in want:
                        rgb = fr.to_ndarray(format="rgb24")
                        if enc is None:
                            enc = Encoder(out, rgb.shape[1], rgb.shape[0], opts.crf, opts.preset, opts.gop)
                        enc.add(rgb)
                        st.add(rgb)
                    total += 1
        finally:
            src.unlink(missing_ok=True)
    n = enc.close() if enc else 0
    return n, total, st.summary(n), np.array(st.motion)


# =========================================================================== checks
def gripper_check(joint_pos: np.ndarray, raw_actions: np.ndarray, max_lag: int = 20) -> dict:
    """Per side: how often the gripper command toggles, and how well the joint in GRIPPER_JOINTS
    follows it (best |correlation| over a delay of 0..max_lag steps). A low value where the gripper
    does toggle means the joint order of this recording differs from the one the indices were
    measured on."""
    out = {}
    for side, col in RAW_GRIPPER_COLS.items():
        closed = (raw_actions[:, col] < 0).astype(np.float64)
        toggles = int(np.abs(np.diff(closed)).sum())
        q = joint_pos[:, GRIPPER_JOINTS[side]]
        corr = 0.0
        if toggles and q.std() > 1e-9:
            corr = max(abs(float(np.corrcoef(closed[: len(closed) - lag], q[lag:])[0, 1])) for lag in range(max_lag + 1))
        out[side] = {"toggles": toggles, "corr": corr}
    return out


def backward_steps(steps) -> str | None:
    """Why a case's frame -> HDF5 step match is unusable, or None. The steps must never go back: a jump
    back means a stray galbot.zip row (e.g. the end of the episode) was matched before the real start,
    so those frames carry the wrong state, action and stage flags."""
    steps = np.asarray(steps)
    back = np.flatnonzero(np.diff(steps) < 0)
    if not back.size:
        return None
    i = int(back[0])
    return (f"video rows go backward in HDF5 steps ({back.size}x; first at frame {i + 1}: "
            f"step {int(steps[i])} -> {int(steps[i + 1])})")


def find_flags(flags_dir: Path, batch: str, cid: str) -> Path | None:
    for p in (flags_dir / batch / f"{cid}.npz", flags_dir / f"{cid}.npz"):
        if p.is_file():
            return p
    return None


def label_case(r: dict, flags_dir: Path, opts) -> dict:
    """Stage of every frame of one converted case, from its replay flags. Returns a record with
    status "ok" and `stage` (n,) or status "failed" and `error`."""
    import pyarrow.parquet as pq

    case_dir = Path(r["_dir"])
    out = {"label_version": LABEL_VERSION, "status": "failed", "margin": opts.release_margin,
           "max_wait": opts.max_wait, "putdown_max_wait": opts.putdown_max_wait}
    try:
        p = find_flags(flags_dir, r["batch"], r["case"])
        if p is None:
            raise LookupError(f"no stage flags file in {flags_dir}")
        out["flags_file"] = str(p)
        z = np.load(p)
        T = int(r["hdf5_steps"])
        flags = np.asarray(z["flags"]).astype(bool)
        if flags.ndim != 2 or flags.shape[1] != N_FLAGS:
            raise ValueError(f"flags have shape {flags.shape}, expected (T, {N_FLAGS})")
        if len(flags) == T + 1:
            flags = flags[:T]
        if len(flags) != T:
            raise ValueError(f"{len(flags)} flag rows for {T} HDF5 steps")
        seen = np.maximum.accumulate(flags, axis=0)
        first = [int(np.argmax(seen[:, k])) if seen[-1, k] else None for k in range(N_FLAGS)]
        out["flag_steps"] = first
        missing = [k + 1 for k, s in enumerate(first) if s is None]
        if missing:
            raise ValueError(f"replay never reached stage flag(s) {missing}")
        if np.any(np.diff(first) < 0):
            raise ValueError(f"stage flags came on out of order (steps {first})")

        if "points" not in z.files:
            raise LookupError(f"{p.name} has no scoring points (compute_stage_flags.py writes them)")
        points = np.asarray(z["points"]).astype(bool)
        if points.ndim != 2 or points.shape[1] != N_POINTS:
            raise ValueError(f"points have shape {points.shape}, expected (T, {N_POINTS})")
        points = points[:T] if len(points) == T + 1 else points
        if len(points) != T:
            raise ValueError(f"{len(points)} point rows for {T} HDF5 steps")
        pseen = np.maximum.accumulate(points, axis=0)
        face_step = {k: int(np.argmax(pseen[:, pt])) for k, pt in WIPE_FACE_POINTS.items() if pseen[-1, pt]}
        if len(face_step) != len(WIPE_FACE_POINTS):
            raise ValueError("not every wipe face is done: "
                             f"{[STAGE_TASKS[k] for k in WIPE_FACE_POINTS if k not in face_step]} missing")
        face_order = sorted(face_step, key=lambda k: (face_step[k], k))   # the order this demo wiped them in
        out["wipe_order"] = [STAGE_TASKS[k] for k in face_order]

        steps = np.load(case_dir / "source_steps.npy")
        t = pq.read_table(case_dir / "data.parquet", columns=["observation.state", "action"])
        cols = {}
        for name in ("observation.state", "action"):
            col = t.column(name).combine_chunks()
            cols[name] = col.flatten().to_numpy(zero_copy_only=False).reshape(len(col), -1)
        state, action = cols["observation.state"], cols["action"]
        if len(steps) != len(state):
            raise ValueError(f"source_steps has {len(steps)} rows, data.parquet {len(state)}")

        out["max_drift"] = None
        if "joint_pos" in z.files:
            jp = np.asarray(z["joint_pos"], dtype=np.float64)
            jp = jp[:T] if len(jp) == T + 1 else jp
            if jp.shape != (T, N_JOINTS):
                raise ValueError(f"replayed joint_pos has shape {jp.shape}, expected ({T}, {N_JOINTS})")
            arms = jp[steps][:, LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS]
            drift = float(np.abs(arms - state[:, STATE_GROUPS["left_arm_q"][0]:STATE_GROUPS["right_arm_q"][1]]).max())
            out["max_drift"] = drift
            if drift > opts.max_drift:
                raise ValueError(f"replay drifted {drift:.3f} rad from the recording (limit {opts.max_drift})")

        closed = action[:, ACTION_GROUPS["gripper"][0]:ACTION_GROUPS["gripper"][1]] > 0.5
        closed_prev = np.vstack([np.zeros((1, 2), dtype=bool), closed[:-1]])
        tracker = StageTracker(opts.release_margin, opts.max_wait,
                               stage_max_wait={**STAGE_MAX_WAIT, WIPE_STAGE: opts.putdown_max_wait})
        wipe = WipeSteps(face_order)
        stage = np.array([wipe.update(tracker.update(f, c), pt)
                          for f, c, pt in zip(flags[steps], closed_prev, points[steps])], dtype=np.int64)
        out.update(status="ok", stage=stage, switches=[list(e) for e in tracker.events])
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def step_seconds(joint_pos: np.ndarray, joint_vel: np.ndarray) -> float | None:
    """Length of one recorded step, from the data itself: a joint moves by velocity x step."""
    dq = np.diff(joint_pos, axis=0)
    v = 0.5 * (joint_vel[1:] + joint_vel[:-1])
    moving = np.abs(v) > 0.2
    dt = dq[moving] / v[moving]
    dt = dt[(dt > 0.002) & (dt < 0.2)]
    return float(np.median(dt)) if dt.size > 500 else None


def sync_lag(motion: np.ndarray, signal: np.ndarray, max_lag: int = 15) -> tuple[int | None, float]:
    """Lag (frames) at which wrist-image motion best follows gripper joint motion. 0 = in sync."""
    n = min(len(motion), len(signal))
    m, s = motion[:n], signal[:n]
    best, best_c = None, -1.0
    for lag in range(-max_lag, max_lag + 1):
        a = m[max(0, lag): n + min(0, lag)]
        b = s[max(0, -lag): n - max(0, lag)]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 50 and a[ok].std() > 0 and b[ok].std() > 0:
            c = float(np.corrcoef(a[ok], b[ok])[0, 1])
            if c > best_c:
                best, best_c = lag, c
    return best, best_c


# =========================================================================== one case
def convert_case(batch: str, cid: str, path: str, work: str, opts_d: dict) -> dict:
    opts = argparse.Namespace(**opts_d)
    path, work = Path(path), Path(work)
    final = work / "cases" / batch / cid
    stage = work / "cases" / batch / f".{cid}.tmp"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"{cid}_", dir=opts.tmp or str(work / "tmp")))
    t0 = time.time()
    rec = {"batch": batch, "case": cid, "source": str(path), "source_size": _size(path), "status": "failed",
           "notes": [], "converter_version": VERSION}
    try:
        src = read_case(path, tmp)
        if src["hdf5"] is None:
            raise ValueError("no HDF5 in case")
        h = load_hdf5(src["hdf5"])
        rec["instance_id"] = (src["args"] or {}).get("instance_id")
        rec["hdf5_steps"] = T = len(h["actions"])
        rec["hdf5_demos_with_actions"] = h["n_demos"]

        if src["zip"] is not None and len(h["cameras"]) < len(CAMERAS):
            # batch2: video from the zip, rows matched to HDF5 steps by action
            zd = read_zip(src["zip"])
            match = align(zd["actions"], h["actions"])
            rows = np.flatnonzero(match >= 0)
            steps = match[rows]
            rec.update(video_source="galbot.zip", zip_rows=len(zd["actions"]), zip_episodes=zd["episodes"],
                       rows_dropped=int(len(zd["actions"]) - len(rows)))
            why = backward_steps(steps)
            if why:
                raise ValueError(why)
            if len(rows) < 0.9 * T:
                raise ValueError(f"only {len(rows)} of {T} HDF5 steps found in galbot.zip")
            if not np.array_equal(zd["actions"][rows].astype(np.float32), h["actions"][steps].astype(np.float32)):
                raise ValueError("matched zip actions differ from HDF5 actions")
            missing = set(CAMERAS) - set(zd["videos"])
            if missing:
                raise ValueError(f"galbot.zip lacks videos {sorted(missing)}")
        elif len(h["cameras"]) == len(CAMERAS):
            rows = steps = np.arange(T)
            zd = None
            rec["video_source"] = "hdf5"
        else:
            raise ValueError(f"no complete camera set: HDF5 has {sorted(h['cameras'])}, zip: {src['zip'] is not None}")

        dt = step_seconds(h["joint_pos"], h["joint_vel"])
        rec["step_seconds"] = dt
        if dt is not None and abs(dt * FPS - 1.0) > 0.15:
            raise ValueError(f"one HDF5 step lasts {dt * 1000:.1f} ms, but the dataset is written at {FPS} fps")

        state = build_state(h["eef_pos"][steps], h["eef_quat"][steps], h["joint_pos"][steps])
        action = build_action(h["actions"][steps])
        raw = h["actions"][steps]
        if not (np.isfinite(state).all() and np.isfinite(action).all()):
            raise ValueError("non-finite values in state or action")
        n = len(steps)
        rec.update(frames=n, hdf5_steps_used=n, first_step=int(steps[0]), last_step=int(steps[-1]))

        # videos
        rec["video"] = {}
        motions = {}
        (stage / "videos").mkdir()
        for lk, (hk, gk) in CAMERAS.items():
            out = stage / "videos" / f"{lk}.mp4"
            if zd is None:
                got, stats, motion = encode_from_hdf5(src["hdf5"], hk, out, opts)
            else:
                got, total, stats, motion = encode_from_zip(zd["zip"], zd["videos"][lk], rows, out, tmp, opts)
                if total != len(zd["actions"]):
                    raise ValueError(f"{lk}: {total} video frames but {len(zd['actions'])} zip rows")
            if got != n:
                raise ValueError(f"{lk}: wrote {got} frames, expected {n}")
            if stats["black"] > 0.05 * n or stats["repeated"] > 0.98 * n:
                raise ValueError(f"{lk}: bad video ({stats})")
            rec["video"][lk] = stats
            motions[gk] = motion

        # gripper joints and video sync
        rec["gripper"] = gripper_check(h["joint_pos"][steps], raw)
        rec["sync"] = {}
        for side, cam in (("left", "left_wrist"), ("right", "right_wrist")):
            if rec["gripper"][side]["toggles"]:
                q = h["joint_pos"][steps, GRIPPER_JOINTS[side]]
                lag, corr = sync_lag(motions[cam], np.concatenate([[np.nan], np.abs(np.diff(q))]))
                rec["sync"][side] = {"lag": lag, "corr": corr, "toggles": rec["gripper"][side]["toggles"]}

        # per-column stats for the report
        rec["col_stats"] = {
            "state_min": state.min(0).tolist(), "state_max": state.max(0).tolist(),
            "action_min": action.min(0).tolist(), "action_max": action.max(0).tolist(),
            "raw_gripper_closed_share": {s: float((raw[:, c] < 0).mean()) for s, c in RAW_GRIPPER_COLS.items()},
        }

        _write_case_parquet(stage / "data.parquet", state, action)
        np.save(stage / "source_steps.npy", steps.astype(np.int64))
        rec["status"] = "ok"
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc(limit=4)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rec["seconds"] = round(time.time() - t0, 1)
    (stage / "case.json").write_text(json.dumps(rec, indent=1))
    shutil.rmtree(final, ignore_errors=True)
    stage.rename(final)
    if rec["status"] != "ok":
        for p in ("data.parquet", "videos"):
            q = final / p
            shutil.rmtree(q, ignore_errors=True) if q.is_dir() else q.unlink(missing_ok=True)
    return {k: rec.get(k) for k in ("batch", "case", "status", "frames", "seconds", "error")}


def _size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size


def _write_case_parquet(path: Path, state: np.ndarray, action: np.ndarray) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    n = len(state)
    t = pa.table({
        "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(state.reshape(-1), pa.float32()), STATE_DIM),
        "action": pa.FixedSizeListArray.from_arrays(pa.array(action.reshape(-1), pa.float32()), ACTION_DIM),
        "timestamp": pa.array((np.arange(n) / FPS).astype(np.float32)),
        "frame_index": pa.array(np.arange(n, dtype=np.int64)),
    })
    pq.write_table(t, path)


# =========================================================================== merge
def merge(work: Path, out: Path, opts, exclude=frozenset(), only=None, role: str = "train") -> dict:
    """Build the dataset at `out` from the converted cases. exclude / only: (batch, case) pairs to leave
    out / to keep (the held-out episodes). role "train" also writes WORK_DIR/report.md."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    recs = []
    for cj in sorted((work / "cases").glob("*/*/case.json")):
        r = json.loads(cj.read_text())
        r["_dir"] = cj.parent
        recs.append(r)
    if opts.batches:
        recs = [r for r in recs if r["batch"] in opts.batches]
    recs = [r for r in recs if (r["batch"], r["case"]) not in exclude
            and (only is None or (r["batch"], r["case"]) in only)]
    ok = [r for r in recs if r["status"] == "ok"]
    ok.sort(key=lambda r: (r["batch"], r["case"]))
    # cases converted before this check existed: drop those whose frames go back in HDF5 steps
    rejected = []
    for r in ok:
        why = backward_steps(np.load(Path(r["_dir"]) / "source_steps.npy"))
        if why:
            rejected.append({"batch": r["batch"], "case": r["case"], "error": why})
    bad = {(e["batch"], e["case"]) for e in rejected}
    ok = [r for r in ok if (r["batch"], r["case"]) not in bad]
    if not ok:
        raise SystemExit("No converted cases to merge.")

    # stage labels: one per frame, from the replay flags; the record goes to stages.json per case
    flags_dir = (Path(opts.flags_dir) if opts.flags_dir else work / "flags").resolve()
    full_index = len(STAGE_TASKS)
    unlabeled = []
    for r in ok:
        lab = label_case(r, flags_dir, opts)
        rec = {k: v for k, v in lab.items() if k != "stage"}
        if lab["status"] == "ok":
            st = lab["stage"]
            rec["stage_starts"] = {STAGE_TASKS[k]: int(np.argmax(st == k)) for k in np.unique(st)}
        (Path(r["_dir"]) / "stages.json").write_text(json.dumps(rec, indent=1))
        if lab["status"] == "ok":
            r["_stage"] = lab["stage"]
        else:
            unlabeled.append({"batch": r["batch"], "case": r["case"], "error": lab["error"]})
            r["_stage"] = None if opts.unlabeled == "drop" else "full"
        r["_label"] = rec
    if opts.unlabeled == "drop":
        ok = [r for r in ok if r["_stage"] is not None]
        if not ok:
            raise SystemExit(f"No case has usable stage flags in {flags_dir} (first problem: {unlabeled[0]['error']}). "
                             "Log the flags first, or use --unlabeled full.")
    tasks = STAGE_TASKS + ([opts.task] if any(isinstance(r["_stage"], str) for r in ok) else [])

    # clear previous output (only what this script writes)
    for d in ("data", "videos"):
        shutil.rmtree(out / d, ignore_errors=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    for f in ("info.json", "episodes.jsonl", "episodes_stats.jsonl", "tasks.jsonl", "modality.json",
              "conversion.json", "stats.json", "relative_stats.json"):
        (out / "meta" / f).unlink(missing_ok=True)

    chunks = 1000
    episodes, mapping, ep_stats = [], [], []
    index = 0
    for ep, r in enumerate(ok):
        chunk = ep // chunks
        t = pq.read_table(r["_dir"] / "data.parquet")
        n = t.num_rows
        # 52 state values: the *_eef_base groups are (re)computed from the arm joints, so cases written
        # with 34 values need no new conversion
        col = t.column("observation.state").combine_chunks()
        state = add_eef_base(col.flatten().to_numpy(zero_copy_only=False).reshape(n, -1))
        t = t.set_column(t.column_names.index("observation.state"), "observation.state",
                         pa.FixedSizeListArray.from_arrays(pa.array(state.reshape(-1), pa.float32()), STATE_DIM))
        s_lo = state.min(0) if ep == 0 else np.minimum(s_lo, state.min(0))
        s_hi = state.max(0) if ep == 0 else np.maximum(s_hi, state.max(0))
        t = t.append_column("episode_index", pa.array(np.full(n, ep, np.int64)))
        t = t.append_column("index", pa.array(np.arange(index, index + n, dtype=np.int64)))
        stage = np.full(n, full_index, np.int64) if isinstance(r["_stage"], str) else r["_stage"]
        if len(stage) != n:
            raise SystemExit(f"{r['batch']}/{r['case']}: {len(stage)} stage labels for {n} frames")
        t = t.append_column("task_index", pa.array(stage))
        t = t.append_column("annotation.human.task_description", pa.array(stage))
        dp = out / f"data/chunk-{chunk:03d}/episode_{ep:06d}.parquet"
        dp.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, dp)
        for lk in CAMERAS:
            vp = out / f"videos/chunk-{chunk:03d}/{lk}/episode_{ep:06d}.mp4"
            vp.parent.mkdir(parents=True, exist_ok=True)
            src = r["_dir"] / "videos" / f"{lk}.mp4"
            try:
                os.link(src, vp)
            except OSError:
                shutil.copy2(src, vp)
        episodes.append({"episode_index": ep, "tasks": [tasks[k] for k in np.unique(stage)], "length": n})
        ep_stats.append({"episode_index": ep, "stats": {**table_stats(t), **case_video_stats(r["_dir"])}})
        print(f"\rmerge: episode {ep + 1}/{len(ok)}", end="", flush=True)
        mapping.append({"episode_index": ep, "batch": r["batch"], "case": r["case"], "frames": n,
                        "video_source": r["video_source"], "first_hdf5_step": r["first_step"],
                        "last_hdf5_step": r["last_step"], "hdf5_steps": r["hdf5_steps"],
                        "labels": "full task" if isinstance(r["_stage"], str) else "stages",
                        "stage_frames": np.bincount(stage, minlength=len(tasks)).tolist(),
                        "stage_starts": r["_label"].get("stage_starts"),
                        "switches": r["_label"].get("switches"), "wipe_order": r["_label"].get("wipe_order"),
                        "max_drift": r["_label"].get("max_drift")})
        index += n

    # gripper joints: how well the fixed joint indices follow the command, over the cases where it toggles
    grip = {}
    for i, side in enumerate(GRIPPER_JOINTS):
        corrs = [r["gripper"][side]["corr"] for r in ok if r["gripper"][side]["toggles"]]
        grip[side] = {"state_col": STATE_GROUPS["gripper"][0] + i, "cases_toggling": len(corrs),
                      "mean_corr": float(np.mean(corrs)) if corrs else None}

    state_groups = {k: {"start": a, "end": b} for k, (a, b) in STATE_GROUPS.items()}
    modality = {
        "state": state_groups,
        "action": {k: {"start": a, "end": b} for k, (a, b) in ACTION_GROUPS.items()},
        "video": {gk: {"original_key": lk} for lk, (_, gk) in CAMERAS.items()},
        "annotation": {"human.task_description": {}},
    }
    # video shapes from the first episode
    import av
    shapes = {}
    for lk in CAMERAS:
        with av.open(str(out / f"videos/chunk-000/{lk}/episode_000000.mp4")) as c:
            s = c.streams.video[0]
            shapes[lk] = (s.codec_context.height, s.codec_context.width)

    total = index
    info = {
        "codebase_version": "v2.1", "robot_type": "Galbot-Mobile",
        "total_episodes": len(ok), "total_frames": total, "total_tasks": len(tasks),
        "total_videos": len(ok) * len(CAMERAS), "total_chunks": (len(ok) - 1) // chunks + 1,
        "chunks_size": chunks, "fps": FPS, "splits": {"train": f"0:{len(ok)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [STATE_DIM], "names": state_names()},
            "action": {"dtype": "float32", "shape": [ACTION_DIM], "names": action_names()},
            **{lk: {"dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
                    "info": {"video.height": h, "video.width": w, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                             "video.is_depth_map": False, "video.fps": FPS, "video.channels": 3, "has_audio": False}}
               for lk, (h, w) in shapes.items()},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "annotation.human.task_description": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    meta = out / "meta"
    (meta / "info.json").write_text(json.dumps(info, indent=4))
    (meta / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    (meta / "episodes_stats.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ep_stats))
    print()
    (meta / "tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": s}) + "\n" for i, s in enumerate(tasks)))
    (meta / "modality.json").write_text(json.dumps(modality, indent=4))

    # constant columns over the whole dataset
    def span(key_min, key_max):
        lo = np.min([r["col_stats"][key_min] for r in ok], axis=0)
        hi = np.max([r["col_stats"][key_max] for r in ok], axis=0)
        return lo, hi
    a_lo, a_hi = span("action_min", "action_max")   # state: s_lo / s_hi from the merge loop (52 values)
    const_action = [action_names()[i] for i in np.flatnonzero(a_hi - a_lo < 1e-6)]
    const_state = int((s_hi - s_lo < 1e-6).sum())

    summary = {
        "converter_version": VERSION, "role": role,
        "held_out": sorted(f"{b}/{c}" for b, c in exclude) if role == "train" else None,
        "episodes": len(ok), "frames": total, "hours": round(total / FPS / 3600, 2),
        "per_batch": {b: {"episodes": c, "frames": int(sum(m["frames"] for m in mapping if m["batch"] == b))}
                      for b, c in Counter(m["batch"] for m in mapping).items()},
        "failed_cases": [{"batch": r["batch"], "case": r["case"], "error": r.get("error")} for r in recs if r["status"] != "ok"],
        "gripper_columns": grip, "constant_action_columns": const_action, "constant_state_columns": const_state,
        "state_groups": state_groups, "action_groups": modality["action"], "tasks": tasks,
        "stage_labels": {
            "label_version": LABEL_VERSION, "flags_dir": str(flags_dir), "release_margin": opts.release_margin,
            "max_wait": opts.max_wait, "putdown_max_wait": opts.putdown_max_wait, "max_drift": opts.max_drift,
            "unlabeled_policy": opts.unlabeled, "main_stage": list(MAIN_STAGE),
            "eval_face_order": [STAGE_TASKS[k] for k in EVAL_FACE_ORDER],
            "wipe_orders": [[list(o), c] for o, c in Counter(tuple(m["wipe_order"]) for m in mapping
                                                              if m["wipe_order"]).most_common()],
            "episodes_with_stages": sum(m["labels"] == "stages" for m in mapping),
            "episodes_full_task": sum(m["labels"] == "full task" for m in mapping),
            "frames_per_task": np.sum([np.pad(m["stage_frames"], (0, len(tasks) - len(m["stage_frames"])))
                                       for m in mapping], axis=0).astype(int).tolist(),
            "switch_reasons": dict(Counter(e[2] for m in mapping for e in (m["switches"] or []))),
            "unlabeled_cases": unlabeled,
        },
        "rejected_cases": rejected,
        "quaternion_orders": {"action": ACTION_QUAT_ORDER, "state_eef": STATE_QUAT_ORDER},
        "episodes_map": mapping,
    }
    (meta / "conversion.json").write_text(json.dumps(summary, indent=1))
    write_config(out)
    write_codec(out, modality, opts)
    if role == "train":
        write_report(work, summary, ok, recs)
    return summary


def choose_holdout(work: Path, opts) -> set:
    """(batch, case) pairs of the episodes kept out of training (opts.holdout of opts.holdout_batch).
    Chosen once and stored in WORK_DIR/holdout.json, so reruns (e.g. after more of the batch is
    downloaded) keep the same episodes; topped up in a fixed pseudo-random order (sha1 of the case
    name) while fewer are stored than asked for. Only converted cases are chosen."""
    if opts.holdout <= 0:
        return set()
    import hashlib

    path = work / "holdout.json"
    ok = [cj.parent.name for cj in sorted((work / "cases" / opts.holdout_batch).glob("*/case.json"))
          if json.loads(cj.read_text()).get("status") == "ok"]
    stored = json.loads(path.read_text()) if path.is_file() else {}
    kept = [c for c in stored.get("cases", []) if c in ok] if stored.get("batch") == opts.holdout_batch else []
    if len(kept) < opts.holdout:
        rest = sorted((c for c in ok if c not in kept), key=lambda c: hashlib.sha1(c.encode()).hexdigest())
        kept += rest[:opts.holdout - len(kept)]
    kept = kept[:opts.holdout]
    if kept:
        path.write_text(json.dumps({"batch": opts.holdout_batch, "cases": kept}, indent=1))
    return {(opts.holdout_batch, c) for c in kept}


# --------------------------------------------------------------------------- episodes_stats.jsonl
def _stats(x: np.ndarray, axis, keepdims: bool = False) -> dict:
    x = x.astype(np.float64)
    return {"min": x.min(axis=axis, keepdims=keepdims), "max": x.max(axis=axis, keepdims=keepdims),
            "mean": x.mean(axis=axis, keepdims=keepdims), "std": x.std(axis=axis, keepdims=keepdims)}


def table_stats(t) -> dict:
    """LeRobot v2.1 stats for every numeric column of one episode table (per dimension)."""
    import pyarrow as pa

    out = {}
    for name in t.column_names:
        col = t.column(name).combine_chunks()
        if pa.types.is_fixed_size_list(col.type):
            arr = col.flatten().to_numpy(zero_copy_only=False).reshape(len(col), col.type.list_size)
        else:
            arr = col.to_numpy(zero_copy_only=False).reshape(-1, 1)
        if not np.issubdtype(arr.dtype, np.number):
            continue
        s = _stats(arr, axis=0)
        out[name] = {k: v.tolist() for k, v in s.items()} | {"count": [int(len(arr))]}
    return out


def _video_channel_stats(path: Path, max_samples: int = 100) -> dict:
    """Per-RGB-channel stats in [0, 1], shape (3, 1, 1), on keyframes only (fast: no full decode).
    Frames are downscaled to ~150 px like LeRobot's own stats sampling."""
    import av

    frames = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.codec_context.skip_frame = "NONKEY"
        for fr in c.decode(s):
            frames.append(fr)
    if not frames:
        raise ValueError(f"no keyframes decoded from {path}")
    pick = np.linspace(0, len(frames) - 1, min(max_samples, len(frames))).round().astype(int)
    imgs = []
    for i in np.unique(pick):
        rgb = frames[i].to_ndarray(format="rgb24")
        k = max(1, min(rgb.shape[:2]) // 150)
        imgs.append(rgb[::k, ::k])
    x = np.stack(imgs).astype(np.float64).transpose(0, 3, 1, 2) / 255.0   # (N, 3, H, W)
    s = _stats(x, axis=(0, 2, 3), keepdims=True)
    return {k: v[0].tolist() for k, v in s.items()} | {"count": [int(len(imgs))]}


def case_video_stats(case_dir: Path) -> dict:
    """Camera stats of one converted case, cached in the case folder (rebuilt when a case is redone)."""
    cache = case_dir / "video_stats.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        if set(d) == set(CAMERAS):
            return d
    d = {lk: _video_channel_stats(case_dir / "videos" / f"{lk}.mp4") for lk in CAMERAS}
    cache.write_text(json.dumps(d))
    return d


def state_names() -> list[str]:
    n = [f"{side}_arm_q.{i}" for side in ("left", "right") for i in range(1, 8)] + ["gripper.left", "gripper.right"]
    for group in ("eef_world", "eef_base"):
        for side in ("left", "right"):
            n += [f"{side}_{group}.{a}" for a in ("x", "y", "z")] + [f"{side}_{group}.rot6d_{i}" for i in range(6)]
    return n


def action_names() -> list[str]:
    n = []
    for side in ("left", "right"):
        n += [f"{side}_eef.{a}" for a in ("x", "y", "z")] + [f"{side}_eef.rot6d_{i}" for i in range(6)]
    return n + ["gripper.left", "gripper.right", "base_vel.vx", "base_vel.vy", "base_vel.wz"]


def write_config(out: Path) -> None:
    (out / "galbot_config.py").write_text(f'''"""GR00T modality config for the converted ChamberServiceTask dataset (convert_dataset.py).

Pass it to fine-tuning with --modality-config-path. Keys match meta/modality.json.
left_eef_world / right_eef_world tell the model where the hands are in the room. Remove them from
STATE_KEYS (no need to convert again) to train a model that does not rely on a fixed scene.
Keep left_eef_base / right_eef_base: the arm actions are relative to them.
"""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (ActionConfig, ActionFormat, ActionRepresentation, ActionType,
                              ModalityConfig)

STATE_KEYS = {list(STATE_GROUPS)!r}
ACTION_KEYS = {list(ACTION_GROUPS)!r}
ACTION_HORIZON = 40  # GR00T N1.7 default action horizon

# Arm targets (xyz + rot6d of the arm_link7 target in the robot root frame) are learned RELATIVE to the
# current arm_link7 pose in the same frame and layout (state *_eef_base, forward kinematics of the arm
# joints); GR00T turns them back into absolute targets. Gripper and base velocity stay ABSOLUTE.
ACTION_CONFIGS = {{
    "left_eef": ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF,
                             format=ActionFormat.XYZ_ROT6D, state_key="left_eef_base"),
    "right_eef": ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF,
                              format=ActionFormat.XYZ_ROT6D, state_key="right_eef_base"),
    "gripper": ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF,
                            format=ActionFormat.DEFAULT),
    "base_vel": ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF,
                             format=ActionFormat.DEFAULT),
}}
galbot_config = {{
    "video": ModalityConfig(delta_indices=[0], modality_keys={[gk for _, gk in CAMERAS.values()]!r}),
    "state": ModalityConfig(delta_indices=[0], modality_keys=STATE_KEYS),
    "action": ModalityConfig(
        delta_indices=list(range(ACTION_HORIZON)),
        modality_keys=ACTION_KEYS,
        action_configs=[ACTION_CONFIGS[k] for k in ACTION_KEYS],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}}
register_modality_config(galbot_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
''')


def write_codec(out: Path, modality: dict, opts) -> None:
    """The codec is the source of the functions above, so the dataset and the evaluation share it."""
    shared = (quat_to_mat, mat_to_rot6d, pose_to_xyz_rot6d, rot6d_to_mat, mat_to_quat, eef_base_from_arm_q,
              add_eef_base, build_state, action_to_env,
              StageTracker, LabelFlags, WipeSteps)
    (out / "galbot_action_codec.py").write_text(f'''"""Map between the Galbot env and the converted dataset (written by convert_dataset.py).

At evaluation, per episode:
    tracker = StageTracker()                         # same rule and margins as the training labels
    label_flags = LabelFlags()
    wipe = WipeSteps()                               # faces in EVAL_FACE_ORDER
    closed_prev = np.zeros(2, dtype=bool)
    every control step:
        flags = label_flags(task.get_success_stage_flags(),             # both positions in world frame
                            task._asset_pos_w(env, "Chamber002")[0].cpu().numpy(),
                            task._old_part_ref[0].cpu().numpy())
        main_stage = tracker.update(flags, closed_prev)                 # 0..6 (6 = done)
        points = task._point_flags[0].cpu().numpy()                     # the 13 scoring points
        stage = wipe.update(main_stage, points)                         # index into STAGE_TASKS
        instruction = STAGE_TASKS[stage]             # language input of the model, exactly this string
        state  = build_state(eef_pos, eef_quat, joint_pos)[0]   # (52,); *_eef_base by FK of the arm joints
        groups = split_state(state)                  # per meta/modality.json
        ...model predicts action groups (or take the next action of the current chunk)...
        env_action = action_to_env(pred)             # (T, 20) -> task_env.step(env_action[t]);
                                                     # wheels=False for an env that takes 19 values
        closed_prev = env_action[t, 14:16] < 0       # the gripper command just applied
    When the stage changes, drop the rest of the current action chunk and ask the model again.

Inputs come from the policy observation (policy + embodiment_general_obs groups):
    eef_pos (2,3) and eef_quat (2,4) from ee_frame (world frame),
    joint_pos = ABSOLUTE joint positions (embodiment_general_obs "joint_pos", not joint_pos_rel).
"""
import numpy as np

STAGE_TASKS = {json.dumps(STAGE_TASKS, indent=4)}
RELEASE_MARGIN = {int(opts.release_margin)}   # as used for the training labels
MAX_WAIT = {int(opts.max_wait)}
PUTDOWN_MAX_WAIT = {int(opts.putdown_max_wait)}
STATE_DIM = {STATE_DIM}
STATE_DIM_RECORDED = {STATE_DIM_RECORDED}
CALIBRATION_JSON = "{CALIBRATION_JSON.name} (copied into FK_CHAINS)"
TORSO_DEFAULTS = {TORSO_DEFAULTS!r}   # leg joints held at the env's default pose
FK_CHAINS = {json.dumps(FK_CHAINS)}   # base -> arm_link7: [joint_pos index, xyz, quat xyzw] per joint
N_FLAGS = {N_FLAGS}
N_MAIN = {N_MAIN}
MAIN_STAGE = {MAIN_STAGE!r}   # STAGE_TASKS index -> main stage
WIPE_STAGE = {WIPE_STAGE}
PICK_UP_SPONGE, PUT_SPONGE_DOWN = {PICK_UP_SPONGE}, {PUT_SPONGE_DOWN}
N_POINTS = {N_POINTS}
SPONGE_POINT = {SPONGE_POINT}
WIPE_FACE_POINTS = {WIPE_FACE_POINTS!r}   # "Wipe <face>" index -> scoring point
EVAL_FACE_ORDER = {EVAL_FACE_ORDER!r}
STAGE_END_AT_FLAG = {STAGE_END_AT_FLAG!r}
STAGE_MAX_WAIT = {{WIPE_STAGE: PUTDOWN_MAX_WAIT}}
CHAMBER_INNER_HALF_XY = {CHAMBER_INNER_HALF_XY!r}
MODALITY = {json.dumps(modality)}
ACTION_QUAT_ORDER = "{ACTION_QUAT_ORDER}"   # quaternion order of the env's arm action
STATE_QUAT_ORDER = "{STATE_QUAT_ORDER}"     # order eef_quat is read in
LEFT_ARM_JOINTS = {LEFT_ARM_JOINTS}
RIGHT_ARM_JOINTS = {RIGHT_ARM_JOINTS}
GRIPPER_JOINTS = {GRIPPER_JOINTS}
WHEELS_FROM_BASE_VEL = {WHEELS_FROM_BASE_VEL}
BASE_VEL_FROM_WHEELS = {BASE_VEL_FROM_WHEELS}


{chr(10).join(inspect.getsource(f) + chr(10) for f in shared)}
def split_state(state):
    """State vector -> dict of groups, as in meta/modality.json."""
    return {{k: state[v["start"]:v["end"]] for k, v in MODALITY["state"].items()}}
''')


def write_report(work: Path, s: dict, ok: list, recs: list) -> None:
    L = ["# LeRobot v2.1 conversion report", "",
         f"Episodes: **{s['episodes']}**, frames {s['frames']} ({s['hours']} h at {FPS} fps)", ""]
    for b, v in sorted(s["per_batch"].items()):
        L.append(f"- {b}: {v['episodes']} episodes, {v['frames'] / FPS / 3600:.2f} h")
    if s["failed_cases"]:
        L += ["", f"## Failed cases ({len(s['failed_cases'])}) - not in the dataset"]
        L += [f"- {f['batch']}/{f['case']}: {f['error']}" for f in s["failed_cases"]]
    sl = s["stage_labels"]
    L += ["", "## Stage instructions",
          f"Flags from {sl['flags_dir']}; release margin {sl['release_margin']} steps, max wait {sl['max_wait']} steps "
          f"({sl['putdown_max_wait']} for the wipe stage), max replay drift {sl['max_drift']} rad.",
          f"- episodes with stage labels: {sl['episodes_with_stages']}",
          f"- episodes with the full-task instruction: {sl['episodes_full_task']}",
          f"- switch reasons: {sl['switch_reasons'] or 'none'}", "",
          "| task_index | instruction | frames | h |", "|---|---|---|---|"]
    L += [f"| {i} | {t} | {n} | {n / FPS / 3600:.2f} |" for i, (t, n) in enumerate(zip(s["tasks"], sl["frames_per_task"]))]
    orders = sl.get("wipe_orders") or []
    if orders:
        n = sum(c for _, c in orders)
        L += ["", f"### Wipe face orders ({len(orders)} different in {n} episodes; evaluation uses "
                  f"{' > '.join(sl['eval_face_order'])})"]
        L += [f"- {c} ({100 * c / n:.1f}%): {' > '.join(o)}" for o, c in orders[:10]]
    if sl["unlabeled_cases"]:
        what = "dropped" if sl["unlabeled_policy"] == "drop" else "kept with the full-task instruction"
        L += ["", f"### Cases without usable stage flags ({len(sl['unlabeled_cases'])}, {what})"]
        L += [f"- {u['batch']}/{u['case']}: {u['error']}" for u in sl["unlabeled_cases"]]
    if s.get("rejected_cases"):
        L += ["", f"### Cases rejected at merge ({len(s['rejected_cases'])}, dropped)"]
        L += [f"- {u['batch']}/{u['case']}: {u['error']}" for u in s["rejected_cases"]]
    L += ["", "## Gripper joints (state group gripper)"]
    for side, g in s["gripper_columns"].items():
        if not g["cases_toggling"]:
            L.append(f"- {side}: state column {g['state_col']}; the {side} gripper never closes in the data")
        else:
            L.append(f"- {side}: state column {g['state_col']}; follows the command with mean |corr| "
                     f"{g['mean_corr']:.2f} in the {g['cases_toggling']} episodes where it toggles"
                     f"{'' if g['mean_corr'] > 0.5 else '  <-- LOW: check GRIPPER_JOINTS against this recording'}")
    L += ["", "## Constant columns over the whole dataset",
          f"- action: {s['constant_action_columns'] or 'none'}",
          f"- state: {s['constant_state_columns']} of {STATE_DIM}"]
    L += ["", "## Video sync (wrist image motion vs gripper joint motion; lag 0 = in sync)"]
    by = defaultdict(list)
    for r in ok:
        for side, v in r.get("sync", {}).items():
            if v["lag"] is not None:
                by[(r["batch"], r["video_source"])].append(v["lag"])
    for (b, vs), lags in sorted(by.items()):
        c = Counter(lags)
        L.append(f"- {b} ({vs}): {len(lags)} measurements, lags {dict(c.most_common(6))}")
    L += ["", "batch1/batch3 cameras come from the same HDF5 step as the state, so their lags show the",
          "physical delay between joint motion and image change. batch2 should show the same lags.", "",
          "## Per case", "", "| batch | case | frames | source | dropped zip rows | sec |", "|---|---|---|---|---|---|"]
    for r in recs:
        if r["status"] == "ok":
            L.append(f"| {r['batch']} | {r['case']} | {r['frames']} | {r['video_source']} | "
                     f"{r.get('rows_dropped', '')} | {r['seconds']} |")
        else:
            L.append(f"| {r['batch']} | {r['case']} | FAILED | {r.get('error', '')[:60]} | | {r['seconds']} |")
    (work / "report.md").write_text("\n".join(L) + "\n")


VERSION = "3"   # bump when the written values change: cases of an older version are converted again


# =========================================================================== main
def _test_stages() -> None:
    """StageTracker rules on a hand-made episode, and label_case on files written to a temp dir."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    T = 120
    on_from = [10, 40, 45, 60, 70, 110]
    flags = np.stack([np.arange(T) >= s for s in on_from], axis=1)
    closed_prev = np.zeros((T, 2), dtype=bool)
    closed_prev[5:21, 0] = True     # left holds through flag 1, opens at 21 -> switch at 26
    closed_prev[30:51, 1] = True    # right holds; flag 3 at 45 comes first -> switch at 45
    closed_prev[66:, 0] = True      # left never opens after flag 5 -> timeout at 70 + 30
    tr = StageTracker(margin=5, max_wait=30, end_at_flag=(False,) * 5)   # the release rule for every stage
    got = np.array([tr.update(f, c) for f, c in zip(flags, closed_prev)])
    want = np.repeat(np.arange(6), [26, 19, 11, 9, 35, 20])
    assert np.array_equal(got, want), f"stage tracker: {np.flatnonzero(got != want)[:5]}"
    assert [e[2] for e in tr.events] == ["release", "next flag", "release", "flag, no gripper closed", "timeout"]
    lf = LabelFlags()   # flag 2 only once the task's flag 2 is on AND the part is outside the cavity
    ref = np.array([0.0, 0.0, 1.0])
    assert not lf([1, 0, 0, 0, 0, 0], [0.5, 0.0, 1.0], ref)[1]          # outside, but task flag 2 off
    assert not lf([1, 1, 0, 0, 0, 0], [0.2, 0.2, 1.1], ref)[1]          # lifted, still in the cavity
    assert lf([1, 1, 0, 0, 0, 0], [0.36, 0.0, 1.1], ref)[1]             # left through the x wall
    assert lf([1, 1, 1, 0, 0, 0], [0.0, 0.0, 1.0], ref)[1]              # stays on
    tr2 = StageTracker(margin=5, max_wait=30, end_at_flag=(False,) * 5)
    assert tr2.update({f"{k}. stage": bool(v) for k, v in enumerate(flags[0])}, [False, False]) == 0   # dict input
    tr3 = StageTracker(margin=5, max_wait=30, end_at_flag=(False,) * 5, stage_max_wait={4: 35})
    got = np.array([tr3.update(f, c) for f, c in zip(flags, closed_prev)])   # stage 4 times out 5 steps later
    assert np.array_equal(got, np.repeat(np.arange(6), [26, 19, 11, 9, 40, 15])), "per-stage max wait"
    cp4 = closed_prev.copy()
    cp4[112:, 0] = False            # left opens after the last flag (110) -> "Done" from 117
    tr4 = StageTracker(margin=5, max_wait=30, end_at_flag=(False,) * 6)
    got = np.array([tr4.update(f, c) for f, c in zip(flags, cp4)])
    assert np.array_equal(got, np.repeat(np.arange(7), [26, 19, 11, 9, 35, 17, 3])), "done stage"
    assert tr4.events[-1] == (117, 6, "release")

    # WipeSteps: the instruction inside the wipe stage, with the evaluation's face order
    assert [STAGE_TASKS[k] for k in EVAL_FACE_ORDER] == ["Wipe right wall", "Wipe floor", "Wipe left wall",
                                                         "Wipe far wall", "Wipe near wall"]
    assert all(MAIN_STAGE[k] == WIPE_STAGE for k in (PICK_UP_SPONGE, PUT_SPONGE_DOWN, *WIPE_FACE_POINTS))
    assert len(MAIN_STAGE) == len(STAGE_TASKS) and sorted(set(MAIN_STAGE)) == list(range(N_MAIN))
    assert STAGE_TASKS[MAIN_STAGE.index(N_MAIN - 1)] == "Done" and len(STAGE_END_AT_FLAG) == N_FLAGS
    ws = WipeSteps()
    pts = np.zeros(N_POINTS, dtype=bool)
    seq = [ws.update(2, pts), ws.update(3, pts)]                 # pack, then the wipe stage starts
    pts[SPONGE_POINT] = True
    seq.append(ws.update(3, pts))                                # sponge up -> first face of the order
    for k in (5, 4, 6, 8, 7):                                    # left is done before floor, out of order
        pts[WIPE_FACE_POINTS[k]] = True
        seq.append(ws.update(3, {i: bool(v) for i, v in enumerate(pts)}))   # dict input
    seq.append(ws.update(4, np.zeros(N_POINTS)))                 # points stay on once on
    seq.append(ws.update(5, pts))
    seq.append(ws.update(6, pts))
    assert seq == [2, 3, 5, 6, 6, 8, 7, 9, 10, 11, 12], f"wipe steps (evaluation order): {seq}"
    try:
        WipeSteps((4, 5, 6, 7))
        raise AssertionError("an incomplete face order was accepted")
    except ValueError:
        pass

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        case = d / "cases" / "b" / "C"
        case.mkdir(parents=True)
        steps = np.arange(T)
        joints = np.zeros((T, N_JOINTS))
        state = build_state(np.zeros((T, 2, 3)), np.tile([0.0, 0, 0, 1], (T, 2, 1)), joints)
        action = np.zeros((T, ACTION_DIM), dtype=np.float32)
        action[:, 18:20] = np.vstack([closed_prev[1:], closed_prev[-1:]])   # command at t = closed_prev at t + 1
        _write_case_parquet(case / "data.parquet", state, action)
        np.save(case / "source_steps.npy", steps)
        r = {"_dir": case, "batch": "b", "case": "C", "hdf5_steps": T}
        opts = argparse.Namespace(release_margin=5, max_wait=30, putdown_max_wait=30, max_drift=0.05)
        # scoring points: the demo wipes left (52), floor (54), far (58), right (59), near (60); the sponge
        # comes up at 57. Main stage 3 runs over steps 56..64, so its frames are labelled
        # 56 pick up, 57 far, 58 right, 59 near, 60..64 put down.
        points = np.zeros((T, N_POINTS), dtype=bool)
        for pt, s in ((SPONGE_POINT, 57), (WIPE_FACE_POINTS[4], 52), (WIPE_FACE_POINTS[6], 54),
                      (WIPE_FACE_POINTS[8], 58), (WIPE_FACE_POINTS[5], 59), (WIPE_FACE_POINTS[7], 60)):
            points[s:, pt] = True
        (d / "flags").mkdir()
        np.savez(d / "flags" / "C.npz", flags=np.vstack([flags, flags[-1:]]), points=np.vstack([points, points[-1:]]),
                 joint_pos=joints)   # T + 1 rows
        lab = label_case(r, d / "flags", opts)
        # default rule: stage 2 ends at its flag (step 40) instead of at flag 3 (step 45)
        want_default = np.concatenate([np.repeat([0, 1, 2], [26, 14, 16]), [3, 8, 5, 7], np.full(5, 9),
                                       np.repeat([10, 11], [35, 20])])
        assert lab["status"] == "ok" and np.array_equal(lab["stage"], want_default), lab.get("error") or lab["stage"][50:70]
        assert [e[2] for e in lab["switches"]][:2] == ["release", "flag"]
        assert lab["flag_steps"] == on_from and lab["max_drift"] == 0.0
        assert lab["wipe_order"] == ["Wipe left wall", "Wipe floor", "Wipe far wall", "Wipe right wall", "Wipe near wall"]
        bad = joints.copy()
        bad[:, LEFT_ARM_JOINTS[0]] = 0.2
        np.savez(d / "flags" / "C.npz", flags=flags, points=points, joint_pos=bad)
        assert "drifted" in label_case(r, d / "flags", opts)["error"]
        np.savez(d / "flags" / "C.npz", flags=flags[:, [0, 2, 1, 3, 4, 5]], points=points)
        assert "out of order" in label_case(r, d / "flags", opts)["error"]
        f5 = flags.copy()
        f5[:, 4] = False
        np.savez(d / "flags" / "C.npz", flags=f5, points=points)
        assert "never reached stage flag(s) [5]" in label_case(r, d / "flags", opts)["error"]
        np.savez(d / "flags" / "C.npz", flags=flags)
        assert "no scoring points" in label_case(r, d / "flags", opts)["error"]
        p4 = points.copy()
        p4[:, WIPE_FACE_POINTS[7]] = False
        np.savez(d / "flags" / "C.npz", flags=flags, points=p4)
        assert "['Wipe near wall'] missing" in label_case(r, d / "flags", opts)["error"]
        assert "no stage flags file" in label_case({**r, "case": "D"}, d / "flags", opts)["error"]


def _test_eef_base(rng) -> None:
    """The *_eef_base groups: real rotations, the merge path = build_state, and the same poses as
    GalbotCalibration.arm_poses (when src/astra/perception/galbot.py can be imported here)."""
    assert FK_CHAINS is not None, f"{CALIBRATION_JSON} not found"
    for side, arm in (("left", LEFT_ARM_JOINTS), ("right", RIGHT_ARM_JOINTS)):
        idx = [j[0] for j in FK_CHAINS[side]]
        assert idx == sorted(TORSO_DEFAULTS) + arm, f"{side} chain joints {idx}: not the torso, then the arm joints in order"
    n = 50
    joints = np.zeros((n, N_JOINTS))
    for i, v in TORSO_DEFAULTS.items():
        joints[:, i] = v
    joints[:, LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS] = rng.uniform(-2.0, 2.0, size=(n, 14))
    state = build_state(rng.normal(size=(n, 2, 3)), rng.normal(size=(n, 2, 4)), joints)
    assert state.shape == (n, STATE_DIM)
    for g in ("left_eef_base", "right_eef_base"):
        a, b = STATE_GROUPS[g]
        R = rot6d_to_mat(state[:, a + 3:b])
        assert np.allclose(R[:, :2], state[:, a + 3:b].reshape(n, 2, 3), atol=1e-5), f"{g}: rot6d rows not orthonormal"
    assert np.array_equal(add_eef_base(state[:, :STATE_DIM_RECORDED]), state), "merge path differs from build_state"
    assert np.array_equal(add_eef_base(state), state)
    moved = joints.copy()
    moved[:, LEFT_ARM_JOINTS[3]] += 0.5
    s2 = build_state(np.zeros((n, 2, 3)), np.tile([0.0, 0, 0, 1], (n, 2, 1)), moved)
    L, Rr = STATE_GROUPS["left_eef_base"], STATE_GROUPS["right_eef_base"]
    assert not np.allclose(s2[:, L[0]:L[1]], state[:, L[0]:L[1]]) and np.allclose(s2[:, Rr[0]:Rr[1]], state[:, Rr[0]:Rr[1]]), \
        "a left arm joint must move only the left pose"
    try:   # the runtime's own FK; needs cv2, scipy and robofinals, so often not importable here
        root = Path(__file__).resolve().parents[1]
        sys.path[:0] = [str(root / "src"), str(root / "third_party" / "task_repo")]
        from astra.perception.galbot import GalbotCalibration
        from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS
    except Exception as exc:
        print(f"self-test: GalbotCalibration not importable here ({type(exc).__name__}: {exc}); "
              "FK not compared with it")
        return
    assert all(abs(JOINT_DEFAULT_POS[i] - v) < 1e-9 for i, v in TORSO_DEFAULTS.items()), "TORSO_DEFAULTS != JOINT_DEFAULT_POS"
    calib = GalbotCalibration(CALIBRATION_JSON)
    for k in range(n):
        q = np.asarray(JOINT_DEFAULT_POS, dtype=np.float64).copy()
        q[LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS] = state[k, 0:14]
        ref = calib.arm_poses(q)   # (2, 7): xyz + quat xyzw
        for i, g in enumerate(("left_eef_base", "right_eef_base")):
            a, b = STATE_GROUPS[g]
            assert np.allclose(state[k, a:a + 3], ref[i, :3], atol=1e-5), f"{g} position differs from GalbotCalibration"
            want = mat_to_rot6d(quat_to_mat(ref[i, 3:], "xyzw"))
            assert np.allclose(state[k, a + 3:b], want, atol=1e-5), f"{g} rotation differs from GalbotCalibration"
    print("self-test: *_eef_base matches GalbotCalibration.arm_poses")


def self_test() -> None:
    """Checks that need no data: the action round trip, the quaternion order and the row matching."""
    rng = np.random.default_rng(0)
    q = rng.normal(size=(200, 2, 4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    env = np.concatenate([rng.normal(size=(200, 3)), q[:, 0], rng.normal(size=(200, 3)), q[:, 1],
                          rng.choice([-1.0, 1.0], size=(200, 2)), rng.normal(size=(200, 4))], axis=1)
    env[:, 16:20] = rng.normal(size=(200, 3)) @ np.asarray(WHEELS_FROM_BASE_VEL).T   # wheels of a real base motion
    back = action_to_env(build_action(env))
    for a, b in ((0, 3), (7, 10), (14, 20)):
        assert np.allclose(back[:, a:b], env[:, a:b], atol=1e-5), "positions, grippers or wheels changed"
    for a in (3, 10):   # q and -q are the same rotation, so compare matrices
        assert np.allclose(quat_to_mat(back[:, a:a + 4], "xyzw"), quat_to_mat(env[:, a:a + 4], "xyzw"), atol=1e-5)
    assert np.allclose(np.asarray(BASE_VEL_FROM_WHEELS) @ np.asarray(WHEELS_FROM_BASE_VEL), np.eye(3))
    assert np.allclose(np.asarray(BASE_VEL_FROM_WHEELS) @ np.full(4, 0.4), [0.4, 0.0, 0.0]), "equal wheels drive straight"
    assert backward_steps(np.arange(10)) is None and backward_steps([0, 0, 1, 1, 2]) is None, "repeats are fine"
    why = backward_steps([9, 0, 1, 2, 3, 8])
    assert why and "frame 1: step 9 -> 0" in why, why
    assert action_to_env(build_action(env), wheels=False).shape == (200, 19)
    assert np.allclose(quat_to_mat(np.array([0.0, 0.0, 0.0, 1.0]), "xyzw"), np.eye(3))
    turn_z = quat_to_mat(np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)]), "xyzw")
    assert np.allclose(turn_z @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-9), "xyzw: 90 deg about z turns x into y"
    assert np.allclose(rot6d_to_mat(mat_to_rot6d(turn_z[None])), turn_z[None])
    h5 = rng.normal(size=(300, 20))
    lr = np.concatenate([rng.normal(size=(8, 20)), h5[:250]]).astype(np.float32)   # 8 extra rows, then the demo
    assert np.array_equal(align(lr, h5.astype(np.float32)), np.r_[np.full(8, -1), np.arange(250)])
    joints = rng.normal(size=(5, N_JOINTS))
    state = build_state(rng.normal(size=(5, 2, 3)), q[:5], joints)
    assert state.shape == (5, STATE_DIM) and build_action(env).shape == (200, ACTION_DIM)
    assert np.allclose(state[:, 14:16], joints[:, [65, 69]]) and np.allclose(state[:, 0:7], joints[:, LEFT_ARM_JOINTS])
    assert [b - a for a, b in STATE_GROUPS.values()] == [7, 7, 2, 9, 9, 9, 9]
    assert STATE_GROUPS["right_eef_world"][1] == STATE_DIM_RECORDED and STATE_GROUPS["right_eef_base"][1] == STATE_DIM
    assert len(state_names()) == STATE_DIM
    _test_eef_base(rng)
    _test_stages()
    # the runtime package defines the same layout; compare when it is in this checkout
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    try:
        from astra import types as rt
    except ImportError:
        print("self-test: src/astra not in this checkout, layout not compared with the runtime")
    else:
        mine = {"STATE_DIM": STATE_DIM, "MODEL_ACTION_DIM": ACTION_DIM,
                **{f"STATE_{k.upper()}": slice(*v) for k, v in STATE_GROUPS.items()},
                **{f"MODEL_{k.upper()}": slice(*v) for k, v in ACTION_GROUPS.items()}}
        differ = [f"{k}: here {v}, there {getattr(rt, k, 'missing')}" for k, v in mine.items() if getattr(rt, k, None) != v]
        if not (np.allclose(getattr(rt, "WHEELS_FROM_BASE_VEL", 0), WHEELS_FROM_BASE_VEL)
                and np.allclose(getattr(rt, "BASE_VEL_FROM_WHEELS", 0), BASE_VEL_FROM_WHEELS)):
            differ.append("the wheel <-> base velocity matrices")
        # the runtime may still have the 34-value state: only the new groups may differ, with a warning
        new_only = {"STATE_DIM", "STATE_LEFT_EEF_BASE", "STATE_RIGHT_EEF_BASE"}
        old_runtime = getattr(rt, "STATE_DIM", None) == STATE_DIM_RECORDED and not hasattr(rt, "STATE_LEFT_EEF_BASE")
        if differ and old_runtime and all(d.split(":")[0] in new_only for d in differ):
            print(f"self-test: WARNING src/astra/types.py still has the {STATE_DIM_RECORDED}-value state; grow it to "
                  f"{STATE_DIM} (left_eef_base, right_eef_base) before evaluating a model trained on this dataset")
        elif differ:
            raise SystemExit("self-test: the layout differs from src/astra/types.py in this checkout:\n  " + "\n  ".join(differ))
        else:
            print("self-test: layout matches src/astra/types.py")
    print("self-test passed")


def main() -> int:
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_dir", type=Path, help="folder that holds the batch folders")
    ap.add_argument("output_dir", type=Path, help="LeRobot v2.1 dataset to write")
    ap.add_argument("--batches", nargs="+", help="only these batches, e.g. --batches batch1 batch2 [all]")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 4)),
                    help="cases converted in parallel; each needs ~3 GB temp disk for batch1/3 [%(default)s]")
    ap.add_argument("--limit", type=int, help="convert at most N new cases per batch (for a quick test)")
    ap.add_argument("--flags-dir", type=Path, help="replay stage flags, <batch>/<case>.npz or <case>.npz [WORK_DIR/flags]")
    ap.add_argument("--unlabeled", choices=["drop", "full"], default="drop",
                    help="cases without usable flags: leave out, or keep with the full-task instruction [drop]")
    ap.add_argument("--release-margin", type=int, default=RELEASE_MARGIN,
                    help="steps a stage lasts after the gripper lets go [%(default)s]")
    ap.add_argument("--holdout", type=int, default=25,
                    help="episodes of --holdout-batch kept out of training and written as a separate dataset "
                         "for the open-loop check; 0 = none [%(default)s]")
    ap.add_argument("--holdout-batch", default="batch4", help="batch the held-out episodes come from [%(default)s]")
    ap.add_argument("--holdout-out", type=Path, help="held-out dataset [OUTPUT_DIR.holdout]")
    ap.add_argument("--putdown-max-wait", type=int, default=PUTDOWN_MAX_WAIT,
                    help="steps the wipe stage may last after its flag before 'Put the sponge down' is cut "
                         "short, when the sponge is not released [%(default)s]")
    ap.add_argument("--max-wait", type=int, default=MAX_WAIT,
                    help="steps a stage may last after its flag without a release [%(default)s]")
    ap.add_argument("--max-drift", type=float, default=MAX_DRIFT,
                    help="largest replayed-vs-recorded arm joint gap, rad [%(default)s]")
    ap.add_argument("--task", default=DEFAULT_TASK, help="full-task instruction (only with --unlabeled full)")
    ap.add_argument("--crf", type=int, default=20, help="H.264 quality, lower = better/larger [20]")
    ap.add_argument("--preset", default="veryfast", help="x264 preset [veryfast]")
    ap.add_argument("--gop", type=int, default=FPS, help="keyframe interval in frames [one per second]")
    ap.add_argument("--work-dir", type=Path, help="per-case results [OUTPUT_DIR.work]")
    ap.add_argument("--tmp", type=Path, help="temp dir for extracted HDF5 files [WORK_DIR/tmp]")
    ap.add_argument("--retry-failed", action="store_true", help="convert failed cases again")
    ap.add_argument("--redo", action="store_true", help="convert every case again")
    ap.add_argument("--merge-only", action="store_true", help="only rebuild OUTPUT_DIR from converted cases")
    opts = ap.parse_args()

    inp = opts.input_dir.resolve()
    out = opts.output_dir.resolve()
    work = (opts.work_dir or out.with_name(out.name + ".work")).resolve()
    ours = {"meta", "data", "videos", "galbot_config.py", "galbot_action_codec.py", "__pycache__"}
    if out.exists() and {p.name for p in out.iterdir() if not p.name.startswith(".")} - ours:
        raise SystemExit(f"{out} holds files this script did not write; choose an empty or new OUTPUT_DIR.")
    for d in (out, work / "cases", work / "tmp"):
        d.mkdir(parents=True, exist_ok=True)
    if opts.tmp:
        opts.tmp.mkdir(parents=True, exist_ok=True)

    if not opts.merge_only:
        cases = find_cases(inp, opts.batches)
        if not cases:
            raise SystemExit(f"No cases found under {inp}")
        todo, per_batch = [], Counter()
        for b, cid, p in cases:
            cj = work / "cases" / b / cid / "case.json"
            if cj.exists() and not opts.redo:
                r = json.loads(cj.read_text())
                same = r.get("source_size") == _size(p) and r.get("converter_version") == VERSION
                if same and (r["status"] == "ok" or not opts.retry_failed):
                    continue
            if opts.limit and per_batch[b] >= opts.limit:
                continue
            per_batch[b] += 1
            todo.append((b, cid, p))
        print(f"{len(cases)} cases found in {inp}; {len(todo)} to convert with {opts.workers} worker(s); "
              f"work dir {work}", flush=True)
        opts_d = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(opts).items()}
        done = 0
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=opts.workers) as ex:
            futs = {ex.submit(convert_case, b, cid, str(p), str(work), opts_d): (b, cid) for b, cid, p in todo}
            for f in as_completed(futs):
                done += 1
                try:
                    r = f.result()
                except Exception as exc:  # worker crashed (e.g. out of memory)
                    b, cid = futs[f]
                    r = {"batch": b, "case": cid, "status": "failed", "error": repr(exc), "seconds": None}
                eta = (time.time() - t0) / done * (len(todo) - done)
                msg = f"{r['frames']} frames, {r['seconds']} s" if r["status"] == "ok" else f"FAILED: {r.get('error')}"
                print(f"[{done}/{len(todo)}] {r['batch']}/{r['case']}: {msg}  (eta {eta / 60:.0f} min)", flush=True)

    held = set() if opts.batches and opts.holdout_batch not in opts.batches else choose_holdout(work, opts)
    s = merge(work, out, opts, exclude=held)
    print(f"\nDataset: {out}\n  {s['episodes']} episodes, {s['frames']} frames ({s['hours']} h); per batch "
          f"{ {b: v['episodes'] for b, v in s['per_batch'].items()} }")
    if held:
        hout = Path(opts.holdout_out).resolve() if opts.holdout_out else out.parent / f"{out.name}.holdout"
        try:
            hs = merge(work, hout, opts, only=held, role="holdout")
            print(f"Held-out dataset: {hout}\n  {hs['episodes']} episodes of {opts.holdout_batch}, not in {out} "
                  f"(list in {work / 'holdout.json'})")
        except SystemExit as exc:
            print(f"Held-out dataset not written: {exc}")
    elif opts.holdout > 0:
        print(f"No held-out episodes: no converted case of {opts.holdout_batch} is in the merge")
    if s["failed_cases"]:
        print(f"  {len(s['failed_cases'])} failed cases left out (see {work / 'report.md'})")
    if s["rejected_cases"]:
        print(f"  {len(s['rejected_cases'])} case(s) rejected (frames go back in HDF5 steps): "
              + ", ".join(f"{u['batch']}/{u['case']}" for u in s["rejected_cases"]))
    sl = s["stage_labels"]
    print(f"  stage labels: {sl['episodes_with_stages']} episode(s); full-task instruction: {sl['episodes_full_task']}; "
          f"without usable flags: {len(sl['unlabeled_cases'])} ({'dropped' if opts.unlabeled == 'drop' else 'kept'})")
    for i, (t, n) in enumerate(zip(s["tasks"], sl["frames_per_task"])):
        print(f"    {i} {t!r}: {n} frames")
    for side, g in s["gripper_columns"].items():
        print(f"  {side} gripper: state column {g['state_col']}, toggles in {g['cases_toggling']} episode(s)")
    if s["constant_action_columns"]:
        print(f"  constant action columns: {s['constant_action_columns']}")
    print(f"  report: {work / 'report.md'}\n  GR00T config: {out / 'galbot_config.py'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
