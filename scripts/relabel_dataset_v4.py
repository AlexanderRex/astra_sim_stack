# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pyarrow"]
# ///
"""Relabel a LeRobot v2.1 Galbot ChamberServiceTask dataset to 14 instructions (label_version 4).

Changes from label_version 3 (13 instructions):
  1. Adds task 9: "Pick up the sponge in chamber" whenever the sponge is dropped / not held inside
     the chamber during the wipe or put-down sub-stages and subsequently re-grasped.
  2. Renames task 3 from "Pick up the sponge" to "Pick up the sponge on table" and shifts tasks
     9..12 -> 10..13 (Put the sponge down, Unbox new part, Close and lock, Done).
  3. Fixes premature "first-time condition met" label switching to "last-time condition met":
     - Wipe sub-steps (4..8): switches from face A to face B immediately after the LAST active
       wiping frame of face A (using both-arm FK tool-tip estimation calibrated to 1.4 cm std
       against ground-truth HDF5 spongebody poses), and switches from the final wipe face to
       "Put the sponge down" (10) immediately after the LAST active wipe frame in the cavity.
     - "Pick up the sponge on table" (3): ends when the sustained sponge grasp that enters the
       chamber is established (keeping table fumbles in task 3 rather than task 9).
     - "Put the sponge down" (10): stays active until RELEASE_MARGIN (15 frames = 0.3 s) after
       the LAST sustained sponge hold prior to picking up the new part on the table. Any
       in-chamber drop & recovery before that final put-down is labelled task 9.
     - "Unbox the new part and place it in the chamber" (11): stays active until at least
       SETTLE_AND_RELEASE_MARGIN (65 frames = 1.3 s) after the LAST sustained new-part hold
       over the chamber (preventing premature switches to "Close and lock" when the operator
       re-grasps/adjusts the new part).

Usage:
    uv run scripts/relabel_dataset_v4.py data/galbot_gr00t_v21 [--dry-run] [--workers 8]
    uv run scripts/relabel_dataset_v4.py --self-test
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

LABEL_VERSION = "4"
ANNOTATION = "annotation.human.task_description"

STAGE_TASKS: list[str] = [
    "Lift the chamber top",                             # 0
    "Extract the old part from the chamber",            # 1
    "Pack the old part into the box",                   # 2
    "Pick up the sponge on table",                      # 3
    "Wipe left wall",                                   # 4
    "Wipe right wall",                                  # 5
    "Wipe floor",                                       # 6
    "Wipe near wall",                                   # 7
    "Wipe far wall",                                    # 8
    "Pick up the sponge in chamber",                    # 9
    "Put the sponge down",                              # 10
    "Unbox the new part and place it in the chamber",   # 11
    "Close and lock the chamber",                       # 12
    "Done",                                             # 13
]

MAIN_STAGE: tuple[int, ...] = (0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 6)
WIPE_STAGE = 3
PICK_UP_SPONGE = 3
PICK_UP_SPONGE_IN_CHAMBER = 9
PUT_SPONGE_DOWN = 10
WIPE_FACES = (4, 5, 6, 7, 8)
EVAL_FACE_ORDER = (5, 6, 4, 8, 7)

# Fixed workcell geometry (identical across batches 1-4; std = 0.00000 m on batch4 HDF5s)
CHAMBER_REF = np.array([-0.52236, -0.24907, 0.98940], dtype=np.float32)
CHAMBER_INNER_HALF_X = 0.344
CHAMBER_INNER_HALF_Y = 0.347
CHAMBER_FLOOR_BELOW_PART_M = 0.183
CHAMBER_INNER_HEIGHT_M = 0.30

# Calibrated sponge center offset in EEF local frame (R_eef^T @ (sponge - eef), std = 1.4 cm)
TOOL_OFFSET_LOCAL = np.array([-0.2814, 0.0, 0.0], dtype=np.float32)

# Contact & hold thresholds (validated against 14 ground-truth batch4 HDF5s)
WIPE_CONTACT_DIST_M = 0.095     # 0.08 m task threshold + 0.015 m EEF->sponge estimation margin
WIPE_OUTSIDE_TOL_M = 0.030      # 0.01 m task tolerance + 0.020 m margin
WIPE_HEIGHT_PAD_M = 0.030
MIN_WIPE_BOUT_FRAMES = 20       # 0.40 s minimum sustained contact to count as a distinct face bout
MIN_DROP_FRAMES = 15            # 0.30 s minimum non-holding interval for label 9
CHAMBER_DROP_MAX_X = -0.05      # world X threshold separating chamber interior/rim from table
TABLE_PICKUP_MIN_X = -0.15      # world X threshold for new-part pickup on the table
RELEASE_MARGIN = 15             # 0.30 s kept in PutDown after final sponge release
NEW_PART_SETTLE_MARGIN = 65     # 1.0 s settle + 0.3 s release margin after last new-part hold
CLOSE_LID_MIN_TAIL = 60         # guarantee at least 1.2 s for Close & lock before Done


def rot6d_to_mat(r6: np.ndarray) -> np.ndarray:
    """GR00T rot6d (first two rows of R) -> (..., 3, 3) rotation matrix."""
    r0 = r6[..., 0:3]
    r1 = r6[..., 3:6]
    r0 = r0 / np.maximum(np.linalg.norm(r0, axis=-1, keepdims=True), 1e-8)
    r1 = r1 - (r0 * r1).sum(axis=-1, keepdims=True) * r0
    r1 = r1 / np.maximum(np.linalg.norm(r1, axis=-1, keepdims=True), 1e-8)
    r2 = np.cross(r0, r1)
    return np.stack([r0, r1, r2], axis=-2)


def clean_sponge_hold(
    cmd: np.ndarray,
    gpos: np.ndarray,
    lo: float = 0.35,
    hi: float = 1.44,
    min_run: int = 12,
    fill_gap: int = 8,
) -> np.ndarray:
    """Detect sustained sponge grasp (lengthwise ~0.50, flat ~1.15, sideways ~1.36 rad).

    Rejects closing ramps that pass briefly through [0.35, 1.44] on the way to grasping
    the new part (~1.59 rad) or closing empty (~1.70 rad).
    """
    raw = (cmd > 0.5) & (gpos >= lo) & (gpos <= hi)
    t_len = len(raw)
    out = raw.copy()
    i = 0
    while i < t_len:
        if not out[i]:
            j = i
            while j < t_len and not out[j]:
                j += 1
            if i > 0 and j < t_len and (j - i) <= fill_gap and (cmd[i:j] > 0.5).all() and (gpos[i:j] <= 1.48).all():
                out[i:j] = True
            i = j
        else:
            i += 1
    i = 0
    while i < t_len:
        if out[i]:
            j = i
            while j < t_len and out[j]:
                j += 1
            run_len = j - i
            climbs_past = j < t_len and cmd[j] > 0.5 and gpos[j] > hi
            if run_len < min_run or (run_len < 30 and climbs_past):
                out[i:j] = False
            i = j
        else:
            i += 1
    return out


def clean_part_hold(
    cmd: np.ndarray,
    gpos: np.ndarray,
    lo: float = 1.45,
    hi: float = 1.66,
    min_run: int = 15,
    fill_gap: int = 8,
) -> np.ndarray:
    """Detect sustained grasp of the rigid part (~1.59 rad), rejecting empty-close ramps (>1.66)."""
    raw = (cmd > 0.5) & (gpos >= lo) & (gpos <= hi)
    t_len = len(raw)
    out = raw.copy()
    i = 0
    while i < t_len:
        if not out[i]:
            j = i
            while j < t_len and not out[j]:
                j += 1
            if i > 0 and j < t_len and (j - i) <= fill_gap and (cmd[i:j] > 0.5).all():
                out[i:j] = True
            i = j
        else:
            i += 1
    i = 0
    while i < t_len:
        if out[i]:
            j = i
            while j < t_len and out[j]:
                j += 1
            run_len = j - i
            climbs_empty = j < t_len and cmd[j] > 0.5 and gpos[j] > hi
            if run_len < min_run or (run_len < 25 and climbs_empty):
                out[i:j] = False
            i = j
        else:
            i += 1
    return out


def segment_wipe_bouts(active_face: np.ndarray, min_bout: int = MIN_WIPE_BOUT_FRAMES) -> tuple[np.ndarray, int, float]:
    """Segment active_face (N,) in {0, 4, 5, 6, 7, 8} into clean wall-wiping bouts.

    Transitions from bout i to bout i+1 occur at `runs[i].last_t + 1` (immediately after the
    LAST active wiping frame of bout i), so all transit frames toward the next wall receive the
    next wall's instruction while all wiping frames on wall i remain on wall i.
    """
    n_len = len(active_face)
    idx = np.flatnonzero(active_face > 0)
    if len(idx) == 0:
        return np.full(n_len, WIPE_FACES[0], dtype=np.int64), 0, 1.0

    runs: list[list[int]] = []  # [face, first_t, last_t, active_count]
    for t in idx:
        f = int(active_face[t])
        if runs and runs[-1][0] == f:
            runs[-1][2] = int(t)
            runs[-1][3] += 1
        else:
            runs.append([f, int(t), int(t), 1])

    # Remove tiny corner-brush noise bouts while preserving the sole bout of any face with >= 10 active frames
    while len(runs) > 1:
        face_occ = Counter(r[0] for r in runs)
        cand = [i for i, r in enumerate(runs) if r[3] < min_bout and not (face_occ[r[0]] == 1 and r[3] >= 10)]
        if not cand:
            break
        kill = min(cand, key=lambda i: runs[i][3])
        runs.pop(kill)
        merged: list[list[int]] = []
        for r in runs:
            if merged and merged[-1][0] == r[0]:
                merged[-1][2] = r[2]
                merged[-1][3] += r[3]
            else:
                merged.append(r)
        runs = merged

    labels = np.empty(n_len, dtype=np.int64)
    start = 0
    for i, (f, _t0, t1, _cnt) in enumerate(runs):
        end = n_len if i == len(runs) - 1 else (t1 + 1)
        labels[start:end] = f
        start = end
    acc = float((labels[idx] == active_face[idx]).mean())
    return labels, len(runs), acc


def relabel_episode(
    state: np.ndarray,
    action: np.ndarray,
    old_y: np.ndarray,
    n_old_tasks: int = 13,
) -> tuple[np.ndarray, dict]:
    """Compute 14-label (0..13) task_index sequence for one episode.

    Idempotent on both 13-label (v3) and 14-label (v4) inputs.
    """
    t_len = len(old_y)
    if n_old_tasks == 14:
        old_putdown_id, old_newpart_id, old_close_id, old_done_id = 10, 11, 12, 13
    elif n_old_tasks == 13:
        old_putdown_id, old_newpart_id, old_close_id, old_done_id = 9, 10, 11, 12
    else:
        raise ValueError(f"Expected 13 or 14 input tasks, got {n_old_tasks}")

    # Estimate held sponge world position from both arms' EEF world pose
    r_right = rot6d_to_mat(state[:, 28:34])
    r_left = rot6d_to_mat(state[:, 19:25])
    spg_r = state[:, 25:28] + np.einsum("nij,j->ni", r_right, TOOL_OFFSET_LOCAL)
    spg_l = state[:, 16:19] + np.einsum("nij,j->ni", r_left, TOOL_OFFSET_LOCAL)

    hr = clean_sponge_hold(action[:, 19], state[:, 15])
    hl = clean_sponge_hold(action[:, 18], state[:, 14])
    hold_spg = hr | hl
    dr = np.linalg.norm(spg_r - CHAMBER_REF, axis=1)
    dl = np.linalg.norm(spg_l - CHAMBER_REF, axis=1)
    use_r = hr & (~hl | (dr <= dl))
    spg_est = np.where(use_r[:, None], spg_r, spg_l)

    # Cavity face distances (4=left/x-, 5=right/x+, 6=floor, 7=near/y-, 8=far/y+)
    rel = spg_est - CHAMBER_REF
    height = rel[:, 2] + CHAMBER_FLOOR_BELOW_PART_M
    dists = np.stack(
        [
            rel[:, 0] + CHAMBER_INNER_HALF_X,
            CHAMBER_INNER_HALF_X - rel[:, 0],
            height,
            rel[:, 1] + CHAMBER_INNER_HALF_Y,
            CHAMBER_INNER_HALF_Y - rel[:, 1],
        ],
        axis=1,
    )
    f_raw = np.argmin(dists, axis=1) + 4
    min_dist = dists[np.arange(t_len), f_raw - 4]
    est_in = (
        hold_spg
        & (min_dist >= -WIPE_OUTSIDE_TOL_M)
        & (height <= CHAMBER_INNER_HEIGHT_M + WIPE_HEIGHT_PAD_M)
        & (min_dist <= WIPE_CONTACT_DIST_M)
    )

    # Existing stage anchors (Stages 0..2 and Done start are preserved)
    idx3 = np.flatnonzero(old_y == 3)
    t3 = int(idx3[0]) if len(idx3) else int(np.argmax(old_y >= 3))
    t3_old_end = int(idx3[-1]) + 1 if len(idx3) else t3
    t_old_putdown = int(np.argmax(old_y == old_putdown_id)) if (old_y == old_putdown_id).any() else t_len
    t_old_newpart = int(np.argmax(old_y == old_newpart_id)) if (old_y == old_newpart_id).any() else t_len
    t_old_close = int(np.argmax(old_y == old_close_id)) if (old_y == old_close_id).any() else t_len
    t_old_done = int(np.argmax(old_y == old_done_id)) if (old_y == old_done_id).any() else t_len

    # 1. Locate start of new-part carry: sustained part hold starting on table (x > -0.15) entering chamber (x < -0.15)
    pr = clean_part_hold(action[:, 19], state[:, 15])
    pl = clean_part_hold(action[:, 18], state[:, 14])
    part_hold = pr | pl
    search_start = min(t_old_putdown, t_old_newpart)
    t_first_part_table = t_old_close
    for ph_mask, eef_x in ((pr, state[:, 25]), (pl, state[:, 16])):
        i = search_start
        while i < t_old_done:
            if ph_mask[i]:
                j = i
                while j < t_old_done and ph_mask[j]:
                    j += 1
                if eef_x[i] > TABLE_PICKUP_MIN_X and eef_x[i:j].min() < TABLE_PICKUP_MIN_X:
                    t_first_part_table = min(t_first_part_table, i)
                    break
                i = j
            else:
                i += 1

    # 2. Pick up sponge on table (3) ends at the start of the sustained hold that first brings sponge into chamber
    cav_hold = np.flatnonzero(
        hold_spg & (np.arange(t_len) >= t3) & (np.arange(t_len) < t_first_part_table) & (spg_est[:, 0] < -0.10)
    )
    if len(cav_hold):
        t_pick = int(cav_hold[0])
        while t_pick > t3 and hold_spg[t_pick - 1]:
            t_pick -= 1
        t_pickup_done = max(t3_old_end, t_pick)
    else:
        t_pickup_done = t3_old_end

    # 3. Last sustained sponge hold prior to new-part pickup -> end of "Put the sponge down" (10)
    spg_holds = np.flatnonzero(hold_spg & (np.arange(t_len) >= t_pickup_done) & (np.arange(t_len) < t_first_part_table))
    if len(spg_holds):
        t_last_spg_hold = int(spg_holds[-1])
        t_putdown_end = min(t_last_spg_hold + 1 + RELEASE_MARGIN, t_first_part_table)
    else:
        t_last_spg_hold = max(t_pickup_done, t_old_newpart - RELEASE_MARGIN - 1)
        t_putdown_end = min(t_old_newpart, t_first_part_table)

    # 4. Last active wipe frame -> end of wiping faces (4..8), start of "Put the sponge down" (10)
    wipe_frames = np.flatnonzero(est_in & (np.arange(t_len) >= t_pickup_done) & (np.arange(t_len) <= t_last_spg_hold))
    if len(wipe_frames):
        t_last_wipe = int(wipe_frames[-1])
        af = np.where(est_in[t_pickup_done : t_last_wipe + 1], f_raw[t_pickup_done : t_last_wipe + 1], 0)
        wipe_labels, n_bouts, bout_acc = segment_wipe_bouts(af, min_bout=MIN_WIPE_BOUT_FRAMES)
    else:
        t_last_wipe = max(t_pickup_done, t_old_putdown - 1)
        wipe_labels = np.full(t_last_wipe - t_pickup_done + 1, WIPE_FACES[0], dtype=np.int64)
        n_bouts, bout_acc = 0, 1.0

    # 5. End of "Unbox the new part and place it in the chamber" (11) -> "Close and lock" (12)
    #    Keep at least t_old_close; if operator re-grasped/held new part over chamber later, wait 1.0 s + 0.3 s after LAST hold.
    p_ch = np.flatnonzero(
        part_hold
        & (np.arange(t_len) >= t_putdown_end)
        & (np.arange(t_len) < t_old_done)
        & (
            (pr & (state[:, 25] > -0.75) & (state[:, 25] < -0.10))
            | (pl & (state[:, 16] > -0.75) & (state[:, 16] < -0.10))
        )
    )
    if len(p_ch):
        t_new_end = max(t_old_close, min(int(p_ch[-1]) + 1 + NEW_PART_SETTLE_MARGIN, t_old_done - CLOSE_LID_MIN_TAIL))
    else:
        t_new_end = t_old_close
    t_new_end = max(t_putdown_end + 1, min(t_new_end, t_old_done))

    # 6. Assemble base 14-label sequence
    new_y = np.empty(t_len, dtype=np.int64)
    new_y[:t3] = old_y[:t3]
    new_y[t3:t_pickup_done] = PICK_UP_SPONGE
    new_y[t_pickup_done : t_last_wipe + 1] = wipe_labels
    new_y[t_last_wipe + 1 : t_putdown_end] = PUT_SPONGE_DOWN
    new_y[t_putdown_end:t_new_end] = 11
    new_y[t_new_end:t_old_done] = 12
    if t_old_done < t_len:
        new_y[t_old_done:] = 13

    # 7. Overlay label 9 ("Pick up the sponge in chamber") on sustained in-chamber drop/recovery intervals
    seg_hold = hold_spg[t_pickup_done : t_last_spg_hold + 1]
    n_drops = 0
    drop_frames = 0
    i = 0
    m_len = len(seg_hold)
    while i < m_len:
        if not seg_hold[i]:
            j = i
            while j < m_len and not seg_hold[j]:
                j += 1
            t_d0, t_d1 = t_pickup_done + i, t_pickup_done + j
            in_ch = (spg_est[max(0, t_d0 - 1), 0] < CHAMBER_DROP_MAX_X) or (
                spg_est[min(t_len - 1, t_d1), 0] < CHAMBER_DROP_MAX_X
            )
            if (j - i) >= MIN_DROP_FRAMES and in_ch:
                new_y[t_d0:t_d1] = PICK_UP_SPONGE_IN_CHAMBER
                n_drops += 1
                drop_frames += j - i
            i = j
        else:
            i += 1

    # 8. Absorb tiny (<10f) transit slivers created when a drop starts/ends just after a face transition
    i = t_pickup_done
    while i < t_putdown_end:
        j = i
        while j < t_putdown_end and new_y[j] == new_y[i]:
            j += 1
        if (j - i) < 10 and new_y[i] != PICK_UP_SPONGE_IN_CHAMBER and not est_in[i:j].any():
            if j < t_putdown_end and new_y[j] == PICK_UP_SPONGE_IN_CHAMBER:
                new_y[i:j] = new_y[i - 1] if i > t_pickup_done else PICK_UP_SPONGE_IN_CHAMBER
            elif i > t_pickup_done and new_y[i - 1] == PICK_UP_SPONGE_IN_CHAMBER:
                new_y[i:j] = new_y[j] if j < t_putdown_end else PICK_UP_SPONGE_IN_CHAMBER
        i = j

    # First-appearance wipe order across the 5 faces
    wipe_order_ids = [
        k for _, k in sorted((int(np.argmax(new_y == k)), k) for k in WIPE_FACES if (new_y == k).any())
    ]

    diag = {
        "bout_acc": bout_acc,
        "n_bouts": n_bouts,
        "n_drops": n_drops,
        "drop_frames": drop_frames,
        "t_pickup_done": t_pickup_done,
        "t_last_wipe": t_last_wipe,
        "t_putdown_end": t_putdown_end,
        "t_new_end": t_new_end,
        "t_done": t_old_done,
        "shift_wipe_end": (t_last_wipe + 1) - t_old_putdown,
        "shift_putdown_end": t_putdown_end - t_old_newpart,
        "shift_newpart_end": t_new_end - t_old_close,
        "wipe_order": [STAGE_TASKS[k] for k in wipe_order_ids],
    }
    return new_y, diag


def _scalar_stats(arr: np.ndarray) -> dict:
    x = arr.astype(np.float64)
    return {
        "min": [float(x.min())],
        "max": [float(x.max())],
        "mean": [float(x.mean())],
        "std": [float(x.std())],
        "count": [int(len(x))],
    }


def _process_one_episode(args: tuple[str, int, int, bool]) -> dict:
    pq_path_str, ep_idx, n_old_tasks, dry_run = args
    pq_path = Path(pq_path_str)
    table = pq.read_table(pq_path)
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    old_y = table["task_index"].to_numpy(zero_copy_only=False).astype(np.int64)

    new_y, diag = relabel_episode(state, action, old_y, n_old_tasks=n_old_tasks)

    if not dry_run:
        col_arr = pa.array(new_y, type=pa.int64())
        ti_idx = table.schema.get_field_index("task_index")
        new_table = table.set_column(ti_idx, table.schema.field(ti_idx), col_arr)
        if ANNOTATION in table.column_names:
            ann_idx = new_table.schema.get_field_index(ANNOTATION)
            new_table = new_table.set_column(ann_idx, new_table.schema.field(ann_idx), col_arr)
        tmp_path = pq_path.with_suffix(".parquet.tmp")
        pq.write_table(new_table, tmp_path)
        tmp_path.replace(pq_path)

    counts = np.bincount(new_y, minlength=len(STAGE_TASKS)).tolist()
    used = [k for k, c in enumerate(counts) if c > 0]
    starts = {STAGE_TASKS[k]: int(np.argmax(new_y == k)) for k in used}
    return {
        "episode_index": ep_idx,
        "length": int(len(new_y)),
        "stage_frames": counts,
        "tasks": [STAGE_TASKS[k] for k in used],
        "stage_starts": starts,
        "label_stats": _scalar_stats(new_y),
        "diag": diag,
    }


def _update_codec(codec_path: Path) -> None:
    """Update galbot_action_codec.py constants & WipeSteps for 14-label STAGE_TASKS."""
    if not codec_path.exists():
        return
    src = codec_path.read_text()

    tasks_block = "STAGE_TASKS = " + json.dumps(STAGE_TASKS, indent=4)
    src = re.sub(r"STAGE_TASKS\s*=\s*\[.*?\]", tasks_block, src, count=1, flags=re.S)
    src = re.sub(
        r"MAIN_STAGE\s*=\s*\([^)]*\)",
        f"MAIN_STAGE = {MAIN_STAGE!r}",
        src,
        count=1,
    )
    src = re.sub(
        r"PICK_UP_SPONGE,\s*PUT_SPONGE_DOWN\s*=\s*\d+,\s*\d+",
        f"PICK_UP_SPONGE, PICK_UP_SPONGE_IN_CHAMBER, PUT_SPONGE_DOWN = "
        f"{PICK_UP_SPONGE}, {PICK_UP_SPONGE_IN_CHAMBER}, {PUT_SPONGE_DOWN}",
        src,
        count=1,
    )
    # If already upgraded once, keep idempotent
    src = re.sub(
        r"PICK_UP_SPONGE,\s*PICK_UP_SPONGE_IN_CHAMBER,\s*PUT_SPONGE_DOWN\s*=\s*\d+,\s*\d+,\s*\d+",
        f"PICK_UP_SPONGE, PICK_UP_SPONGE_IN_CHAMBER, PUT_SPONGE_DOWN = "
        f"{PICK_UP_SPONGE}, {PICK_UP_SPONGE_IN_CHAMBER}, {PUT_SPONGE_DOWN}",
        src,
        count=1,
    )
    # Add optional sponge_dropped support to WipeSteps.update while staying backward-compatible
    old_sig = "    def update(self, main_stage, points) -> int:"
    new_sig = "    def update(self, main_stage, points, sponge_dropped: bool = False) -> int:"
    if old_sig in src:
        src = src.replace(old_sig, new_sig, 1)
        old_ret = "        if not self.seen[SPONGE_POINT]:\n            return PICK_UP_SPONGE"
        new_ret = (
            "        if not self.seen[SPONGE_POINT]:\n"
            "            return PICK_UP_SPONGE\n"
            "        if sponge_dropped:\n"
            "            return PICK_UP_SPONGE_IN_CHAMBER"
        )
        src = src.replace(old_ret, new_ret, 1)

    codec_path.write_text(src)


def relabel_dataset(root: Path, workers: int = 8, dry_run: bool = False) -> dict:
    meta = root / "meta"
    info = json.loads((meta / "info.json").read_text())
    n_eps = int(info["total_episodes"])
    chunks_size = int(info["chunks_size"])
    n_old_tasks = int(info["total_tasks"])

    jobs = []
    for ep in range(n_eps):
        chunk = ep // chunks_size
        pq_path = root / info["data_path"].format(episode_chunk=chunk, episode_index=ep)
        jobs.append((str(pq_path), ep, n_old_tasks, dry_run))

    t0 = time.time()
    results: list[dict | None] = [None] * n_eps
    if workers <= 1:
        for job in jobs:
            res = _process_one_episode(job)
            results[res["episode_index"]] = res
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_process_one_episode, job) for job in jobs]
            for fut in as_completed(futs):
                res = fut.result()
                results[res["episode_index"]] = res

    res_list = [r for r in results if r is not None]
    assert len(res_list) == n_eps

    frames_per_task = np.sum([r["stage_frames"] for r in res_list], axis=0).astype(int).tolist()
    eps_per_task = [sum(1 for r in res_list if r["stage_frames"][k] > 0) for k in range(len(STAGE_TASKS))]
    accs = [r["diag"]["bout_acc"] for r in res_list]
    sh_wipe = [r["diag"]["shift_wipe_end"] for r in res_list]
    sh_pd = [r["diag"]["shift_putdown_end"] for r in res_list]
    sh_np = [r["diag"]["shift_newpart_end"] for r in res_list]
    total_drops = sum(r["diag"]["n_drops"] for r in res_list)

    if not dry_run:
        # 1. meta/tasks.jsonl
        (meta / "tasks.jsonl").write_text(
            "".join(json.dumps({"task_index": i, "task": s}) + "\n" for i, s in enumerate(STAGE_TASKS))
        )

        # 2. meta/info.json
        info["total_tasks"] = len(STAGE_TASKS)
        (meta / "info.json").write_text(json.dumps(info, indent=4) + "\n")

        # 3. meta/episodes.jsonl
        ep_rows = [
            {"episode_index": r["episode_index"], "tasks": r["tasks"], "length": r["length"]}
            for r in res_list
        ]
        (meta / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ep_rows))

        # 4. meta/episodes_stats.jsonl (update task_index & annotation stats only, preserve all other columns)
        stats_path = meta / "episodes_stats.jsonl"
        if stats_path.exists():
            new_stats_lines = []
            for line in stats_path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                ep = int(row["episode_index"])
                lstat = res_list[ep]["label_stats"]
                row["stats"]["task_index"] = lstat
                if ANNOTATION in row["stats"]:
                    row["stats"][ANNOTATION] = lstat
                new_stats_lines.append(json.dumps(row))
            stats_path.write_text("\n".join(new_stats_lines) + "\n")

        # 5. meta/conversion.json
        conv_path = meta / "conversion.json"
        if conv_path.exists():
            conv = json.loads(conv_path.read_text())
            conv["tasks"] = STAGE_TASKS
            sl = conv.setdefault("stage_labels", {})
            sl["label_version"] = LABEL_VERSION
            sl["main_stage"] = list(MAIN_STAGE)
            sl["frames_per_task"] = frames_per_task
            sl["relabel_rule"] = "last_condition_met_with_in_chamber_sponge_recovery"
            wipe_order_counts = Counter(tuple(r["diag"]["wipe_order"]) for r in res_list)
            sl["wipe_orders"] = [[list(k), v] for k, v in wipe_order_counts.most_common()]
            for em in conv.get("episodes_map", []):
                ep = int(em["episode_index"])
                r = res_list[ep]
                em["stage_frames"] = r["stage_frames"]
                em["stage_starts"] = r["stage_starts"]
                em["wipe_order"] = r["diag"]["wipe_order"]
                # Keep main-stage switches aligned with updated boundaries
                if em.get("switches"):
                    updated_sw = []
                    for sw in em["switches"]:
                        step, stg, why = sw[0], sw[1], sw[2]
                        if stg == 4:
                            step = r["diag"]["t_putdown_end"]
                            why = "last_sponge_release"
                        elif stg == 5:
                            step = r["diag"]["t_new_end"]
                            if r["diag"]["shift_newpart_end"] > 0:
                                why = "last_newpart_release"
                        updated_sw.append([step, stg, why])
                    em["switches"] = updated_sw
            conv_path.write_text(json.dumps(conv, indent=1) + "\n")

        # 6. galbot_action_codec.py
        _update_codec(root / "galbot_action_codec.py")

    elapsed = time.time() - t0
    mode = "DRY-RUN" if dry_run else "UPDATED"
    print(f"\n=== [{mode}] {root} ({n_eps} eps in {elapsed:.1f}s) ===")
    print(
        f"Wipe bout accuracy: min={min(accs)*100:.1f}%, p5={np.percentile(accs,5)*100:.1f}%, "
        f"med={np.median(accs)*100:.1f}%, p95={np.percentile(accs,95)*100:.1f}%"
    )
    print(
        f"In-chamber sponge drops (label 9): {total_drops} drops in {eps_per_task[9]}/{n_eps} eps "
        f"({eps_per_task[9]/n_eps*100:.1f}%)"
    )
    print(
        f"Boundary shifts (frames, new-old): "
        f"wipe_end p50={np.median(sh_wipe):+.0f} (p95={np.percentile(sh_wipe,95):+.0f}) | "
        f"putdown_end p50={np.median(sh_pd):+.0f} (p95={np.percentile(sh_pd,95):+.0f}) | "
        f"newpart_end p50={np.median(sh_np):+.0f} (p95={np.percentile(sh_np,95):+.0f})"
    )
    for k, name in enumerate(STAGE_TASKS):
        print(f"  {k:2d} {name!r:48s}: {frames_per_task[k]:8d} frames ({frames_per_task[k]/50/3600:5.2f} h) in {eps_per_task[k]:3d}/{n_eps} eps")
    return {"frames_per_task": frames_per_task, "eps_per_task": eps_per_task}


def self_test() -> None:
    """Verify last-time transitions, drop recovery (label 9), premature putdown/newpart fixes, and idempotency."""
    t_len = 1600
    state = np.zeros((t_len, 52), dtype=np.float32)
    action = np.zeros((t_len, 23), dtype=np.float32)
    # Identity rotation (rot6d = [1,0,0, 0,1,0]) for both arms so spg = eef + [-0.2814, 0, 0]
    state[:, 19:25] = [1, 0, 0, 0, 1, 0]
    state[:, 28:34] = [1, 0, 0, 0, 1, 0]
    state[:, 16:19] = [-1.2, -0.5, 1.4]
    state[:, 25:28] = [0.4, -0.5, 1.1]

    def set_spg_r(sl, spg_xyz, gpos=1.16, cmd=1.0):
        state[sl, 25:28] = np.asarray(spg_xyz, dtype=np.float32) - TOOL_OFFSET_LOCAL
        state[sl, 15] = gpos
        action[sl, 19] = cmd

    # Stages 0..2: 0..149; Stage 3 (Pick up on table): 150..219
    old_y = np.zeros(t_len, dtype=np.int64)
    old_y[0:50] = 0
    old_y[50:100] = 1
    old_y[100:150] = 2
    old_y[150:220] = 3

    # Carry sponge from table (220..250)
    set_spg_r(slice(215, 250), [0.35, -0.50, 1.05])
    # Wipe right wall (face 5: rel_x = +0.31) from 250..350 (old switches prematurely at 275!)
    set_spg_r(slice(250, 350), CHAMBER_REF + [0.31, 0.0, -0.05])
    old_y[220:275] = 5
    # Transit 350..370
    set_spg_r(slice(350, 370), CHAMBER_REF + [0.0, 0.0, 0.05])
    # Wipe floor (face 6: z = floor + 0.03) from 370..470, with an IN-CHAMBER DROP at 410..445!
    set_spg_r(slice(370, 410), CHAMBER_REF + [0.0, 0.0, -0.15])
    # Drop at 410..445 (gripper opens inside chamber)
    state[410:445, 25:28] = CHAMBER_REF + [0.0, 0.0, 0.10] - TOOL_OFFSET_LOCAL
    state[410:445, 15] = 0.0
    action[410:445, 19] = 0.0
    set_spg_r(slice(445, 490), CHAMBER_REF + [0.0, 0.0, -0.15])
    old_y[275:395] = 6
    # Wipe left (4): 510..580; far (8): 600..660; near (7): 680..760 (old switches to putdown early at 705!)
    set_spg_r(slice(490, 510), CHAMBER_REF + [0.0, 0.0, 0.05])
    set_spg_r(slice(510, 580), CHAMBER_REF + [-0.31, 0.0, -0.05])
    old_y[395:535] = 4
    set_spg_r(slice(580, 600), CHAMBER_REF + [0.0, 0.0, 0.05])
    set_spg_r(slice(600, 660), CHAMBER_REF + [0.0, 0.31, -0.05])
    old_y[535:625] = 8
    set_spg_r(slice(660, 680), CHAMBER_REF + [0.0, 0.0, 0.05])
    set_spg_r(slice(680, 760), CHAMBER_REF + [0.0, -0.31, -0.05])
    old_y[625:705] = 7

    # Put down: robot lifts out, drops inside chamber at 780..820, re-picks at 820, carries to table 820..920, releases at 920!
    set_spg_r(slice(760, 780), CHAMBER_REF + [0.0, 0.0, 0.25])
    state[780:820, 25:28] = CHAMBER_REF + [0.0, 0.0, 0.15] - TOOL_OFFSET_LOCAL
    state[780:820, 15] = 0.0
    action[780:820, 19] = 0.0
    set_spg_r(slice(820, 920), [0.30, -0.50, 1.00])
    # Old putdown switched prematurely at 795 (during drop!)
    old_y[705:795] = 9

    # New part: picked on table at 970..1020, carried into chamber 1020..1120, released 1120, RE-GRASPED 1200..1280!
    old_y[795:1185] = 10
    state[970:1020, 25:28] = [0.05, -0.43, 1.10]
    state[970:1020, 15] = 1.59
    action[970:1020, 19] = 1.0
    state[1020:1120, 25:28] = [-0.45, -0.30, 1.25]
    state[1020:1120, 15] = 1.59
    action[1020:1120, 19] = 1.0
    # Re-grasp new part after old_11 started at 1185!
    state[1200:1280, 25:28] = [-0.45, -0.30, 1.25]
    state[1200:1280, 15] = 1.58
    action[1200:1280, 19] = 1.0
    old_y[1185:1550] = 11
    old_y[1550:1600] = 12

    new_y, diag = relabel_episode(state, action, old_y, n_old_tasks=13)

    # Verify last-time wipe transitions
    assert (new_y[220:350] == 5).all(), f"right wall should run through last contact 349: {np.unique(new_y[220:350])}"
    assert (new_y[350:410] == 6).all(), "transit + pre-drop floor should be face 6"
    assert (new_y[410:445] == 9).all(), "in-chamber drop during floor wipe should be label 9"
    assert (new_y[445:490] == 6).all(), "post-recovery floor wipe should resume face 6"
    assert (new_y[490:580] == 4).all(), "left wall should start right after floor ended at 490"
    assert (new_y[580:660] == 8).all(), "far wall should start right after left ended at 580"
    assert (new_y[660:760] == 7).all(), "near wall should run through last contact 759"
    # Verify putdown + second in-chamber drop recovery
    assert (new_y[760:780] == 10).all(), "putdown starts after last wipe at 760"
    assert (new_y[780:820] == 9).all(), "in-chamber drop during putdown should be label 9"
    assert (new_y[820 : 920 + RELEASE_MARGIN] == 10).all(), "putdown finishes RELEASE_MARGIN after final table release"
    # Verify new part + re-grasp fix
    assert new_y[920 + RELEASE_MARGIN] == 11, "unbox new part starts after putdown"
    assert (new_y[1200 : 1280 + NEW_PART_SETTLE_MARGIN] == 11).all(), "new part re-grasp kept in label 11"
    assert new_y[1280 + NEW_PART_SETTLE_MARGIN] == 12, "close and lock starts after last new-part settle"
    assert (new_y[1550:] == 13).all(), "Done preserved as 13"
    assert diag["n_drops"] == 2

    # Verify idempotency when run a second time on 14-label output
    new_y2, _ = relabel_episode(state, action, new_y, n_old_tasks=14)
    assert np.array_equal(new_y, new_y2), "relabel_episode is not idempotent!"
    print("self-test passed (last-time transitions, drop recovery, premature fixes, idempotency)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, nargs="?", help="LeRobot v2.1 dataset folder (contains meta/, data/)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel episode workers [8]")
    ap.add_argument("--dry-run", action="store_true", help="Compute and print summary without modifying files")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit tests and exit")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0
    if not args.dataset:
        ap.error("DATASET path is required (or pass --self-test)")
    relabel_dataset(args.dataset.resolve(), workers=args.workers, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
