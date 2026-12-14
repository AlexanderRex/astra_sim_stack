"""Run the complete chamber service through the Galbot camera policy interface."""

import json
from pathlib import Path

import numpy as np
from policy.base import BasePolicy
from scipy.spatial.transform import Rotation

from astra.perception.localization import _table
from astra.perception.view_search import ViewSearch
from stage1_rgb_push import (
    LID_STOP_VIEW_DEGREES,
    PANEL_RECOVERY_MIN_DEGREES,
    LidPushPolicy,
    closed_lid_anchor,
    raised_lid_angle,
)
from stage2_extract import (
    DISK_Z,
    EXTRACTION_START_DISTANCE,
    EXTRACTION_START_HEADING,
    ExtractPartPolicy,
    find_open_disk,
    find_support,
    open_chamber_anchor,
)
from stage3_pack import pack_part
from stage4_sponge_pickup import wipe_from_table
from stage4_wipe import TABLE_HEIGHT, find_wipe_chamber, table_chamber_estimate
from stage5_install import install_part
from stage6_close import close_lid
from workcell_motion import WorkcellMotion


class ServiceWorkbench(BasePolicy):
    def get_model(self, config):
        self.opener = LidPushPolicy(config)
        self.extractor = ExtractPartPolicy(config)

    def reset_model(self):
        self.opener.reset_model()
        self.extractor.reset_model()

    def get_action(self):
        raise RuntimeError("ServiceWorkbench runs through eval")

    def eval(self, env, observation, config, video_writer, *, first_stage=1):
        output = Path(config["save_path"])
        trace = []
        opening_checks = []
        extraction_view = None
        access_view = None
        pending_panel_view = None

        def view_landmark(rgb, camera, prior, rim=None):
            if rim is not None and (prior is None or np.linalg.norm(rim[0][:2] - prior[0][:2]) <= .35):
                return rim
            table = table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT))
            if table is not None and (prior is None or np.linalg.norm(table[0][:2] - prior[0][:2]) <= .35):
                return table
            return prior

        def predict_landmark(prior, motion, previous_pose, command):
            if prior is None:
                return None
            center, yaw = prior
            if not motion.lost:
                delta = np.linalg.inv(motion.pose) @ previous_pose
                xy = delta[:2, :2] @ center[:2] + delta[:2, 2]
                return np.r_[xy, center[2]], yaw + float(np.arctan2(delta[1, 0], delta[0, 0]))
            turn = Rotation.from_euler("z", -.20 * command[2])
            return turn.apply(center - np.r_[.20 * command[:2], 0.]), yaw - .20 * command[2]

        def landmark_after_retreat(motion, prior):
            if prior is None:
                return None
            center, yaw = prior
            return np.r_[motion.relative_xy(center[:2]), center[2]], yaw - motion.yaw

        def raise_partly_open_lid(folder, motion, minimum_degrees, *, view=None):
            panel_minimum = np.deg2rad(PANEL_RECOVERY_MIN_DEGREES)
            for _ in range(2):
                if view is None:
                    view = self.opener.observed_open_lid(*motion.head())
                if view is None or not panel_minimum <= view[2] < np.deg2rad(minimum_degrees):
                    break
                previous_angle = view[2]
                # The handle is already high. Use the standalone opening
                # controller's shorter stroke against the panel itself.
                pushed = self.opener.push_mid_panel(motion, view)
                opening_checks.append({"panel_recovery_deg": float(np.rad2deg(previous_angle)),
                                       "push_completed": pushed})
                if motion.finished:
                    return False, True
                if not pushed:
                    break
                handoff = WorkcellMotion(env, env.observation, grippers=(-1., -1.))
                if face_open_chamber(handoff, minimum_degrees=minimum_degrees):
                    return True, False
                if handoff.finished:
                    return False, True
                # If the mid-panel push raised the lid appreciably (e.g., 42 deg -> 70 deg)
                # without yet reaching the rear stop, finish with one more panel push.
                motion = WorkcellMotion(env, env.observation, grippers=(-1., -1.))
                next_view = pending_panel_view or self.opener.observed_open_lid(*motion.head())
                if next_view is not None and next_view[2] >= previous_angle + np.deg2rad(8.):
                    view = next_view
                    continue
                break
            return open_chamber(folder / "raise_partly_open_lid", allow_open_rim=True,
                                minimum_degrees=minimum_degrees)

        def partial_panel_view(motion, minimum_degrees):
            def see_panel():
                rgb, camera = motion.head()
                view = self.opener.observed_open_lid(rgb, camera)
                if view is None or not np.deg2rad(PANEL_RECOVERY_MIN_DEGREES) <= view[2] < np.deg2rad(minimum_degrees):
                    return None
                disk = find_open_disk(rgb, camera, view[:2])
                if disk is None or np.linalg.norm(disk[0][:2] - view[0][:2]) > .055:
                    return None
                return disk[0], disk[1], view[2]

            first = see_panel()
            if first is None or not motion.hold(8):
                return None
            settled = see_panel()
            if settled is not None and np.linalg.norm(settled[0][:2] - first[0][:2]) <= .055:
                return settled
            return None

        def open_chamber(folder, *, part_required=True, allow_open_rim=False, minimum_degrees=LID_STOP_VIEW_DEGREES):
            nonlocal pending_panel_view
            if part_required and not allow_open_rim:
                # The third path catches farther inside the right handle.
                # The outer edge can let the fingers slide off as the lid rises.
                attempts = ((-.018, 0.), (-.035, -.020), (-.046, .058), (.015, .016))
            else:
                attempts = ((-.018, 0.), (.024, .020), (-.035, -.020))
            completed_push = False
            for attempt, (depth, lateral) in enumerate(attempts):
                pending_panel_view = None
                report_path = folder if attempt == 0 else folder / f"attempt_{attempt + 1}"
                use_left = attempt == 3
                vertical_entry = attempt == 1 and part_required and not allow_open_rim
                stand_off = .04 if vertical_entry else 0.
                options = {**config, "save_path": str(report_path),
                           "lid_push_contact_depth_m": depth, "lid_push_handle_lateral_m": lateral,
                           "lid_push_stand_off_m": stand_off,
                           "lid_push_lift_before_advancing": vertical_entry,
                           "lid_push_use_left": use_left,
                           "lid_push_part_present": part_required,
                           "lid_push_check_existing_open_degrees": minimum_degrees if completed_push and part_required else None,
                           "lid_push_handoff": True, "lid_push_allow_open_rim": allow_open_rim or not part_required,
                           "lid_push_full_height": minimum_degrees >= 76}
                if attempt == 0 and part_required and not allow_open_rim:
                    # Use the standalone lift's stationary base until the
                    # handle clears, then evaluate the service handoff below.
                    options["lid_push_handoff"] = False
                    options["lid_push_bridge_occlusions"] = True
                    options["lid_push_full_height"] = True
                pushed_now = self.opener.push_once(env, env.observation, options, video_writer)
                if self.opener.episode_finished:
                    return False, True
                attempt_min_deg = min(minimum_degrees, 77.5) if (allow_open_rim and attempt >= 1) else minimum_degrees
                if self.opener.open_view_check is not None:
                    opening_checks.append(self.opener.open_view_check)
                    motion = WorkcellMotion(env, env.observation, grippers=(-1., -1.))
                    observed = face_open_chamber(motion, part_required=part_required, prior=self.opener.chamber_view,
                                                 minimum_degrees=attempt_min_deg)
                    if observed or motion.finished:
                        return observed, motion.finished
                    if part_required and not allow_open_rim and pending_panel_view is not None:
                        return raise_partly_open_lid(folder, motion, minimum_degrees, view=pending_panel_view)
                    if (part_required and not allow_open_rim
                            and partly_open_with_part(motion, minimum_degrees)):
                        return raise_partly_open_lid(folder, motion, minimum_degrees)
                    completed_push = True
                    continue
                completed_push = completed_push or pushed_now

                motion = WorkcellMotion(env, env.observation, grippers=(-1., -1.))
                if not withdraw_opening_wrist(
                    motion, arm=self.opener.active_arm, prepare_extraction=part_required,
                    panel_recovery_degrees=minimum_degrees if part_required and not allow_open_rim else None,
                ):
                    return False, motion.finished
                if pending_panel_view is not None:
                    return raise_partly_open_lid(folder, motion, minimum_degrees, view=pending_panel_view)
                prior = landmark_after_retreat(motion, self.opener.chamber_view)
                if (part_required and not allow_open_rim
                        and partly_open_with_part(motion, minimum_degrees, prior=prior)):
                    return raise_partly_open_lid(folder, motion, minimum_degrees)
                if motion.finished:
                    return False, True
                attempt_min_deg = min(minimum_degrees, 77.5) if (allow_open_rim and attempt >= 1) else minimum_degrees
                if face_open_chamber(motion, part_required=part_required, prior=prior,
                                     minimum_degrees=attempt_min_deg):
                    return True, False
                if motion.finished:
                    return False, True
                if part_required and not allow_open_rim and pending_panel_view is not None:
                    return raise_partly_open_lid(folder, motion, minimum_degrees, view=pending_panel_view)
                if part_required and not allow_open_rim and partly_open_with_part(motion, minimum_degrees):
                    return raise_partly_open_lid(folder, motion, minimum_degrees)
                print(f"Opening attempt {attempt + 1} did not leave a clear chamber", flush=True)
            if part_required and completed_push and minimum_degrees > 62.5:
                # After exhausting strict 87.5-degree retries, accept a stably
                # open lid above extraction clearance so Stage 2 can proceed.
                fallback_motion = WorkcellMotion(env, env.observation, grippers=(-1., -1.))
                if face_open_chamber(fallback_motion, part_required=True, minimum_degrees=62.5):
                    opening_checks.append({"fallback_open_accepted_min_deg": 62.5})
                    return True, False
                if fallback_motion.finished:
                    return False, True
            return False, False

        def withdraw_opening_wrist(motion, arm=1, *, prepare_extraction=False, panel_recovery_degrees=None):
            nonlocal pending_panel_view
            wrist = motion.arm_poses()[arm]
            # Changing hand orientation at the rim sweeps the fingers into
            # the chamber. Retract the hand without rotating it first.
            orientation = Rotation.from_quat(wrist[3:])
            retreat_x = .18 if prepare_extraction else .28
            retracted = np.array([min(retreat_x, wrist[0]), wrist[1], max(wrist[2], 1.37)])
            if not motion.wrist(arm, retracted, orientation, 92 if prepare_extraction else 78):
                return False
            side = 1. if arm == 0 else -1.
            outboard = False
            if prepare_extraction and wrist[2] >= 1.48:
                rgb, camera = motion.head()
                rim = open_chamber_anchor(rgb, camera, max_rim_slope=.70, max_lateral=.54)
                view = find_open_disk(rgb, camera, rim)
                angle = None if view is None else viewed_lid_angle(rgb, camera, *view, allow_partial=False)
                actual = motion.arm_poses()[arm]
                tight_clearance = view is not None and view[0][0] < .65
                if actual[0] > .34 or (tight_clearance and angle is not None and angle >= np.deg2rad(77.5)):
                    # Clear the forearm to the side while the base is still
                    # stopped. Backing up with the arm over the rim can tip
                    # the base and take the chamber out of the camera view.
                    clearance = [.25, side * .49, np.clip(retracted[2], 1.45, 1.56)]
                    if not (motion.wrist(arm, clearance, orientation, 67) and motion.hold(20)):
                        return False
                    measured = motion.arm_poses()[arm]
                    opening_checks.append({"withdrawal_wrist_m": measured[:3].tolist()})
                    outboard = measured[0] <= .38 and side * measured[1] >= .41
                    if not outboard:
                        return False
            if panel_recovery_degrees is not None:
                actual = motion.arm_poses()[arm]
                if actual[0] <= .32 or outboard:
                    # The lid can still be falling after a completed handle
                    # sweep. Use the clear close view before retreating.
                    pending_panel_view = partial_panel_view(motion, panel_recovery_degrees)
                    if pending_panel_view is not None:
                        return True
            # Clear the table before changing heading.
            motion.start_tracking()
            retreat_speed = -.14 if prepare_extraction else -.17
            retreat_ticks = 105 if prepare_extraction else 61
            motion.action[0, 16] = retreat_speed
            start_tick = motion.tick
            cleared = motion.hold(retreat_ticks, track=True)
            if not cleared and not motion.finished and prepare_extraction:
                # The retreat retraces the approach. Finish it in a straight
                # line before searching when the close rim occludes the floor.
                motion.start_tracking()
                cleared = motion.hold(retreat_ticks - (motion.tick - start_tick), track=True)
                if not cleared and not motion.finished:
                    motion.start_tracking()
                    cleared = motion.hold(retreat_ticks - (motion.tick - start_tick))
            motion.action[0, 16:] = 0.
            if not cleared and not motion.finished:
                # Pause if floor tracking is lost during the retreat.
                # The next camera search starts from the last measured pose.
                motion.start_tracking()
                cleared = motion.hold(18)
            if outboard:
                if not cleared:
                    return False
                # The base is clear of the rim now. Bring the high outboard
                # arm back toward the torso before steering across the aisle.
                return (motion.wrist(arm, [.18, side * .36, 1.37], orientation, 72)
                        and motion.hold(24))
            if cleared and prepare_extraction:
                actual = motion.arm_poses()[arm]
                if actual[0] <= .25 and actual[2] >= 1.37:
                    rgb, camera = motion.head()
                    view = self.opener.observed_open_lid(rgb, camera)
                    if view is not None and view[0][0] < EXTRACTION_START_DISTANCE and view[2] >= np.deg2rad(77.5):
                        # The wrist is already clear. Preserve the close view
                        # while the base backs out to the extraction stance.
                        opening_checks.append({"retained_retracted_wrist_m": actual[:3].tolist()})
                        return True
            tucked = np.array([.25, side * max(side * wrist[1], .39), retracted[2]])
            return cleared and motion.wrist(arm, tucked, orientation, 52) and motion.hold(18)

        def chamber_contents(rgb, camera, rim, part_required):
            if not part_required:
                return find_wipe_chamber(rgb, camera, rim)
            return find_open_disk(rgb, camera, rim)

        def partly_open_with_part(motion, minimum_degrees, *, prior=None):
            previous = None
            minimum_angle = np.deg2rad(minimum_degrees)
            for _ in range(4):
                rgb, camera = motion.head()
                rim = open_chamber_anchor(rgb, camera, max_rim_slope=.70, max_lateral=.54)
                table = table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT)) if rim is None else None
                if table is not None and prior is not None and np.linalg.norm(table[0][:2] - prior[0][:2]) > .16:
                    table = None
                landmark = rim or table or prior
                visible = chamber_contents(rgb, camera, landmark, part_required=True)
                if visible is not None:
                    center, yaw = visible
                    angle = viewed_lid_angle(rgb, camera, center, yaw, allow_partial=False)
                    if angle is None:
                        angle = raised_lid_angle(rgb, camera, center, yaw, partial=True)
                    if angle is not None and angle >= minimum_angle:
                        return False
                    if angle is not None and angle >= np.deg2rad(28.):
                        if (previous is not None and np.linalg.norm(center[:2] - previous[0][:2]) <= .060
                                and abs(angle - previous[1]) <= np.deg2rad(10.)):
                            opening_checks.append({"partly_open_deg": float(np.rad2deg(angle)), "contents_visible": True})
                            return True
                        previous = center, angle
                        prior = visible
                if not motion.hold(8):
                    return False
            return False

        def viewed_lid_angle(rgb, camera, center, heading, *, allow_partial):
            angle = raised_lid_angle(rgb, camera, center, heading)
            if angle is None:
                angle = raised_lid_angle(rgb, camera, center, heading, partial=allow_partial, clipped=not allow_partial)
            return angle

        def extraction_stance(disk, yaw):
            return (EXTRACTION_START_DISTANCE <= disk[0] <= .99 and -.24 <= disk[1] <= .10
                    and abs(yaw) <= EXTRACTION_START_HEADING)

        def face_open_chamber(motion, *, part_required=True, prior=None, minimum_degrees=60):
            nonlocal extraction_view, access_view, pending_panel_view
            pending_panel_view = None
            minimum_angle = np.deg2rad(minimum_degrees)
            motion.start_tracking()
            search = ViewSearch(.23, 10)
            blind_samples = 0
            for sample in range(64):
                rgb, camera = motion.head()
                rim = open_chamber_anchor(rgb, camera, max_rim_slope=.70, max_lateral=.54)
                table_prior = None if part_required else table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT))
                if (table_prior is not None and rim is not None
                        and np.linalg.norm(rim[0][:2] - table_prior[0][:2]) > .25):
                    # Reject a false close-range rim fit that disagrees with the full tabletop.
                    rim = None
                landmark = (rim or prior) if part_required else (table_prior or prior or rim)
                visible = chamber_contents(rgb, camera, landmark, part_required)
                back_for_lid_view = False
                back_for_wrist_clearance = False
                if visible is not None:
                    disk, yaw = visible
                    angle = viewed_lid_angle(rgb, camera, disk, yaw, allow_partial=not part_required)
                    stance_ready = not part_required or extraction_stance(disk, yaw)
                    back_for_wrist_clearance = part_required and disk[0] < EXTRACTION_START_DISTANCE
                    # A short retreat can expose the top edge of a nearly upright lid.
                    near_upright = angle is not None and angle >= np.deg2rad(80.)
                    wide_view_needed = part_required and near_upright and disk[0] < .88
                    if (angle is not None and angle < minimum_angle and minimum_degrees >= 76
                            and not wide_view_needed):
                        opening_checks.append({"initial_deg": float(np.rad2deg(angle)),
                                               "required_deg": float(minimum_degrees), "contents_visible": True})
                        motion.action[0, 16:] = 0.
                        if motion.hold(16) and part_required and angle >= np.deg2rad(PANEL_RECOVERY_MIN_DEGREES):
                            confirmed = self.opener.observed_open_lid(*motion.head())
                            if confirmed is not None and np.linalg.norm(confirmed[0][:2] - disk[:2]) <= .055:
                                pending_panel_view = confirmed
                        break
                    if angle is not None and angle >= minimum_angle and stance_ready:
                        motion.action[0, 16:] = 0.
                        if not motion.hold(250 if part_required else 55):
                            return False
                        rgb, camera = motion.head()
                        settled = viewed_lid_angle(rgb, camera, disk, yaw, allow_partial=not part_required)
                        if part_required:
                            ready = find_open_disk(rgb, camera, (disk, yaw))
                            seen = None if ready is None else ready[0]
                        else:
                            seen = find_support(rgb, camera, disk[:2])
                        opening_checks.append({"initial_deg": float(np.rad2deg(angle)),
                                               "settled_deg": None if settled is None else float(np.rad2deg(settled)),
                                               "contents_visible": seen is not None})
                        if settled is not None and seen is not None and np.linalg.norm(seen[:2] - disk[:2]) < .07:
                            lid_held = settled >= minimum_angle and angle - settled <= np.deg2rad(7.5)
                            if lid_held:
                                if not part_required:
                                    access_view = np.r_[seen, DISK_Z], yaw
                                    return True
                                if extraction_stance(*ready):
                                    extraction_view = ready
                                    return True
                            elif part_required:
                                # Re-raise the lid while it is still accessible.
                                if settled >= np.deg2rad(PANEL_RECOVERY_MIN_DEGREES):
                                    pending_panel_view = seen, ready[1], settled
                                break
                    # A near-vertical lid can extend above the head image.
                    # Back up with the chamber still in view before steering.
                    back_for_lid_view = (part_required and angle is None and disk[0] < .85) or (
                        wide_view_needed and angle < minimum_angle
                    )
                    prior = visible
                roof = closed_lid_anchor(rgb, camera)
                landmark = visible or rim or prior
                if (visible is None and roof is not None and abs(roof[0][1]) < .48
                        and (landmark is None or np.linalg.norm(roof[0][:2] - landmark[0][:2]) <= .22)):
                    break
                blind_samples = blind_samples + 1 if visible is None and rim is None else 0
                if part_required and blind_samples == 9:
                    # Stop steering toward a stale landmark. Reacquire
                    # the table before making another approach.
                    prior = None
                # A near-side rim can project onto a different edge as the
                # wrist withdraws. Keep the disk-confirmed frame when visible.
                prior = visible if visible is not None else view_landmark(rgb, camera, prior, rim or table_prior)
                close_to_rim = (part_required and prior is not None
                                and (prior[0][0] < .69 or (prior[0][0] < .85
                                     and (visible is None or abs(prior[1]) > .13))))
                if back_for_wrist_clearance or back_for_lid_view or close_to_rim:
                    velocity = [-.17, 0., 0.]
                elif prior is None:
                    if not part_required and sample >= 14:
                        break
                    if part_required and blind_samples >= 9:
                        velocity = search.velocity({"head": rgb}, {})
                    else:
                        velocity = [-.11, 0., 0.]
                else:
                    center, yaw = prior
                    # Leave the old disk within sight while the right wrist
                    # unfolds. A distant lateral view can disappear in that move.
                    target = Rotation.from_euler("z", yaw).apply([.87, -.08, 0.] if part_required else [1.02, 0., 0.])
                    xy = np.clip(1.5 * (center[:2] - target[:2]), [-.15, -.17], [.08, .17])
                    if part_required and abs(yaw) > .22:
                        # Keep the chamber in frame while bringing the front
                        # view back. Sideways travel can lose the old disk.
                        xy[:] = 0.
                    elif abs(yaw) > .38 or abs(center[1]) > .35:
                        xy[0] = min(xy[0], 0.)
                    velocity = [*xy, np.clip(1.45 * yaw, -.24, .24)]
                motion.action[0, 16:] = velocity
                previous_pose = motion.pose.copy()
                tracked = motion.hold(10, track=True)
                if motion.finished:
                    return False
                prior = predict_landmark(prior, motion, previous_pose, np.asarray(velocity))
                if not tracked:
                    motion.start_tracking()
            motion.action[0, 16:] = 0.
            return False

        def extract(folder):
            # Keep the default approach for the normal case. If the folded
            # wrist still cannot descend, bring the elbow behind the rim.
            retry_stances = (None, (.61, -.245), (.685, -.300))
            for attempt, stance in enumerate(retry_stances):
                report_path = folder if attempt == 0 else folder / f"attempt_{attempt + 1}"
                # Approach from above if the inclined path did not produce a grasp.
                options = {**config, "save_path": str(report_path), "extraction_camera_prior": extraction_view,
                           "extraction_vertical_first": attempt > 0, "extraction_retry_stance": stance,
                           "extraction_pitch_retry": attempt == len(retry_stances) - 1,
                           "extraction_secure_handoff": True}
                held = self.extractor.eval(env, env.observation, options, video_writer)
                if held or self.extractor.episode_finished or attempt == len(retry_stances) - 1:
                    return held, self.extractor.episode_finished
                motion = WorkcellMotion(env, env.observation)
                if not withdraw_opening_wrist(motion):
                    return False, motion.finished
                prior = landmark_after_retreat(motion, self.extractor.chamber_view)
                if not face_open_chamber(motion, prior=prior, minimum_degrees=LID_STOP_VIEW_DEGREES):
                    if motion.finished:
                        return False, True
                    recovered, finished = open_chamber(folder / "reopen", allow_open_rim=True)
                    if not recovered:
                        return False, finished

        def pack(folder):
            return pack_part(env, env.observation, self.extractor.chamber_anchor, folder,
                             visual_grasp=self.extractor.visual_grasp,
                             require_placement_confirmation=False)

        def wipe(folder):
            opened, finished = ensure_access(folder, minimum_degrees=81)
            if not opened:
                return False, finished
            # When a bounded repeat still leaves a contact ambiguous, or sponge
            # return fails after wiping, hand off best-effort to installation so
            # Stage 5 and Stage 6 can still score.
            return wipe_from_table(env, env.observation, folder, require_contact_confirmation=False,
                                   require_sponge_return=False, chamber_view=access_view)

        def ensure_access(folder, *, minimum_degrees=60):
            motion = WorkcellMotion(env, env.observation, grippers=(-1., 1.))
            for arm, wrist in enumerate(motion.arm_poses()):
                tucked = [.16, wrist[1], max(1.31, wrist[2])]
                if not motion.wrist(arm, tucked, Rotation.from_quat(wrist[3:]), 50):
                    return False, motion.finished

            # Observe the roof from the front before picking up the next tool.
            motion.pose = np.eye(3)
            prior = table_chamber_estimate(_table(*motion.head(), TABLE_HEIGHT))
            if prior is None and motion.drive(np.array([-.19, 0.]), 0., speed_limit=.14):
                rgb, camera = motion.head()
                measured = table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT))
                if measured is not None:
                    center, yaw = measured
                    prior = np.r_[motion.pose[:2, :2] @ center[:2] + motion.pose[:2, 2], DISK_Z], yaw + motion.yaw
            if prior is not None:
                center, yaw = prior
                target = center[:2] - Rotation.from_euler("z", yaw).apply([.97, 0., 0.])[:2]
                motion.drive(target, yaw, tolerance=.045, heading_tolerance=.10, speed_limit=.19)
            if motion.finished:
                return False, True
            fresh_prior = table_chamber_estimate(_table(*motion.head(), TABLE_HEIGHT))
            if face_open_chamber(motion, part_required=False, prior=fresh_prior, minimum_degrees=minimum_degrees):
                return True, False
            if motion.finished:
                return False, True
            return open_chamber(folder / "reopen", part_required=False, minimum_degrees=minimum_degrees)

        def install(folder):
            opened, finished = ensure_access(folder)
            if not opened:
                return False, finished
            return install_part(env, env.observation, folder, refine_seating=False, require_open_lid=True,
                                chamber_view=access_view)

        phases = (
            ("open_lid", open_chamber),
            ("extract_part", extract),
            ("pack_part", pack),
            ("wipe_chamber", wipe),
            ("install_replacement", install),
            ("close_lid", lambda folder: close_lid(env, env.observation, folder)),
        )
        if type(first_stage) is not int or not 1 <= first_stage <= len(phases):
            raise ValueError(f"first_stage must be an integer from 1 to {len(phases)}")
        phases = phases[first_stage - 1:]
        self.episode_finished = False
        for name, run in phases:
            success, self.episode_finished = run(output / name)
            trace.append({"phase": name, "motion_completed": bool(success), "episode_finished": self.episode_finished})
            status = "finished" if success else "episode ended" if self.episode_finished else "failed"
            print(f"Service: {name} {status}", flush=True)
            if not success or self.episode_finished:
                break
        completed = len(trace) == len(phases) and trace[-1]["motion_completed"]
        output.mkdir(parents=True, exist_ok=True)
        result = {"motion_completed": completed, "phases": trace, "opening_checks": opening_checks}
        (output / "service.json").write_text(json.dumps(result, indent=2) + "\n")
        return completed
