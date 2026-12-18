"""Run the complete chamber service through the Galbot camera policy interface."""

import json
from pathlib import Path

import numpy as np
from policy.base import BasePolicy
from scipy.spatial.transform import Rotation

from astra.perception.localization import _table
from astra.perception.view_search import ViewSearch
from bench_survey import BenchSurvey
from stage1_rgb_push import (
    PANEL_RECOVERY_MIN_DEGREES,
    LidPushPolicy,
    closed_lid_anchor,
    open_with_both_hands,
    raised_lid_angle,
)
from stage2_extract import (
    DISK_Z,
    EXTRACTION_START_DISTANCE,
    EXTRACTION_START_HEADING,
    ExtractPartPolicy,
    find_open_disk,
    find_support,
    lift_out_part,
    open_chamber_anchor,
)
from stage3_pack import pack_and_pick_up_sponge, pack_part
from stage4_sponge_pickup import LEFT_READY, SPONGE_PARK, put_back_sponge, wipe_from_table
from stage4_wipe import SPONGE_IN_HAND, TABLE_HEIGHT, find_wipe_chamber, table_chamber_estimate, wipe_with_left_hand
from stage5_install import (
    INSTALL_STANCE_IN_CHAMBER,
    install_new_part,
    install_part,
    reach_over_new_part,
    lower_around_new_part,
    take_new_part,
    TAKE_TURNS,
    wait_over_new_part,
)
from stage6_close import PARK_RIGHT, close_lid, close_lid_from_the_side, head_for_the_side, side_stance
from motion_curves import pointing, seen_from, wrap
import workcell_motion
from workcell_motion import WorkcellMotion


ENTRY_VIA_READY = True       # the sponge goes in through the lowered left ready pose
LOWER_DURING_WIPE = True     # right hand down around the new part's handle during the last face
NEW_PART_BOX = np.array([-.184, -.532])    # chamber frame: where the box of the new part stands when it is not seen


def fast_service(env, observation, report):
    """Run the six stages with both hands at work at once, guided by the cameras; ``report`` gets what happened.

    The left hand wipes the chamber with the sponge while the right one waits over the new part, which it takes when
    the wiping is done; the left hand keeps the sponge until the lid is closed. Returns the first stage that the
    phases of ServiceWorkbench have to take over (7 when none has to) and the motion, whose ``finished`` tells whether
    the episode is over. ``report["sponge_in_hand"]`` tells whether the left hand then still holds the sponge.
    """
    motion = WorkcellMotion(env, observation)
    part, survey = {}, BenchSurvey()
    report["sponge_in_hand"] = False
    if workcell_motion.TIMELINE:
        report["timeline"] = motion.timeline
    problem = open_with_both_hands(motion, lambda: lift_out_part(motion, part, blend=True), LEFT_READY, survey=survey)
    report.update(open_problem=problem, part=part)
    if motion.finished or problem is not None or not part.get("held"):
        return 7 if motion.finished else 1, motion
    box, sponge = survey.box(), survey.sponge()
    report["bench"] = {"box": None if box is None else box.tolist(),
                       "sponge": None if sponge is None else [sponge[0].tolist(), sponge[1]]}
    if box is None or sponge is None:
        return 3, motion
    pack = pack_and_pick_up_sponge(motion, box, *sponge)
    report["pack"] = pack
    report["sponge_in_hand"] = pack["sponge_held"]
    if motion.finished or not pack["sponge_held"]:
        return 7 if motion.finished else 4, motion
    tray = survey.tray()
    tray = NEW_PART_BOX if tray is None else tray
    new, turn, carried, placed = {}, {}, {}, {}

    def reach(stance):
        turn["now"] = yield from reach_over_new_part(motion, tray, stance)

    def along(stance, last):
        turn["now"] = wait_over_new_part(motion, tray, stance, take=last)

    def take(clear):
        # Out of its box and on over the support while the robot goes there, once the sponge is out of the chamber,
        # and on down to set it in without stopping over the support.
        carried["over"] = yield from take_new_part(motion, new, tray, turn["now"], stance=INSTALL_STANCE_IN_CHAMBER,
                                                   clear=clear, lowered=turn.get("lowered", False))
        if carried["over"] is not None:
            yield from install_new_part(motion, placed, stance=INSTALL_STANCE_IN_CHAMBER, over=carried["over"],
                                        leave=lambda: head_for_the_side(motion))

    def lower():
        if LOWER_DURING_WIPE and turn.get("now") in TAKE_TURNS:
            yield from lower_around_new_part(motion, tray, turn["now"])
            turn["lowered"] = True

    felt = wipe_with_left_hand(motion, on_the_way=LEFT_READY[-1:] if ENTRY_VIA_READY else (), right_hand=reach, take_along=along,
                               after_wiping=take, park=SPONGE_PARK, before_wiped=lower)
    report.update(wipe=felt, new_part=new, new_part_box=np.asarray(tray).tolist())
    report["sponge_in_hand"] = not felt["sponge_lost"]
    if motion.finished or not new.get("held"):
        return 7 if motion.finished else 5, motion
    if carried.get("over") is None:
        motion.send(0, [SPONGE_PARK], frame="base", speed=1., turn=2.5, joint_speed=1.4)
        motion.travel(*INSTALL_STANCE_IN_CHAMBER, speed=.9, acceleration=2.)
        motion.run(install_new_part(motion, placed, stance=INSTALL_STANCE_IN_CHAMBER,
                                    leave=lambda: head_for_the_side(motion)))
    report["install"] = placed
    if motion.finished:
        return 7, motion
    closed = {}
    dropped = {}
    motion.run(close_lid_from_the_side(motion, closed, under_way=bool(placed.get("rising"))),
               *([drop_sponge(motion, dropped, pack["hand_rolled"])] if SPONGE_DROP and report.get("sponge_in_hand") else []))
    report["close"] = closed
    if dropped:
        report["sponge_drop"] = dropped
        report["sponge_in_hand"] = not dropped.get("dropped")
    if motion.finished:
        return 7, motion
    if closed.get("lid_down"):
        # The hand went all the way down with the lid. (From beside the chamber the camera check below cannot see
        # the front edge of the lid.)
        return 7, motion
    park_right_arm(motion)
    motion.run(motion.until(lambda: motion.arrived(1, .03, .2), 2.))
    shut = closed_lid_anchor(*motion.head()) is not None
    report["lid_seen_closed"] = shut
    return 7 if shut else 6, motion


def plain(value):
    """JSON form of a value in a report: arrays as lists, rotations as quaternions, anything else as text."""
    if isinstance(value, Rotation):
        return value.as_quat().tolist()
    array = np.asarray(value)
    return repr(value) if array.dtype == object else array.tolist()


# The organisers want the sponge back on the table after the wipe (no point for it). From beside the chamber, where the
# right hand closes the lid, the left hand can reach over the near side of the empty box of the new part, but only from
# another posture than the one it holds the sponge in: it changes over on the robot's turn to there, through wrist
# poses (base frame) from the forward kinematics of a joint blend from the park posture (the arm model keeps 10 deg of
# joint room on them), to 35 cm above the drop. Once the robot stands there it lays the sponge down as it took it,
# the fingers 34 deg down, which holds the black side flat and down, and lets go some 4 cm over the floor of the box;
# it keeps the sponge unless it got there. A sponge held the other way round goes with the hand rolled by half a turn.
SPONGE_DROP = True                                               # back onto the table, face down, while the lid closes
SPONGE_DROP_CENTER = np.array([-.20, -.50, .78])                 # chamber frame, the box floor some 4 cm below it
SPONGE_DROP_DOWN = 34.                                           # deg of the fingers below horizontal; flat at 34
PREDROP_WAYS = ((((.256, .605, 1.417), (-.3046, .771, .5171, .2129)), ((.355, .469, 1.391), (-.155, .8787, .4022, .2051)),
                 ((.389, .32, 1.355), (.0258, .9448, .2983, .1331)), ((.361, .183, 1.321), (.2255, .9484, .2223, .018)),
                 ((.287, .08, 1.3), (.428, .8777, .1847, -.1114)), ((.188, .023, 1.296), (.6147, .7326, .1879, -.224))),
                (((.256, .605, 1.417), (-.1272, .6394, .7332, .1932)), ((.355, .469, 1.393), (.1274, .5287, .8002, .2529)),
                 ((.39, .319, 1.358), (.3058, .3449, .8242, .3289)), ((.362, .182, 1.325), (.381, .132, .8131, .4198)),
                 ((.287, .079, 1.303), (.3478, -.0605, .7786, .5188)), ((.188, .023, 1.296), (.224, -.1879, .7326, .6147))))
PREDROP_TURN = 50.                                               # deg of the turn left when the arm sets off
DROP_SPEED = .8                                                  # m/s down the last 35 cm


def sponge_drop_wrist(rolled=False):
    """Wrist pose (chamber frame) that holds the sponge flat, black side down, over the new part's box."""
    rotation = pointing(SPONGE_DROP_DOWN, 0., 180. if rolled else 0.)
    return SPONGE_DROP_CENTER - rotation.apply(SPONGE_IN_HAND[int(rolled)][0]), rotation


def drop_sponge(motion, report, rolled=False):
    """Behaviour: on the robot's turn to beside the chamber to close the lid, bring the sponge in the left hand over
    the box of the new part and, once the robot stands there, down to let it fall in; then back up."""
    stance = side_stance()
    if not (yield from motion.until(lambda: abs(wrap(motion.stance[2] - stance[2])) < np.deg2rad(PREDROP_TURN), 6.)):
        return
    ways = [(np.asarray(p), Rotation.from_quat(q)) for p, q in PREDROP_WAYS[int(rolled)]]
    motion.send(0, ways, frame="base", speed=1., turn=2.5, joint_speed=1.4)
    if not (yield from motion.until(lambda: motion.standing_at(stance, .03) and motion.arrived(0, .03, .3), 4.)):
        report["late"] = True
        return
    report["over_s"] = round(motion.tick / 50., 2)
    motion.send(0, [sponge_drop_wrist(rolled)], speed=DROP_SPEED, joint_speed=1.4)
    if not (yield from motion.until(lambda: motion.arrived(0, .015, .15), 1.5)):
        report["missed"] = True
        return
    report["reached_s"] = round(motion.tick / 50., 2)
    motion.grip_to(0, 1.)
    report["dropped"] = True
    yield from motion.wait(.25)
    motion.send(0, ways[-1:], frame="base", speed=.8)
    yield from motion.until(lambda: motion.arrived(0, .03, .3), 2.)


def park_right_arm(motion):
    motion.send(1, [(np.asarray(PARK_RIGHT[:3]), Rotation.from_quat(PARK_RIGHT[3:]))], frame="base", speed=1.,
                turn=2.5, joint_speed=1.4)


def return_sponge(motion, pack, report):
    """Lay the sponge in the left hand back where it was taken from, with the right arm out of the way."""
    park_right_arm(motion)
    back = {}
    motion.run(put_back_sponge(motion, back, pack["sponge_center"], pack["sponge_heading_rad"], pack["stance"],
                               pack["hand_rolled"]))
    report["sponge_returned"] = bool(back.get("returned"))
    report["sponge_in_hand"] = False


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
        lid_confirmed_open = False
        left_arm_held_for_pack = False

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

        def open_chamber(folder, *, part_required=True, allow_open_rim=False, minimum_degrees=82.5):
            nonlocal pending_panel_view, extraction_view, lid_confirmed_open, left_arm_held_for_pack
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
                parallel_extract = (attempt == 0 and part_required and not allow_open_rim)
                if parallel_extract:
                    # Use the standalone lift's stationary base until the
                    # handle clears, then hand straight off to Stage 2 without
                    # backing up or retracting the left arm yet.
                    options["lid_push_handoff"] = False
                    options["lid_push_bridge_occlusions"] = True
                    options["lid_push_full_height"] = True
                    options["lid_push_parallel_extract"] = True
                pushed_now = self.opener.push_once(env, env.observation, options, video_writer)
                if self.opener.episode_finished:
                    return False, True
                if parallel_extract and pushed_now and self.opener.active_arm == 0:
                    # Right arm is already open & outboard in VERTICAL_GRASP_QUAT while
                    # the lid rests against its rear stop; check the exposed disk directly
                    # using Stage 1's tracked chamber prior when close to the rim.
                    check_motion = WorkcellMotion(env, env.observation, grippers=(-1., 1.))
                    rgb, camera = check_motion.head()
                    rim = open_chamber_anchor(rgb, camera, max_rim_slope=.75, max_lateral=.54)
                    landmark = rim or self.opener.chamber_view
                    view = find_open_disk(rgb, camera, landmark)
                    if view is None:
                        check_motion.action[0, 16:] = [-.38, 0., 0.]
                        check_motion.hold(16)
                        check_motion.action[0, 16:] = 0.
                        check_motion.hold(6)
                        rgb, camera = check_motion.head()
                        rim = open_chamber_anchor(rgb, camera, max_rim_slope=.75, max_lateral=.54)
                        prior = landmark_after_retreat(check_motion, self.opener.chamber_view)
                        view = find_open_disk(rgb, camera, rim or prior)
                    if view is not None:
                        angle = viewed_lid_angle(rgb, camera, *view, allow_partial=True)
                        # Close-up open lid at ~90 deg extends past top of frame (angle None)
                        # or shows >=65 deg partial panel; verify lid roof is NOT closed.
                        roof = closed_lid_anchor(rgb, camera)
                        lid_closed = roof is not None and np.linalg.norm(roof[0] - view[0][:2]) <= .20
                        if not lid_closed and (angle is None or angle >= np.deg2rad(65.)):
                            extraction_view = view
                            lid_confirmed_open = True
                            left_arm_held_for_pack = True
                            opening_checks.append({
                                "parallel_extract_handoff": True,
                                "disk_m": view[0].tolist(),
                                "lid_deg": None if angle is None else float(np.rad2deg(angle)),
                            })
                            return True, False
                        opening_checks.append({
                            "parallel_extract_rejected": True,
                            "lid_closed": bool(lid_closed),
                            "lid_deg": None if angle is None else float(np.rad2deg(angle)),
                        })
                    else:
                        opening_checks.append({"parallel_extract_disk_not_found": True})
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
            if not motion.wrist(arm, retracted, orientation, 42 if prepare_extraction else 38):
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
                    if not (motion.wrist(arm, clearance, orientation, 36) and motion.hold(8)):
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
            # Tuck the cleared arm toward the torso simultaneously while backing out.
            tuck_goal = (
                np.array([.18, side * .36, 1.37]) if outboard
                else np.array([.22, side * max(side * wrist[1], .39), retracted[2]])
            )
            motion.start_wrists([(arm, tuck_goal, orientation)], 42)
            # Clear the table before changing heading.
            motion.start_tracking()
            retreat_speed = -.42 if prepare_extraction else -.46
            retreat_ticks = 48 if prepare_extraction else 32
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
                cleared = motion.hold(12)
            return cleared and motion.finish_wrists() and motion.hold(8)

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
            nonlocal extraction_view, access_view, pending_panel_view, lid_confirmed_open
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
                        if not motion.hold(58 if part_required else 24):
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
                                if settled >= np.deg2rad(82.5):
                                    lid_confirmed_open = True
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
                    velocity = [-.32, 0., 0.]
                elif prior is None:
                    if not part_required and sample >= 14:
                        break
                    if part_required and blind_samples >= 9:
                        velocity = search.velocity({"head": rgb}, {})
                    else:
                        velocity = [-.22, 0., 0.]
                else:
                    center, yaw = prior
                    # Leave the old disk within sight while the right wrist
                    # unfolds. A distant lateral view can disappear in that move.
                    target = Rotation.from_euler("z", yaw).apply([.87, -.08, 0.] if part_required else [1.02, 0., 0.])
                    xy = np.clip(2.4 * (center[:2] - target[:2]), [-.30, -.34], [.18, .34])
                    if part_required and abs(yaw) > .22:
                        # Keep the chamber in frame while bringing the front
                        # view back. Sideways travel can lose the old disk.
                        xy[:] = 0.
                    elif abs(yaw) > .38 or abs(center[1]) > .35:
                        xy[0] = min(xy[0], 0.)
                    velocity = [*xy, np.clip(2.4 * yaw, -.46, .46)]
                motion.action[0, 16:] = velocity
                previous_pose = motion.pose.copy()
                tracked = motion.hold(6, track=True)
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
                # Always approach vertically first so the gripper descends straight
                # onto the handle without sweeping sideways against the disk rim.
                options = {**config, "save_path": str(report_path), "extraction_camera_prior": extraction_view,
                           "extraction_vertical_first": True, "extraction_retry_stance": stance,
                           "extraction_pitch_retry": attempt == len(retry_stances) - 1,
                           "extraction_keep_left_arm": left_arm_held_for_pack and attempt == 0,
                           "extraction_secure_handoff": True}
                held = self.extractor.eval(env, env.observation, options, video_writer)
                if held or self.extractor.episode_finished or attempt == len(retry_stances) - 1:
                    return held, self.extractor.episode_finished
                motion = WorkcellMotion(env, env.observation)
                if not withdraw_opening_wrist(motion):
                    return False, motion.finished
                prior = landmark_after_retreat(motion, self.extractor.chamber_view)
                if not face_open_chamber(motion, prior=prior, minimum_degrees=82.5):
                    if motion.finished:
                        return False, True
                    recovered, finished = open_chamber(folder / "reopen", allow_open_rim=True)
                    if not recovered:
                        return False, finished

        def pack(folder):
            return pack_part(env, env.observation, self.extractor.chamber_anchor, folder,
                             visual_grasp=self.extractor.visual_grasp,
                             vertical_grasp=self.extractor.vertical_grasp,
                             require_placement_confirmation=False)

        def wipe(folder):
            if not lid_confirmed_open:
                opened, finished = ensure_access(folder, minimum_degrees=81)
                if not opened:
                    return False, finished
            # When a bounded repeat still leaves a contact ambiguous, or sponge
            # return fails after wiping, hand off best-effort to installation so
            # Stage 5 and Stage 6 can still score.
            return wipe_from_table(env, env.observation, folder, require_contact_confirmation=False,
                                   require_sponge_return=False,
                                   chamber_view=None if lid_confirmed_open else access_view)

        def ensure_access(folder, *, minimum_degrees=60):
            motion = WorkcellMotion(env, env.observation, grippers=(-1., 1.))
            arm_targets = [
                (arm, [.16, wrist[1], max(1.31, wrist[2])], Rotation.from_quat(wrist[3:]))
                for arm, wrist in enumerate(motion.arm_poses())
            ]
            motion.start_wrists(arm_targets, 30)

            # Observe the roof from the front before picking up the next tool.
            motion.pose = np.eye(3)
            prior = table_chamber_estimate(_table(*motion.head(), TABLE_HEIGHT))
            if prior is None and motion.drive(np.array([-.19, 0.]), 0., speed_limit=.42):
                rgb, camera = motion.head()
                measured = table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT))
                if measured is not None:
                    center, yaw = measured
                    prior = np.r_[motion.pose[:2, :2] @ center[:2] + motion.pose[:2, 2], DISK_Z], yaw + motion.yaw
            if prior is not None:
                center, yaw = prior
                target = center[:2] - Rotation.from_euler("z", yaw).apply([.97, 0., 0.])[:2]
                motion.drive(target, yaw, tolerance=.045, heading_tolerance=.10, speed_limit=.50)
            if not motion.finish_wrists() or motion.finished:
                return False, motion.finished
            fresh_prior = table_chamber_estimate(_table(*motion.head(), TABLE_HEIGHT))
            if face_open_chamber(motion, part_required=False, prior=fresh_prior, minimum_degrees=minimum_degrees):
                return True, False
            if motion.finished:
                return False, True
            return open_chamber(folder / "reopen", part_required=False, minimum_degrees=minimum_degrees)

        def install(folder):
            if not lid_confirmed_open:
                opened, finished = ensure_access(folder)
                if not opened:
                    return False, finished
            ok, finished = install_part(
                env, env.observation, folder, refine_seating=False, require_open_lid=True,
                chamber_view=None if lid_confirmed_open else access_view,
            )
            if not ok and not finished and lid_confirmed_open:
                # Fallback safety: if the lid somehow dropped during wiping, verify/reopen and retry.
                opened, finished = ensure_access(folder / "recheck")
                if not opened:
                    return False, finished
                return install_part(env, env.observation, folder / "retry", refine_seating=False,
                                    require_open_lid=True, chamber_view=access_view)
            return ok, finished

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
        self.episode_finished = False
        fast = {}
        if first_stage == 1:
            first_stage, motion = fast_service(env, env.observation, fast)
            self.episode_finished = motion.finished
            trace.append({"phase": "fast", "handed_over_at_stage": first_stage, "episode_finished": motion.finished})
            print(f"Service: fast stages {'ended the episode' if motion.finished else f'handed over at stage {first_stage}'}",
                  flush=True)
            if not motion.finished and fast["sponge_in_hand"] and first_stage >= 5:
                # Once the lid is closed, or when the phases below need the left hand.
                return_sponge(motion, fast["pack"], fast)
                self.episode_finished = motion.finished
        phases = phases[first_stage - 1:] if not self.episode_finished else ()
        for name, run in phases:
            success, self.episode_finished = run(output / name)
            trace.append({"phase": name, "motion_completed": bool(success), "episode_finished": self.episode_finished})
            status = "finished" if success else "episode ended" if self.episode_finished else "failed"
            print(f"Service: {name} {status}", flush=True)
            if not success or self.episode_finished:
                break
        legacy = [entry for entry in trace if "motion_completed" in entry]
        if phases:
            completed = len(legacy) == len(phases) and legacy[-1]["motion_completed"]
        else:
            completed = "closed_at_s" in fast.get("close", {})
        output.mkdir(parents=True, exist_ok=True)
        result = {"motion_completed": completed, "phases": trace, "opening_checks": opening_checks,
                  "fast": json.loads(json.dumps(fast, default=plain))}
        (output / "service.json").write_text(json.dumps(result, indent=2) + "\n")
        return completed
