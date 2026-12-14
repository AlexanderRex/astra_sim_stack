"""Close the lid with the left hand from the side of the worktable."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from stage1_rgb_push import closed_lid_anchor
from stage2_extract import find_disk, find_front_yaw, open_chamber_anchor
from workcell_motion import WorkcellMotion


# The left wrist poses are expressed relative to the visible chamber support.
START_BASE = (.119, .702, -1.486)
PRECONTACT = ((.522, .275, .421), (.700, .689, -.027, .188))
FIRST_CONTACT = ((.479, .283, .466), (.771, .598, -.064, .209))
PUSH_PATH = (
    ((.316, .286, .469), (.777, .587, -.068, .214), 82),
    ((.126, .267, .387), (.838, .522, -.001, .156), 81),
    ((.075, .260, .264), (.855, .504, .096, .076), 63),
    ((.106, .257, .405), (.764, .621, -.008, .178), 58),
)
READY_VIEW = np.array([.690, -.171])
READY_STANCE_VIEW = READY_VIEW + [.015, -.010]
PARK_RIGHT = (.255, -.398, 1.427, .339, .863, -.367, .078)
# Wrist targets and lateral speeds five control ticks apart, starting at contact.
READY_PRESS = (
    ((.3199, .3390, 1.4271, .1643, .9622, .0852, .1997), -.0141),
    ((.3242, .3373, 1.4216, .1584, .9630, .0956, .1960), -.2199),
    ((.3218, .3369, 1.4246, .1617, .9619, .0953, .1990), -.4046),
    ((.3159, .3354, 1.4286, .1775, .9583, .0876, .2064), -.5330),
    ((.3143, .3355, 1.4257, .1804, .9576, .0908, .2056), -.5144),
    ((.3142, .3361, 1.4241, .1801, .9578, .0930, .2037), -.3227),
    ((.3142, .3236, 1.4143, .2047, .9543, .0995, .1936), -.4011),
    ((.3142, .3155, 1.4044, .2238, .9519, .1028, .1821), -.4690),
    ((.3148, .3003, 1.3773, .2561, .9485, .1069, .1524), -.3022),
    ((.3143, .2907, 1.3411, .2767, .9484, .1023, .1162), -.1793),
    ((.3125, .2797, 1.3003, .2969, .9455, .1085, .0778), -.1089),
    ((.3094, .2748, 1.2556, .3057, .9457, .1061, .0317), -.0625),
    ((.3120, .2746, 1.2270, .3043, .9461, .1108, -.0005), -.0271),
    ((.3121, .2753, 1.2200, .3005, .9459, .1221, -.0081), -.0142),
    ((.3212, .2837, 1.2488, .2644, .9542, .1384, .0231), -.0073),
    ((.3252, .3060, 1.3335, .1830, .9688, .1217, .1145), -.0028),
    ((.3203, .3121, 1.3550, .1621, .9703, .1202, .1336), 0.),
)


def chamber_from_view(rgb, camera, *, near=None):
    """Measure the cavity center and the inward normal of the visible side."""
    anchor = open_chamber_anchor(rgb, camera, max_rim_slope=.65, max_lateral=.42, near=near)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    disk = find_disk(gray, camera, near=near)
    if anchor is not None:
        if disk is not None and np.linalg.norm(disk[:2] - anchor[0][:2]) <= .12:
            return disk, anchor[1]
        return anchor
    if disk is None:
        return None
    yaw = find_front_yaw(gray, camera, disk)
    return None if yaw is None else (disk, yaw)


def close_lid(env, observation, output, *, side_spawn=False, ready=False):
    motion = WorkcellMotion(env, observation, grippers=(1., 1.))
    trace = []

    def clear_arms():
        for arm in (1, 0):
            wrist = motion.arm_poses()[arm]
            q = Rotation.from_quat(wrist[3:])
            withdrawn = np.array([.15, wrist[1], wrist[2]])
            raised = np.array([.15, wrist[1], max(wrist[2], 1.34)])
            if not (motion.wrist(arm, withdrawn, q, 45) and motion.wrist(arm, raised, q, 36)):
                return False
        return park_right()

    def park_right():
        position = np.asarray(PARK_RIGHT[:3])
        orientation = Rotation.from_quat(PARK_RIGHT[3:])
        return motion.wrist(1, position, orientation, 55) and motion.hold(12)

    def approach_side(front):
        center, heading = front
        room = Rotation.from_euler("z", heading).as_matrix()[:2, :2]
        aisle = ((-1.08, .15, 0.), (-1.08, .77, -.56), (-.66, 1.01, -1.02),
                 (-.12, 1.02, -1.43), (.105, .76, -1.486))
        for x, y, relative_yaw in aisle:
            goal = center[:2] + room @ np.array([x, y])
            if not motion.drive(goal, heading + relative_yaw, tolerance=.044,
                                heading_tolerance=.11, speed_limit=.25):
                return None
        # Use the front observation and camera odometry to associate the
        # first side measurement before resetting the local frame.
        prior = motion.relative_xy(center[:2])
        motion.pose = np.eye(3)
        motion.start_tracking()
        return prior

    def side_alignment(side, contact):
        center, inward = side
        heading = inward + np.pi / 2
        yaw = heading + START_BASE[2]
        if contact:
            relative_target = Rotation.from_euler("z", yaw).apply([*READY_STANCE_VIEW, 0.])
            return center[:2] - relative_target[:2], yaw
        rotation = Rotation.from_euler("z", heading)
        return center[:2] + rotation.apply([*START_BASE[:2], 0.])[:2], yaw

    def associated_side(center, inward, radius):
        rgb, camera = motion.head()
        for near in (center[:2], None):
            observed = chamber_from_view(rgb, camera, near=near)
            if (observed is not None and np.linalg.norm(observed[0][:2] - center[:2]) <= radius
                    and abs(observed[1] - inward) <= .11):
                return observed
        return None

    def reacquire_stationary_side(side):
        center, inward = side
        stationary = []
        for _ in range(10):
            observed = chamber_from_view(*motion.head())
            if (observed is not None and np.linalg.norm(observed[0][:2] - center[:2]) <= .18
                    and abs(observed[1] - inward) <= .12):
                matches = sum(np.linalg.norm(observed[0][:2] - earlier[0][:2]) <= .032
                              and abs(observed[1] - earlier[1]) <= .057 for earlier in stationary)
                if matches >= 2:
                    trace.append({"tick": motion.tick, "reacquired_closing_side_m": observed[0].tolist(),
                                  "reacquired_closing_side_yaw_rad": observed[1]})
                    return observed
                stationary.append(observed)
            if not motion.hold(6):
                break
        return None

    def align_from_side(side, *, contact=False, allow_correction=True):
        """Approach with the visible side rim in the loop and confirm after stopping."""
        for _ in range(48):
            center, inward = side
            shift, yaw = side_alignment(side, contact)
            if np.linalg.norm(shift) <= .033 and abs(yaw) <= .085:
                break
            speed = np.clip(1.3 * shift, -.085, .085)
            if abs(yaw) > .14:
                speed[:] = 0.
            motion.action[0, 16:] = [*speed, np.clip(1.5 * yaw, -.18, .18)]
            if not motion.hold(10):
                return None
            refreshed = chamber_from_view(*motion.head(), near=center[:2])
            if (refreshed is None or np.linalg.norm(refreshed[0][:2] - center[:2]) > .065
                    or abs(refreshed[1] - inward) > .09):
                motion.action[0, 16:] = 0.
                if not motion.hold(12):
                    return None
                # A clipped rim or glare on the disk can make the tight
                # search miss. Reassociate the full image while stopped.
                refreshed = associated_side(center, inward, .14)
                if refreshed is None:
                    break
            side = refreshed

        motion.action[0, 16:] = 0.
        if not motion.hold(15):
            return None
        stationary = []
        shift_gate = .135 if allow_correction and contact else .080
        assoc_radius = .16 if allow_correction and contact else .12
        side_drift_limit = .14 if allow_correction and contact else .085
        for _ in range(12):
            observed = associated_side(*side, assoc_radius)
            if observed is not None:
                shift, yaw = side_alignment(observed, contact)
                trace.append({"tick": motion.tick, "contact_alignment": contact,
                              "chamber_view_m": observed[0].tolist(), "stance_error_m": shift.tolist(),
                              "stance_yaw_error_rad": yaw})
                if (np.linalg.norm(shift) <= shift_gate and abs(yaw) <= .11
                        and np.linalg.norm(observed[0][:2] - side[0][:2]) <= side_drift_limit
                        and abs(observed[1] - side[1]) <= .11):
                    # Two competing edges can alternate between frames.
                    # Require a cluster of three compatible stationary fits.
                    matching = sum(
                        np.linalg.norm(observed[0][:2] - earlier[0][:2]) <= .032
                        and abs(observed[1] - earlier[1]) <= .057
                        for earlier in stationary
                    )
                    if matching >= 2:
                        if np.linalg.norm(shift) <= .05:
                            if not motion.hold(6):
                                return None
                            motion.pose = np.eye(3)
                            return observed
                        if allow_correction and contact:
                            # A consistent fit can still be outside the press
                            # stance. Move from that fit, then confirm it again.
                            motion.action[0, 16:] = [*np.clip(1.35 * shift, -.090, .090), 0.]
                            moved = motion.hold(28)
                            motion.action[0, 16:] = 0.
                            if not moved or not motion.hold(12):
                                return None
                            expected = observed[0][:2] - .50 * shift
                            refreshed = chamber_from_view(*motion.head(), near=expected)
                            if refreshed is not None and abs(refreshed[1] - observed[1]) <= .11:
                                return align_from_side(refreshed, contact=True, allow_correction=False)
                            return None
                    stationary.append(observed)
            if not motion.hold(6):
                return None
        return None

    def push(side, adjustment):
        center, inward_yaw = side
        heading = inward_yaw + np.pi / 2
        room = Rotation.from_euler("z", heading)
        center = center + room.apply([.009, 0., -.004])
        start = np.asarray(START_BASE)
        target = center[:2] + room.apply(np.r_[start[:2], 0.])[:2]
        trace.append({"tick": motion.tick, "side_measurement_m": center.tolist(), "side_yaw_rad": inward_yaw,
                      "side_stance_xy_m": target.tolist()})
        if np.linalg.norm(target) > .13:
            aligned = motion.drive(target, heading + start[2], tolerance=.040, heading_tolerance=.09, speed_limit=.13)
            if not aligned and (motion.finished or np.linalg.norm(motion.relative_xy(target)) > .08):
                return "side_alignment_failed"
        motion.start_tracking()

        def wrist_target(position, orientation):
            point = center + room.apply(np.asarray(position) + adjustment)
            point[:2] = motion.relative_xy(point[:2])
            q = Rotation.from_euler("z", -motion.yaw) * room * orientation
            return point, q

        trace.append({"tick": motion.tick, "chamber_support_m": center.tolist(), "chamber_heading_rad": heading,
                      "contact_adjustment_m": adjustment.tolist()})
        before, before_q = wrist_target(PRECONTACT[0], Rotation.from_quat(PRECONTACT[1]))
        first, first_q = wrist_target(FIRST_CONTACT[0], Rotation.from_quat(FIRST_CONTACT[1]))
        if not (motion.wrist(0, before + [-.06, 0., .11], before_q, 85)
                and motion.wrist(0, before, before_q, 65) and motion.wrist(0, first, first_q, 63)):
            return "lid_contact_interrupted"

        for wrist, quat, ticks in PUSH_PATH:
            position, q = wrist_target(wrist, Rotation.from_quat(quat))
            if not motion.wrist(0, position, q, ticks):
                return "lid_push_interrupted"
            trace.append({"tick": motion.tick, "left_wrist_m": motion.arm_poses()[0, :3].tolist()})

        motion.action[0, 16:] = 0.
        raised = motion.action[0, :7].copy()
        if motion.wrist(0, raised[:3] + [-.13, 0., .08], Rotation.from_quat(raised[3:]), 65) and motion.hold(72):
            return "closing_motion_finished"
        return "lid_withdrawal_interrupted"

    def close_from_side(side):
        for correction in ([0., 0., 0.], [-.035, -.035, .017], [.035, .028, -.018]):
            result = push(side, np.asarray(correction))
            if result != "closing_motion_finished" or motion.finished:
                return result
            closed = closed_lid_anchor(*motion.head(), require_panel=False)
            if closed is not None and np.linalg.norm(closed[0] - side[0][:2]) <= .10:
                return result
            left = motion.arm_poses()[0]
            tucked = np.array([.17, left[1], max(left[2], 1.32)])
            if not (motion.wrist(0, tucked, Rotation.from_quat(left[3:]), 55) and motion.hold(12)):
                return "lid_withdrawal_interrupted"
            refreshed = chamber_from_view(*motion.head())
            if refreshed is not None and np.linalg.norm(refreshed[0][:2] - side[0][:2]) <= .22:
                side = refreshed
                motion.pose = np.eye(3)
        return result

    def press_from_contact(measured, *, already_at_contact):
        offset = np.zeros(2)
        if measured is not None and np.linalg.norm(measured[0][:2] - READY_VIEW) < .10:
            offset = np.clip(measured[0][:2] - READY_VIEW, -.020, .020)
        if not already_at_contact:
            contact = np.asarray(READY_PRESS[0][0][:3]) + np.r_[offset, 0.]
            orientation = Rotation.from_quat(READY_PRESS[0][0][3:])
            if not (motion.wrist(0, contact + [-.075, .045, .015], orientation, 72)
                    and motion.wrist(0, contact, orientation, 64) and motion.hold(12)):
                return "lid_contact_interrupted"
        trace.append({"tick": motion.tick, "ready_contact_offset_m": offset.tolist()})
        for wrist, speed in READY_PRESS:
            target = np.asarray(wrist)
            target[:2] += offset
            motion.action[0, :7] = target
            motion.action[0, 17] = speed
            if not motion.hold(5):
                return "lid_push_interrupted"
        motion.action[0, 16:] = 0.
        if not motion.hold(100):
            return "lid_withdrawal_interrupted"
        return "closing_motion_finished"

    def finish_from_side(side):
        trace.append({"tick": motion.tick, "initial_closing_side_m": side[0].tolist(),
                      "initial_closing_side_yaw_rad": side[1]})
        aligned = align_from_side(side, contact=True)
        if aligned is None and not motion.finished:
            # A mistaken tight fit can keep the real disk outside the
            # association window. Recover a stationary full-image cluster.
            refreshed = reacquire_stationary_side(side)
            if refreshed is not None:
                side = refreshed
                aligned = align_from_side(side, contact=True)
        if aligned is None and not motion.finished:
            # A short retreat restores the full rim when the approach
            # ends with a partly occluded or inconsistent camera fit.
            motion.action[0, 16:] = [-.085, 0., 0.]
            if not motion.hold(46):
                return "side_alignment_failed"
            motion.action[0, 16:] = 0.
            if not motion.hold(18):
                return "side_alignment_failed"
            predicted = side[0] + [.078, 0., 0.]
            refreshed = associated_side(predicted, side[1], .18)
            if refreshed is not None and abs(refreshed[1] + np.pi / 2 + START_BASE[2]) <= .22:
                aligned = align_from_side(refreshed, contact=True)
        if aligned is None:
            return "side_alignment_failed"
        result = press_from_contact(aligned, already_at_contact=False)
        if motion.finished or result != "closing_motion_finished":
            return result
        if closed_lid_anchor(*motion.head(), require_panel=False) is not None:
            return result
        refreshed = chamber_from_view(*motion.head())
        if refreshed is None and not motion.finished:
            # Step back slightly to clear the left arm / rim before re-checking.
            motion.action[0, 16:] = [-.10, 0., 0.]
            backed = motion.hold(24)
            motion.action[0, 16:] = 0.
            if backed and motion.hold(12):
                if closed_lid_anchor(*motion.head(), require_panel=False) is not None:
                    return result
                refreshed = chamber_from_view(*motion.head())
        if refreshed is None:
            return "lid_not_visible_after_press"
        aligned = align_from_side(refreshed)
        return "side_recovery_failed" if aligned is None else close_from_side(aligned)

    def run():
        if ready:
            return press_from_contact(chamber_from_view(*motion.head()), already_at_contact=True)
        side = None
        if side_spawn:
            # Observe the side before either wrist crosses the camera's view.
            for _ in range(3):
                detected = chamber_from_view(*motion.head())
                if (detected is not None and .60 <= detected[0][0] <= 1.12
                        and abs(detected[0][1] + .17) <= .25 and abs(detected[1]) <= .24):
                    side = detected
                    break
                if not motion.hold(6):
                    break
        if not clear_arms():
            return "closing_initialization_failed"
        if side is not None:
            refreshed = chamber_from_view(*motion.head())
            if (refreshed is not None and np.linalg.norm(refreshed[0][:2] - side[0][:2]) <= .14
                    and abs(refreshed[1] - side[1]) <= .15):
                side = refreshed
            return finish_from_side(side)
        side_prior = None
        if not side_spawn:
            front = chamber_from_view(*motion.head())
            if front is None:
                return "chamber_not_visible_from_front"
            side_prior = approach_side(front)
            if side_prior is None:
                return "could_not_reach_side_of_chamber"
        for _ in range(3):
            side = chamber_from_view(*motion.head(), near=side_prior)
            if side is not None:
                return finish_from_side(side)
            if not motion.hold(10):
                break
        if side_prior is not None and not motion.finished:
            # The aisle traverse can drift enough to miss the tight disk
            # search. Require a stationary cluster before approaching it.
            expected_inward = -np.pi / 2 - START_BASE[2]
            side = reacquire_stationary_side((side_prior, expected_inward))
            if side is not None:
                return finish_from_side(side)
        return "chamber_not_visible_from_side"

    reason = run()
    if motion.terminated:
        # The chamber service can confirm stable closure before the remaining wrist motion finishes.
        reason = "service_success"
    elif motion.finished:
        reason = "episode_timed_out_during_closing"
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    report = {"reason": reason, "steps": motion.tick, "trace": trace}
    (path / "closing.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Closing: {reason} at tick {motion.tick}", flush=True)
    return reason in {"closing_motion_finished", "service_success"}, motion.finished
