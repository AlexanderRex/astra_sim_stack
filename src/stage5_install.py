"""Pick up the replacement disk and install it in the open chamber."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from astra.perception.galbot import read_sensors
from astra.perception.localization import _table
from stage1_rgb_push import closed_lid_anchor, raised_lid_angle
from stage2_extract import DISK_Z, OUTLINE_RING, find_lifted_disk, find_partial_rim, find_support, fit_circle, open_chamber_anchor
from stage3_pack import box_center
from stage4_wipe import TABLE_HEIGHT, TABLE_TO_CHAMBER, front_heading, table_center_from_chamber
from workcell_motion import WorkcellMotion


TRAY_FROM_TABLE = np.array([-.432, -.010])
REPLACEMENT_Z = .733
PICKUP_STANCE = np.array([.532, -.128])
INSTALL_STANCE = np.array([.678, -.150])
INSERT_Q = Rotation.from_quat([.252, -.664, .699, .083])
SEATED_Q = Rotation.from_quat([.301, -.645, .691, .125])
TRAY_GRASP = (
    ((-.100, -.072, .490), (.466, -.584, .587, .310), 70),
    ((-.085, -.072, .323), (.453, -.594, .592, .307), 55),
    ((-.044, -.071, .299), (.432, -.601, .602, .300), 35),
)
TRAY_LIFT = (
    ((-.052, -.068, .304), (.370, -.593, .688, .196), 45),
    ((-.110, -.033, .414), (.315, -.593, .724, .156), 35),
    ((-.111, -.129, .666), (.114, -.684, .720, -.038), 70),
)


def find_replacement(rgb, camera, prediction, yaw):
    """Fit a circular disk outline near the measured replacement tray."""
    tray = box_center(rgb, camera, prediction, yaw)
    center = prediction if tray is None else tray
    offsets = np.linspace(-.10, .10, 29) if tray is None else np.linspace(-.06, .06, 25)
    fitted = fit_circle(rgb, camera, center, offsets, (.145, .149, .153, .157), REPLACEMENT_Z, 1.45, .49)
    return None if fitted is None else np.r_[fitted, REPLACEMENT_Z]


def find_seated_replacement(rgb, camera, center):
    """Find the larger replacement outline at the chamber's seating height."""
    offsets = np.linspace(-.085, .085, 19)
    radii = (.143, .149, .154, .160)
    return fit_circle(rgb, camera, center, offsets, radii, DISK_Z, .80, .46)


def retry_disk_center(rgb, camera, reference, yaw):
    """Recheck a large apparent jump against the disk outline without the tray rim."""
    tray_fit = find_replacement(rgb, camera, reference, yaw)
    if tray_fit is not None and np.linalg.norm(tray_fit[:2] - reference) <= .035:
        return tray_fit
    outline = fit_circle(rgb, camera, reference, np.linspace(-.035, .035, 15),
                         (.145, .149, .153, .157), REPLACEMENT_Z, 1.45, .49)
    if outline is not None and np.linalg.norm(outline - reference) <= .035:
        return np.r_[outline, REPLACEMENT_Z]
    return tray_fit


def visible_disk_edge(rgb, camera, disk):
    """Check for a bright inner edge around the 30 cm replacement disk."""
    points = np.vstack([disk + radius * OUTLINE_RING for radius in (.134, .166)])
    pixels = camera.project(np.c_[points, np.full(len(points), DISK_Z)])
    if not np.isfinite(pixels).all():
        return False
    x, y = np.rint(pixels).astype(int).T
    if np.any((x < 0) | (x >= camera.width) | (y < 0) | (y >= camera.height)):
        return False
    inner, outer = np.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[y, x].astype(float), 2)
    return np.mean(inner - outer > 22.) >= .60


def consistent_seat_view(samples, disk, center, exposed_support, grip):
    """Allow one glare-obscured frame between two centered outline fits."""
    if exposed_support or grip > .18 or (disk is not None and np.linalg.norm(disk - center) > .055):
        samples.clear()
        return False
    if disk is not None and any(old is not None and np.linalg.norm(disk - old) <= .020 for old in samples):
        return True
    samples.append(disk)
    del samples[:-2]
    return False


def install_part(env, observation, output, *, refine_seating=True, require_open_lid=False,
                 chamber_view=None):
    """Run the camera-guided pickup, transfer, and seating of the new part."""
    motion = WorkcellMotion(env, observation)
    trace = []
    pinch_offset = np.zeros(3)

    def tuck():
        for arm, wrist in enumerate(motion.arm_poses()):
            q = Rotation.from_quat(wrist[3:])
            if not motion.wrist(arm, np.array([.17, wrist[1], max(1.32, wrist[2])]), q, 56):
                return False
        return motion.hold(15)

    table_prior = None
    if chamber_view is not None:
        center, yaw = chamber_view
        table_prior = table_center_from_chamber(center[:2], yaw), yaw

    def table_pose():
        table = _table(*motion.head(), TABLE_HEIGHT)
        if table is None:
            return None
        turn = motion.pose[:2, :2]
        center = turn @ np.asarray(table.base_xyz_m[:2]) + motion.pose[:2, 2]
        heading = motion.yaw + front_heading(table.yaw_rad)
        if table_prior is not None:
            expected, expected_heading = table_prior
            if np.linalg.norm(center - expected) > .24 or abs(heading - expected_heading) > .24:
                return None
        return center, heading

    def acquire(expected, heading, *, tracking=False):
        relative = motion.relative_xy(expected)
        found = find_replacement(*motion.head(), relative, heading - motion.yaw)
        max_error = .060 if tracking and relative[0] < .68 else .140
        if found is not None and np.linalg.norm(found[:2] - relative) > max_error:
            return None
        return found

    def holding_disk():
        return .15 < motion.grip() < 1.68

    def align_pickup(source_xy, heading):
        motion.start_tracking()
        invisible = 0
        for sample in range(55):
            if sample % 4 == 0:
                table = table_pose()
                if table is not None and abs(table[1] - heading) <= .14:
                    heading = table[1]
                    # The shiny chamber side and the tray can both fit a circle.
                    # Re-anchor a drifting disk track to the observed tabletop.
                    tray = table[0] + Rotation.from_euler("z", heading).apply([*TRAY_FROM_TABLE, 0.])[:2]
                    if np.linalg.norm(tray - source_xy) > .09:
                        trace.append({"tick": motion.tick, "tray_track_correction_m": (tray - source_xy).tolist()})
                        source_xy = tray
            yaw_error = (heading - motion.yaw + np.pi) % (2. * np.pi) - np.pi
            frame = Rotation.from_euler("z", yaw_error).as_matrix()[:2, :2]
            desired = frame @ PICKUP_STANCE
            source = acquire(source_xy, heading, tracking=True)
            if source is None:
                invisible += 1
                speed = np.array([-.10, 0.])
            else:
                invisible = 0
                source_xy = motion.pose[:2, :2] @ source[:2] + motion.pose[:2, 2]
                error = source[:2] - desired
                if np.linalg.norm(error) <= .036 and abs(yaw_error) <= .072:
                    motion.action[0, 16:] = 0.
                    if not motion.hold(18, track=True):
                        return None
                    measured = acquire(source_xy, heading, tracking=True)
                    stopped_yaw = (heading - motion.yaw + np.pi) % (2. * np.pi) - np.pi
                    stopped_target = Rotation.from_euler("z", stopped_yaw).apply([*PICKUP_STANCE, 0.])[:2]
                    if measured is None:
                        continue
                    position_error = float(np.linalg.norm(measured[:2] - stopped_target))
                    if (abs(stopped_yaw) <= .072 and position_error <= .045
                            and np.linalg.norm(measured[:2] - source[:2]) <= .030):
                        trace.append({"tick": motion.tick, "pickup_stance_error_m": position_error,
                                      "pickup_heading_error_rad": stopped_yaw})
                        return measured, heading
                    continue
                speed = np.clip(1.6 * error, [-.115, -.14], [.115, .14])
                if abs(error[1]) > .12:
                    speed[0] = min(speed[0], 0.)
            motion.action[0, 16:] = [*speed, np.clip(1.6 * yaw_error, -.25, .25)]
            if invisible >= 9:
                break
            if not motion.hold(10, track=True):
                if motion.finished:
                    break
                # A fresh disk observation still controls the next local move
                # when the ground tracker drops a brief sequence of frames.
                motion.start_tracking()
        motion.action[0, 16:] = 0.
        return None

    def grasp(target, heading):
        frame = Rotation.from_euler("z", heading - motion.yaw)
        # The tray presents the handle along the table's long axis. Use a
        # low, oblique pinch so the handle seats between the fingers in transit.
        frame *= Rotation.from_euler("z", -.115)

        def move_waypoint(xyz, quat, ticks):
            return motion.wrist(1, target + frame.apply(xyz), frame * Rotation.from_quat(quat), ticks)

        reference = target.copy()
        shoulder_limited = False
        for attempt, bias in enumerate(((0., 0., 0.), (-.018, .018, -.012), (.015, -.018, -.008)), start=1):
            if attempt > 1:
                # The wrist is clear after the failed lift. Reacquire the
                # disk before applying a small correction to the pinch.
                if not motion.settle_gripper(1, 1., 24) or not tuck():
                    return False
                measured = retry_disk_center(*motion.head(), reference[:2], heading - motion.yaw)
                if measured is None or np.linalg.norm(measured[:2] - reference[:2]) > .075:
                    return False
                target = measured + frame.apply(bias)
                if shoulder_limited:
                    # A small change to the pinch cannot free a saturated
                    # shoulder. Turn the wrist above the aisle before descent.
                    aisle = [.50, -.45, 1.45]
                    current = Rotation.from_quat(motion.arm_poses()[1, 3:])
                    turned = current * Rotation.from_euler("z", -135., degrees=True)
                    if not (motion.wrist(1, aisle, current, 55)
                            and motion.wrist(1, aisle, turned, 85) and motion.hold(15)):
                        return False
                    trace.append({"tick": motion.tick, "tray_shoulder_recovery": True})
            trace.append({"tick": motion.tick, "replacement_m": target.tolist(), "grasp_attempt": attempt})
            if not all(move_waypoint(*waypoint) for waypoint in TRAY_GRASP):
                return False
            _, joints = read_sensors(motion.observation)
            shoulder_limited = joints[motion.calibration.joints["right_arm_joint1"][0]] < np.deg2rad(-170.)
            motion.action[0, 15] = -1.
            for waypoint in TRAY_LIFT:
                if not move_waypoint(*waypoint):
                    return False
                trace.append({"tick": motion.tick, "contact_wrist_m": motion.arm_poses()[1, :3].tolist(),
                              "gripper_rad": motion.grip()})
            if not motion.hold(20):
                return False
            if holding_disk():
                # Preserve the retry's off-center pinch in wrist coordinates.
                pinch_offset[:] = Rotation.from_quat(TRAY_GRASP[-1][1]).inv().apply(bias)
                return True
        return False

    def transfer(chamber, frame, heading):
        behind = frame @ np.array([-.20, 0.])
        backed_up = motion.drive(motion.pose[:2, 2] + behind, heading, heading_tolerance=.11, speed_limit=.16)
        if motion.finished or not holding_disk():
            return None
        motion.start_tracking()
        if not backed_up and not motion.hold(18):
            return None
        last_seen = None
        for _ in range(68):
            prior = motion.relative_xy(chamber)
            rgb, camera = motion.head()
            measured = open_chamber_anchor(rgb, camera, max_rim_slope=.85, max_lateral=.46)
            association_limit = .38 if last_seen is None else .20
            if measured is not None and np.linalg.norm(measured[0][:2] - prior) >= association_limit:
                measured = None
            if measured is None and (last_seen is None or motion.tick - last_seen > 20):
                measured = find_partial_rim(rgb, camera, prior)
            if measured is not None and np.linalg.norm(measured[0][:2] - prior) < association_limit:
                center, yaw = measured
                chamber = motion.pose[:2, :2] @ center[:2] + motion.pose[:2, 2]
                heading = motion.yaw + yaw
                if last_seen is None:
                    trace.append({"tick": motion.tick, "chamber_acquired_m": center.tolist()})
                last_seen = motion.tick
                prior = center[:2]

            yaw = (heading - motion.yaw + np.pi) % (2. * np.pi) - np.pi
            rotation = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
            stance = INSTALL_STANCE if last_seen is not None else INSTALL_STANCE + [.16, 0.]
            error = prior - rotation @ stance
            if last_seen is not None and np.linalg.norm(error) <= .032 and abs(yaw) <= .07:
                motion.action[0, 16:] = 0.
                if not motion.hold(12) or not holding_disk():
                    return None
                rgb, camera = motion.head()
                final = open_chamber_anchor(rgb, camera, max_rim_slope=.85, max_lateral=.46)
                if final is not None and np.linalg.norm(final[0][:2] - prior) <= .05:
                    return final
                support = find_support(rgb, camera, prior)
                if support is not None:
                    return np.r_[support, DISK_Z], yaw
                if motion.tick - last_seen <= 32:
                    return np.r_[prior, DISK_Z], yaw

            velocity = np.clip(1.65 * error, [-.11, -.17], [.11, .17])
            if last_seen is not None and abs(yaw) > .20:
                velocity[:] = 0.
            motion.action[0, 16:] = [*velocity, np.clip(1.65 * yaw, -.25, .25)]
            if not holding_disk():
                break
            if not motion.hold(10, track=True):
                if motion.finished:
                    break
                motion.start_tracking()
        motion.action[0, 16:] = 0.
        trace.append({"tick": motion.tick, "last_rim_tick": last_seen,
                      "final_chamber_prior_m": motion.relative_xy(chamber).tolist()})
        return None

    def confirm_seated_replacement(center):
        samples = []
        for _ in range(6):
            rgb, camera = motion.head()
            disk = find_seated_replacement(rgb, camera, center[:2])
            support = find_support(rgb, camera, center[:2])
            exposed_support = support is not None and np.linalg.norm(support - center[:2]) <= .050
            # A reflection on the part can also fit the smaller support.
            # Resolve competing circles by checking the outer perimeter,
            # then require the usual repeated observations and open jaws.
            if exposed_support and disk is not None and np.linalg.norm(disk - center[:2]) <= .035:
                exposed_support = not visible_disk_edge(rgb, camera, disk)
            if consistent_seat_view(samples, disk, center[:2], exposed_support, motion.grip()):
                trace.append({"tick": motion.tick, "verified_replacement_xy_m": disk.tolist()})
                return True
            if not motion.hold(14):
                return False
        return False

    def release_replacement(position, orientation, center):
        if not (motion.settle_gripper(1, 1., 34)
                and motion.wrist(1, position + [-.105, 0., .201], orientation, 72) and motion.hold(72)):
            return "insertion_interrupted"
        if require_open_lid and not confirm_seated_replacement(center):
            rgb, camera = motion.head()
            support = find_support(rgb, camera, center[:2])
            wrist = motion.arm_poses()[1]
            raised_disk = find_lifted_disk(rgb, camera, wrist)
            still_at_wrist = raised_disk is not None and bool(np.linalg.norm(raised_disk - center[:2]) <= .21)
            exposed_support = support is not None and np.linalg.norm(support - center[:2]) <= .050
            if still_at_wrist or exposed_support:
                # An open finger can remain threaded through the handle.
                # Lower the part, slide parallel to the seat, then lift.
                outward = orientation.apply([1., 0., 0.])
                outward[2] = 0.
                outward *= .115 / np.linalg.norm(outward)
                clear = position + outward
                trace.append({"tick": motion.tick, "retry_threaded_replacement_release": True,
                              "replacement_still_at_wrist": still_at_wrist})
                if not (motion.wrist(1, position + [0., 0., .060], orientation, 72)
                        and motion.wrist(1, position, orientation, 45) and motion.hold(24)
                        and motion.wrist(1, clear, orientation, 65) and motion.hold(20)
                        and motion.wrist(1, clear + [0., 0., .21], orientation, 64)):
                    return "insertion_interrupted"
            wrist = motion.arm_poses()[1]
            parked = [.24, min(wrist[1], -.37), max(1.34, wrist[2])]
            if not (motion.wrist(1, parked, Rotation.from_quat(wrist[3:]), 55)
                    and motion.hold(16) and confirm_seated_replacement(center)):
                return "replacement_seat_not_confirmed"
        return "replacement_released"

    def seat(center, heading):
        frame = Rotation.from_euler("z", heading)
        center = center + frame.apply([.009, 0., -.004])
        refined = find_support(*motion.head(), center[:2])
        if refined is not None:
            center[:2] = refined
        q = frame * INSERT_Q
        position = center + frame.apply([-.220, -.095, .209])
        # The tool turns between pickup and insertion. Compensate the pinch
        # in the seating plane without driving the wrist below release height.
        position[:2] += q.apply(pinch_offset)[:2]
        high = position + np.array([0., 0., .235])
        trace.append({"tick": motion.tick, "seat_m": center.tolist(), "support_visible": refined is not None,
                      "insert_wrist_m": position.tolist()})
        if not motion.wrist(1, high, q, 95):
            return "insertion_interrupted"
        if require_open_lid:
            rgb, camera = motion.head()
            roof = closed_lid_anchor(rgb, camera)
            if roof is not None and np.linalg.norm(roof[0] - center[:2]) <= .13:
                angle = raised_lid_angle(rgb, camera, center, heading, clipped=True)
                if angle is None:
                    return "lid_closed_at_insertion"
        if not (motion.wrist(1, position, q, 95) and motion.hold(37) and holding_disk()):
            return "insertion_interrupted"

        if not refine_seating:
            return release_replacement(position, q, center)

        flat = frame * SEATED_Q
        above_seat = position + frame.apply([.003, .005, -.010])
        if not motion.wrist(1, above_seat, flat, 48) or not motion.hold(18):
            return "insertion_interrupted"

        offsets = np.linspace(-.065, .065, 27)
        radii = (.143, .149, .154, .160)
        first = fit_circle(*motion.head(), center[:2], offsets, radii, DISK_Z + .014, .75, .42)
        if not motion.hold(12):
            return "insertion_interrupted"
        second = fit_circle(*motion.head(), center[:2], offsets, radii, DISK_Z + .014, .75, .42)
        correction = np.zeros(2)
        if first is not None and second is not None and np.linalg.norm(first - second) <= .015:
            offset = center[:2] - (first + second) / 2.
            if .009 <= np.linalg.norm(offset) <= .054:
                correction = .8 * offset
        target = above_seat + np.r_[correction, -.012]
        trace.append({"tick": motion.tick, "seating_correction_m": correction.tolist(),
                      "held_disk_center_m": None if second is None else second.tolist()})
        if not (motion.wrist(1, target, flat, 58) and motion.hold(26) and holding_disk()):
            return "insertion_interrupted"
        return release_replacement(target, flat, center)

    def run():
        if not tuck():
            return "installation_initialization_failed"
        table = table_pose() or table_prior
        if table is None and motion.drive(np.array([-.17, 0.]), 0.):
            table = table_pose()
        if table is None:
            return "table_not_visible_at_pickup"
        table_center, heading = table
        trace.append({"tick": motion.tick, "table_xy_m": table_center.tolist(), "table_heading_rad": heading})
        frame = Rotation.from_euler("z", heading).as_matrix()[:2, :2]
        expected = table_center + frame @ TRAY_FROM_TABLE
        def view_source(distance):
            nonlocal table_center, heading, frame, expected
            # The chamber can hide part of the tray. Shift sideways with the
            # wrists tucked, then verify the outline from the new viewpoint.
            viewing_stance = np.array([distance, PICKUP_STANCE[1]])
            viewing_position = expected - frame @ viewing_stance
            if not motion.drive(viewing_position, heading, tolerance=.040,
                                heading_tolerance=.090, speed_limit=.17) and motion.finished:
                return None
            latest = table_pose()
            if latest is not None:
                measured_center, measured_heading = latest
                if np.linalg.norm(measured_center - table_center) <= .21 and abs(measured_heading - heading) <= .24:
                    table_center, heading = measured_center, measured_heading
                    frame = Rotation.from_euler("z", heading).as_matrix()[:2, :2]
                    expected = table_center + frame @ TRAY_FROM_TABLE
            source = acquire(expected, heading)
            trace.append({"tick": motion.tick, "tray_view_stand_off_m": distance,
                          "expected_tray_xy_m": motion.relative_xy(expected).tolist(),
                          "replacement_in_view": source is not None})
            return source

        def approach_source(source):
            xy = motion.pose[:2, :2] @ source[:2] + motion.pose[:2, 2]
            pickup = xy - frame @ PICKUP_STANCE
            trace.append({"tick": motion.tick, "source_xy_m": xy.tolist(), "pickup_base_xy_m": pickup.tolist()})
            return align_pickup(xy, heading)

        source = acquire(expected, heading)
        pickup = None
        if source is not None:
            pickup = approach_source(source)
        saw_source = source is not None
        # A partial disk fit can start the alignment without surviving the
        # approach. Reuse the clear viewing stances before giving up.
        for distance in (.80, .65):
            if pickup is not None or motion.finished:
                break
            source = view_source(distance)
            if source is not None:
                saw_source = True
                pickup = approach_source(source)
        if pickup is None:
            if motion.finished:
                return "replacement_view_interrupted"
            return "replacement_alignment_failed" if saw_source else "replacement_not_visible"
        source, heading = pickup
        frame = Rotation.from_euler("z", heading).as_matrix()[:2, :2]
        if not grasp(source, heading):
            return "replacement_grasp_failed"

        chamber = table_center + frame @ TABLE_TO_CHAMBER
        cavity = transfer(chamber, frame, heading)
        if cavity is None:
            return "transfer_to_chamber_failed"
        return seat(*cavity)

    reason = run()
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    (path / "installation.json").write_text(json.dumps({"reason": reason, "steps": motion.tick,
        "gripper_rad": motion.grip(), "trace": trace}, indent=2, allow_nan=False) + "\n")
    print(f"Installation: {reason} at tick {motion.tick}", flush=True)
    return reason == "replacement_released", motion.finished
