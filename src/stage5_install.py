"""Pick up the replacement disk and install it in the open chamber."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from astra.perception.localization import _table
from astra.perception.lid_localization import closed_lid_anchor
from astra.perception.chamber_localization import DISK_Z, RIM_Z, open_chamber_anchor
from astra.perception.circle_localization import fit_circle
from astra.perception.packing_box import box_center
from astra.perception.workcell_geometry import TABLE_HEIGHT, TABLE_TO_CHAMBER, find_support, front_heading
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


def find_partial_rim(rgb, camera, prior):
    """Fit the square cavity rim when a carried part hides one of its edges."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return None
    candidate_centers, candidate_yaws = [], []
    for line in lines.reshape(-1, 2, 2):
        if np.linalg.norm(line[1] - line[0]) < 48:
            continue
        ends = camera.pixels_on_plane(line, RIM_Z)[:, :2]
        if not np.isfinite(ends).all():
            continue
        vector = ends[1] - ends[0]
        length = np.linalg.norm(vector)
        if not .28 < length < .81:
            continue
        tangent = vector / length
        normal = np.array([-tangent[1], tangent[0]])
        yaw = (np.arctan2(tangent[1], tangent[0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4
        for sign in (-1., 1.):
            middle = ends.mean(axis=0) + sign * .35 * normal
            for offset in np.linspace(-.16, .16, 9):
                center = middle + offset * tangent
                if .48 <= center[0] <= 1.26 and np.linalg.norm(center - prior) < .46:
                    candidate_centers.append(center)
                    candidate_yaws.append(yaw)
    if not candidate_centers:
        return None

    centers = np.asarray(candidate_centers)
    yaws = np.asarray(candidate_yaws)
    corners = .35 * np.array([[-1., -1., 0.], [-1., 1., 0.], [1., 1., 0.], [1., -1., 0.]])
    segments = np.roll(corners, -1, axis=0) - corners
    samples = corners[:, None] + segments[:, None] * np.linspace(.08, .92, 25)[None, :, None]
    frame = Rotation.from_euler("z", yaws[:, None]).as_matrix()[:, :2, :2]
    perimeter = centers[:, None, None] + samples[None, :, :, :2] @ frame.transpose(0, 2, 1)[:, None]
    pixels = camera.project(np.c_[perimeter.reshape(-1, 2), np.full(perimeter.size // 2, RIM_Z)])
    valid = np.isfinite(pixels).all(axis=1)
    x, y = np.rint(np.where(valid[:, None], pixels, -1.)).astype(int).T
    valid &= (x >= 1) & (x < camera.width - 1) & (y >= 1) & (y < camera.height - 1)
    edges = cv2.Canny(gray, 20, 58)
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    support = np.zeros(len(pixels))
    support[valid] = np.exp(-distance[y[valid], x[valid]] / 2.2)
    coverage = support.reshape(len(centers), 4, -1).mean(axis=2)
    adjacent = np.minimum(coverage, np.roll(coverage, -1, axis=1)).max(axis=1)
    score = .72 * adjacent + .28 * coverage.mean(axis=1) - .34 * np.linalg.norm(centers - prior, axis=1)
    index = int(np.argmax(score))
    if score[index] < .36:
        return None
    center = centers[index]
    seat = find_support(rgb, camera, center)
    if seat is None or np.linalg.norm(seat - center) > .11:
        return None
    return np.r_[seat, DISK_Z], float(yaws[index])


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


def install_part(env, observation, output, *, refine_seating=True, require_open_lid=False):
    """Run the camera-guided pickup, transfer, and seating of the new part."""
    motion = WorkcellMotion(env, observation)
    trace = []

    def tuck():
        for arm, wrist in enumerate(motion.arm_poses()):
            q = Rotation.from_quat(wrist[3:])
            if not motion.wrist(arm, np.array([.17, wrist[1], max(1.32, wrist[2])]), q, 56):
                return False
        return motion.hold(15)

    def table_pose():
        table = _table(*motion.head(), TABLE_HEIGHT)
        if table is None:
            return None
        turn = motion.pose[:2, :2]
        center = turn @ np.asarray(table.base_xyz_m[:2]) + motion.pose[:2, 2]
        return center, motion.yaw + front_heading(table.yaw_rad)

    def acquire(expected, heading, *, tracking=False):
        relative = motion.relative_xy(expected)
        found = find_replacement(*motion.head(), relative, heading - motion.yaw)
        if (tracking and found is not None and relative[0] < .68
                and np.linalg.norm(found[:2] - relative) > .060):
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
                    if (measured is not None and np.linalg.norm(measured[:2] - desired) <= .045
                            and np.linalg.norm(measured[:2] - source[:2]) <= .030):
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

        trace.append({"tick": motion.tick, "replacement_m": target.tolist()})
        if not all(move_waypoint(*waypoint) for waypoint in TRAY_GRASP):
            return False
        motion.action[0, 15] = -1.
        for waypoint in TRAY_LIFT:
            if not move_waypoint(*waypoint):
                return False
            trace.append({"tick": motion.tick, "contact_wrist_m": motion.arm_poses()[1, :3].tolist(),
                          "gripper_rad": motion.grip()})
        return motion.hold(20) and holding_disk()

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
        previous = None
        for _ in range(4):
            disk = find_seated_replacement(*motion.head(), center[:2])
            if (disk is not None and previous is not None and motion.grip() <= .18
                    and np.linalg.norm(disk - center[:2]) <= .055
                    and np.linalg.norm(disk - previous) <= .020):
                trace.append({"tick": motion.tick, "verified_replacement_xy_m": disk.tolist()})
                return True
            previous = disk
            if not motion.hold(14):
                return False
        return False

    def release_replacement(position, orientation, center):
        if not (motion.settle_gripper(1, 1., 34)
                and motion.wrist(1, position + [-.105, 0., .201], orientation, 72) and motion.hold(72)):
            return "insertion_interrupted"
        if require_open_lid and not confirm_seated_replacement(center):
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
        high = position + np.array([0., 0., .235])
        trace.append({"tick": motion.tick, "seat_m": center.tolist(), "support_visible": refined is not None,
                      "insert_wrist_m": position.tolist()})
        if not motion.wrist(1, high, q, 95):
            return "insertion_interrupted"
        if require_open_lid:
            roof = closed_lid_anchor(*motion.head(), require_panel=False)
            if roof is not None and np.linalg.norm(roof[0] - center[:2]) <= .13:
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
        table = table_pose()
        if table is None and motion.drive(np.array([-.17, 0.]), 0.):
            table = table_pose()
        if table is None:
            return "table_not_visible_at_pickup"
        table_center, heading = table
        trace.append({"tick": motion.tick, "table_xy_m": table_center.tolist(), "table_heading_rad": heading})
        frame = Rotation.from_euler("z", heading).as_matrix()[:2, :2]
        expected = table_center + frame @ TRAY_FROM_TABLE
        source = acquire(expected, heading)
        if source is None:
            # An offset start can put the tray near the edge of the head
            # image. Move sideways with the arms tucked until
            # the tray is centered, then confirm it from the new viewpoint.
            for distance in (.80, .65):
                viewing_stance = np.array([distance, PICKUP_STANCE[1]])
                viewing_position = expected - frame @ viewing_stance
                if not motion.drive(viewing_position, heading, tolerance=.040,
                                    heading_tolerance=.090, speed_limit=.17) and motion.finished:
                    return "replacement_view_interrupted"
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
                if source is not None:
                    break
        if source is None:
            return "replacement_not_visible"

        source_xy = motion.pose[:2, :2] @ source[:2] + motion.pose[:2, 2]
        pickup = source_xy - frame @ PICKUP_STANCE
        trace.append({"tick": motion.tick, "source_xy_m": source_xy.tolist(), "pickup_base_xy_m": pickup.tolist()})
        pickup = align_pickup(source_xy, heading)
        if pickup is None:
            return "replacement_alignment_failed"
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
