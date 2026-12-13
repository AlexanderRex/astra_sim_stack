"""Place the held old part into the packing box."""

import json
from pathlib import Path

import cv2
import numpy as np
from astra.perception.galbot import GalbotCalibration, array, read_sensors, transform
from astra.perception.localization import _table
from astra.perception.planar_odometry import PlanarOdometry
from scipy.spatial.transform import Rotation, Slerp

from astra.perception.chamber_localization import open_chamber_anchor
from astra.perception.circle_localization import fit_circle


from astra.perception.packing_box import BOX_RIM_Z, box_center


HELD_DISK_CENTER = np.array([-.2614, .0449, .0147])
VISUAL_GRASP_LIMIT_RAD = 1.69
PACKED_DISK_Z = .733
# Installation dimensions in the workbench frame. The chamber supplies the
# initial visual landmark and the box rim supplies the final measurement.
DISK_TO_BOX = np.array([-.174, -1.220])
BOX_FROM_TABLE = np.array([-.432, -.698])
# The wrist orientation places the held disk parallel to the box floor.
HELD_DROP_QUAT = np.array([.1878, -.7465, .6170, .1636])
# The shallow extraction pinch shifts the disk toward the left side of the
# tool. Compensate in the box frame when there is no clear overhead outline.
EXTRACTED_DROP_OFFSET = np.array([.025, -.043, 0.])


def packed_disk(rgb, camera, box, *, height=PACKED_DISK_Z):
    return fit_circle(rgb, camera, box, np.linspace(-.10, .10, 27),
                      (.143, .148, .153, .158), height, .7, .43)


def box_content_change(reference, current, box):
    """Measure newly visible material in the center of a stationary packing box."""
    axis = np.linspace(-.114, .114, 45)
    offsets = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    xy = box + offsets[np.linalg.norm(offsets, axis=1) <= .114]
    samples = np.c_[xy, np.full(len(xy), .760)]
    visible = np.ones(len(samples), dtype=bool)
    indices = []
    for rgb, camera in (reference, current):
        pixels = camera.project(samples)
        valid = np.isfinite(pixels).all(axis=1)
        x, y = np.rint(np.where(valid[:, None], pixels, -1.)).astype(int).T
        visible &= valid & (0 <= x) & (x < rgb.shape[1]) & (0 <= y) & (y < rgb.shape[0])
        indices.append((y, x))
    if visible.mean() < .80:
        return 0.
    before, after = [rgb[y[visible], x[visible]].astype(float)
                     for (rgb, _), (y, x) in zip((reference, current), indices)]
    return float(np.mean(np.abs(before - after).mean(axis=1) >= 23.))


def packed_handle(rgb, camera, box):
    """Locate the part's dark handle recess near the middle of the box."""
    height = BOX_RIM_Z + .017
    corners = box + np.array([[-.13, -.13], [-.13, .13], [.13, -.13], [.13, .13]])
    pixels = camera.project(np.c_[corners, np.full(len(corners), height)])
    if not np.isfinite(pixels).all():
        return None
    x0, y0 = np.maximum(np.floor(pixels.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(pixels.max(axis=0)).astype(int) + 1, [camera.width, camera.height])
    if x0 >= x1 or y0 >= y1:
        return None
    crop = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((crop < 110).astype(np.uint8))
    best = None
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < 8:
            continue
        y, x = np.where(labels == label)
        points = camera.pixels_on_plane(np.c_[x + x0, y + y0], height)[:, :2]
        if not np.isfinite(points).all():
            continue
        center, sides, _ = cv2.minAreaRect(points.astype(np.float32))
        width, length = sorted(sides)
        if .014 <= width <= .034 and .026 <= length <= .053:
            distance = np.linalg.norm(center - box)
            if distance <= .095 and (best is None or distance < best[0]):
                best = distance, np.asarray(center)
    return None if best is None else best[1]


def packed_disk_pose(views, box):
    """Fit the same circular outline in two calibrated views to resolve its height."""
    heights = np.arange(.724, .825, .010)
    offsets = np.linspace(-.09, .09, 19)
    xy = box + np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    angles = np.linspace(0., 2. * np.pi, 72, endpoint=False)
    ring = .150 * np.c_[np.cos(angles), np.sin(angles)]
    points = np.empty((len(heights), len(xy), len(ring), 3))
    points[..., :2] = xy[None, :, None, :] + ring
    points[..., 2] = heights[:, None, None]
    scores = []
    for rgb, camera in views:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 13, 42)
        distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
        pixels = camera.project(points.reshape(-1, 3))
        valid = np.isfinite(pixels).all(axis=1)
        x, y = np.rint(np.where(valid[:, None], pixels, -1)).astype(int).T
        valid &= (x >= 1) & (x < camera.width - 1) & (y >= 1) & (y < camera.height - 1)
        evidence = np.zeros(len(pixels))
        evidence[valid] = np.exp(-distance[y[valid], x[valid]] / 2.)
        sides = evidence.reshape(len(heights), len(xy), 4, -1).mean(axis=-1)
        scores.append(.75 * sides.mean(axis=-1) + .25 * sides.min(axis=-1))
    if len(scores) != 2:
        return None
    evidence = np.minimum(*scores)
    fit = evidence - .35 * np.linalg.norm(xy - box, axis=1)
    row, col = np.unravel_index(int(np.argmax(fit)), fit.shape)
    return np.r_[xy[col], heights[row]] if evidence[row, col] >= .45 else None


def packing_view_wrist(wrist, camera, box):
    """Aim the wrist camera at the box from clear space above its near corner."""
    tool_from_camera = np.linalg.inv(transform(wrist[:3], wrist[3:])) @ camera.base_from_optical
    look_from = np.r_[box + [-.27, -.18], 1.18]
    forward = np.r_[box, PACKED_DISK_Z] - look_from
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    if right @ camera.base_from_optical[:3, 0] < 0.:
        right = -right
    cam_rotation = Rotation.from_matrix(np.column_stack((right, np.cross(forward, right), forward)))
    tool_rotation = cam_rotation * Rotation.from_matrix(tool_from_camera[:3, :3]).inv()
    return look_from - tool_rotation.apply(tool_from_camera[:3, 3]), tool_rotation.as_quat()


def pack_part(env, observation, anchor, output, *, visual_grasp=False):
    """Transport a held part from the extraction pose and release it over the empty box."""
    calibration = GalbotCalibration()
    odometry = PlanarOdometry()
    pose = np.eye(3)
    measure_period = 5
    tick = 0
    finished = False
    lost = 0
    trace = []
    empty_box_view = None
    action = array(observation["policy"]["actions"]).copy()
    held_start = anchor is None
    holding_limit = VISUAL_GRASP_LIMIT_RAD if visual_grasp else 1.65
    unloaded_at = max(holding_limit, 1.67)
    if held_start:
        # At a prepared reset there is no previous target to hold.
        _, joints = read_sensors(observation)
        pose_targets = calibration.arm_poses(joints).ravel()
        action = np.r_[pose_targets, -1., -1., 0., 0., 0.][None].astype(np.float32)
    action[0, 16:] = 0.

    def gripping():
        return float(array(observation["policy"]["gripper_pos"])[0, 1])

    def images_and_camera():
        images, joints = read_sensors(observation)
        return images["head"], calibration.cameras(joints)["head"]

    def step(track=False):
        nonlocal observation, finished, tick, lost, pose
        if finished:
            return False
        observation, terminated, truncated = env.step(action)
        finished = bool(np.asarray(terminated).any() or np.asarray(truncated).any())
        tick += 1
        if track and not finished and tick % measure_period == 0:
            delta = odometry.update(*images_and_camera())
            if delta is None:
                lost += 1
            else:
                pose = pose @ delta
                lost = 0
        return not finished and lost < 4

    def hold(ticks, track=False):
        for _ in range(ticks):
            if not step(track):
                return False
        return True

    def drive(target, tolerance):
        for _ in range(70):
            current_yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
            change = pose[:2, :2].T @ (target - pose[:2, 2])
            yaw = forward_yaw - current_yaw
            if np.linalg.norm(change) < tolerance and abs(yaw) < .045:
                action[0, 16:] = 0.
                return hold(22, track=True)
            speed = np.clip(1.65 * change, -.19, .19)
            action[0, 16:] = [*speed, np.clip(1.6 * yaw, -.30, .30)]
            if tick % 20 == 0:
                trace.append({"step": tick, "base_xy_m": pose[:2, 2].tolist(), "yaw_rad": current_yaw,
                              "goal_xy_m": target.tolist(), "gripper_rad": gripping()})
            if not hold(10, track=True):
                return False
            if gripping() >= unloaded_at:
                return False
        return False

    def move_wrist(position, rotation, ticks):
        start = action[0, 7:14].copy()
        orientations = Slerp([0., 1.], Rotation.from_quat([start[3:], rotation]))
        for fraction in np.linspace(0., 1., ticks + 1)[1:]:
            action[0, 7:10] = start[:3] + fraction * (position - start[:3])
            action[0, 10:14] = orientations(fraction).as_quat()
            if not step():
                return False
        return True

    def reach_box_from_held_start(center, heading):
        action[0, 16:] = [-.17, 0., 0.]
        if not hold(58):
            return None
        center = np.asarray(center) + [.19, 0.]
        for _ in range(68):
            rgb, camera = images_and_camera()
            table = _table(rgb, camera, .718)
            if table is not None and table.score >= .35:
                yaw = (table.yaw_rad + np.pi) % np.pi - np.pi / 2
                rotation = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
                predicted = np.asarray(table.base_xyz_m[:2]) + rotation @ BOX_FROM_TABLE
                if abs(yaw) < .54 and np.linalg.norm(predicted - center) <= .42:
                    center, heading = predicted, yaw
            found = box_center(rgb, camera, center, heading) if abs(center[1]) < .62 else None
            if found is not None:
                center = found
            rotation = Rotation.from_euler("z", heading).as_matrix()[:2, :2]
            shift = .10 if abs(center[1] + .34) > .21 else 0.
            error = center - rotation @ [.70 + shift, -.34]
            if found is not None and np.linalg.norm(error) < .033 and abs(heading) < .080:
                action[0, 16:] = 0.
                if not hold(18):
                    return None
                final = box_center(*images_and_camera(), center, heading)
                if final is not None and np.linalg.norm(final - center) < .05:
                    return final, heading
            speed = np.clip(1.55 * error, [-.14, -.19], [.14, .19])
            if shift:
                speed[0] = min(0., speed[0])
            yaw_rate = float(np.clip(1.65 * heading, -.22, .22))
            action[0, 16:] = [*speed, yaw_rate]
            if not hold(10) or not .15 < gripping() < 1.65:
                break
            turn = Rotation.from_euler("z", -.20 * yaw_rate).as_matrix()[:2, :2]
            center = turn @ (center - .20 * speed)
            heading -= .20 * yaw_rate
        action[0, 16:] = 0.
        return None

    def level_release_pose(found, relative_yaw, offset=None):
        turn = Rotation.from_euler("z", relative_yaw)
        wrist = turn * Rotation.from_quat(HELD_DROP_QUAT)
        goal = np.r_[found, BOX_RIM_Z - .019] - wrist.apply(HELD_DISK_CENTER)
        if offset is not None:
            goal += turn.apply(offset)
        return goal, wrist

    def release_held_part(found, relative_yaw):
        goal, wrist = level_release_pose(found, relative_yaw)
        withdrawal = wrist.apply([.185, 0., 0.])
        q = wrist.as_quat()
        trace.append({"step": tick, "box_xy_m": found.tolist(), "release_target_m": goal.tolist()})
        if not (move_wrist(goal + [0., 0., .30], q, 105) and move_wrist(goal, q, 95)
                and hold(40) and gripping() < 1.67):
            return "release_interrupted"
        action[0, 15] = 1.
        if not (hold(40) and move_wrist(goal + withdrawal, q, 60)):
            return "release_interrupted"
        if not move_wrist(goal + withdrawal + [0., 0., .17], q, 55):
            return "release_interrupted"
        if hold(65):
            return "release_finished"
        return "release_interrupted"

    def confirm_packed_disk(box, previous, *, height=PACKED_DISK_Z, tolerance=.041):
        for _ in range(3):
            current = packed_disk(*images_and_camera(), box, height=height)
            if (previous is not None and current is not None and np.max(np.abs(current - box)) <= tolerance
                    and np.linalg.norm(previous - current) < .035):
                return True
            previous = current
            if not hold(32):
                return False
        return False

    def inspect_disk_height(box):
        _, encoders = read_sensors(observation)
        wrist = calibration.arm_poses(encoders)[1]
        camera = calibration.cameras(encoders)["right_wrist"]
        point, orientation = packing_view_wrist(wrist, camera, box)
        if not (move_wrist(point, orientation, 65) and hold(24)):
            return None
        images, encoders = read_sensors(observation)
        cameras = calibration.cameras(encoders)
        if "right_wrist" not in images:
            return None
        disk = packed_disk_pose([(images[view], cameras[view]) for view in ("head", "right_wrist")], box)
        trace.append({"step": tick, "measured_packed_disk_m": None if disk is None else disk.tolist()})
        return disk

    def withdraw_open_gripper(goal, rotation, box):
        unloaded = gripping() >= unloaded_at
        action[0, 15] = 1.
        if not hold(25 if unloaded else 47):
            return False
        tool = Rotation.from_quat(rotation)
        withdrawal = tool.apply([.185, 0., 0.])
        if unloaded:
            trace.append({"step": tick, "disk_released_before_gripper_opened": True})
            return move_wrist(goal + withdrawal + [-.025, 0., .142], rotation, 62) and hold(16)

        # The handle can remain threaded around an open finger. Slide the
        # fingers out parallel to the box floor before lifting the wrist.
        opening_at_release = gripping()
        trace.append({"step": tick, "release_gripper_rad": opening_at_release})
        planar = np.r_[withdrawal[:2], 0.]
        slide = .052 * planar / np.linalg.norm(planar)
        relief = goal + [0., 0., .050]
        if opening_at_release < .18:
            retreat = goal + slide
            if not (move_wrist(retreat, rotation, 58) and hold(30)):
                return False
            relief = retreat + [0., 0., .050]
        if not (move_wrist(relief, rotation, 50) and hold(34)):
            return False
        opening_after_relief = gripping()
        if opening_at_release >= .18 and opening_after_relief < .18:
            # Let a bound finger open with the part still supported, then
            # slide out before a vertical move can catch the handle again.
            relief += slide
            if not (move_wrist(relief, rotation, 58) and hold(30)):
                return False
        trace.append({"step": tick, "gripper_rad_after_shallow_relief": opening_after_relief})
        raised = relief + [0., 0., .150]
        if not (move_wrist(raised, rotation, 70) and hold(24)):
            return False
        current = images_and_camera()
        change = box_content_change(empty_box_view, current, box)
        disk = packed_disk(*current, box)
        if disk is None or np.max(np.abs(disk - box)) > .045:
            disk = packed_disk(*current, box, height=BOX_RIM_Z - .019)
        opening_after_lift = gripping()
        wrist = calibration.arm_poses(read_sensors(observation)[1])[1]
        fingertip = wrist[:3] + Rotation.from_quat(wrist[3:]).apply([-.285, 0., 0.])
        trace.append({"step": tick, "box_change_after_vertical_release": change,
                      "gripper_rad_after_vertical_release": opening_after_lift,
                      "release_fingertip_m": fingertip.tolist()})
        centered_disk = disk is not None and np.max(np.abs(disk - box)) <= .045
        # A large change across the box means the arm or a raised disk may
        # still block the view. Keep the fingertips over the box in that case.
        if .075 <= change <= .34 and centered_disk:
            return move_wrist(raised + withdrawal, rotation, 65) and hold(28)

        # Release any threaded handle by pointing the fingertips down and
        # using the measured box center to keep the drop inside the rim.
        axis = np.cross(tool.apply([-1., 0., 0.]), [0., 0., -1.])
        tipped = Rotation.from_rotvec(.74 * axis / np.linalg.norm(axis)) * tool
        unhook = np.r_[box, BOX_RIM_Z + .085] - tipped.apply(HELD_DISK_CENTER)
        q = tipped.as_quat()
        trace.append({"step": tick, "unhook_wrist_m": unhook.tolist()})
        return (move_wrist(unhook, q, 78) and hold(60)
                and move_wrist(unhook + [0., 0., .18], q, 68) and hold(28))

    def deposit(goal, orientation, box):
        hover = goal + [0., 0., .13]
        if not (move_wrist(goal + [0., 0., .30], orientation, 105)
                and move_wrist(hover, orientation, 55) and hold(34)):
            return False
        if gripping() >= unloaded_at:
            return withdraw_open_gripper(hover, orientation, box)
        return (move_wrist(goal, orientation, 65) and hold(40)
                and withdraw_open_gripper(goal, orientation, box))

    def recover_disk(disk, goal, rotation, box):
        # The round part was released with this handle orientation. Approach
        # the observed landing point with the fingers open before regrasping.
        wrist = disk - [0., 0., .005] - rotation.apply(HELD_DISK_CENTER)
        orientation = rotation.as_quat()
        action[0, 15] = 1.
        if not (move_wrist(wrist + [0., 0., .24], orientation, 85)
                and move_wrist(wrist, orientation, 80) and hold(23)):
            return False
        action[0, 15] = -1.
        if not (hold(35) and .15 < gripping() < 1.65
                and move_wrist(wrist + [0., 0., .18], orientation, 60) and .15 < gripping() < 1.65):
            return False
        return deposit(goal, orientation, box)

    def nudge_disk(disk, box):
        shift = box - disk[:2]
        distance = np.linalg.norm(shift)
        if not .018 <= distance <= .100 or disk[2] > BOX_RIM_Z + .055:
            return False
        inward = shift / distance
        heading = float(np.arctan2(inward[1], inward[0]))
        tool = Rotation.from_euler("z", heading) * Rotation.from_euler("y", -1.96)
        tip = np.r_[disk[:2] - .038 * inward, BOX_RIM_Z + .065]
        start = tip - tool.apply([-.285, 0., 0.])
        end = start + np.r_[min(.065, distance + .025) * inward, -.033]
        q = tool.as_quat()
        if not move_wrist(start + [0., 0., .11], q, 75):
            return False
        action[0, 15] = -1.
        trace.append({"step": tick, "disk_nudge_m": shift.tolist()})
        if not (hold(23) and move_wrist(start, q, 55) and move_wrist(end, q, 58)
                and hold(30) and move_wrist(end + [0., 0., .14], q, 60)):
            return False
        action[0, 15] = 1.
        return hold(28)

    def verify_part_near_rim(box, disk):
        # A tilted but supported part can bias the flat outline fit. Confirm
        # its central handle independently after the open wrist is clear.
        if np.max(np.abs(disk[:2] - box)) > .095 or disk[2] > BOX_RIM_Z + .043:
            return False
        if packed_handle(*empty_box_view, box) is not None:
            return False
        previous = None
        for _ in range(3):
            current = images_and_camera()
            change = box_content_change(empty_box_view, current, box)
            handle = packed_handle(*current, box)
            if (handle is not None and .075 <= change <= .34 and gripping() < .18
                    and np.linalg.norm(handle - disk[:2]) <= .045):
                if previous is not None and np.linalg.norm(handle - previous) <= .022:
                    trace.append({"step": tick, "verified_packed_handle_m": handle.tolist()})
                    return True
                previous = handle
            else:
                previous = None
            if not hold(32):
                return False
        return False

    def verify_release(box):
        first = packed_disk(*images_and_camera(), box)
        disk = inspect_disk_height(box)
        if finished:
            return False, None
        change = box_content_change(empty_box_view, images_and_camera(), box)
        trace.append({"step": tick, "packed_box_change": change})
        minimum_change = .055 if disk is not None else .075
        if change < minimum_change:
            return False, None
        if disk is not None:
            lateral_error = np.max(np.abs(disk[:2] - box))
            clearance = BOX_HALF_WIDTH - .150 - lateral_error
            if disk[2] <= BOX_RIM_Z - .024 and clearance >= -.060:
                return True, disk
            if disk[2] <= BOX_RIM_Z + .012 and lateral_error <= .060:
                return True, disk
            if lateral_error <= .060 and disk[2] <= BOX_RIM_Z + .052:
                # A shallow view can fit several heights to a tilted disk.
                # Confirm the projected outline on the working box plane
                # before touching a disk whose image already looks settled.
                height = min(float(disk[2]), BOX_RIM_Z - .019)
                if confirm_packed_disk(box, None, height=height, tolerance=.061):
                    return True, disk
            return verify_part_near_rim(box, disk), disk
        return confirm_packed_disk(box, first), disk

    reason = "empty_gripper"
    if anchor is None:
        reason = "chamber_not_visible"
        for _ in range(20):
            if not hold(3):
                break
            anchor = open_chamber_anchor(*images_and_camera())
            if anchor is not None:
                if tick < 30 and not hold(30 - tick):
                    anchor = None
                break
        if anchor is None and not finished and .15 < gripping() < holding_limit:
            # Near the rim, the carried disk and fingers can hide the edge.
            # Step back with the disk raised to bring the chamber into view.
            action[0, 16] = -.125
            backed = hold(47)
            action[0, 16:] = 0.
            if backed and hold(18):
                anchor = open_chamber_anchor(*images_and_camera())
    if anchor is not None and not finished and .15 < gripping() < holding_limit:
        disk, forward_yaw = anchor
        chamber_frame = Rotation.from_euler("z", forward_yaw).as_matrix()[:2, :2]
        box = np.asarray(disk[:2]) + chamber_frame @ DISK_TO_BOX
        if held_start:
            ready = reach_box_from_held_start(box, forward_yaw)
            reason = "box_not_visible" if ready is None else release_held_part(*ready)
        else:
            odometry.update(*images_and_camera())
            reason = "transport_failed"
            # Move backwards first to clear the chamber rim, cross in the aisle,
            # then approach the box. Keep the part's lift height during transport.
            backward = chamber_frame @ np.array([-.20, 0.])
            desired_box = chamber_frame @ np.array([.70, -.34])
            transport = box - desired_box + chamber_frame @ np.array([-.12, 0.])
            if drive(backward, .027) and drive(transport, .035):
                reason = "box_not_visible"
                relative_yaw = forward_yaw - float(np.arctan2(pose[1, 0], pose[0, 0]))
                estimate = pose[:2, :2].T @ (box - pose[:2, 2])
                found = box_center(*images_and_camera(), estimate, relative_yaw)
                if found is not None:
                    box = pose[:2, :2] @ found + pose[:2, 2]
                    reason = "box_alignment_failed"
                    if drive(box - desired_box, .020):
                        relative_yaw = forward_yaw - float(np.arctan2(pose[1, 0], pose[0, 0]))
                        estimate = pose[:2, :2].T @ (box - pose[:2, 2])
                        found = box_center(*images_and_camera(), estimate, relative_yaw)
                        if found is not None:
                            reference, camera = images_and_camera()
                            empty_box_view = reference.copy(), camera
                            goal, rotation = level_release_pose(found, relative_yaw, EXTRACTED_DROP_OFFSET)
                            q = rotation.as_quat()
                            trace.append({"step": tick, "box_xy_m": found.tolist(), "release_target_m": goal.tolist()})
                            reason = "release_interrupted"
                            if deposit(goal, q, found):
                                reason = "part_not_seen_in_box"
                                placed, disk = verify_release(found)
                                if placed:
                                    reason = "release_finished"
                                elif disk is not None and not finished:
                                    reason = "part_above_box_floor"
                                    if nudge_disk(disk, found):
                                        placed, disk = verify_release(found)
                                    if not placed and disk is not None and not finished and recover_disk(disk, goal, rotation, found):
                                        placed, _ = verify_release(found)
                                    if placed:
                                        reason = "release_finished"

    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    report = {"reason": reason, "steps": tick, "trace": trace}
    (path / "packing.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Packing: {reason} at tick {tick}", flush=True)
    return reason == "release_finished", finished
