"""Place the held old part into the packing box."""

import json
from pathlib import Path

import cv2
import numpy as np
from astra.perception.galbot import GalbotCalibration, array, read_sensors, transform
from astra.perception.localization import _table
from astra.perception.planar_odometry import PlanarOdometry
from scipy.spatial.transform import Rotation, Slerp

from stage2_extract import HELD_DISK_CENTER, VISUAL_GRASP_LIMIT_RAD, find_lifted_disk, fit_circle, open_chamber_anchor


BOX_RIM_Z = .773
HANDLE_VIEW_Z = BOX_RIM_Z + .017
BOX_HALF_WIDTH = .175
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


def box_center(rgb, camera, prediction, yaw):
    """Find a compact square rim near the expected empty box."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 21, 58)
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    corners = BOX_HALF_WIDTH * np.array([[-1., -1.], [-1., 1.], [1., 1.], [1., -1.]])
    samples = corners[:, None, :] + (np.roll(corners, -1, axis=0) - corners)[:, None, :] * np.linspace(
        .12, .88, 21
    )[None, :, None]
    frame = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
    offsets = np.linspace(-.130, .130, 19)
    xy = np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    xy = prediction + xy @ frame.T
    points = xy[:, None, None, :] + samples[None] @ frame.T
    uv = camera.project(np.c_[points.reshape(-1, 2), np.full(points.size // 2, BOX_RIM_Z)])
    valid = np.isfinite(uv).all(axis=1)
    indices = np.rint(np.where(valid[:, None], uv, -1.)).astype(int)
    x, y = indices.T
    valid &= (x >= 2) & (x < camera.width - 2) & (y >= 2) & (y < camera.height - 2)
    support = np.zeros(len(uv))
    support[valid] = np.exp(-distance[y[valid], x[valid]] / 2.)
    perimeter = support.reshape(len(xy), 4, -1).mean(axis=-1)
    scores = .7 * perimeter.mean(axis=1) + .3 * perimeter.min(axis=1)
    scores -= .7 * np.linalg.norm(xy - prediction, axis=1)
    scores[perimeter.min(axis=1) < .20] = 0.
    best = int(np.argmax(scores))
    return xy[best] if scores[best] >= .42 else None


def packed_disk(rgb, camera, box, *, height=PACKED_DISK_Z):
    return fit_circle(rgb, camera, box, np.linspace(-.10, .10, 27),
                      (.143, .148, .153, .158), height, .7, .43)


def box_content_change(reference, current, box, *, reference_box=None):
    """Measure newly visible material in the center of a stationary packing box."""
    axis = np.linspace(-.114, .114, 45)
    offsets = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    offsets = offsets[np.linalg.norm(offsets, axis=1) <= .114]
    if reference_box is None:
        reference_box = box
    visible = np.ones(len(offsets), dtype=bool)
    indices = []
    for (rgb, camera), center in ((reference, reference_box), (current, box)):
        samples = np.c_[center + offsets, np.full(len(offsets), .760)]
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


def packed_handle(rgb, camera, box, *, darkness=110, near=None):
    """Locate the part's dark handle recess near the middle of the box."""
    height = HANDLE_VIEW_Z
    corners = box + np.array([[-.13, -.13], [-.13, .13], [.13, -.13], [.13, .13]])
    pixels = camera.project(np.c_[corners, np.full(len(corners), height)])
    if not np.isfinite(pixels).all():
        return None
    x0, y0 = np.maximum(np.floor(pixels.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(pixels.max(axis=0)).astype(int) + 1, [camera.width, camera.height])
    if x0 >= x1 or y0 >= y1:
        return None
    crop = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((crop < darkness).astype(np.uint8))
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
        min_width, max_length = (.014, .053) if near is None else (.011, .068)
        if not (min_width <= width <= .034 and .026 <= length <= max_length):
            continue
        if np.linalg.norm(center - box) > .095:
            continue
        distance = np.linalg.norm(center - (box if near is None else near))
        if (near is None or distance <= .024) and (best is None or distance < best[0]):
            best = distance, np.asarray(center)
    return None if best is None else best[1]


def packed_handle_position(head, wrist, cameras):
    """Triangulate the handle detections projected to the common reference plane."""
    origins = [cameras[name].base_from_optical[:3, 3] for name in ("head", "right_wrist")]
    rays = [np.r_[point, HANDLE_VIEW_Z] - origin for point, origin in zip((head, wrist), origins)]
    lengths = np.linalg.lstsq(np.column_stack((rays[0], -rays[1])), origins[1] - origins[0], rcond=None)[0]
    first, second = np.asarray(origins) + lengths[:, None] * rays
    if min(lengths) <= 0. or np.linalg.norm(first - second) > .012:
        return None
    return .5 * (first + second)


def stereo_packed_handle(images, cameras, box):
    """Estimate handle height even when the two views have different glare."""
    if "right_wrist" not in images:
        return None
    head, wrist = ([packed_handle(images[key], cameras[key], box, darkness=value)
                    for value in range(90, 151, 10)] for key in ("head", "right_wrist"))
    positions = []
    for first in head:
        for second in wrist:
            if first is None or second is None or np.linalg.norm(first - second) > .045:
                continue
            point = packed_handle_position(first, second, cameras)
            if point is not None and abs(point[2] - HANDLE_VIEW_Z) < .090:
                positions.append(point)
    return np.median(positions, axis=0) if positions else None


def perched_handle(samples, box):
    """A centered circle can hide a tilted part resting on the rim."""
    if len(samples) < 3:
        return None
    center = np.median(samples, axis=0)
    supported = sum(np.linalg.norm(point - center) <= .015 for point in samples)
    if (supported >= 3 and center[2] > BOX_RIM_Z + .014
            and .018 <= np.linalg.norm(center[:2] - box) <= .095):
        return center
    return None


def centered_packed_handle(samples, box):
    """Check the handle against the new box center after a sliding release."""
    if len(samples) < 3:
        return False
    spread = np.max(np.ptp(samples, axis=0))
    offset = np.linalg.norm(np.median(samples, axis=0)[:2] - box)
    # Allow two millimetres of stereo height noise only when the handle
    # is both stationary and close to the center of the shifted box.
    limit = .016 if spread <= .006 and offset <= .012 else .014
    return (spread <= .015 and offset < .018
            and all(BOX_RIM_Z - .023 <= point[2] <= BOX_RIM_Z + limit for point in samples))


def settled_box_and_handle(samples):
    """Check the rim and handle together after moving to the higher view."""
    if len(samples) < 3:
        return None
    boxes, handles = map(np.asarray, zip(*samples))
    if np.max(np.ptp(boxes, axis=0)) > .025 or np.max(np.ptp(handles, axis=0)) > .015:
        return None
    box, handle = np.median(boxes, axis=0), np.median(handles, axis=0)
    if (BOX_RIM_Z - .023 <= handle[2] <= BOX_RIM_Z + .011
            and np.linalg.norm(handle[:2] - box) <= .060):
        return box, np.r_[handle[:2], handle[2] - .027]
    return None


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


def packing_view_wrist(wrist, camera, box, *, elevated=False):
    """Aim the wrist camera at the box from clear space above its near corner."""
    tool_from_camera = np.linalg.inv(transform(wrist[:3], wrist[3:])) @ camera.base_from_optical
    look_from = np.r_[box + [-.29, -.08], 1.30] if elevated else np.r_[box + [-.27, -.18], 1.18]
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

    def part_still_held():
        if gripping() < unloaded_at:
            return True
        if not visual_grasp:
            return False
        images, joints = read_sensors(observation)
        camera = calibration.cameras(joints)["head"]
        wrist = calibration.arm_poses(joints)[1]
        return find_lifted_disk(images["head"], camera, wrist) is not None

    def drive(target, tolerance, *, speed_limit=.19):
        for _ in range(70):
            current_yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
            change = pose[:2, :2].T @ (target - pose[:2, 2])
            yaw = forward_yaw - current_yaw
            if np.linalg.norm(change) < tolerance and abs(yaw) < .045:
                action[0, 16:] = 0.
                return hold(22, track=True)
            speed = np.clip(1.65 * change, -speed_limit, speed_limit)
            action[0, 16:] = [*speed, np.clip(1.6 * yaw, -.30, .30)]
            if tick % 20 == 0:
                trace.append({"step": tick, "base_xy_m": pose[:2, 2].tolist(), "yaw_rad": current_yaw,
                              "goal_xy_m": target.tolist(), "gripper_rad": gripping()})
            if not hold(10, track=True):
                trace.append({"step": tick, "transport_tracking_lost": lost})
                return False
            if not part_still_held():
                trace.append({"step": tick, "transport_part_lost_gripper_rad": gripping()})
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
            if not hold(10):
                break
            if gripping() <= .15 or not (part_still_held() if visual_grasp else gripping() < 1.65):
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

    def inspect_box(box, yaw):
        _, encoders = read_sensors(observation)
        wrist = calibration.arm_poses(encoders)[1]
        camera = calibration.cameras(encoders)["right_wrist"]
        point, orientation = packing_view_wrist(wrist, camera, box)
        if not (move_wrist(point, orientation, 65) and hold(24)):
            return box, None
        # Release can slide the box on the table. Confirm the new rim center
        # from two stopped views before measuring the disk against it.
        first = box_center(*images_and_camera(), box, yaw)
        if first is not None and .035 < np.linalg.norm(first - box) <= .165:
            if not hold(12):
                return box, None
            confirmed = box_center(*images_and_camera(), box, yaw)
            if confirmed is not None and np.linalg.norm(confirmed - first) <= .032:
                trace.append({"step": tick, "packing_box_shift_m": (confirmed - box).tolist()})
                box = confirmed
        disk = None
        for elevated in (False, True):
            images, encoders = read_sensors(observation)
            cameras = calibration.cameras(encoders)
            if "right_wrist" not in images:
                break
            if elevated:
                wrist = calibration.arm_poses(encoders)[1]
                point, orientation = packing_view_wrist(wrist, cameras["right_wrist"], box, elevated=True)
                if not move_wrist(point, orientation, 78):
                    break
                # A corrective push can slide the box while the wrist hides
                # its rim. Recheck both features during the settling pause.
                samples = []
                for duration in (12, 8, 8):
                    if not hold(duration):
                        return box, None
                    images, encoders = read_sensors(observation)
                    cameras = calibration.cameras(encoders)
                    rim = box_center(images["head"], cameras["head"], box, yaw)
                    if rim is not None and gripping() < .18:
                        handle = stereo_packed_handle(images, cameras, rim)
                        if handle is not None:
                            samples.append((rim, handle))
                settled = settled_box_and_handle(samples)
                if settled is not None:
                    box, disk = settled
                    trace.append({"step": tick, "settled_packing_box_m": box.tolist()})
                    break
            viewed = packed_disk_pose([(images[view], cameras[view]) for view in ("head", "right_wrist")], box)
            if viewed is not None:
                disk = viewed
                break
        trace.append({"step": tick, "measured_packed_disk_m": None if disk is None else disk.tolist()})
        return box, disk

    def unhook_over_box(box, tool):
        # Point the open fingers down over the box so a threaded handle can
        # slide off without taking the disk away with the retracting wrist.
        axis = np.cross(tool.apply([-1., 0., 0.]), [0., 0., -1.])
        tipped = Rotation.from_rotvec(.74 * axis / np.linalg.norm(axis)) * tool
        unhook = np.r_[box, BOX_RIM_Z + .085] - tipped.apply(HELD_DISK_CENTER)
        q = tipped.as_quat()
        trace.append({"step": tick, "unhook_wrist_m": unhook.tolist()})
        return (move_wrist(unhook + [0., 0., .07], q, 78)
                and move_wrist(unhook, q, 50) and hold(60)
                and move_wrist(unhook + [0., 0., .18], q, 68) and hold(28))

    def withdraw_open_gripper(goal, rotation, box, *, reference_box=None):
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
        change = box_content_change(empty_box_view, current, box, reference_box=reference_box)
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

        return unhook_over_box(box, tool)

    def deposit(goal, orientation, box, *, reference_box=None):
        hover = goal + [0., 0., .13]
        if not (move_wrist(goal + [0., 0., .30], orientation, 105)
                and move_wrist(hover, orientation, 55) and hold(34)):
            return False
        if gripping() >= unloaded_at:
            return withdraw_open_gripper(hover, orientation, box, reference_box=reference_box)
        return (move_wrist(goal, orientation, 65) and hold(40)
                and withdraw_open_gripper(goal, orientation, box, reference_box=reference_box))

    def recover_disk(disk, goal, rotation, box, reference_box):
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
        return deposit(goal, orientation, box, reference_box=reference_box)

    def nudge_disk(disk, box, *, alternate=False):
        shift = box - disk[:2]
        distance = np.linalg.norm(shift)
        if not .018 <= distance <= .100 or disk[2] > BOX_RIM_Z + .055:
            return False, False
        inward = shift / distance
        heading = float(np.arctan2(inward[1], inward[0]))
        tool = Rotation.from_euler("z", heading) * Rotation.from_euler("y", -1.96)
        if alternate:
            # Use an outboard clearance pose to change elbow configuration
            # before bringing the fingertips back over the same handle.
            tool = Rotation.from_euler("zy", [15., -125.], degrees=True)
            wrist = calibration.arm_poses(read_sensors(observation)[1])[1]
            parking = np.array([.38, -.48, 1.46])
            turned = tool * Rotation.from_euler("z", -135., degrees=True)
            if not (move_wrist(parking, wrist[3:], 65)
                    and move_wrist(parking, turned.as_quat(), 85) and hold(15)):
                return False, False
        tip = np.r_[disk[:2] - .038 * inward, max(BOX_RIM_Z + .065, disk[2] + .037)]
        start = tip - tool.apply([-.285, 0., 0.])
        depth = min(.067, tip[2] - max(BOX_RIM_Z + .008, disk[2] - .016))
        end = start + np.r_[min(.065, distance + .025) * inward, -depth]
        q = tool.as_quat()
        if not move_wrist(start + [0., 0., .11], q, 90 if alternate else 75):
            return False, False
        action[0, 15] = -1.
        trace.append({"step": tick, "disk_nudge_m": shift.tolist()})
        if not (hold(23) and move_wrist(start, q, 80 if alternate else 55)
                and move_wrist(end, q, 88 if alternate else 58) and hold(30)):
            return False, False
        wrist = calibration.arm_poses(read_sensors(observation)[1])[1]
        actual_tip = wrist[:3] + Rotation.from_quat(wrist[3:]).apply([-.285, 0., 0.])
        expected_tip = end + tool.apply([-.285, 0., 0.])
        blocked = np.linalg.norm(actual_tip - expected_tip) > .035
        if blocked:
            trace.append({"step": tick, "nudge_fingertip_error_m": (actual_tip - expected_tip).tolist()})
        if not move_wrist(end + [0., 0., .14], q, 60):
            return False, blocked
        action[0, 15] = 1.
        return hold(28), blocked

    def verify_part_near_rim(box, disk, reference_box, *, require_wrist_handle=False, centered_handle=False):
        # A tilted but supported part can bias the flat outline fit. Confirm
        # its central handle independently after the open wrist is clear.
        lateral_error = np.max(np.abs(disk[:2] - box))
        offset_outline = lateral_error > .085
        needs_handle_height = centered_handle and (disk[2] > BOX_RIM_Z + .012 or offset_outline)
        max_outline_height = BOX_RIM_Z + (.055 if needs_handle_height else .027)
        # A high outline can belong to a tilted disk overhanging the rim.
        # Require its triangulated handle to be closer to the box center.
        stereo_center_limit = .040 if disk[2] > BOX_RIM_Z + .045 else .045 if offset_outline else .065
        if lateral_error > .095 or disk[2] > max_outline_height:
            return False
        if packed_handle(*empty_box_view, reference_box) is not None:
            return False
        # A centered outline can coincide with glare in both cameras.
        # Search for a brighter head handle only at the new box center.
        allow_bright_head = (
            needs_handle_height and lateral_error <= .025 and disk[2] <= BOX_RIM_Z + .038
            and packed_handle(*empty_box_view, reference_box, darkness=140, near=reference_box) is None
        )
        previous = None
        previous_stereo = None
        wrist_reference = None
        bridged_head_glare = False
        samples = 5 if needs_handle_height else 4 if centered_handle else 3
        for _ in range(samples):
            images, joints = read_sensors(observation)
            cameras = calibration.cameras(joints)
            current = images["head"], cameras["head"]
            change = box_content_change(empty_box_view, current, box, reference_box=reference_box)
            handle = packed_handle(*current, box)
            if centered_handle and handle is None:
                handle = packed_handle(*current, box, darkness=100)
                if handle is None:
                    handle = packed_handle(*current, box, darkness=90)
                if handle is None and allow_bright_head:
                    handle = packed_handle(*current, box, darkness=140, near=box)
            matching = False
            stereo = None
            if handle is not None and needs_handle_height:
                stereo = packed_handle_at_rim(
                    images, cameras, box, handle, center_limit=stereo_center_limit, allow_bright_wrist=True
                )
                matching = stereo is not None
            elif handle is not None and (require_wrist_handle or centered_handle):
                wrist_handle = (packed_handle(images["right_wrist"], cameras["right_wrist"], box)
                                if "right_wrist" in images else None)
                matching = wrist_handle is not None and np.linalg.norm(handle - wrist_handle) <= .024
                if centered_handle and not matching and "right_wrist" in images:
                    # A dark reflection can join the edge of the handle in
                    # the wrist image. Check the darker core against the head.
                    wrist_handle = packed_handle(images["right_wrist"], cameras["right_wrist"], box, darkness=100)
                    matching = wrist_handle is not None and np.linalg.norm(handle - wrist_handle) <= .024
                    if not matching and BOX_RIM_Z - .010 <= disk[2] <= BOX_RIM_Z + .012:
                        # Glare can erase the wrist handle while leaving the
                        # disk outline visible in both cameras at tray height.
                        height = BOX_RIM_Z - .028
                        head_disk = packed_disk(*current, box, height=height)
                        wrist_disk = packed_disk(images["right_wrist"], cameras["right_wrist"], box, height=height)
                        matching = (head_disk is not None and wrist_disk is not None
                                    and np.linalg.norm(head_disk - wrist_disk) <= .030
                                    and np.linalg.norm(handle - wrist_disk) <= .065)
                if require_wrist_handle and not matching:
                    handle = None
            reference = box if centered_handle else disk[:2]
            tolerance = .065 if centered_handle else .045
            if (handle is not None and .075 <= change <= .34 and gripping() < .18
                    and np.linalg.norm(handle - reference) <= tolerance):
                if matching:
                    wrist_reference = handle
                stable_head = previous is not None and np.linalg.norm(handle - previous) <= .022
                if not stable_head:
                    previous_stereo = None
                confirmed_center = (not centered_handle or wrist_reference is not None
                                    and np.linalg.norm(handle - wrist_reference) <= .022)
                confirmed_height = (not needs_handle_height or stereo is not None and previous_stereo is not None
                                    and np.linalg.norm(stereo - previous_stereo) <= .022)
                if stable_head and confirmed_center and confirmed_height:
                    trace.append({"step": tick, "verified_packed_handle_m": handle.tolist()})
                    return True
                previous = handle
                # Brief wrist glare is common while the head still tracks
                # the same stationary handle. Keep the last usable depth.
                if stereo is not None:
                    previous_stereo = stereo
                    bridged_head_glare = False
            else:
                if (needs_handle_height and handle is None and previous_stereo is not None
                        and not bridged_head_glare and "right_wrist" in images and .075 <= change <= .34
                        and gripping() < .18):
                    camera = cameras["right_wrist"]
                    wrist = packed_handle(images["right_wrist"], camera, box)
                    pixel = camera.project(previous_stereo[None])
                    expected = camera.pixels_on_plane(pixel, HANDLE_VIEW_Z)[0, :2]
                    bridged_head_glare = wrist is not None and np.linalg.norm(wrist - expected) <= .022
                    if not bridged_head_glare:
                        previous = None
                        previous_stereo = None
                else:
                    previous = None
                    previous_stereo = None
            if not hold(32):
                return False
        return False

    def confirm_packed_from_both_views(box):
        previous = None
        for _ in range(4):
            images, joints = read_sensors(observation)
            cameras = calibration.cameras(joints)
            if "right_wrist" not in images or gripping() >= .18:
                return False
            height = BOX_RIM_Z - .028
            head = packed_disk(images["head"], cameras["head"], box, height=height)
            wrist = packed_disk(images["right_wrist"], cameras["right_wrist"], box, height=height)
            if (head is not None and wrist is not None and np.linalg.norm(head - wrist) <= .030
                    and np.max(np.abs(wrist - box)) <= .10):
                if previous is not None and np.linalg.norm(wrist - previous) <= .022:
                    trace.append({"step": tick, "verified_packed_stereo_m": wrist.tolist()})
                    return True
                previous = wrist
            if not hold(16):
                return False
        return False

    def confirm_centered_outline(box):
        previous = None
        for _ in range(3):
            images, joints = read_sensors(observation)
            cameras = calibration.cameras(joints)
            if "right_wrist" not in images or gripping() >= .18:
                return False
            views = [(images[name], cameras[name]) for name in ("head", "right_wrist")]
            disk = packed_disk_pose(views, box)
            if (disk is not None and disk[2] <= BOX_RIM_Z + .024
                    and np.linalg.norm(disk[:2] - box) <= .035):
                if previous is not None and np.linalg.norm(disk - previous) <= .022:
                    trace.append({"step": tick, "verified_centered_outline_m": disk.tolist()})
                    return True
                previous = disk
            else:
                previous = None
            if not hold(32):
                return False
        return False

    def packed_handle_at_rim(images, cameras, box, head, *, center_limit=.095, allow_bright_wrist=False):
        if "right_wrist" not in images:
            return None
        head_view = images["head"], cameras["head"]
        wrist_view = images["right_wrist"], cameras["right_wrist"]
        wrists = [packed_handle(*wrist_view, box, darkness=darkness) for darkness in (110, 100, 90)]
        for darkness in (None, 100, 90):
            candidate = head if darkness is None else packed_handle(*head_view, box, darkness=darkness)
            for wrist in wrists:
                if candidate is None or wrist is None or np.linalg.norm(candidate - wrist) > .024:
                    continue
                position = packed_handle_position(candidate, wrist, cameras)
                if (position is not None and BOX_RIM_Z - .023 <= position[2] <= BOX_RIM_Z + .023
                        and np.linalg.norm(position[:2] - box) <= center_limit):
                    return position
        if allow_bright_wrist and head is not None:
            # The head sees the dark recess while the wrist can see a bright
            # reflection. Only search close to the independently observed handle.
            for darkness in (140, 155, 170):
                wrist = packed_handle(*wrist_view, box, darkness=darkness, near=head)
                position = None if wrist is None else packed_handle_position(head, wrist, cameras)
                if (position is not None and BOX_RIM_Z - .023 <= position[2] <= BOX_RIM_Z + .023
                        and np.linalg.norm(position[:2] - box) <= min(.030, center_limit)):
                    return position
        return None

    def verify_release(reference_box, yaw):
        box, disk = inspect_box(reference_box, yaw)
        if finished:
            return False, None, box
        change = box_content_change(empty_box_view, images_and_camera(), box, reference_box=reference_box)
        trace.append({"step": tick, "packed_box_change": change})
        minimum_change = .055 if disk is not None else .075
        if change < minimum_change:
            return False, None, box
        if disk is not None:
            lateral_error = float(np.max(np.abs(disk[:2] - box)))
            moved_box = np.linalg.norm(box - reference_box) > .035
            shifted = moved_box and lateral_error >= .045
            if shifted or (disk[2] > BOX_RIM_Z + .006 and lateral_error <= .025):
                # A shifted box can leave the part across its rim even when
                # glare gives a low circle fit. Sample more often during
                # the same settling window when the handle is off center.
                samples = []
                interval = 8 if moved_box else 16
                for elapsed in range(0, 65, interval):
                    if elapsed and not hold(interval):
                        return False, None, box
                    images, joints = read_sensors(observation)
                    point = stereo_packed_handle(images, calibration.cameras(joints), box)
                    if point is None:
                        continue
                    samples.append(point)
                    handle = perched_handle(samples, box)
                    if handle is not None:
                        trace.append({"step": tick, "perched_handle_m": handle.tolist()})
                        return False, np.r_[handle[:2], handle[2] - .027], box
                    if (moved_box and lateral_error <= .025 and gripping() < .18
                            and change >= .075 and centered_packed_handle(samples, box)):
                        trace.append({"step": tick, "centered_packed_handle_m": np.median(samples, axis=0).tolist()})
                        return True, disk, box
                    if len(samples) >= 3 and max(p[2] for p in samples) <= BOX_RIM_Z + .011:
                        break
            if BOX_RIM_Z - .025 < disk[2] <= BOX_RIM_Z + .006 and lateral_error >= .045:
                # A flat outline can lock onto the tray under a tilted disk.
                # Use the handle to locate the disk before trying to seat it.
                images, joints = read_sensors(observation)
                cameras = calibration.cameras(joints)
                head = packed_handle(images["head"], cameras["head"], box)
                handle = packed_handle_at_rim(images, cameras, box, head)
                if (handle is not None and np.linalg.norm(disk[:2] - handle[:2]) >= .055
                        and np.linalg.norm(handle[:2] - box) >= .036):
                    trace.append({"step": tick, "disk_reseat_handle_m": handle.tolist()})
                    return False, np.r_[handle[:2], disk[2]], box
            if disk[2] > BOX_RIM_Z + .012 or (disk[2] > BOX_RIM_Z + .006 and lateral_error >= .025):
                # A disk perched on the rim can still yield a repeatable
                # circle on the floor plane. Require the newly visible
                # handle in both cameras before accepting this fit.
                images, joints = read_sensors(observation)
                cameras = calibration.cameras(joints)
                head = packed_handle(images["head"], cameras["head"], box)
                reseat_handle = packed_handle_at_rim(images, cameras, box, head)
                # With a centered outline and an open gripper, repeat the
                # two-view height fit before trying a glare-obscured handle.
                if (change >= .075 and lateral_error <= .025 and disk[2] <= BOX_RIM_Z + .038
                        and confirm_centered_outline(box)):
                    return True, disk, box
                if verify_part_near_rim(box, disk, reference_box, centered_handle=True):
                    # A near-rim outline can follow a reflection along the
                    # tray. Use the observed, stationary handle to locate it.
                    return True, disk, box
                if verify_part_near_rim(box, disk, reference_box, require_wrist_handle=True):
                    return True, disk, box
                trace.append({"step": tick, "elevated_disk_offset_m": lateral_error})
                if reseat_handle is not None:
                    trace.append({"step": tick, "elevated_disk_reseat_handle_m": reseat_handle.tolist()})
                    return False, np.r_[reseat_handle[:2], reseat_handle[2] - .027], box
                return False, disk, box
        if change >= .075 and confirm_packed_from_both_views(box):
            return True, disk, box
        if disk is not None:
            clearance = BOX_HALF_WIDTH - .150 - lateral_error
            if disk[2] <= BOX_RIM_Z - .024 and clearance >= -.060:
                return True, disk, box
            if disk[2] <= BOX_RIM_Z - .024 and verify_part_near_rim(box, disk, reference_box, centered_handle=True):
                # A low outline fit can track the tray edge instead of the
                # disk. The centered, stationary handle provides a second fit.
                return True, disk, box
            if disk[2] <= BOX_RIM_Z + .012 and lateral_error <= .060:
                return True, disk, box
            if lateral_error <= .060 and disk[2] <= BOX_RIM_Z + .027:
                # A shallow view can fit several heights to a tilted disk.
                # Confirm the projected outline on the working box plane
                # before touching a disk whose image already looks settled.
                height = min(float(disk[2]), BOX_RIM_Z - .019)
                if confirm_packed_disk(box, None, height=height, tolerance=.061):
                    return True, disk, box
            return verify_part_near_rim(box, disk, reference_box), disk, box
        return confirm_packed_disk(box, None), disk, box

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
            if drive(backward, .027, speed_limit=.09 if visual_grasp else .19) and drive(transport, .035):
                relative_yaw = forward_yaw - float(np.arctan2(pose[1, 0], pose[0, 0]))
                estimate = pose[:2, :2].T @ (box - pose[:2, 2])
                found = box_center(*images_and_camera(), estimate, relative_yaw)
                if found is None:
                    trace.append({"step": tick, "pack_box_search_prior_m": estimate.tolist()})
                    ready = reach_box_from_held_start(estimate, relative_yaw)
                    if ready is not None:
                        found, relative_yaw = ready
                else:
                    box = pose[:2, :2] @ found + pose[:2, 2]
                    found = None
                    if drive(box - desired_box, .020):
                        relative_yaw = forward_yaw - float(np.arctan2(pose[1, 0], pose[0, 0]))
                        estimate = pose[:2, :2].T @ (box - pose[:2, 2])
                        found = box_center(*images_and_camera(), estimate, relative_yaw)
                reason = "box_not_visible"
                if found is not None:
                    reference, camera = images_and_camera()
                    empty_box_view = reference.copy(), camera
                    goal, rotation = level_release_pose(found, relative_yaw, EXTRACTED_DROP_OFFSET)
                    q = rotation.as_quat()
                    trace.append({"step": tick, "box_xy_m": found.tolist(), "release_target_m": goal.tolist()})
                    reason = "release_interrupted"
                    if deposit(goal, q, found):
                        reason = "part_not_seen_in_box"
                        placed, disk, observed_box = verify_release(found, relative_yaw)
                        if not placed and disk is None and not finished and gripping() < .18:
                            # An open encoder reading also occurs with a handle
                            # hanging from one finger. Reseat it over the last
                            # unobscured box center before looking again.
                            if unhook_over_box(found, rotation):
                                placed, disk, observed_box = verify_release(found, relative_yaw)
                        if not placed and disk is not None and not finished:
                            reason = "placement_not_confirmed"
                            nudged, blocked = nudge_disk(disk, observed_box)
                            if nudged:
                                placed, disk, observed_box = verify_release(found, relative_yaw)
                            if not placed and disk is not None and blocked and not finished:
                                nudged, _ = nudge_disk(disk, observed_box, alternate=True)
                                if nudged:
                                    placed, disk, observed_box = verify_release(found, relative_yaw)
                            if not placed and disk is not None and not finished:
                                recovery_goal = goal + np.r_[observed_box - found, 0.]
                                if recover_disk(disk, recovery_goal, rotation, observed_box, found):
                                    placed, _, _ = verify_release(found, relative_yaw)
                        if placed:
                            reason = "release_finished"

    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    report = {"reason": reason, "steps": tick, "trace": trace}
    (path / "packing.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Packing: {reason} at tick {tick}", flush=True)
    return reason == "release_finished", finished
