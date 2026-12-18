"""Extract the exposed round part using calibrated RGB and gripper feedback."""

import json
from pathlib import Path

import cv2
import numpy as np
from policy.base import BasePolicy
from scipy.spatial.transform import Rotation, Slerp

from astra.perception.galbot import JOINT_DEFAULT_POS, GalbotCalibration, array, read_sensors
from motion_curves import pointing_down, wrist_at

# The disk rests on the chamber support. The heights are relative to base_link
# with the table and robot in their calibrated operating stance.
DISK_Z = .961
RIM_Z = 1.12
PIXEL_M = .0025
GRID_X = .21 + np.arange(514) * PIXEL_M
GRID_Y = .65 - np.arange(521) * PIXEL_M
ANGLES = np.linspace(0., 2 * np.pi, 72, endpoint=False)
RING = np.c_[np.cos(ANGLES), np.sin(ANGLES)]
OUTLINE_ANGLES = np.linspace(0., 2 * np.pi, 96, endpoint=False)
OUTLINE_RING = np.c_[np.cos(OUTLINE_ANGLES), np.sin(OUTLINE_ANGLES)]
GRIPPER_TIP = np.array([-.285, 0., 0.])
HANDLE_APPROACH_TIP = np.array([.055, .032, .070])
# The gripper stops near 1.70 rad when it closes on air. A loaded handle
# can rest near that stop, which requires a separate camera check.
VISUAL_GRASP_LIMIT_RAD = 1.69
HELD_DISK_CENTER = np.array([-.2614, .0449, .0147])
# Pure vertical grasp orientation (~13 deg lean toward +X, jaws closing
# front-to-back perpendicular to the left-right handle bar) keeps the disk
# level on pickup/drop-off without sweeping sideways against the rim.
VERTICAL_GRASP_QUAT = np.array([.4402, -.5534, .5534, .4402])
VERTICAL_HANDLE_TIP = np.array([.002, 0., .012])
VERTICAL_DISK_CENTER = np.array([-.3066, .0132, 0.])
# Grasp from the two-handed opening stance: the fingers lean 28 degrees along the handle bar, which keeps
# the right arm off its joint limits, while their pads close flat on the front and the back of the bar.
HANDLE_TIP_Z = .980
RISE_BLEND_SHARE = .8          # of the rise out of the chamber after which a blended carry takes over
# With a blended carry the part rises only to the height it is carried at (stage3_pack.CARRY_TIP), not past it and
# back, and the carry takes over still on the way up once the fingertips are BLEND_FROM_TIP_Z high: the disk then lies
# 19 cm inside the wall and is over the rim (1.12) within a few cm across. Rising .32 and stopping hard at the top, the
# hand then set off sideways with the robot at once (v35: 5 m/s^2 down at the top, 3.6 across). None: as before.
BLEND_RISE_TIP_Z = 1.25
BLEND_FROM_TIP_Z = 1.12
PART_HELD_RAD = 1.67     # the fingers stop short of this on the handle and near 1.70 when they miss it
# Fingers 40 deg from vertical, leaning along the handle bar (27.9 before). In paired spin tests (2026-12-16) it
# was not more resistant than 27.9; it is in the eval loops to measure how often the old part flips.
PART_GRASP = pointing_down(40., 90., 0.)
# Keep the arm clear of the front rim as it rotates into the grasp posture.
EXTRACTION_START_DISTANCE = .74
EXTRACTION_START_HEADING = .28

# Positions relative to the disk center in the chamber-facing frame.
# Each row specifies the position, xyzw tool orientation, gripper, and ticks.
APPROACH = (
    ((-.179, -.098, .300), (.437, -.544, .715, .022), 1., 65),
    ((-.159, -.074, .234), (.382, -.589, .712, .025), 1., 35),
    ((-.135, -.070, .234), (.327, -.605, .726, .017), 1., 18),
)
GRASP_AND_LIFT = (
    ((-.135, -.070, .234), (.327, -.605, .726, .017), -1., 22),
    ((-.176, -.064, .237), (.389, -.580, .716, .006), -1., 18),
    ((-.157, -.067, .314), (.322, -.599, .729, -.084), -1., 20),
    ((-.199, -.116, .438), (.339, -.649, .659, -.170), -1., 26),
    ((-.255, -.181, .532), (.321, -.683, .607, -.247), -1., 25),
)


def find_disk(gray, camera, *, near=None):
    """Find the known 30 cm disk in a top-down projection of the RGB frame."""
    xx, yy = np.meshgrid(GRID_X, GRID_Y)
    plane = np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, DISK_Z)]
    pixels = camera.project(plane).reshape(*xx.shape, 2).astype(np.float32)
    bird = cv2.remap(gray, pixels, None, cv2.INTER_LINEAR)
    smooth = cv2.GaussianBlur(bird, (5, 5), 1.4)
    high, votes = (70, 16) if near is None else (60, 13)
    circles = cv2.HoughCircles(smooth, cv2.HOUGH_GRADIENT, 1, 30, param1=high, param2=votes,
                               minRadius=54, maxRadius=66)
    if circles is None:
        return None

    best = None
    for u, v, radius in circles[0]:
        center = np.array([GRID_X[0] + u * PIXEL_M, GRID_Y[0] - v * PIXEL_M, DISK_Z])
        distance = 0. if near is None else float(np.linalg.norm(center[:2] - near))
        if distance > .09:
            continue
        inside = np.rint([u, v] + (radius - 4) * RING).astype(int)
        outside = np.rint([u, v] + (radius + 4) * RING).astype(int)
        if (np.any(outside < 0) or np.any(outside[:, 0] >= bird.shape[1])
                or np.any(outside[:, 1] >= bird.shape[0])):
            continue
        inner = bird[inside[:, 1], inside[:, 0]].astype(float)
        outer = bird[outside[:, 1], outside[:, 0]].astype(float)
        change = inner - outer
        support = float(np.mean(change > 12.))
        if near is None:
            if support < .46 or np.median(inner) < 120.:
                continue
        else:
            # The seated disk can appear brighter or darker as the camera
            # moves. With the rim as a prior, either edge polarity is valid.
            support = max(support, float(np.mean(change < -12.)))
            if support < .33 or np.mean(np.abs(change) > 12.) < .49:
                continue
            support -= distance + .012 * abs(radius - 60.)
        if best is None or support > best[0]:
            best = support, center
    return None if best is None else best[1]


def find_front_yaw(gray, camera, center):
    """Resolve chamber heading from the long rim segment in front of the disk."""
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return None
    best = None
    for line in lines.reshape(-1, 2, 2):
        if np.linalg.norm(line[1] - line[0]) < 75:
            continue
        ends = camera.pixels_on_plane(line, RIM_Z)[:, :2]
        if not np.isfinite(ends).all():
            continue
        delta = ends[1] - ends[0]
        length = np.linalg.norm(delta)
        if not .19 < length < .80 or abs(delta[0]) > .60 * abs(delta[1]):
            continue
        tangent = np.sign(delta[1]) * delta / length
        forward = np.array([tangent[1], -tangent[0]])
        separation = center[:2] - ends.mean(axis=0)
        if not .25 < separation @ forward < .46 or abs(separation @ tangent) > .5 * length + .08:
            continue
        if best is None or length > best[0]:
            best = length, float(np.arctan2(forward[1], forward[0]))
    return None if best is None else best[1]


def open_chamber_anchor(rgb, camera, *, max_rim_slope=.35, max_lateral=.32, near=None):
    """Recover the chamber center and direction from a visible transverse rim."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detected = cv2.createLineSegmentDetector().detect(gray)[0]
    if detected is None:
        return None
    front_hits = []
    back_hits = []
    for line in detected.reshape(-1, 2, 2):
        if np.linalg.norm(line[1] - line[0]) < 120:
            continue
        ends = camera.pixels_on_plane(line, RIM_Z)[:, :2]
        if not np.isfinite(ends).all():
            continue
        delta = ends[1] - ends[0]
        length = np.linalg.norm(delta)
        midpoint = ends.mean(axis=0)
        front = .21 < midpoint[0] < .55
        back = .82 < midpoint[0] < 1.30
        if not .51 < length < .76 or not (front or back) or abs(midpoint[1]) > max_lateral:
            continue
        if abs(delta[0]) > max_rim_slope * abs(delta[1]):
            continue
        tangent = np.sign(delta[1]) * delta / length
        forward = np.array([tangent[1], -tangent[0]])
        center = midpoint + (.36 if front else -.36) * forward
        if near is not None and np.linalg.norm(center - near) > .10:
            continue
        score = -abs(length - .70)
        yaw = float(np.arctan2(forward[1], forward[0]))
        (front_hits if front else back_hits).append((score, np.r_[center, DISK_Z], yaw))
    if front_hits:
        return max(front_hits, key=lambda hit: hit[0])[1:]
    if not back_hits:
        return None
    confidence, center, yaw = max(back_hits, key=lambda hit: hit[0])
    # Near-vertical lid poses show two parallel hinge edges. The lower
    # edge belongs to the cavity rim; projecting the upper edge on this
    # plane moves the target several centimetres past the true rim.
    lower = [hit for hit in back_hits if confidence - hit[0] <= .080
             and abs(center[0] - hit[1][0]) <= .12 and abs(center[1] - hit[1][1]) <= .075
             and abs(yaw - hit[2]) <= .10]
    return min(lower, key=lambda hit: hit[1][0])[1:]


def find_open_disk(rgb, camera, rim):
    """Measure the visible old disk and the chamber's front heading."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    disk = find_disk(gray, camera)
    yaw = None if disk is None else find_front_yaw(gray, camera, disk)
    if yaw is None and rim is not None:
        disk = find_disk(gray, camera, near=rim[0][:2])
        if disk is None:
            disk = seated_disk_outline(rgb, camera, rim[0][:2])
        yaw = rim[1]
    if disk is not None and yaw is not None and .48 <= disk[0] <= 1.30:
        if abs(disk[1]) <= .46 and abs(yaw) <= .38:
            return disk, yaw
    return None


def fit_circle(rgb, camera, center, offsets, radii, height, weight, minimum_score):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 13, 42)
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    centers = center + np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    best = None
    for radius in radii:
        points = centers[:, None, :] + radius * OUTLINE_RING
        pixels = camera.project(np.c_[points.reshape(-1, 2), np.full(points.size // 2, height)])
        valid = np.isfinite(pixels).all(axis=1)
        x, y = np.rint(np.where(valid[:, None], pixels, -1.)).astype(int).T
        valid &= (x >= 1) & (x < camera.width - 1) & (y >= 1) & (y < camera.height - 1)
        d = np.full(len(pixels), 12.)
        d[valid] = distance[y[valid], x[valid]]
        support = np.exp(-d.reshape(len(centers), -1) / 2.)
        perimeter = support.reshape(len(centers), 4, -1).mean(axis=2)
        score = support.mean(axis=1) - weight * np.linalg.norm(centers - center, axis=1)
        score[perimeter.min(axis=1) < .23] = 0.
        index = int(np.argmax(score))
        if best is None or score[index] > best[0]:
            best = score[index], centers[index]
    return None if best[0] < minimum_score else best[1]


def seated_disk_outline(rgb, camera, center):
    """Recover the disk's perimeter when reflections hide its intensity boundary."""
    outline = fit_circle(rgb, camera, center, np.linspace(-.085, .085, 19),
                         (.143, .149, .154, .159), DISK_Z, .85, .47)
    return None if outline is None else np.r_[outline, DISK_Z]


def find_lifted_disk(rgb, camera, wrist, *, held_offset=HELD_DISK_CENTER):
    """Look for the part outline near its expected position in the raised wrist."""
    center = wrist[:3] + Rotation.from_quat(wrist[3:]).apply(held_offset)
    for height in center[2] + np.array([0., .030, .060, -.030]):
        if height < DISK_Z + .18:
            continue
        found = fit_circle(rgb, camera, center[:2], np.linspace(-.048, .048, 13),
                           (.145, .153, .160), height, 1., .59)
        if found is not None:
            return found
    return None


def find_support(rgb, camera, prediction):
    """Measure the circular support inside the rim before the held part occludes it."""
    return fit_circle(rgb, camera, prediction, np.linspace(-.12, .12, 37),
                      (.106, .110, .114, .118), DISK_Z, .7, .54)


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


ABOVE_JOINT_SPEED = 1.45    # rad/s on the way to over a handle (the simulator holds the arm joints to 1.5)


def close_on_handle(motion, arm):
    """Behaviour: close a gripper until its fingers stop. Returns whether they stopped on a handle bar."""
    motion.grip_to(arm, -1.)
    last, still = motion.grip(arm), 0
    for tick in range(45):
        yield
        grip = motion.grip(arm)
        still = still + 1 if tick > 8 and abs(grip - last) < .006 else 0
        last = grip
        if still >= 3:
            break
    return .15 < last < PART_HELD_RAD


def lift_out_part(motion, outcome, *, arm=1, center=(0., 0.), tip_z=HANDLE_TIP_Z, rotation=PART_GRASP,
                  approach=.135, rise=.32, attempts=3, blend=False, first_approach=None):
    """Behaviour: pinch the handle of a part from above and lift the part straight up by ``rise``; with ``rise`` None,
    end as soon as the fingers close on the handle. With ``blend`` it ends near the top of the rise, the hand still
    going up, for a move sent with blend to carry the part on without stopping.

    ``outcome["held"]`` tells whether the gripper closed on the handle.
    """
    motion.grip_to(arm, 1.)
    for attempt in range(attempts):
        x, y = np.asarray(center) + (0., .006 * (-1) ** attempt * (attempt > 0))
        high = approach if attempt or first_approach is None else first_approach
        yield from motion.move(arm, [(wrist_at([x, y, tip_z + high], rotation), rotation)], speed=.9,
                               joint_speed=ABOVE_JOINT_SPEED)
        yield from motion.move(arm, [(wrist_at([x, y, tip_z], rotation), rotation)], speed=.5)
        yield from motion.until(lambda: motion.arrived(arm, .006, .05), .5)
        outcome["attempts"] = attempt + 1
        outcome["held"] = yield from close_on_handle(motion, arm)
        outcome["grip"] = motion.grip(arm)
        if outcome["held"]:
            motion.carry(arm)
            if rise is None:
                return
            top, share = tip_z + rise, RISE_BLEND_SHARE if blend else 1.
            if blend and BLEND_RISE_TIP_Z is not None:
                top, share = BLEND_RISE_TIP_Z, (BLEND_FROM_TIP_Z - tip_z) / (BLEND_RISE_TIP_Z - tip_z)
            yield from motion.move(arm, [(wrist_at([x, y, top], rotation), rotation)], speed=.8, share=share)
            outcome["grip"] = motion.grip(arm)
            outcome["held"] = .15 < outcome["grip"] < PART_HELD_RAD
            if outcome["held"]:
                return
            motion.carry(arm, False)
        motion.grip_to(arm, 1.)
        yield from motion.wait(.2)


class ExtractPartPolicy(BasePolicy):
    def get_model(self, config):
        self.calibration = GalbotCalibration()
        self.travel_wrist = self.calibration.arm_poses(JOINT_DEFAULT_POS)[1]

    def reset_model(self):
        self.chamber_anchor = None
        self.visual_grasp = False
        self.vertical_grasp = False
        self.chamber_view = None

    def get_action(self):
        raise RuntimeError("ExtractPartPolicy runs through eval")

    def eval(self, env, observation, config, video_writer):
        if config["actions_dim"] != 19 or config["env_cfg"]["num_envs"] != 1:
            raise ValueError("Extraction requires one Galbot-Mobile with native velocity actions")
        _, joints = read_sensors(observation)
        arms = self.calibration.arm_poses(joints)
        action = np.r_[arms.ravel(), 1., 1., 0., 0., 0.][None].astype(np.float32)
        trace = []
        tick = 0
        finished = False
        recovered_pinch_view = False
        bg_segments = []  # queued (arm, start_xyz, end_xyz, slerp, gripper, total, done)

        def enqueue_arm(arm, waypoints):
            """Queue non-blocking arm waypoints that advance in parallel with base alignment."""
            offset = arm * 7
            prev = action[0, offset:offset + 7].copy()
            for xyz, quat, gripper, count in waypoints:
                goal_xyz = np.asarray(xyz, dtype=float)
                slerp = Slerp([0., 1.], Rotation.from_quat([prev[3:], quat]))
                bg_segments.append([arm, prev[:3].copy(), goal_xyz, slerp, float(gripper), int(count), 0])
                prev = np.r_[goal_xyz, quat]

        def advance():
            nonlocal observation, finished, tick
            if finished:
                return False
            if bg_segments:
                # Advance one active segment per arm in parallel with base motion.
                seen_arms = set()
                remaining = []
                for seg in bg_segments:
                    arm = seg[0]
                    if arm in seen_arms:
                        remaining.append(seg)
                        continue
                    seen_arms.add(arm)
                    seg[6] += 1
                    frac = min(1., seg[6] / float(seg[5]))
                    offset = arm * 7
                    action[0, 14 + arm] = seg[4]
                    action[0, offset:offset + 3] = seg[1] + frac * (seg[2] - seg[1])
                    action[0, offset + 3:offset + 7] = seg[3](frac).as_quat()
                    if seg[6] < seg[5]:
                        remaining.append(seg)
                bg_segments[:] = remaining
            observation, terminated, truncated = env.step(action)
            finished = bool(np.asarray(terminated).any() or np.asarray(truncated).any())
            tick += 1
            return not finished

        def detect(allow_rim, prior=None):
            images, joints = read_sensors(observation)
            rgb = images["head"]
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            camera = self.calibration.cameras(joints)["head"]
            center = find_disk(gray, camera)
            if center is not None and (prior is None or np.linalg.norm(center[:2] - prior[0][:2]) <= .14):
                yaw = find_front_yaw(gray, camera, center)
                if yaw is not None:
                    return center, yaw
            measured_rim = open_chamber_anchor(rgb, camera, max_rim_slope=.66, max_lateral=.46)
            if (measured_rim is not None and prior is not None
                    and np.linalg.norm(measured_rim[0][:2] - prior[0][:2]) > .19):
                measured_rim = None
            rim = prior if measured_rim is None else measured_rim
            if rim is None:
                return None
            if center is None or np.linalg.norm(center[:2] - rim[0][:2]) > .12:
                center = find_disk(gray, camera, near=rim[0][:2])
            if center is not None:
                return center, rim[1]
            outline = seated_disk_outline(rgb, camera, rim[0][:2])
            if outline is not None:
                return outline, rim[1]
            return measured_rim if allow_rim else None

        def detect_or_settle(allow_rim=False, prior=None):
            result = detect(allow_rim, prior)
            for _ in range(3):
                if result is not None or finished:
                    break
                # A frame can drop the fit while the base is turning. Stop and
                # let both motion and RGB exposure settle before abandoning it.
                action[0, 16:] = 0.
                for _ in range(8):
                    if not advance():
                        return None
                result = detect(allow_rim, prior)
            return result

        def grasp_status():
            return float(array(observation["policy"]["gripper_pos"])[0, 1])

        def settle_right_wrist(distance, angle, limit):
            target = action[0, 7:14].copy()
            target_rotation = Rotation.from_quat(target[3:])
            for _ in range(limit):
                _, encoders = read_sensors(observation)
                actual = self.calibration.arm_poses(encoders)[1]
                orientation_error = (Rotation.from_quat(actual[3:]).inv() * target_rotation).magnitude()
                if np.linalg.norm(actual[:3] - target[:3]) <= distance and orientation_error <= angle:
                    return True
                if not advance():
                    break
            return False

        def move_arm(grip_path, center, yaw, arm=1):
            offset = arm * 7
            frame = Rotation.from_euler("z", yaw)
            for xyz, quat, gripper, count in grip_path:
                start = action[0, offset:offset + 7].copy()
                goal_xyz = center + frame.apply(xyz)
                goal_quat = (frame * Rotation.from_quat(quat)).as_quat()
                interp = Slerp([0., 1.], Rotation.from_quat([start[3:], goal_quat]))
                action[0, 14 + arm] = gripper
                for fraction in np.linspace(0., 1., count + 1)[1:]:
                    action[0, offset:offset + 3] = start[:3] + fraction * (goal_xyz - start[:3])
                    action[0, offset + 3:offset + 7] = interp(fraction).as_quat()
                    if not advance():
                        return False
                _, joints = read_sensors(observation)
                actual = self.calibration.arm_poses(joints)[arm]
                trace.append({"tick": tick, "target": goal_xyz.tolist(), "actual": actual.tolist(),
                              "arm": arm, "gripper_rad": float(array(observation["policy"]["gripper_pos"])[0, arm])})
            return True

        def park_wrist_outboard():
            current = self.calibration.arm_poses(read_sensors(observation)[1])[1]
            clear = np.array([.30, -.48, np.clip(current[2], 1.47, 1.55)])
            travel = self.travel_wrist[3:]
            path = ((clear, current[3:], 1., 65), (clear, travel, 1., 75))
            if not move_arm(path, np.zeros(3), 0.):
                return False
            if settle_right_wrist(.075, .30, 65):
                return True
            current = self.calibration.arm_poses(read_sensors(observation)[1])[1]
            if not finished and current[0] <= .34 and current[1] <= -.43 and 1.35 <= current[2] <= 1.60:
                # The base can align with the wrist held clear beside the
                # torso. Set the grasp orientation later at the outboard pose.
                action[0, 7:14] = current
                trace.append({"tick": tick, "measured_outboard_travel_wrist_m": current[:3].tolist()})
                return True
            return False

        def align_handle(center, frame, *, allow_shallow_probe=False, handle_tip=HANDLE_APPROACH_TIP):
            nominal = action[0, 7:10].copy()
            orientation = action[0, 10:14].copy()
            target = center + frame.apply(handle_tip)
            correction = np.zeros(3)
            bounds = np.array([.043, .035, .075 if allow_shallow_probe else .055])
            for correction_attempt in range(7 if allow_shallow_probe else 6):
                _, measured_joints = read_sensors(observation)
                wrist = self.calibration.arm_poses(measured_joints)[1]
                tip = wrist[:3] + Rotation.from_quat(wrist[3:]).apply(GRIPPER_TIP)
                error = target - tip
                horizontal_error = np.linalg.norm(error[:2])
                if abs(error[2]) <= .009 and horizontal_error <= .020:
                    trace.append({"tick": tick, "pinch_tip_error_m": error.tolist(),
                                  "pinch_wrist_correction_m": correction.tolist()})
                    return correction
                if allow_shallow_probe and -.025 <= error[2] <= .009 and horizontal_error <= .022:
                    # Use the reachable shallow pose when first observed.
                    # More descent can roll the wrist away from the handle.
                    trace.append({"tick": tick, "shallow_pinch_tip_error_m": error.tolist()})
                    return correction
                if correction_attempt == 6:
                    break
                correction = np.clip(correction + np.clip(.75 * error, -.017, .017), -bounds, bounds)
                if not move_arm(((nominal + correction, orientation, 1., 27),), np.zeros(3), 0.):
                    break
            return None

        def verify_part_at_wrist(center, *, held_offset=HELD_DISK_CENTER):
            previous = None
            stable_samples = 0
            for _ in range(4):
                grip = grasp_status()
                if not 1.62 <= grip < VISUAL_GRASP_LIMIT_RAD:
                    return False
                images, joints = read_sensors(observation)
                rgb = images["head"]
                camera = self.calibration.cameras(joints)["head"]
                wrist = self.calibration.arm_poses(joints)[1]
                support = find_support(rgb, camera, center[:2])
                if (support is not None and np.linalg.norm(support - center[:2]) <= .095
                        and wrist[2] >= DISK_Z + .36):
                    steady = (previous is not None and np.linalg.norm(support - previous[0]) <= .030
                              and abs(grip - previous[1]) <= .009)
                    stable_samples = stable_samples + 1 if steady else 1
                    previous = support, grip
                    # Glare can erase the lifted outline. In that case require
                    # the bare support and loaded encoder gap to stay steady.
                    lifted = (find_lifted_disk(rgb, camera, wrist, held_offset=held_offset)
                              if stable_samples >= 2 else None)
                    if lifted is not None or stable_samples >= 3:
                        trace.append({"tick": tick,
                                      "verified_lifted_disk_xy_m": None if lifted is None else lifted.tolist(),
                                      "visible_bare_support_xy_m": support.tolist(),
                                      "gripper_rad_at_visual_grasp": grip})
                        return True
                else:
                    previous = None
                    stable_samples = 0
                for _ in range(13):
                    if not advance():
                        return False
            return False

        def redock_after_withdrawal(view):
            wrist = self.calibration.arm_poses(read_sensors(observation)[1])[1]
            if wrist[0] > .36 or wrist[2] < 1.34:
                return None
            for _ in range(30):
                center, yaw = view
                error = center[:2] - Rotation.from_euler("z", yaw).apply(stance)[:2]
                if np.linalg.norm(error) <= .042 and abs(yaw) <= .115:
                    action[0, 16:] = 0.
                    if not all(advance() for _ in range(20)):
                        return None
                    settled = detect_or_settle(prior=view)
                    if settled is None:
                        break
                    center, yaw = settled
                    error = center[:2] - Rotation.from_euler("z", yaw).apply(stance)[:2]
                    if np.linalg.norm(error) <= .050 and abs(yaw) <= .125:
                        trace.append({"tick": tick, "redocked_disk_m": center.tolist(), "redocked_yaw_rad": yaw})
                        return settled
                    view = settled
                    continue
                translation = np.zeros(2) if abs(yaw) > .17 else np.clip(1.8 * error, -.105, .105)
                action[0, 16:] = [*translation, np.clip(1.8 * yaw, -.22, .22)]
                if not all(advance() for _ in range(10)):
                    break
                view = detect_or_settle(prior=view)
                if view is None:
                    break
            action[0, 16:] = 0.
            return None

        def grasp_disk(center, yaw):
            nonlocal recovered_pinch_view
            frame = Rotation.from_euler("z", yaw)
            result = "pinch_pose_blocked"
            retry_pitch = config.get("extraction_pitch_retry", False)
            if vertical_retry:
                approaches = (
                    ((0., 0., 0.), True),
                    ((-.008, -.014, -.006), True),
                    ((-.019, .006, -.008), False),
                )
            else:
                approaches = (
                    ((0., 0., 0.), False),
                    ((-.019, .006, -.008), False),
                    ((.009, -.018, -.010), True),
                )
            if retry_pitch:
                # A shifted chamber or an empty pinch gets one new approach.
                approaches += (((.009, -.018, -.010), True),)
            for attempt, (bias, vertical_approach) in enumerate(approaches):
                vertical_orient = vertical_retry and vertical_approach and attempt < 2
                pitched_grasp = vertical_orient or (vertical_approach and attempt >= 2 and retry_pitch)
                prepare_outboard = outboard_start or attempt > 0 or vertical_approach
                if prepare_outboard:
                    current = self.calibration.arm_poses(read_sensors(observation)[1])[1]
                    clear = [.30, -.47, 1.48]
                    already_at_clear = (attempt == 0 and vertical_orient
                                        and np.linalg.norm(current[:3] - clear) <= .07)
                    if not already_at_clear:
                        if not move_arm(((clear, current[3:], 1., 42),), np.zeros(3), 0.):
                            return "interrupted"
                    latest = detect_or_settle(prior=(center, yaw))
                    if latest is None:
                        return "part_not_visible_after_withdrawal"
                    shifted = np.linalg.norm(latest[0][:2] - center[:2]) > .06
                    secure_handoff = config.get("extraction_secure_handoff")
                    if shifted and not secure_handoff:
                        return "part_moved_during_approach"
                    if secure_handoff and (shifted or abs(latest[1] - yaw) > .10):
                        trace.append({"tick": tick, "disk_after_withdrawal_m": latest[0].tolist(),
                                      "yaw_after_withdrawal_rad": latest[1]})
                        latest = redock_after_withdrawal(latest)
                        if latest is None:
                            return "redock_after_withdrawal_failed"
                    center, yaw = latest
                    self.chamber_view = latest
                    frame = Rotation.from_euler("z", yaw)
                grip_center = center + frame.apply(bias)
                if vertical_approach:
                    # Align the hand vertically over the handle and descend
                    # straight down without sweeping fingers against the disk edge.
                    offset, quat, _, _ = GRASP_AND_LIFT[0]
                    if vertical_orient:
                        tool = frame * Rotation.from_quat(VERTICAL_GRASP_QUAT)
                        handle_tip = VERTICAL_HANDLE_TIP
                    else:
                        tool = frame * Rotation.from_quat(quat)
                        if attempt >= 2 and retry_pitch:
                            pitch = -.60 if result == "grasp_failed" else -.25
                            tool *= Rotation.from_euler("z", pitch)
                        handle_tip = HANDLE_APPROACH_TIP
                    target = grip_center + frame.apply(handle_tip) - tool.apply(GRIPPER_TIP)
                    overhead = target + [0., 0., .16]
                    orientation = tool.as_quat()
                    cur_arm = self.calibration.arm_poses(read_sensors(observation)[1])[1]
                    orient_err = (Rotation.from_quat(cur_arm[3:]).inv() * tool).magnitude()
                    if np.linalg.norm(cur_arm[:3] - clear) > .08 or orient_err > .22:
                        if not move_arm(((clear, orientation, 1., 40),), np.zeros(3), 0.):
                            return "interrupted"
                        if not settle_right_wrist(.07, .30, 36):
                            continue
                    if not move_arm(((overhead, orientation, 1., 42),), np.zeros(3), 0.):
                        return "interrupted"
                    if not settle_right_wrist(.044, .26, 36):
                        continue
                    if vertical_orient and attempt == 0:
                        # Refresh the disk center once the base is completely stationary
                        # and the wrist is overhead clear of the head view.
                        fresh_oh = detect(allow_rim=False, prior=(center, yaw))
                        if fresh_oh is not None and np.linalg.norm(fresh_oh[0][:2] - center[:2]) <= .045:
                            center, yaw = fresh_oh
                            self.chamber_view = fresh_oh
                            frame = Rotation.from_euler("z", yaw)
                            grip_center = center + frame.apply(bias)
                            tool = frame * Rotation.from_quat(VERTICAL_GRASP_QUAT)
                            target = grip_center + frame.apply(handle_tip) - tool.apply(GRIPPER_TIP)
                    if not move_arm(((target, tool.as_quat(), 1., 34),), np.zeros(3), 0.):
                        return "interrupted"
                    command_shift = target - (grip_center + frame.apply(offset))
                else:
                    handle_tip = HANDLE_APPROACH_TIP
                    if prepare_outboard:
                        # Change pitch at clearance, then use the same pinch
                        # approach that seats the fingers from the travel pose.
                        orientation = (frame * Rotation.from_quat(APPROACH[0][1])).as_quat()
                        if not move_arm(((clear, orientation, 1., 80),), np.zeros(3), 0.):
                            return "interrupted"
                        if not settle_right_wrist(.07, .30, 65):
                            continue
                    if config.get("extraction_secure_handoff"):
                        # Extend above the rim with the tool already in the
                        # approach attitude. Rotating on the inclined path can
                        # catch the rim and rotate the chassis under the arm.
                        offset, quat, gripper, _ = APPROACH[0]
                        hover = (np.asarray(offset) + [0., 0., .105], quat, gripper, 67)
                        if not move_arm((hover,), grip_center, yaw):
                            return "interrupted"
                        if not settle_right_wrist(.064, .34, 55):
                            continue
                        view = detect_or_settle(prior=(center, yaw))
                        trace.append({"tick": tick, "hover_disk_m": None if view is None else view[0].tolist(),
                                      "hover_yaw_rad": None if view is None else float(view[1])})
                        if (view is None or np.linalg.norm(view[0][:2] - center[:2]) > .045
                                or abs(view[1] - yaw) > .095):
                            return "chamber_shifted_during_approach"
                    if not move_arm(APPROACH[:1], grip_center, yaw):
                        return "interrupted"
                    if not settle_right_wrist(.061, .38, 55):
                        continue
                    if not move_arm(APPROACH[1:], grip_center, yaw):
                        return "interrupted"
                    command_shift = np.zeros(3)
                if not settle_right_wrist(.063, .31, 42):
                    continue
                correction = align_handle(
                    grip_center, frame,
                    allow_shallow_probe=(pitched_grasp and not vertical_orient),
                    handle_tip=handle_tip,
                )
                if correction is None:
                    continue
                if pitched_grasp:
                    # The forearm can turn the chassis even with the base
                    # command zero. Recheck the disk before closing the jaws.
                    fresh = detect(allow_rim=False, prior=(center, yaw))
                    if fresh is not None and (np.linalg.norm(fresh[0][:2] - center[:2]) > .045
                                              or abs(fresh[1] - yaw) > .095):
                        trace.append({"tick": tick, "disk_before_pinch_m": fresh[0].tolist(),
                                      "yaw_before_pinch_rad": fresh[1]})
                        current = self.calibration.arm_poses(read_sensors(observation)[1])[1]
                        raised = current[:3] + [0., 0., .16]
                        if not move_arm(((raised, current[3:], 1., 58),), np.zeros(3), 0.):
                            return "interrupted"
                        center, yaw = fresh
                        frame = Rotation.from_euler("z", yaw)
                        self.chamber_view = fresh
                        recovered_pinch_view = True
                        result = "chamber_shifted_before_pinch"
                        continue
                grip_center = grip_center + command_shift + correction
                result = "grasp_failed"
                lift_path = GRASP_AND_LIFT[1:]
                if pitched_grasp:
                    wrist = action[0, 7:14].copy()
                    close = (wrist[:3], wrist[3:], -1., 24)
                    if not move_arm((close,), np.zeros(3), 0.):
                        return "interrupted"
                elif not move_arm(GRASP_AND_LIFT[:1], grip_center, yaw):
                    return "interrupted"
                if grasp_status() >= 1.67:
                    trace.append({"tick": tick, "missed_grasp_at_offset_m": list(bias)})
                    if pitched_grasp and attempt + 1 < len(approaches):
                        raised = wrist[:3] + [0., 0., .16]
                        if not move_arm(((raised, wrist[3:], 1., 42),), np.zeros(3), 0.):
                            return "interrupted"
                    continue
                if vertical_orient:
                    # Lift straight up vertically while keeping the vertical grasp
                    # orientation so Stage 3 drops off vertically over the box.
                    rise = (wrist[:3] + [0., 0., .24], wrist[3:], -1., 30)
                    if not move_arm((rise,), np.zeros(3), 0.):
                        return "interrupted"
                    # Carry outboard to the right so the hanging disk never blocks
                    # the head camera's view of the packing box rim in Stage 3!
                    carry = (np.array([.28, -.46, max(1.50, float(wrist[2] + .24))]), wrist[3:], -1., 30)
                    if not move_arm((carry,), np.zeros(3), 0.):
                        return "interrupted"
                    lift_path = ()
                elif pitched_grasp:
                    # Keep the pinch angle until the part is above the rim.
                    rise = (wrist[:3] + [0., 0., .16], wrist[3:], -1., 42)
                    if not move_arm((rise,), np.zeros(3), 0.):
                        return "interrupted"
                    lift_path = GRASP_AND_LIFT[3:]
                if lift_path and not move_arm(lift_path, grip_center, yaw):
                    return "interrupted"
                for _ in range(18):
                    if not advance():
                        return "interrupted"
                if .15 < grasp_status() < 1.62:
                    self.vertical_grasp = bool(vertical_orient)
                    return "holding_part"
                if verify_part_at_wrist(center, held_offset=VERTICAL_DISK_CENTER if vertical_orient else HELD_DISK_CENTER):
                    if config.get("extraction_secure_handoff") and grasp_status() >= 1.67:
                        # The disk is visible, but the jaws are too close to
                        # their empty stop to carry it across the table.
                        trace.append({"tick": tick, "weak_lift_return_gripper_rad": grasp_status()})
                        lower = tuple((xyz, quat, -1., 32) for xyz, quat, _, _ in reversed(GRASP_AND_LIFT[:-1]))
                        if not move_arm(lower, grip_center, yaw):
                            return "interrupted"
                        action[0, 15] = 1.
                        for _ in range(18):
                            if not advance():
                                return "interrupted"
                        continue
                    self.visual_grasp = True
                    self.vertical_grasp = bool(vertical_orient)
                    return "holding_part"
            return result

        for _ in range(6):
            if not advance():
                break

        detection = config.get("extraction_camera_prior")
        if detection is not None:
            self.chamber_view = detection
            trace.append({"tick": tick, "handoff_disk_m": detection[0].tolist(), "handoff_yaw_rad": detection[1]})
        reason = "part_not_visible"
        wrist_ready = False
        outboard_start = False
        # The service retry needs a new line of approach as well as a new
        # wrist path. Moving left aligns the right arm more directly with the
        # handle and clears the near corner that can block the descent.
        vertical_retry = bool(config.get("extraction_vertical_first"))
        retry_stance = config.get("extraction_retry_stance")
        if retry_stance is None:
            retry_stance = (.62, -.195) if vertical_retry else (.63, -.145)
        stance = [*retry_stance, 0.]
        if not finished:
            left = action[0, :7].copy()
            left[0] = .14
            if vertical_retry:
                # Pre-position the right arm outboard in VERTICAL_GRASP_QUAT while the
                # base aligns to the chamber. When Stage 1 left the left arm up after
                # pushing the lid, leave it there so Stage 3 retracts it while shifting right!
                current = action[0, 7:14].copy()
                clear = np.array([.30, -.46, 1.48])
                init_yaw = 0. if detection is None else float(detection[1])
                vert_q = (Rotation.from_euler("z", init_yaw) * Rotation.from_quat(VERTICAL_GRASP_QUAT)).as_quat()
                if not config.get("extraction_keep_left_arm", False):
                    enqueue_arm(0, ((left[:3], left[3:], -1., 28),))
                if (np.linalg.norm(current[:3] - clear) > .08
                        or (Rotation.from_quat(current[3:]).inv() * Rotation.from_quat(vert_q)).magnitude() > .20):
                    enqueue_arm(1, ((clear, current[3:], 1., 30), (clear, vert_q, 1., 38)))
                else:
                    action[0, 15] = 1.
                wrist_ready = True
                outboard_start = True
            else:
                if move_arm(((left[:3], left[3:], -1., 32),), np.zeros(3), 0., arm=0):
                    current = action[0, 7:14].copy()
                    retreat = current[:3].copy()
                    retreat[0] = .15
                    raised = retreat.copy()
                    raised[2] = 1.31
                    travel_quat = self.travel_wrist[3:]
                    mismatch = Rotation.from_quat(current[3:]).inv() * Rotation.from_quat(travel_quat)
                    if mismatch.magnitude() > .32:
                        clear = np.array([.31, min(retreat[1], -.48), max(1.52, current[2])])
                        lowered = np.array([.30, clear[1], 1.39])
                        waypoints = [(clear, current[3:], 1., 48), (clear, travel_quat, 1., 60),
                                     (lowered, travel_quat, 1., 50)]
                        raised[1] = self.travel_wrist[1]
                    else:
                        waypoints = [(retreat, current[3:], 1., 28)]
                        travel_quat = current[3:]
                    waypoints.append((raised, travel_quat, 1., 42))
                    wrist_ready = (move_arm(waypoints, np.zeros(3), 0.)
                                   and settle_right_wrist(.075, .30, 50))
                    if not wrist_ready and not finished:
                        outboard_start = park_wrist_outboard()
                        wrist_ready = outboard_start
                        if outboard_start:
                            trace.append({"tick": tick, "outboard_travel": True})
                if not wrist_ready:
                    reason = "travel_wrist_blocked"

        alignment_views = []
        for sample in range(65):
            if finished or not wrist_ready:
                break
            # The previous camera fix narrows the disk search after a short
            # move, but it cannot substitute for a new visual measurement.
            detection = detect_or_settle(allow_rim=True, prior=detection)
            if detection is None:
                break
            self.chamber_view = detection
            center, yaw = detection
            # Keep the approach on the camera-facing side of the rim.
            desired = Rotation.from_euler("z", yaw).apply(stance)
            error = center[:2] - desired[:2]
            trace.append({"tick": tick, "disk": center.tolist(), "rim_yaw_rad": yaw})
            if np.linalg.norm(error) <= .035 and abs(yaw) <= .085:
                reason = "aligned"
                break
            if vertical_retry:
                alignment_views.append([*error, yaw])
                recent = np.asarray(alignment_views[-5:])
                if (sample >= 15 and np.linalg.norm(error) <= .045 and abs(yaw) <= .125
                        and np.all(np.ptp(recent, axis=0) <= [.055, .035, .045])
                        and np.linalg.norm(np.median(recent[:, :2], axis=0)) <= .035):
                    # The overhead wrist path follows the measured yaw.
                    # Use a stable near-front view if the fine turn stalls.
                    trace.append({"tick": tick, "stable_overhead_alignment": np.median(recent, axis=0).tolist()})
                    reason = "aligned"
                    break
            reason = "base_alignment_failed"
            speed_limit = .50 if center[0] > .85 else .32
            translation = np.zeros(2) if abs(yaw) > .14 else np.clip(2.6 * error, -speed_limit, speed_limit)
            action[0, 16:] = np.r_[translation, np.clip(2.8 * yaw, -.55, .55)]
            for _ in range(5):
                if not advance():
                    break

        action[0, 16:] = 0.
        while bg_segments and not finished:
            if not advance():
                break
        if reason == "aligned" and not finished:
            for _ in range(24):
                if not advance():
                    break
            detection = None if finished else detect_or_settle(prior=detection)
            reason = "lost_part_after_alignment" if detection is None else "interrupted"
            if detection is not None:
                center, yaw = detection
                self.chamber_view = detection
                reason = grasp_disk(center, yaw)

        if reason == "holding_part":
            if recovered_pinch_view:
                center, yaw = self.chamber_view
            self.chamber_anchor = center.copy(), yaw

        output = Path(config["save_path"])
        output.mkdir(parents=True, exist_ok=True)
        (output / "extraction.json").write_text(
            json.dumps({"reason": reason, "trace": trace}, indent=2, allow_nan=False) + "\n"
        )
        self.episode_finished = finished
        print(f"Extraction: {reason} at tick {tick}", flush=True)
        return reason == "holding_part"
