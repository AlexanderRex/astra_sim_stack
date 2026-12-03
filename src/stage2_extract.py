"""Extract the exposed round part using calibrated RGB and gripper feedback."""

import json
from pathlib import Path

import cv2
import numpy as np
from policy.base import BasePolicy
from scipy.spatial.transform import Rotation, Slerp

from astra.perception.chamber_localization import DISK_Z, open_chamber_anchor
from astra.perception.circle_localization import fit_circle
from astra.perception.disk_localization import find_disk, find_front_yaw
from astra.perception.galbot import JOINT_DEFAULT_POS, GalbotCalibration, array, read_sensors
from astra.perception.localization import _table

HELD_DISK_CENTER = np.array([-.2614, .0449, .0147])
VISUAL_GRASP_LIMIT_RAD = 1.69
GRIPPER_TIP = np.array([-.285, 0., 0.])
HANDLE_APPROACH_TIP = np.array([.055, .032, .070])
# From Table291 and Chamber001_01 in Scene/scene04_1.usd. The tabletop
# plane and fixture offset are expressed in the base and front-facing frames.
TABLE_HEIGHT = .718
TABLE_TO_CHAMBER = np.array([-.258, .522, 0.])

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


def find_support(rgb, camera, prediction):
    """Measure the circular support inside the rim before the held part occludes it."""
    return fit_circle(rgb, camera, prediction, np.linspace(-.12, .12, 37),
                      (.106, .110, .114, .118), DISK_Z, .7, .54)


def find_lifted_disk(rgb, camera, wrist):
    """Look for the part outline near its expected position in the raised wrist."""
    center = wrist[:3] + Rotation.from_quat(wrist[3:]).apply(HELD_DISK_CENTER)
    for height in center[2] + np.array([0., .030, .060, -.030]):
        if height < DISK_Z + .18:
            continue
        found = fit_circle(rgb, camera, center[:2], np.linspace(-.048, .048, 13),
                           (.145, .153, .160), height, 1., .59)
        if found is not None:
            return found
    return None


def chamber_from_table(rgb, camera):
    """Predict the chamber search area from a visible tabletop."""
    table = _table(rgb, camera, TABLE_HEIGHT)
    if table is None or table.score < .36:
        return None
    heading = (table.yaw_rad + np.pi) % np.pi - np.pi / 2
    if abs(heading) > .55:
        return None
    center = np.asarray(table.base_xyz_m[:2]) + Rotation.from_euler("z", heading).apply(TABLE_TO_CHAMBER)[:2]
    return np.r_[center, DISK_Z], heading


class ExtractPartPolicy(BasePolicy):
    def get_model(self, config):
        self.calibration = GalbotCalibration()
        self.travel_wrist = self.calibration.arm_poses(JOINT_DEFAULT_POS)[1]

    def reset_model(self):
        self.chamber_anchor = None
        self.visual_grasp = False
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

        def advance():
            nonlocal observation, finished, tick
            if finished:
                return False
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
            if prior is None:
                # At the initial standoff, the front rim can project
                # into the expected range of the rear rim. Check the first
                # search area against the tabletop before using the rim alone.
                table_anchor = chamber_from_table(rgb, camera)
                if table_anchor is not None and (
                    rim is None or np.linalg.norm(rim[0][:2] - table_anchor[0][:2]) > .19
                ):
                    rim = table_anchor
                    measured_rim = None
            if rim is None:
                return None
            if center is None or np.linalg.norm(center[:2] - rim[0][:2]) > .12:
                center = find_disk(gray, camera, near=rim[0][:2])
            if center is not None:
                return center, rim[1]
            # Reflections under the raised lid can obscure the dark disk mask.
            # Search for the part's circular edge near the observed chamber.
            outline = fit_circle(rgb, camera, rim[0][:2], np.linspace(-.085, .085, 19),
                                 (.143, .149, .154, .159), DISK_Z, .85, .47)
            if outline is not None:
                return np.r_[outline, DISK_Z], rim[1]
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
            return move_arm(path, np.zeros(3), 0.) and settle_right_wrist(.075, .30, 65)

        def align_handle(center, frame):
            nominal = action[0, 7:10].copy()
            orientation = action[0, 10:14].copy()
            target = center + frame.apply(HANDLE_APPROACH_TIP)
            correction = np.zeros(3)
            bounds = np.array([.043, .035, .055])
            for _ in range(6):
                _, measured_joints = read_sensors(observation)
                wrist = self.calibration.arm_poses(measured_joints)[1]
                tip = wrist[:3] + Rotation.from_quat(wrist[3:]).apply(GRIPPER_TIP)
                error = target - tip
                if abs(error[2]) <= .009 and np.linalg.norm(error[:2]) <= .020:
                    trace.append({"tick": tick, "pinch_tip_error_m": error.tolist(),
                                  "pinch_wrist_correction_m": correction.tolist()})
                    return correction
                correction = np.clip(correction + np.clip(.75 * error, -.017, .017), -bounds, bounds)
                if not move_arm(((nominal + correction, orientation, 1., 27),), np.zeros(3), 0.):
                    break
            return None

        def verify_part_at_wrist(center):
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
                    lifted = find_lifted_disk(rgb, camera, wrist) if stable_samples >= 2 else None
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

        def grasp_disk(center, yaw):
            frame = Rotation.from_euler("z", yaw)
            result = "pinch_pose_blocked"
            biases = ((0., 0., 0.), (-.019, .006, -.008), (.009, -.018, -.010))
            for attempt, bias in enumerate(biases):
                prepare_outboard = outboard_start or attempt > 0
                vertical_approach = attempt == len(biases) - 1
                if prepare_outboard:
                    current = self.calibration.arm_poses(read_sensors(observation)[1])[1]
                    clear = [.30, -.47, 1.48]
                    if not move_arm(((clear, current[3:], 1., 85),), np.zeros(3), 0.):
                        return "interrupted"
                    latest = detect_or_settle(prior=(center, yaw))
                    if latest is None or np.linalg.norm(latest[0][:2] - center[:2]) > .06:
                        return "part_moved_during_approach"
                    center, yaw = latest
                    frame = Rotation.from_euler("z", yaw)
                grip_center = center + frame.apply(bias)
                if vertical_approach:
                    # Align the hand with the handle well above the part and
                    # descend vertically from outboard. Turning beside the disk
                    # can sweep the open fingers against its edge.
                    offset, quat, _, _ = GRASP_AND_LIFT[0]
                    tool = frame * Rotation.from_quat(quat)
                    target = grip_center + frame.apply(HANDLE_APPROACH_TIP) - tool.apply(GRIPPER_TIP)
                    overhead = target + [0., 0., .14]
                    orientation = tool.as_quat()
                    if not move_arm(((clear, orientation, 1., 80),), np.zeros(3), 0.):
                        return "interrupted"
                    if not settle_right_wrist(.07, .30, 65):
                        continue
                    if not move_arm(((overhead, orientation, 1., 95),), np.zeros(3), 0.):
                        return "interrupted"
                    if not settle_right_wrist(.044, .26, 80):
                        continue
                    if not move_arm(((target, tool.as_quat(), 1., 74),), np.zeros(3), 0.):
                        return "interrupted"
                    command_shift = target - (grip_center + frame.apply(offset))
                else:
                    if prepare_outboard:
                        # Change pitch at clearance, then use the same pinch
                        # approach that seats the fingers from the travel pose.
                        orientation = (frame * Rotation.from_quat(APPROACH[0][1])).as_quat()
                        if not move_arm(((clear, orientation, 1., 80),), np.zeros(3), 0.):
                            return "interrupted"
                        if not settle_right_wrist(.07, .30, 65):
                            continue
                    if not move_arm(APPROACH[:1], grip_center, yaw):
                        return "interrupted"
                    if not settle_right_wrist(.061, .38, 55):
                        continue
                    if not move_arm(APPROACH[1:], grip_center, yaw):
                        return "interrupted"
                    command_shift = np.zeros(3)
                if not settle_right_wrist(.063, .31, 42):
                    continue
                correction = align_handle(grip_center, frame)
                if correction is None:
                    continue
                grip_center = grip_center + command_shift + correction
                result = "grasp_failed"
                if not move_arm(GRASP_AND_LIFT[:1], grip_center, yaw):
                    return "interrupted"
                if grasp_status() >= 1.67:
                    trace.append({"tick": tick, "missed_grasp_at_offset_m": list(bias)})
                    continue
                if not move_arm(GRASP_AND_LIFT[1:], grip_center, yaw):
                    return "interrupted"
                for _ in range(50):
                    if not advance():
                        return "interrupted"
                if .15 < grasp_status() < 1.62:
                    return "holding_part"
                if verify_part_at_wrist(center):
                    self.visual_grasp = True
                    return "holding_part"
            return result

        for _ in range(12):
            if not advance():
                break

        detection = config.get("extraction_camera_prior")
        if detection is not None:
            self.chamber_view = detection
            trace.append({"tick": tick, "handoff_disk_m": detection[0].tolist(), "handoff_yaw_rad": detection[1]})
        reason = "part_not_visible"
        wrist_ready = False
        outboard_start = False
        if not finished:
            # Retract before raising the wrist. The fingers sweep forward when
            # the tool rotates into its grasp orientation.
            left = action[0, :7].copy()
            left[0] = .14
            if move_arm(((left[:3], left[3:], -1., 48),), np.zeros(3), 0., arm=0):
                current = action[0, 7:14].copy()
                retreat = current[:3].copy()
                retreat[0] = .15
                raised = retreat.copy()
                raised[2] = 1.31
                travel_quat = self.travel_wrist[3:]
                mismatch = Rotation.from_quat(current[3:]).inv() * Rotation.from_quat(travel_quat)
                if mismatch.magnitude() > .32:
                    # The lid push can leave the wrist tilted upward. Rotate
                    # alongside the torso before approaching the disk handle.
                    clear = np.array([.31, min(retreat[1], -.48), max(1.52, current[2])])
                    lowered = np.array([.30, clear[1], 1.39])
                    waypoints = [(clear, current[3:], 1., 70), (clear, travel_quat, 1., 90),
                                 (lowered, travel_quat, 1., 74)]
                    raised[1] = self.travel_wrist[1]
                else:
                    waypoints = [(retreat, current[3:], 1., 40)]
                    travel_quat = current[3:]
                waypoints.append((raised, travel_quat, 1., 60))
                wrist_ready = (move_arm(waypoints, np.zeros(3), 0.)
                               and settle_right_wrist(.075, .30, 75))
                if not wrist_ready and not finished:
                    outboard_start = park_wrist_outboard()
                    wrist_ready = outboard_start
                    if outboard_start:
                        trace.append({"tick": tick, "outboard_travel": True})
            if not wrist_ready:
                reason = "travel_wrist_blocked"

        for _ in range(34):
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
            desired = Rotation.from_euler("z", yaw).apply([.63, -.145, 0.])
            error = center[:2] - desired[:2]
            trace.append({"tick": tick, "disk": center.tolist(), "rim_yaw_rad": yaw})
            if np.linalg.norm(error) <= .035 and abs(yaw) <= .085:
                reason = "aligned"
                break
            reason = "base_alignment_failed"
            speed_limit = .22 if center[0] > .90 else .15
            translation = np.zeros(2) if abs(yaw) > .14 else np.clip(2.0 * error, -speed_limit, speed_limit)
            action[0, 16:] = np.r_[translation, np.clip(2.4 * yaw, -.35, .35)]
            for _ in range(12):
                if not advance():
                    break

        action[0, 16:] = 0.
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
            self.chamber_anchor = center.copy(), yaw

        output = Path(config["save_path"])
        output.mkdir(parents=True, exist_ok=True)
        (output / "extraction.json").write_text(
            json.dumps({"reason": reason, "trace": trace}, indent=2, allow_nan=False) + "\n"
        )
        self.episode_finished = finished
        print(f"Extraction: {reason} at tick {tick}", flush=True)
        return reason == "holding_part"
