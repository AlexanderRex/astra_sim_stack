"""Push the lid with Cartesian arm commands and camera-based base tracking."""

import json
from pathlib import Path

import cv2
import numpy as np
from policy.base import BasePolicy
from scipy.spatial.transform import Rotation, Slerp

from astra.perception.galbot import read_sensors
from astra.perception.localization import WorkbenchLocalizer, _line_support, _table
from astra.perception.planar_odometry import PlanarOdometry
from astra.perception.view_search import ViewSearch
from astra.perception.chamber_localization import DISK_Z, open_chamber_anchor
from astra.perception.disk_localization import find_disk, find_front_yaw
from astra.perception.workcell_geometry import TABLE_HEIGHT, TABLE_TO_CHAMBER, find_support, front_heading
from astra.perception.lid_localization import closed_lid_anchor
from workcell_motion import WorkcellMotion


# Keep the wrist clear of the rim when checking the open chamber.
EXTRACTION_START_DISTANCE = .74
EXTRACTION_START_HEADING = .28
# The physical stop is at 90 degrees. The camera fit samples 2.5-degree bins.
LID_STOP_ANGLE = np.deg2rad(87.5)
LID_CHECK_INTERVAL_TICKS = 50
LID_CHECK_SAMPLES = 9
LID_CHECK_MAX_SAMPLES = 11


def planar_rotation(yaw):
    return Rotation.from_euler("z", yaw).as_matrix()[:2, :2]


def raised_lid_angle(rgb, camera, center, heading, *, partial=False, clipped=False):
    """Fit the elevated lid edge and sides using the calibrated hinge geometry."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 25, 70)
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    if clipped:
        angles = np.deg2rad(np.arange(72.5, 90.1, 2.5))
        offsets = np.array([(x, y) for x in np.linspace(-.065, .065, 7) for y in np.linspace(-.06, .06, 7)])
        count = 25
        side = np.linspace(.075, .68, count)
    else:
        angles = np.deg2rad(np.arange(12.5 if partial else 52.5, 90.1, 2.5))
        offsets = np.array([(x, y) for x in (-.045, -.022, 0., .022, .045) for y in (-.04, -.02, 0., .02, .04)])
        count = 21
        side = np.linspace(.10, .66, count)
    edge_length = np.r_[np.full(count, .698), np.tile(side, 2)]
    edge_width = np.r_[np.linspace(-.31, .31, count), np.full(count, -.352), np.full(count, .352)]
    if partial or clipped:
        inner_lengths = np.linspace(.14, .63, 10) if clipped else np.linspace(.13, .64, 10)
        inner_widths = np.linspace(-.27, .27, 9) if clipped else np.linspace(-.285, .285, 9)
        inside_length, inside_width = np.meshgrid(inner_lengths, inner_widths)
        edge_length = np.r_[edge_length, inside_length.ravel()]
        edge_width = np.r_[edge_width, inside_width.ravel()]
    points = np.empty((len(angles), len(offsets), len(edge_length), 3))
    points[..., 0] = (.359 - np.cos(angles[:, None]) * edge_length)[:, None, :] + offsets[None, :, 0, None]
    points[..., 1] = edge_width + offsets[None, :, 1, None]
    points[..., 2] = (1.122 + np.sin(angles[:, None]) * edge_length)[:, None, :]
    points[..., :2] = points[..., :2] @ planar_rotation(heading).T + np.asarray(center)[:2]
    pixels = camera.project(points.reshape(-1, 3))
    valid = np.isfinite(pixels).all(axis=1)
    x, y = np.rint(np.where(valid[:, None], pixels, -1)).astype(int).T
    valid &= (x > 0) & (y > 0) & (x < camera.width - 1) & (y < camera.height - 1)
    support = np.zeros(len(pixels))
    support[valid] = np.exp(-distance[y[valid], x[valid]] / 2.7)
    samples = support.reshape(len(angles), len(offsets), -1)
    edge_count = 3 * count
    sides = samples[..., :edge_count].reshape(len(angles), len(offsets), 3, count).mean(axis=-1)
    if clipped:
        # Near the table, the full top edge can leave the image while both
        # sides and the inside of the upright lid remain visible.
        visible = valid.reshape(len(angles), len(offsets), -1)[..., :edge_count]
        visible = visible.reshape(len(angles), len(offsets), 3, count).mean(axis=-1)
        support = sides / np.maximum(visible, .25)
        side_support = support[..., 1:]
        metal = (np.ptp(rgb, axis=2) < 33) & (gray < 191)
        material = np.zeros(len(pixels))
        material[valid] = metal[y[valid], x[valid]]
        coverage = material.reshape(len(angles), len(offsets), -1)[..., edge_count:].mean(axis=-1)
        scores = (.46 * side_support.mean(axis=-1) + .25 * side_support.min(axis=-1)
                  + .19 * sides[..., 0] + .10 * coverage - .32 * np.linalg.norm(offsets, axis=1))
        scores[(visible[..., 1:].min(axis=-1) < .58) | (side_support.min(axis=-1) < .59) | (coverage < .60)] = 0.
        row, column = np.unravel_index(int(np.argmax(scores)), scores.shape)
        return float(angles[row]) if scores[row, column] >= .64 else None

    scores = sides @ [.57, .215, .215] - .40 * np.linalg.norm(offsets, axis=1)
    scores[(sides[..., 0] < .48) | (sides[..., 1:].sum(axis=-1) < .68)] = 0.
    if partial:
        metal = (np.ptp(rgb, axis=2) < 25) & (gray < 174)
        material = np.zeros(len(pixels))
        material[valid] = metal[y[valid], x[valid]]
        coverage = material.reshape(len(angles), len(offsets), -1)[..., edge_count:].mean(axis=-1)
        scores = sides @ [.55, .225, .225] + .30 * (coverage - .60) - .65 * np.linalg.norm(offsets, axis=1)
        scores[(sides[..., 0] < .48) | (coverage < .58)] = 0.
    row, column = np.unravel_index(int(np.argmax(scores)), scores.shape)
    return float(angles[row]) if scores[row, column] >= (.64 if partial else .57) else None


def find_open_disk(rgb, camera, rim):
    """Measure the visible old disk and the chamber's front heading."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    disk = find_disk(gray, camera)
    yaw = None if disk is None else find_front_yaw(gray, camera, disk)
    if yaw is None and rim is not None:
        disk = find_disk(gray, camera, near=rim[0][:2])
        yaw = rim[1]
    if disk is not None and yaw is not None and .48 <= disk[0] <= 1.30:
        if abs(disk[1]) <= .46 and abs(yaw) <= .52:
            return disk, yaw
    return None


def table_chamber_estimate(table):
    if table is None or table.score < .36:
        return None
    heading = front_heading(table.yaw_rad)
    if abs(heading) > .60:
        return None
    offset = Rotation.from_euler("z", heading).apply([*TABLE_TO_CHAMBER, 0.])[:2]
    predicted = np.asarray(table.base_xyz_m[:2]) + offset
    return np.r_[predicted, DISK_Z], heading


def find_open_chamber(rgb, camera, previous=None):
    """Locate the cavity's circular support with a tabletop or tracked prior."""
    rough = table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT))
    if rough is not None:
        predicted, heading = rough
        if previous is None or np.linalg.norm(predicted[:2] - previous[0][:2]) <= .24:
            support = find_support(rgb, camera, predicted[:2])
            if support is not None:
                return np.r_[support, DISK_Z], heading
    if previous is None:
        return None
    center, heading = previous
    support = find_support(rgb, camera, center[:2])
    if support is None:
        return None
    rim = open_chamber_anchor(rgb, camera, max_rim_slope=.70, max_lateral=.52)
    if rim is not None and np.linalg.norm(rim[0][:2] - support) <= .11 and abs(rim[1] - heading) <= .20:
        heading = rim[1]
    return np.r_[support, DISK_Z], heading


class LidPushPolicy(BasePolicy):
    def get_model(self, config):
        self.localizer = WorkbenchLocalizer()
        path = Path(__file__).with_name("stage1_rgb_reference.json")
        self.reference = np.asarray(json.loads(path.read_text()), dtype=float)
        if self.reference.shape != (102, 20) or not np.isfinite(self.reference).all():
            raise ValueError("Invalid Cartesian lid push reference")

    def reset_model(self):
        self.chamber_view = None

    def get_action(self):
        raise RuntimeError("LidPushPolicy runs through eval")

    def eval(self, env, observation, config, video_writer):
        if (config.get("lid_push_handoff")
                or config.get("lid_push_method", "handle") != "handle"):
            return self.push_once(env, observation, config, video_writer)

        output = Path(config["save_path"])
        self.episode_finished = False
        attempts = (
            {"lid_push_handoff": False, "lid_push_bridge_occlusions": True},
            {"lid_push_contact_depth_m": .024, "lid_push_handle_lateral_m": .020},
            {"lid_push_contact_depth_m": -.035, "lid_push_handle_lateral_m": -.020,
             "lid_push_stand_off_m": .04, "lid_push_lift_before_advancing": True},
            {"lid_push_contact_depth_m": .015, "lid_push_handle_lateral_m": .016, "lid_push_use_left": True},
        )
        partly_open = False
        for index, changes in enumerate(attempts):
            options = {**config, "lid_push_part_present": True, "lid_push_handoff": True,
                       **changes, "lid_push_allow_open_rim": partly_open,
                       "save_path": str(output if index == 0 else output / f"attempt_{index + 1}")}
            finished_push = self.push_once(env, observation, options, video_writer)
            if self.episode_finished:
                return False
            motion = WorkcellMotion(env, env.observation, grippers=(-1., -1.))

            arm = self.active_arm
            wrist = motion.arm_poses()[arm]
            position = np.array([min(wrist[0], .23), wrist[1], max(wrist[2], 1.34)])
            if not (motion.wrist(arm, position, Rotation.from_quat(wrist[3:]), 70) and motion.hold(15)):
                self.episode_finished = motion.finished
                return False
            side = 1. if arm == 0 else -1.
            cleared = motion.arm_poses()[arm]
            if cleared[0] >= .36:
                outboard = [.23, side * .42, max(cleared[2], 1.35)]
                if not (motion.wrist(arm, outboard, Rotation.from_quat(wrist[3:]), 52) and motion.hold(15)):
                    self.episode_finished = motion.finished
                    return False
                cleared = motion.arm_poses()[arm]
            if cleared[0] >= .36 and side * cleared[1] < .39:
                return False
            motion.action[0, 16] = -.16
            if not motion.hold(68):
                self.episode_finished = motion.finished
                return False
            motion.action[0, 16:] = 0.
            if not motion.hold(26):
                self.episode_finished = motion.finished
                return False
            view = self.observed_open_lid(*motion.head())
            if finished_push:
                for _ in range(7):
                    if view is not None or not motion.hold(12):
                        break
                    view = self.observed_open_lid(*motion.head())
            for press in range(3):
                if view is not None and view[2] < np.deg2rad(40.):
                    break
                if view is not None and (view[2] < LID_STOP_ANGLE or press > 0):
                    if not self.push_mid_panel(motion, view, lower=press == 1):
                        if motion.finished:
                            self.episode_finished = True
                            return False
                        break
                stable, view = self.observe_opening(motion)
                if stable:
                    self.chamber_view = view[:2]
                    return True
                if motion.finished or view is None:
                    break
            if motion.finished or index == len(attempts) - 1:
                self.episode_finished = motion.finished
                return False
            rgb, camera = motion.head()
            view = self.observed_open_lid(rgb, camera)
            partly_open = view is not None
            if finished_push and not partly_open and closed_lid_anchor(rgb, camera) is None:
                # The chamber may be open with its top edge out of frame.
                # Preserve the cleared pose when the camera cannot confirm a retry.
                return False
            observation = motion.observation
        return False

    @staticmethod
    def observed_open_lid(rgb, camera, *, prior=None):
        rim = open_chamber_anchor(rgb, camera, max_rim_slope=.75, max_lateral=.60)
        disk = find_open_disk(rgb, camera, rim)
        views = [prior, disk, rim]
        table = table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT))
        if table is not None:
            center, heading = table
            old_part = find_disk(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), camera, near=center[:2])
            if old_part is not None:
                views.append((old_part, heading))
        # Try full contours at all associated locations before accepting a
        # cropped or partial match from a single candidate.
        fits = [(view, fit) for fit in ({}, {"clipped": True}, {"partial": True}) for view in views]
        # The measured table supplies a candidate hinge when the dark cavity
        # hides the rim and disk. Require the lid outline and its metal interior.
        fits.extend(((table, {"partial": True}), (table, {"clipped": True})))
        for view, fit in fits:
            if (view is None or abs(view[1]) > .52 or not .48 <= view[0][0] <= 1.25
                    or abs(view[0][1]) > .48):
                continue
            angle = raised_lid_angle(rgb, camera, *view, **fit)
            if angle is not None and angle >= np.deg2rad(30.):
                return *view, angle
        return None

    @staticmethod
    def panel_dock_measurement(rgb, camera, previous):
        center, heading = previous
        rim = open_chamber_anchor(rgb, camera, max_rim_slope=.75, max_lateral=.58)
        view = find_open_disk(rgb, camera, rim)
        if (view is not None and np.linalg.norm(view[0][:2] - center[:2]) <= .10
                and abs(view[1] - heading) <= .15):
            return view
        disk = find_disk(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), camera, near=center[:2])
        if disk is None or np.linalg.norm(disk[:2] - center[:2]) > .078:
            return None
        if (rim is not None and np.linalg.norm(rim[0][:2] - disk[:2]) <= .12
                and abs(rim[1] - heading) <= .15):
            heading = rim[1]
        return disk, heading

    def dock_for_panel_press(self, motion, center, heading, desired):
        for _ in range(3):
            error = center[:2] - planar_rotation(heading) @ desired
            if np.linalg.norm(error) > .48 or abs(heading) > .52:
                return None
            # The lid can obscure the rim heading while the base is turning.
            # Move in the camera-odometry frame and reacquire the fixture once
            # stopped, so a stale rim estimate cannot keep turning the base.
            target = motion.pose[:2, :2] @ error + motion.pose[:2, 2]
            if not motion.drive(target, motion.yaw + heading, speed_limit=.13):
                print("Lid panel dock: camera odometry lost the approach", flush=True)
                return None
            view = self.panel_dock_measurement(*motion.head(), (np.r_[desired, center[2]], 0.))
            if view is None:
                print("Lid panel dock: chamber not reacquired after settling", flush=True)
                return None
            center, heading = view
            correction = center[:2] - planar_rotation(heading) @ desired
            if np.linalg.norm(correction) <= .045 and abs(heading) <= .10:
                return view
        return None

    def push_mid_panel(self, motion, view, *, lower=False):
        center, heading, angle = view
        pitch = np.deg2rad(160. if lower else 170.)
        height = 1.38 if lower else 1.44
        # Approach from the inboard side of Table291. The outboard
        # chassis path overlaps its low support in scene04_1.usd.
        lateral = .13
        tip_height = height + .285 * np.sin(pitch)
        clearance = .585 - .285 * np.cos(pitch) - .359 + (tip_height - 1.122) / np.tan(angle)
        far_stance = [max(.86, clearance + .10), lateral]
        docked = self.dock_for_panel_press(motion, center, heading, far_stance)
        if docked is None:
            return False
        center, heading = docked
        chamber = Rotation.from_euler("z", heading)
        forward = chamber.apply([1., 0., 0.])
        orientation = chamber * Rotation.from_euler("y", pitch)
        # Keep the wrist and forearm above the front lip as the base moves
        # in. A forward-tilted low wrist can reach the panel with its tips
        # while still catching the housing with the forearm.
        prepared = chamber.apply([.585, lateral, height])

        # Set the wrist in free space. Interpolating its orientation from
        # the withdrawn handle pose near the lid can bind the elbow or wrist.
        open_pose = prepared - .13 * forward + [0., 0., .035]
        motion.action[0, :7] = motion.arm_poses()[0]
        if not (motion.wrist(0, open_pose, orientation, 92)
                and motion.wrist(0, prepared, orientation, 78)):
            return False
        for _ in range(7):
            actual = motion.arm_poses()[0]
            if np.linalg.norm(actual[:3] - prepared) <= .04:
                break
            if not motion.hold(18):
                return False

        actual = motion.arm_poses()[0]
        tip = actual[:3] + Rotation.from_quat(actual[3:]).apply([-.285, 0., 0.])
        setup_error = float(np.linalg.norm(actual[:3] - prepared))
        _, joints = read_sensors(motion.observation)
        left_angles = [float(np.rad2deg(joints[motion.calibration.joints[f"left_arm_joint{i}"][0]]))
                       for i in range(1, 8)]
        # In the chamber frame the hinge is .359 m beyond the cavity center.
        # Allow for wrist deflection under load while keeping the base clear.
        hinge_reach = float(tip @ forward - .359)
        stop_distance = max(.435, hinge_reach - .062)
        measured = self.panel_dock_measurement(*motion.head(), (center, heading))
        travel = 0. if measured is None else float(measured[0] @ forward - stop_distance)
        ready = (setup_error <= .065 and hinge_reach - stop_distance >= .025
                 and stop_distance <= .54 and .25 <= travel <= .65
                 and actual[2] >= 1.35 and 1.34 <= tip[2] <= 1.57
                 and abs(tip[1] - center[1]) <= .10)
        commanded_stroke = 0.
        if ready:
            # Use the aligned heading for the final stroke. The nearby hand
            # can occlude the disk and make lateral vision corrections drift.
            contact_travel = .17
            for distance, speed in ((travel - contact_travel, .092), (contact_travel, .034)):
                ticks = int(round(distance / (speed * .02)))
                motion.action[0, 16:18] = speed * forward[:2]
                if not motion.hold(ticks):
                    return False
                commanded_stroke += ticks * speed * .02
            motion.action[0, 16:] = 0.
            # Take up the remaining compliance after the base has stopped.
            if not (motion.wrist(0, prepared + .025 * forward, orientation, 45) and motion.hold(24)):
                return False
            # Withdraw the whole robot while holding the same wrist pose to
            # unload the lid before changing the arm's configuration.
            motion.action[0, 16:] = [-.15, 0., 0.]
            if not motion.hold(92):
                return False
            motion.action[0, 16:] = 0.
            if not motion.hold(20):
                return False

        actual = motion.arm_poses()[0]
        motion.action[0, :7] = actual
        orientation = Rotation.from_quat(actual[3:])
        withdrawn = [min(actual[0], .24), actual[1], max(actual[2], 1.38)]
        if not (motion.wrist(0, withdrawn, orientation, 78)
                and motion.wrist(0, [.23, .43, 1.43], orientation, 60)
                and motion.hold(20)):
            return False
        clear = motion.arm_poses()[0]
        print(f"Lid panel push: setup error={setup_error:.3f} m, "
              f"fingertip={tip.round(3).tolist()} m, left joints="
              f"{np.round(left_angles, 1).tolist()} deg, "
              f"commanded stroke={commanded_stroke:.3f} m", flush=True)
        return clear[0] < .37 and clear[1] > .32

    def observe_opening(self, motion):
        """Require stationary RGB evidence near the stop after withdrawal."""
        motion.action[0, 16:] = 0.
        anchor = None
        latest = None
        readings = []
        stable = False
        for sample in range(LID_CHECK_MAX_SAMPLES):
            rgb, camera = motion.head()
            # Prefer the same hinge geometry while the base is stationary
            # so pixel jitter does not shift the angle fit between frames.
            view = self.observed_open_lid(rgb, camera, prior=None if anchor is None else anchor[:2])
            if view is not None and (anchor is None
                                     or np.linalg.norm(view[0][:2] - anchor[0][:2]) <= .065
                                     and abs(view[1] - anchor[1]) <= .12):
                anchor = view if anchor is None else anchor
                latest = view
                readings.append(view[2])
            else:
                readings.append(None)
                if closed_lid_anchor(rgb, camera) is not None:
                    latest = None
                    break
            # Two below-stop readings trigger another press while the lid is
            # still high enough to use the panel instead of the handle.
            if len(readings) >= 2 and all(angle is not None and angle < LID_STOP_ANGLE
                                          for angle in readings[-2:]):
                break
            if len(readings) >= LID_CHECK_SAMPLES:
                measured = [angle for angle in readings if angle is not None]
                near_stop = [angle is not None and angle >= LID_STOP_ANGLE for angle in readings[-3:]]
                stable = (len(measured) >= 6 and near_stop[-1] and sum(near_stop) >= 2
                          and float(np.median(measured[:3])) - float(np.median(measured[-3:]))
                          <= np.deg2rad(2.5))
                if stable:
                    break
            if sample + 1 < LID_CHECK_MAX_SAMPLES and not motion.hold(LID_CHECK_INTERVAL_TICKS):
                break

        degrees = [None if angle is None else round(float(np.rad2deg(angle)), 1) for angle in readings]
        print(f"Lid settle check: {degrees} deg, stable={stable}", flush=True)
        return stable, latest

    def push_once(self, env, observation, config, video_writer):
        if config["actions_dim"] != 19 or config["env_cfg"]["num_envs"] != 1:
            raise ValueError("Lid push requires one Galbot-Mobile with native velocity actions")
        _, joints = read_sensors(observation)
        arms = self.localizer.calibration.arm_poses(joints)
        action = np.r_[arms.ravel(), 1., 1., 0., 0., 0.][None].astype(np.float32)
        steps = 0
        trace = []
        done = False
        missed_tracking = 0
        odometry = PlanarOdometry()
        pose = None
        approaching = True
        sweep_angle = 0.
        predicted_delta = np.eye(3)
        filtered_velocity = np.zeros(3)
        contact_depth = float(config.get("lid_push_contact_depth_m", -.018))
        handle_lateral = float(config.get("lid_push_handle_lateral_m", 0.))
        use_left = bool(config.get("lid_push_use_left", False))
        self.active_arm = 0 if use_left else 1
        recover_handoff = bool(config.get("lid_push_handoff", False))
        bridge_occlusions = bool(config.get("lid_push_bridge_occlusions", False))
        contact_base_locked = False
        allow_open_rim = bool(config.get("lid_push_allow_open_rim", False))
        part_present = bool(config.get("lid_push_part_present", False))
        full_height = bool(config.get("lid_push_full_height", False))
        lift_before_advancing = bool(config.get("lid_push_lift_before_advancing", False))
        minimum_open_degrees = config.get("lid_push_check_existing_open_degrees")
        self.open_view_check = None
        self.chamber_view = None

        def vision():
            images, encoders = read_sensors(observation)
            return images, encoders, self.localizer.calibration.cameras(encoders)["head"]

        def chamber_center(rgb, camera, prior):
            if part_present:
                disk = find_disk(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), camera, near=prior)
                return None if disk is None else disk[:2]
            return find_support(rgb, camera, prior)

        def chamber_landmark(rgb, camera):
            roof = closed_lid_anchor(rgb, camera)
            if not allow_open_rim:
                return roof
            rim = open_chamber_anchor(rgb, camera, max_rim_slope=.68, max_lateral=.53)
            table = table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT))
            if part_present:
                for anchor in (table, rim):
                    if anchor is not None:
                        center = chamber_center(rgb, camera, anchor[0][:2])
                        if center is not None:
                            return center, anchor[1]
                return roof
            if table is not None:
                chamber = find_open_chamber(rgb, camera, table)
                if chamber is not None and np.linalg.norm(chamber[0][:2] - table[0][:2]) <= .23:
                    return chamber[0][:2], chamber[1]
                if roof is None or np.linalg.norm(roof[0] - table[0][:2]) > .24:
                    return None
            elif rim is not None:
                support = find_support(rgb, camera, rim[0][:2])
                if support is not None and np.linalg.norm(support - rim[0][:2]) <= .12:
                    return support, rim[1]
            return roof

        def move():
            nonlocal observation, done, steps, pose, missed_tracking, predicted_delta
            if done:
                return False
            if recover_handoff or bridge_occlusions:
                filtered_velocity[:] += .1 * (action[0, 16:] - filtered_velocity)
                increment = np.eye(3)
                yaw_step = .02 * filtered_velocity[2]
                increment[:2, :2] = planar_rotation(yaw_step)
                increment[:2, 2] = .02 * planar_rotation(.5 * yaw_step) @ filtered_velocity[:2]
                predicted_delta = predicted_delta @ increment
            observation, terminated, truncated = env.step(action)
            steps += 1
            done = bool(np.asarray(terminated).any() or np.asarray(truncated).any())
            if pose is not None and not done and not contact_base_locked and steps % 5 == 0:
                images, _, camera = vision()
                rgb = images["head"]
                delta = odometry.update(rgb, camera)
                if recover_handoff and sweep_angle > 0. and delta is not None:
                    discrepancy = np.linalg.inv(predicted_delta) @ delta
                    if (np.linalg.norm(discrepancy[:2, 2]) > .032
                            or abs(np.arctan2(discrepancy[1, 0], discrepancy[0, 0])) > .052):
                        delta = None
                if delta is not None:
                    pose = pose @ delta
                    missed_tracking = 0
                elif can_bridge_tracking():
                    # Bridge brief floor occlusions with the robot's velocity commands.
                    pose = pose @ predicted_delta
                    missed_tracking += 1
                elif np.linalg.norm(action[0, 16:]) > .025:
                    missed_tracking += 1
                if approaching and steps % 10 == 0:
                    front = chamber_landmark(rgb, camera)
                    if front is not None:
                        center, heading = front
                        rotation = planar_rotation(-heading)
                        xy = -rotation @ center
                        if np.linalg.norm(xy - pose[:2, 2]) < .18:
                            pose[:2, :2] = rotation
                            pose[:2, 2] = xy
                            missed_tracking = 0
                recover_rim = recover_handoff or (bridge_occlusions and missed_tracking >= 2)
                if recover_rim and can_bridge_tracking() and sweep_angle >= .55 and steps % 10 == 0:
                    rim = open_chamber_anchor(rgb, camera, max_rim_slope=.55, max_lateral=.52)
                    if rim is not None:
                        center, heading = rim
                        yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
                        xy = -planar_rotation(-heading) @ center[:2]
                        if np.linalg.norm(xy - pose[:2, 2]) < .095 and abs(yaw + heading) < .13:
                            weight = .55 if missed_tracking else .30
                            pose[:2, :2] = planar_rotation(yaw - weight * (yaw + heading))
                            pose[:2, 2] += weight * (xy - pose[:2, 2])
                            missed_tracking = 0
                predicted_delta = np.eye(3)
            elif steps % 5 == 0:
                predicted_delta = np.eye(3)
            return not done and missed_tracking < tracking_limit()

        def can_bridge_tracking():
            return sweep_angle > 0. and (recover_handoff or (bridge_occlusions and sweep_angle >= .60))

        def tracking_limit():
            return 18 if can_bridge_tracking() else 6

        def hold(ticks):
            for _ in range(ticks):
                if not move():
                    return False
            return True

        def prepare(goal, ticks):
            start = action[0, :14].reshape(2, 7).copy()
            target = np.asarray(goal).reshape(2, 7)
            rotations = [Slerp([0., 1.], Rotation.from_quat([start[i, 3:], target[i, 3:]]))
                         for i in range(2)]
            for fraction in np.linspace(0., 1., ticks + 1)[1:]:
                for i, (arm, orient) in enumerate(zip(action[0, :14].reshape(2, 7), rotations)):
                    arm[:3] = start[i, :3] + fraction * (target[i, :3] - start[i, :3])
                    arm[3:] = orient(fraction).as_quat()
                if not move():
                    return False
            return True

        def velocity(target, feedforward=None):
            yaw = np.arctan2(pose[1, 0], pose[0, 0])
            rotation = pose[:2, :2].T
            xy = rotation @ (target[:2] - pose[:2, 2])
            yaw_error = np.arctan2(np.sin(target[2] - yaw), np.cos(target[2] - yaw))
            command = np.r_[2.4 * xy, 2.2 * yaw_error]
            if feedforward is not None:
                command[:2] += planar_rotation(yaw_error) @ feedforward[:2]
                command[2] += feedforward[2]
            maximum = .23 if approaching else .44
            action[0, 16:] = np.clip(command, [-maximum, -.30, -.42], [maximum, .30, .42])
            return float(np.linalg.norm(xy)), float(abs(yaw_error))

        def drive(target, *, stop_at_roof=False):
            for attempt in range(70):
                if stop_at_roof and measure_roof():
                    action[0, 16:] = 0.
                    return hold(18)
                distance, heading = velocity(target)
                if attempt % 5 == 0:
                    trace.append({"step": steps, "target": target.tolist(), "base_xy_m": pose[:2, 2].tolist(),
                                  "position_error_m": distance, "yaw_error_rad": heading})
                if distance < .022 and heading < .035:
                    action[0, 16:] = 0.
                    return hold(18)
                if not hold(8):
                    return False
            action[0, 16:] = 0.
            return False

        def measure_roof():
            nonlocal odometry, missed_tracking
            images, _, camera = vision()
            roof = chamber_landmark(images["head"], camera)
            if roof is None:
                return False
            center, heading = roof
            if not .63 <= center[0] <= 1.59 or abs(center[1]) > .59 or abs(heading) > .36:
                return False
            rotation = planar_rotation(-heading)
            translation = -rotation @ center
            if allow_open_rim:
                estimate = float(np.arctan2(pose[1, 0], pose[0, 0]))
                if np.linalg.norm(translation - pose[:2, 2]) > .16 or abs(heading + estimate) > .26:
                    return False
            pose[:2, :2] = rotation
            pose[:2, 2] = translation
            odometry = PlanarOdometry()
            odometry.update(images["head"], camera)
            missed_tracking = 0
            return True

        def dock_for_push(target):
            # Ground flow can drift during the long sideways move down the
            # aisle. Measure the roof again before committing the wrist path.
            if allow_open_rim:
                # A partly raised lid can hide the front rim briefly during
                # the final approach. Keep the last visually anchored pose and
                # continue tracking ground features until the rim reappears.
                for sample in range(45):
                    if sample % 2 == 0:
                        measure_roof()
                    distance, heading = velocity(target)
                    if distance <= .030 and heading <= .060:
                        action[0, 16:] = 0.
                        return hold(22)
                    if not hold(8):
                        return False
                action[0, 16:] = 0.
                return False
            if not measure_roof() and not drive(target):
                return False
            missing = 0
            for sample in range(60):
                if not measure_roof():
                    missing += 1
                    action[0, 16:] = 0.
                    if missing >= 5 or not hold(10):
                        return False
                    continue
                missing = 0
                distance, heading = velocity(target)
                lateral_error = (pose[:2, :2].T @ (target[:2] - pose[:2, 2]))[1]
                if abs(lateral_error) > .20 or heading > .22:
                    action[0, 16] = min(action[0, 16], 0.)
                if sample % 5 == 0:
                    trace.append({"step": steps, "roof_docking_error_m": distance, "yaw_error_rad": heading})
                if distance <= .025 and heading <= .040:
                    action[0, 16:] = 0.
                    if not hold(18):
                        return False
                    if measure_roof():
                        position_error = np.linalg.norm(target[:2] - pose[:2, 2])
                        yaw_error = abs(target[2] - np.arctan2(pose[1, 0], pose[0, 0]))
                        if position_error <= .035 and yaw_error <= .060:
                            return True
                elif not hold(10):
                    return False
            action[0, 16:] = 0.
            return False

        def wrist_under_handle(angle, behind=0., *, under_panel=False):
            base_yaw = np.arctan2(pose[1, 0], pose[0, 0])
            lateral = -.24 + handle_lateral
            if under_panel:
                lateral = .135 - .4 * handle_lateral
            elif use_left:
                lateral = -lateral
            hinge = np.array([.3592, lateral, 1.122])
            arc = Rotation.from_euler("y", angle)
            if under_panel:
                tip = hinge + arc.apply([-.605, 0., -.018]) - [behind, 0., .18 * behind]
            else:
                tip = hinge + arc.apply([-.6442 - behind, 0., .032])
            pivot = angle
            if lift_before_advancing and not under_panel:
                # Lift the front edge before advancing into the arc. Moving
                # inward before the lid rises can wedge the finger in the handle.
                advance = np.clip((angle - .28) / .39, 0., 1.)
                start_x = hinge[0] - .6442 - behind
                tip[0] = start_x + advance * (tip[0] - start_x)
                pivot *= advance
            pitch = np.pi - .67 * pivot
            if full_height or under_panel:
                pitch += .15 * np.clip((angle - .94) / .60, 0., 1.)
            rotation = Rotation.from_euler("z", -base_yaw) * Rotation.from_euler("y", pitch)
            tip[:2] = pose[:2, :2].T @ (tip[:2] - pose[:2, 2])
            position = tip - rotation.apply([-.285, 0., 0.])
            return np.r_[position, rotation.as_quat()]

        def push_at_handle(initial):
            nonlocal sweep_angle, missed_tracking, odometry, contact_base_locked
            contact_base_locked = bridge_occlusions
            start_angle = 0.
            if allow_open_rim:
                images, _, camera = vision()
                center = -pose[:2, :2].T @ pose[:2, 2]
                yaw = -float(np.arctan2(pose[1, 0], pose[0, 0]))
                support = chamber_center(images["head"], camera, center)
                if support is not None and np.linalg.norm(support - center) <= .11:
                    current_angle = raised_lid_angle(images["head"], camera, support, yaw, partial=True)
                    if current_angle is not None and current_angle >= np.deg2rad(28):
                        start_angle = max(0., current_angle - .14)
                        trace.append({"step": steps, "start_lid_angle_rad": current_angle})
            under_panel = start_angle > 0.
            arm = 0 if under_panel or use_left else 1
            self.active_arm = arm
            wrist_slice = slice(7 * arm, 7 * (arm + 1))
            poses = action[0, :14].reshape(2, 7).copy()
            # Keep the idle hand outside the lid's sweep as the base advances.
            if arm == 0:
                poses[1] = [.22, -.416, 1.43, .339, .863, -.367, .078]
            else:
                poses[0] = [.22, .416, 1.43, -.339, .863, .367, .078]
            poses[arm, 2] = max(poses[arm, 2], 1.31)
            action[0, 14:16] = -1.
            if not prepare(poses, 65):
                return False
            poses[arm] = wrist_under_handle(start_angle, behind=.12, under_panel=under_panel)
            if not prepare(poses, 90):
                return False
            poses[arm] = wrist_under_handle(start_angle, behind=contact_depth, under_panel=under_panel)
            if not prepare(poses, 72) or not hold(24):
                return False

            angles = np.linspace(0., 1.565, 455) if recover_handoff else np.linspace(0., 1.48, 365)
            if full_height or under_panel:
                rate = 247 if bridge_occlusions and not under_panel else 320
                angles = np.linspace(start_angle, 1.635, int(rate * (1.635 - start_angle)))
            base_follow = .307 if full_height else .27
            lag_samples = 0
            for angle in angles:
                sweep_angle = angle
                if contact_base_locked and angle >= .61:
                    # Use the last docked frame until the handle has lifted.
                    # The base is parked while the moving wrist and lid can
                    # cover the floor features used for tracking.
                    contact_base_locked = False
                    images, _, camera = vision()
                    odometry = PlanarOdometry()
                    odometry.update(images["head"], camera)
                    missed_tracking = 0
                target = initial.copy()
                if under_panel:
                    target[0] += .29 * np.clip((angle - .94) / .65, 0., 1.)
                else:
                    target[0] += base_follow * np.clip((angle - .61) / .87, 0., 1.)
                distance, heading = velocity(target)
                if contact_base_locked:
                    action[0, 16:] = 0.
                action[0, wrist_slice] = wrist_under_handle(angle, behind=contact_depth, under_panel=under_panel)
                if steps % 25 == 0:
                    _, joints = read_sensors(observation)
                    calibration = self.localizer.calibration
                    measured = calibration.arm_poses(joints)[arm]
                    side = "left" if arm == 0 else "right"
                    indices = [calibration.joints[f"{side}_arm_joint{i}"][0] for i in range(1, 8)]
                    trace.append({"step": steps, "arc_rad": float(angle), "position_error_m": distance,
                                  "yaw_error_rad": heading, "wrist_m": measured[:3].tolist(),
                                  "target_wrist_m": action[0, wrist_slice][:3].tolist(),
                                  "arm_joint_angles_deg": np.rad2deg(joints[indices]).tolist(),
                                  "base_command": action[0, 16:].tolist()})
                    if recover_handoff and .25 <= angle <= .70:
                        lag = action[0, wrist_slice][2] - measured[2]
                        lag_samples = lag_samples + 1 if lag > .070 else 0
                        if lag_samples >= 2:
                            action[0, 16:] = 0.
                            if not hold(28):
                                return False
                            _, joints = read_sensors(observation)
                            measured = self.localizer.calibration.arm_poses(joints)[arm]
                            if action[0, wrist_slice][2] - measured[2] > .060:
                                trace.append({"step": steps, "lift_stalled_at_rad": float(angle)})
                                return False
                            lag_samples = 0
                if not move():
                    return False
            action[0, 16:] = 0.
            sweep_angle = 0.
            if bridge_occlusions:
                missed_tracking = 0
            if recover_handoff and not hold(30):
                return False
            poses = action[0, :14].reshape(2, 7).copy()
            poses[arm, 0] -= .13
            if not prepare(poses, 65):
                return False
            if arm == 0:
                poses[arm, :2] = [.25, .40]
                if not prepare(poses, 70):
                    return False
            return hold(105)

        def open_disk_in_view(rgb, camera):
            rim = open_chamber_anchor(rgb, camera, max_rim_slope=.70, max_lateral=.54)
            view = find_open_disk(rgb, camera, rim)
            return view if view is not None and view[0][0] >= EXTRACTION_START_DISTANCE else None

        def angle_in_view(rgb, camera, view):
            angle = raised_lid_angle(rgb, camera, *view)
            return angle if angle is not None else raised_lid_angle(rgb, camera, *view, clipped=True)

        def verify_open_from_search(rgb, camera):
            if minimum_open_degrees is None:
                return False
            view = open_disk_in_view(rgb, camera)
            if view is None:
                return False
            initial = angle_in_view(rgb, camera, view)
            minimum = np.deg2rad(minimum_open_degrees)
            if initial is None or initial < minimum:
                return False
            # Stop the broad search as soon as the open chamber is visible.
            # Turn in place while there is clearance until the next arm
            # motion can begin from a front view.
            for _ in range(12):
                if abs(view[1]) <= EXTRACTION_START_HEADING - .045:
                    break
                action[0, 16:] = [0., 0., np.clip(1.40 * view[1], -.20, .20)]
                if not hold(9):
                    return False
                images, _, camera = vision()
                view = open_disk_in_view(images["head"], camera)
                if view is None:
                    return False
            action[0, 16:] = 0.
            if not hold(30):
                return False
            images, _, camera = vision()
            rgb = images["head"]
            settled = open_disk_in_view(rgb, camera)
            if (settled is None or abs(settled[1]) > EXTRACTION_START_HEADING
                    or np.linalg.norm(view[0][:2] - settled[0][:2]) > .10):
                return False
            angle = angle_in_view(rgb, camera, settled)
            if angle is None or angle < minimum or initial - angle > np.deg2rad(7.5):
                return False
            result = {"initial_deg": float(np.rad2deg(initial)), "settled_deg": float(np.rad2deg(angle)),
                      "contents_visible": True, "observed_during_recovery": True}
            self.open_view_check = result
            self.chamber_view = settled
            trace.append({"step": steps, **result})
            return True

        reason = "initialization_interrupted"
        tucked = arms.copy()
        tucked[:, 0] = .14
        tucked[:, 2] += .07
        if prepare(tucked, 65):
            search = ViewSearch(.52, 12)
            reason = "chamber_not_visible"
            for _ in range(50):
                images, joints, camera = vision()
                if verify_open_from_search(images["head"], camera):
                    reason = "lid_already_open"
                    break
                if done:
                    break
                front = chamber_landmark(images["head"], camera)
                hits = {} if front is not None else self.localizer.locate(images, joints)
                if front is None and not allow_open_rim and "chamber" in hits and "table" in hits:
                    center = np.asarray(hits["chamber"].base_xyz_m[:2])
                    table = hits["table"]
                    normal = planar_rotation(table.yaw_rad)[:, 1]
                    if normal @ np.asarray(table.base_xyz_m[:2]) < 0.:
                        normal *= -1.
                    direction = np.arctan2(normal[1], normal[0])
                    heading = hits["chamber"].yaw_rad
                    heading += np.rint((direction - heading) / (np.pi / 2)) * (np.pi / 2)
                    front = center, heading
                if front is not None:
                    center, heading = front
                    pose = np.eye(3)
                    pose[:2, :2] = planar_rotation(-heading)
                    pose[:2, 2] = -pose[:2, :2] @ center
                    odometry.update(images["head"], camera)
                    trace.append({"step": steps, "chamber": center.tolist(), "heading": heading})
                    break
                action[0, 16:] = search.velocity(images, hits)
                if not hold(12):
                    break

        if pose is not None:
            reason = "approach_failed"
            initial = self.reference[0, :3].copy()
            initial[0] -= float(config.get("lid_push_stand_off_m", 0.))
            if use_left:
                initial[1] *= -1.
            clearance = min(pose[0, 2], -1.02)
            nearby = np.linalg.norm(initial[:2] - pose[:2, 2]) < .13 and abs(pose[1, 0]) < .16
            clear = nearby or (drive(np.array([clearance, pose[1, 2], 0.]))
                               and drive(np.array([clearance, initial[1], 0.]), stop_at_roof=True))
            prepared = False
            if clear and dock_for_push(initial):
                action[0, 16:] = 0.
                approaching = False
                if config.get("lid_push_method", "handle") == "handle":
                    reason = "push_interrupted"
                    if push_at_handle(initial):
                        reason = "push_motion_finished"
                else:
                    raised = action[0, :14].reshape(2, 7).copy()
                    raised[:, 2] = np.maximum(raised[:, 2], 1.31)
                    prepared = prepare(raised, 60) and prepare(self.reference[0, 6:], 100)
            if prepared:
                reason = "push_interrupted"
                n = (len(self.reference) - 1) * 5
                for tick in range(n + 1):
                    left = min(tick // 5, len(self.reference) - 2)
                    fraction = (tick - 5 * left) / 5.
                    row = (1. - fraction) * self.reference[left] + fraction * self.reference[left + 1]
                    distance, heading = velocity(row[:3], row[3:6])
                    yaw = np.arctan2(pose[1, 0], pose[0, 0])
                    turn = Rotation.from_euler("z", row[2] - yaw)
                    correction = pose[:2, :2].T @ (row[:2] - pose[:2, 2])
                    desired = row[6:].reshape(2, 7)
                    # Limit the wrist correction if base tracking falls behind.
                    desired[:, :2] = turn.apply(desired[:, :3])[:, :2] + np.clip(correction, -.05, .05)
                    desired[:, 3:] = (turn * Rotation.from_quat(desired[:, 3:])).as_quat()
                    action[0, :14] = desired.ravel()
                    if tick % 25 == 0:
                        trace.append({"step": steps, "reference_step": tick,
                                      "position_error_m": distance, "yaw_error_rad": heading})
                    if not move():
                        break
                else:
                    action[0, 16:] = 0.
                    if hold(100):
                        reason = "push_motion_finished"

        if missed_tracking >= tracking_limit():
            reason = "ground_tracking_lost"
        output = Path(config["save_path"])
        output.mkdir(parents=True, exist_ok=True)
        (output / "lid_push_rgb.json").write_text(
            json.dumps({"reason": reason, "trace": trace}, indent=2, allow_nan=False) + "\n"
        )
        if pose is not None:
            center = -pose[:2, :2].T @ pose[:2, 2]
            heading = -float(np.arctan2(pose[1, 0], pose[0, 0]))
            self.chamber_view = np.r_[center, DISK_Z], heading
        self.episode_finished = done
        print(f"Lid push: {reason} at tick {steps}", flush=True)
        return reason in {"push_motion_finished", "lid_already_open"}
