"""Push the lid with Cartesian arm commands and camera-based base tracking."""

import json
from pathlib import Path

import cv2
import numpy as np
from policy.base import BasePolicy
from scipy.spatial.transform import Rotation, Slerp

from astra.perception.galbot import read_sensors
from astra.perception.localization import (
    WorkbenchLocalizer, _inside_image, _line_support, _mask_at, _roof_material_support, _table,
)
from astra.perception.planar_odometry import PlanarOdometry
from astra.perception.view_search import ViewSearch
from stage2_extract import (
    DISK_Z,
    EXTRACTION_START_DISTANCE,
    EXTRACTION_START_HEADING,
    find_disk,
    find_open_disk,
    find_support,
    open_chamber_anchor,
)
from stage4_wipe import TABLE_HEIGHT, find_wipe_chamber, table_chamber_estimate
from workcell_motion import WorkcellMotion


# The vision fit uses a 2.5-degree grid. Allow its last bin before the 90-degree stop.
LID_STOP_VIEW_DEGREES = 87.5
LID_STOP_OVERTRAVEL_M = .060
PANEL_RECOVERY_MIN_DEGREES = 36.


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


def closed_lid_anchor(rgb, camera, *, require_panel=True):
    """Fit the closed roof without requiring the whole tabletop in view."""
    roof_z = 1.127
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return None
    edge_distance = cv2.distanceTransform((cv2.Canny(gray, 20, 62) == 0).astype(np.uint8),
                                          cv2.DIST_L2, 3)
    neutral = np.ptp(rgb, axis=2) < 27
    # Scene lighting can render the same lid dark or clipped white.
    material = neutral & (gray >= 35)
    midtone = material & (gray > 140) & (gray < 240)
    panel = neutral & (gray > 10) & (gray < 130)
    width, height = np.meshgrid(np.linspace(-.239, .239, 7), np.linspace(.845, 1.040, 6))
    best = None
    for line in lines.reshape(-1, 2, 2):
        if np.linalg.norm(line[1] - line[0]) < 120:
            continue
        ends = camera.pixels_on_plane(line, roof_z)[:, :2]
        if not np.isfinite(ends).all():
            continue
        offset = ends[1] - ends[0]
        length = np.linalg.norm(offset)
        front_edge = ends.mean(axis=0)
        if not .48 < length < .80 or abs(offset[0]) > .52 * abs(offset[1]):
            continue
        if not .19 < front_edge[0] < 1.30 or abs(front_edge[1]) > .72:
            continue
        lateral = np.sign(offset[1]) * offset / length
        forward = np.array([lateral[1], -lateral[0]])
        for shift in (-.05, 0., .05):
            front = front_edge + shift * lateral
            back = front + .70 * forward
            corners = np.asarray([front - .35 * lateral, front + .35 * lateral,
                                  back + .35 * lateral, back - .35 * lateral])
            uv = camera.project(np.c_[corners, np.full(4, roof_z)])
            if not np.isfinite(uv).all() or _roof_material_support(material, uv) < .78:
                continue
            sample = front + width.ravel()[:, None] * lateral
            panel_score = float(_mask_at(panel, camera.project(np.c_[sample, height.ravel()]), camera).mean())
            if require_panel and panel_score < .49:
                continue
            roof_edges = _line_support(edge_distance, uv)
            if _roof_material_support(midtone, uv) < .78:
                # A cropped near-white tabletop can look like the lid. Require
                # the whole outline when relying on the wider exposure range.
                if not _inside_image(uv, camera, border=2).all() or roof_edges < .48:
                    continue
            score = roof_edges - .15 * abs(length - .70) + .18 * panel_score
            if best is None or score > best[0]:
                yaw = float(np.arctan2(forward[1], forward[0]))
                best = score, front + .339 * forward, yaw
    return None if best is None or best[0] < .40 else best[1:]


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
                       "lid_push_full_height": True,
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
            if view is not None and view[2] < np.deg2rad(LID_STOP_VIEW_DEGREES):
                self.push_mid_panel(motion, view)
                if motion.finished:
                    self.episode_finished = True
                    return False
            if self.observe_opening(motion):
                return True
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
    def observed_open_lid(rgb, camera):
        rim = open_chamber_anchor(rgb, camera, max_rim_slope=.75, max_lateral=.60)
        disk = find_open_disk(rgb, camera, rim)
        views = [disk, rim]
        table = table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT))
        if table is not None:
            center, heading = table
            old_part = find_disk(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), camera, near=center[:2])
            if old_part is not None:
                views.append((old_part, heading))
        for view in views:
            if view is None:
                continue
            center, heading = view
            if abs(heading) > .35 or not .48 <= center[0] <= 1.25 or abs(center[1]) > .48:
                continue
            for fit in ({}, {"clipped": True}, {"partial": True}):
                angle = raised_lid_angle(rgb, camera, *view, **fit)
                if angle is not None and angle >= np.deg2rad(36.):
                    return *view, angle
        return None

    @classmethod
    def opening_observation(cls, rgb, camera):
        lid = cls.observed_open_lid(rgb, camera)
        if lid is not None:
            return lid[0], lid[2]
        rim = open_chamber_anchor(rgb, camera, max_rim_slope=.75, max_lateral=.54)
        disk = find_open_disk(rgb, camera, rim)
        return (None, None) if disk is None else (disk[0], None)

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

    def dock_for_panel_press(self, motion, center, heading):
        desired = np.array([.49, -.235])
        previous = center, heading
        missing = 0
        for _ in range(63):
            center, heading = previous
            error = center[:2] - planar_rotation(heading) @ desired
            if np.linalg.norm(error) < .028 and abs(heading) < .080:
                motion.action[0, 16:] = 0.
                if not motion.hold(18):
                    return None
                view = self.panel_dock_measurement(*motion.head(), previous)
                if view is not None:
                    correction = view[0][:2] - planar_rotation(view[1]) @ desired
                    if np.linalg.norm(correction) <= .040 and abs(view[1]) <= .104:
                        return view
                    previous = view
                    missing = 0
                    continue
                missing = max(missing, 1)

            speed = np.clip(1.65 * error, -.115, .115)
            if abs(error[1]) > .14 or abs(heading) > .17:
                speed[0] = min(speed[0], 0.)
            yaw_rate = float(np.clip(1.6 * heading, -.18, .18))
            motion.action[0, 16:] = [*speed, yaw_rate] if missing == 0 else 0.
            if not motion.hold(10):
                return None
            # When only the disk is visible it supplies position but no
            # heading. Account for the commanded turn over 10 ticks at
            # 50 Hz so the returning rim can still match the heading prior.
            previous = center, heading - .20 * float(motion.action[0, 18])
            view = self.panel_dock_measurement(*motion.head(), previous)
            if view is not None:
                previous = view
                missing = 0
            else:
                missing += 1
                if missing >= 7:
                    break
        motion.action[0, 16:] = 0.
        return None

    def push_mid_panel(self, motion, view):
        center, heading, angle = view
        if angle >= np.deg2rad(LID_STOP_VIEW_DEGREES):
            return True
        docked = self.dock_for_panel_press(motion, center, heading)
        if docked is None:
            return False
        center, heading = docked
        expected = center[:2]
        if not (.445 <= expected[0] <= .56 and -.30 <= expected[1] <= -.16 and abs(heading) <= .16):
            return False
        print(f"Lid panel stance at {expected.round(3)} m and {heading:.3f} rad", flush=True)

        chamber = Rotation.from_euler("z", heading)
        _, joints = read_sensors(motion.observation)
        indices = motion.calibration.joints
        turned_shoulder = joints[indices["right_arm_joint1"][0]] > np.pi / 2
        low_panel = angle <= np.deg2rad(55. if turned_shoulder else 50.)
        high_wrist = low_panel and not turned_shoulder and motion.arm_poses()[1, 2] > 1.60
        elbow = joints[indices["right_arm_joint4"][0]]
        upright_entry = high_wrist and elbow > np.pi / 2
        side_entry = (high_wrist and elbow < np.deg2rad(-100.)
                      and joints[indices["right_arm_joint5"][0]] > np.deg2rad(155.))
        forward = chamber.apply([1., 0., 0.])
        hinge = np.r_[expected, 1.122] + chamber.apply([.359, 0., 0.])
        if low_panel:
            # The near end of a low central push folds the elbow against
            # its stop. Move outboard and roll the wrist when the shoulder
            # is already turned past 90 degrees to keep the pitch in range.
            angles = [-45., 180., 25.] if turned_shoulder else [0., 165., 20.]
            lateral = -.12 if upright_entry else -.21
            if side_entry:
                angles, lateral = [45., 175., 15.], -.25
            orientation = chamber * Rotation.from_euler("xyz", angles, degrees=True)
            hinge += chamber.apply([0., lateral, 0.])
            height, reach = .20, .29
        else:
            orientation = chamber * Rotation.from_euler("y", np.pi)
            height = .32
            reach = height / np.tan(min(angle, np.deg2rad(84.)))
        fingertip_offset = orientation.apply([-.285, 0., 0.])
        before = hinge + [0., 0., height] - (reach + .072) * forward - fingertip_offset
        beyond_stop = hinge + [0., 0., height] + LID_STOP_OVERTRAVEL_M * forward - fingertip_offset
        def panel_entry_reached():
            wrist = motion.arm_poses()[1]
            angle_error = (orientation.inv() * Rotation.from_quat(wrist[3:])).magnitude()
            return np.linalg.norm(wrist[:3] - before) <= .065 and angle_error <= .26

        def turn_at_clearance():
            # Changing pitch while moving toward the panel can fold the
            # elbow against its limit. Turn the wrist in the clear aisle.
            actual = motion.arm_poses()[1]
            current = Rotation.from_quat(actual[3:])
            parking = np.array([.25, -.43, 1.49])
            motion.action[0, 7:14] = actual
            return (motion.wrist(1, parking, current, 55) and motion.wrist(1, parking, orientation, 65)
                    and motion.wrist(1, before, orientation, 78) and motion.hold(16) and panel_entry_reached())

        if side_entry:
            # With the elbow and forearm at opposite limits the fingertips
            # sweep forward as the wrist turns. Rotate outside the lid edge.
            actual = motion.arm_poses()[1]
            motion.action[0, 7:14] = actual
            if not (motion.wrist(1, [.18, -.75, 1.67], Rotation.from_quat(actual[3:]), 75)
                    and motion.hold(8) and motion.wrist(1, [.18, -.75, 1.27], orientation, 78)
                    and motion.hold(12) and motion.wrist(1, before, orientation, 66)
                    and motion.hold(16) and panel_entry_reached()):
                return False
        elif upright_entry:
            # The raised fingers would sweep across the top of the lid.
            # Lower them in front of its edge before pitching underneath.
            tilted = orientation * Rotation.from_euler("y", -np.pi / 3)
            if not (motion.wrist(1, [.20, -.42, 1.23], tilted, 85) and motion.hold(10)
                    and motion.wrist(1, before, orientation, 76) and motion.hold(16) and panel_entry_reached()):
                return False
        elif low_panel:
            if not (motion.wrist(1, before - .045 * forward + [0., 0., .09], orientation, 68)
                    and motion.wrist(1, before, orientation, 66) and motion.hold(16) and panel_entry_reached()):
                return False
        else:
            if not (motion.wrist(1, before - .09 * forward + [0., 0., .09], orientation, 64)
                    and motion.wrist(1, before, orientation, 62) and motion.hold(16)):
                return False
            if not panel_entry_reached() and not turn_at_clearance():
                return False

        # A horizontal push at reachable height rotates the raised panel;
        # the hand can stay below the outer handle throughout the stroke.
        span = beyond_stop - before
        for fraction in np.r_[np.linspace(0., 1., 142)[1:], np.ones(85)]:
            target = before + fraction * span
            actual = motion.arm_poses()[1, :3]
            excess = max(0., float((target - actual) @ forward) - .032)
            motion.action[0, 7:10] = target - excess * forward
            if not motion.step():
                return False

        actual = motion.arm_poses()[1]
        remaining = float((beyond_stop - actual[:3]) @ forward)
        if remaining > .025:
            # When the wrist is near its comfortable reach, carry the
            # pressure forward a few centimetres with the centered base.
            motion.action[0, 16:18] = .052 * forward[:2]
            if not motion.hold(47):
                return False
            motion.action[0, 16:] = 0.
            if not motion.hold(18):
                return False
            actual = motion.arm_poses()[1]

        motion.action[0, 7:14] = actual
        orientation = Rotation.from_quat(actual[3:])
        out = actual[:3] - .130 * forward
        if not (motion.wrist(1, out, orientation, 68) and motion.hold(18)
                and motion.wrist(1, [.23, -.43, max(out[2], 1.42)], orientation, 68)):
            return False
        clear = motion.arm_poses()[1]
        if clear[0] >= .37 or clear[1] >= -.32:
            if not motion.wrist(1, [.19, -.46, 1.48], orientation, 58):
                return False
            clear = motion.arm_poses()[1]
            if clear[0] >= .37 or clear[1] >= -.32:
                print(f"Lid wrist stopped at {clear[:3].round(3)} m during withdrawal", flush=True)
                return False
        motion.action[0, 16] = -.15
        if not motion.hold(82):
            return False
        motion.action[0, 16:] = 0.
        if not motion.hold(26):
            return False
        print(f"Lid center push: {remaining:.3f} m of wrist lag before withdrawal adjustment", flush=True)
        return True

    def observe_opening(self, motion):
        frames = []
        minimum = np.deg2rad(LID_STOP_VIEW_DEGREES)
        for sample in range(4):
            rgb, camera = motion.head()
            center, angle = self.opening_observation(rgb, camera)
            if closed_lid_anchor(rgb, camera) is not None and (angle is None or angle < minimum):
                return False
            associated = center is not None and (not frames or np.linalg.norm(center[:2] - frames[0][0][:2]) <= .065)
            if associated:
                frames.append((center, angle))
            if sample in (0, 3) and not associated:
                return False
            if sample < 3 and not motion.hold(85):
                return False

        return len(frames) >= 2 and all(angle is not None and angle >= minimum for _, angle in frames[-2:])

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
                chamber = find_wipe_chamber(rgb, camera, table)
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

        def measure_roof(*, closed_only=False):
            nonlocal odometry, missed_tracking
            images, _, camera = vision()
            rgb = images["head"]
            roof = closed_lid_anchor(rgb, camera) if closed_only else chamber_landmark(rgb, camera)
            if roof is None:
                return False
            center, heading = roof
            if not .63 <= center[0] <= 1.59 or abs(center[1]) > .59 or abs(heading) > .36:
                return False
            rotation = planar_rotation(-heading)
            translation = -rotation @ center
            if allow_open_rim and not closed_only:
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
            closed_only = False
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
                        if not hold(22):
                            return False
                        if part_present:
                            return True
                        images, _, camera = vision()
                        roof = closed_lid_anchor(images["head"], camera)
                        predicted = -pose[:2, :2].T @ pose[:2, 2]
                        if roof is None or np.linalg.norm(roof[0] - predicted) <= .16:
                            return True
                        if not hold(12):
                            return False
                        images, _, camera = vision()
                        confirmed = closed_lid_anchor(images["head"], camera)
                        if (confirmed is None or np.linalg.norm(confirmed[0] - roof[0]) > .055
                                or abs(confirmed[1] - roof[1]) > .08):
                            return False
                        trace.append({"step": steps, "reopen_roof_correction_m": (confirmed[0] - predicted).tolist()})
                        # The stationary camera fits agree on a closed lid.
                        # Re-anchor before selecting the handle waypoint.
                        closed_only = True
                        break
                    if not hold(8):
                        return False
                else:
                    action[0, 16:] = 0.
                    return False
            if not measure_roof(closed_only=closed_only) and (closed_only or not drive(target)):
                return False
            missing = 0
            for sample in range(60):
                if not measure_roof(closed_only=closed_only):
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
                    if measure_roof(closed_only=closed_only):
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
                    if current_angle is None:
                        # The upper edge can be above the image during a retry.
                        current_angle = raised_lid_angle(images["head"], camera, support, yaw, clipped=True)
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
                    measured = self.localizer.calibration.arm_poses(joints)[arm]
                    trace.append({"step": steps, "arc_rad": float(angle), "position_error_m": distance,
                                  "yaw_error_rad": heading, "wrist_m": measured[:3].tolist(),
                                  "target_wrist_m": action[0, wrist_slice][:3].tolist()})
                    if (recover_handoff or bridge_occlusions) and .25 <= angle <= .70:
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
            if full_height or under_panel:
                end_position = action[0, wrist_slice][:3].copy()
                _, joints = read_sensors(observation)
                measured = self.localizer.calibration.arm_poses(joints)[arm, :3]
                if np.linalg.norm(end_position - measured) <= .12:
                    forward = np.r_[pose[:2, :2].T[:, 0], 0.]
                    # Continue through the stop with bounded wrist lead,
                    # then give the joints time to take up their tracking lag.
                    press = np.linspace(0., LID_STOP_OVERTRAVEL_M, 91)[1:]
                    for advance in np.r_[press, np.full(65, LID_STOP_OVERTRAVEL_M)]:
                        target = end_position + advance * forward
                        _, joints = read_sensors(observation)
                        measured = self.localizer.calibration.arm_poses(joints)[arm, :3]
                        lead = float((target - measured) @ forward)
                        action[0, wrist_slice][:3] = target - max(0., lead - .035) * forward
                        if not move():
                            return False
                    _, joints = read_sensors(observation)
                    measured = self.localizer.calibration.arm_poses(joints)[arm, :3]
                    difference = end_position + LID_STOP_OVERTRAVEL_M * forward - measured
                    lead = float(difference @ forward)
                    reach_error = np.linalg.norm(difference - lead * forward)
                    # If wrist reach is limiting the press, advance the base
                    # slowly while the wrist is level with the stop target.
                    if lead > .025 and reach_error <= .050:
                        action[0, 16:18] = .045 * forward[:2]
                        # The open panel can occlude floor features during
                        # this short straight press. Reobserve on withdrawal.
                        contact_base_locked = True
                        advanced = hold(42)
                        contact_base_locked = False
                        action[0, 16:] = 0.
                        if not advanced:
                            return False
                    trace.append({"step": steps, "lid_stop_press_m": LID_STOP_OVERTRAVEL_M,
                                  "wrist_forward_error_m": lead})
            if (recover_handoff or full_height) and not hold(30):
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
