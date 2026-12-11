"""Press the held sponge against each cavity face and return it to the table."""

import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from astra.perception.galbot import GalbotCalibration, array, read_sensors
from astra.perception.localization import _mask_at, _table, _table_masks
from astra.perception.planar_odometry import PlanarOdometry
from stage2_extract import DISK_Z, find_partial_rim, find_support, open_chamber_anchor


HALF_SPONGE = np.array([.05, .025, .015])
SPONGE_IN_TOOL = np.array([-.2753, -.0008, .0129])
SPONGE_ROTATION = Rotation.from_quat([.3278, .0087, -.9446, .0158])
TABLE_HEIGHT = .718
TABLE_TO_CHAMBER = np.array([-.258, .522])
# The quaternion of each wrist pose is expressed in the chamber-facing frame.
# Normals point from the cavity interior into the surface.
PRESSES = (
    ("floor", (0., 0., -1.), .183, (-.10, -.04, 0.), (.7673, -.291, .4722, .3219)),
    ("front", (-1., 0., 0.), .347, (0., -.03, -.075), (.8829, -.1851, .343, .2619)),
    ("left", (0., 1., 0.), .344, (-.09, 0., .040), (.6148, -.6247, .4711, .0993)),
    ("right", (0., -1., 0.), .344, (-.09, 0., .025), (.4572, -.1701, .7266, .4838)),
    ("back", (1., 0., 0.), .347, (0., -.04, .075), (.2894, -.357, .882, .1042)),
)
RETURN_Q = (.251, -.935, .09, .232)
# Roll the sponge's long axis level with the left wall on the alternate track.
LEFT_WALL_ALTERNATE_Q = (.621804, -.670513, .403215, .034491)
BACK_WALL_LOWER_Q = (.33869, -.32631, .88205, .02837)
# Roll the wrist on the opposite-side retry while keeping the front face
# of the foam aimed roughly along the back-wall normal.
BACK_WALL_RETRY_Q = (.32539, -.13579, .93062, .09817)
# At the flatter right-wall tool angle, loaded foam can extend farther
# along the normal than the rigid tool estimate predicts.
RIGHT_WALL_CONTACT_GAP = .032
RIGHT_WALL_MIN_DEFLECTION = .015


def weak_right_wall_feedback(clearance, grip_change):
    """A wrist stalled across a visible gap needs corroboration at the jaws."""
    return clearance > .022 and abs(grip_change) < .012


def right_foam_stopped_at_wall(samples, tick, closing, deflection):
    """Check for sustained, stationary foam as the wrist loads and the jaws start slipping."""
    if len(samples) < 7 or not .005 <= closing <= .028 or deflection < .015:
        return False
    window = samples[-7:]
    if window[-1][0] != tick or window[0][0] != tick - 30:
        return False
    gaps = [gap for _, gap in window]
    return max(gaps) <= .070 and max(gaps) - min(gaps) <= .010


def sponge_color(rgb):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    return (green - red > 18) & (blue - red > 12) & (green > 85) & (blue - green < 9)


def held_sponge_mask(rgb):
    """Select the connected foam silhouette at the jaws of the wrist camera."""
    height, width = rgb.shape[:2]
    count, labels, stats, centers = cv2.connectedComponentsWithStats(sponge_color(rgb).astype(np.uint8))
    candidates = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= .015 * height * width
                  and .26 * width < centers[i, 0] < .80 * width and .22 * height < centers[i, 1] < .85 * height]
    if not candidates:
        return None
    region = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    return labels == region


def exposed_sponge_edge(rgb):
    """Measure the free end of the foam above the jaws in the wrist image."""
    return _edge_from_held_mask(held_sponge_mask(rgb))


def _edge_from_held_mask(mask):
    if mask is None:
        return None
    middle = round(np.nonzero(mask)[1].mean())
    strip = mask[:, middle - 7:middle + 8]
    columns = strip[:, strip.sum(axis=0) >= 4]
    if columns.shape[1] < 8:
        return None
    return float(np.median(np.argmax(columns, axis=0)) / mask.shape[0])


def foam_deformation(reference, current):
    """Measure projected foam movement even when the colored area stays constant."""
    if reference is None or current is None:
        return 0.
    union = np.count_nonzero(reference | current)
    return 1. - np.count_nonzero(reference & current) / union if union else 0.


def triangulate_held_sponge(images, cameras, expected):
    """Intersect head and wrist rays to the visible foam near the expected grasp."""
    origins, rays = [], []
    for name, min_area, radius in (("head", 35, 42), ("right_wrist", 180, 70)):
        camera = cameras[name]
        predicted = camera.project([expected])[0]
        count, _, stats, centers = cv2.connectedComponentsWithStats(sponge_color(images[name]).astype(np.uint8))
        nearby = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_area
                  and np.linalg.norm(centers[i] - predicted) < radius]
        if not nearby:
            return None
        pixel = centers[max(nearby, key=lambda i: stats[i, cv2.CC_STAT_AREA])]
        uv = cv2.undistortPoints(pixel.reshape(1, 1, 2), camera.intrinsic, camera.distortion).ravel()
        origins.append(camera.base_from_optical[:3, 3])
        rays.append(camera.base_from_optical[:3, :3] @ np.r_[uv, 1.])
    lengths = np.linalg.lstsq(np.column_stack((rays[0], -rays[1])), origins[1] - origins[0], rcond=None)[0]
    if min(lengths) <= 0.:
        return None
    head, wrist = np.asarray(origins) + lengths[:, None] * rays
    center = .5 * (head + wrist)
    if np.linalg.norm(head - wrist) > .015 or np.linalg.norm(center - expected) > .080:
        return None
    return center


def hold_landmark_velocity(reference, current):
    """Counter chassis recoil using the range and bearing of the cavity support."""
    if current is None:
        return np.zeros(3)
    reference, current = np.asarray(reference)[:2], np.asarray(current)[:2]
    distance = np.linalg.norm(current)
    if distance < .1 or np.linalg.norm(current - reference) > .13:
        return np.zeros(3)
    bearing = np.arctan2(reference[0] * current[1] - reference[1] * current[0], reference @ current)
    radial = np.clip(2.0 * (distance - np.linalg.norm(reference)), -.10, .10)
    return np.r_[radial * current / distance, np.clip(2.6 * bearing, -.32, .32)]


def find_table_sponge(rgb, camera, prediction, forward, *, surface_z=TABLE_HEIGHT, search_radius=.22,
                      partial=False):
    """Fit the sponge's projected top rectangle and resolve its long-axis direction."""
    color = sponge_color(rgb)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(color.astype(np.uint8))
    best = None
    for label in range(1, count):
        if not 18 <= stats[label, cv2.CC_STAT_AREA] <= 1600:
            continue
        y, x = np.where(labels == label)
        points = camera.pixels_on_plane(np.c_[x, y], surface_z + .030)[:, :2]
        if not np.isfinite(points).all():
            continue
        center, sizes, degrees = cv2.minAreaRect(points.astype(np.float32))
        width, height = sorted(sizes)
        min_length, min_width = (.047, .019) if partial else (.066, .025)
        if not (min_length <= height <= .145 and min_width <= width <= .079):
            continue
        center = np.asarray(center)
        error = float(np.linalg.norm(center - prediction))
        if error > search_radius:
            continue
        yaw = np.deg2rad(degrees + (90. if sizes[1] > sizes[0] else 0.))
        if forward @ np.array([np.cos(yaw), np.sin(yaw)]) < 0.:
            yaw -= np.pi
        score = error + 1.4 * (abs(.10 - height) + abs(.05 - width))
        if best is None or score < best[0]:
            best = score, np.r_[center, surface_z + .015], float(yaw)
    return None if best is None else best[1:]


def find_sponge_return_spot(rgb, camera, nominal, level):
    """Find the nearest visible clear tabletop patch large enough for the sponge."""
    offsets = np.array([[0., 0.], [.07, 0.], [-.07, 0.], [0., -.07], [0., .07],
                        [.07, -.07], [.07, .07], [-.07, -.07], [-.07, .07], [0., -.12], [0., .12]])
    axes = level.as_matrix()[:2, :2]
    candidates = nominal + offsets @ axes.T
    samples = np.stack(np.meshgrid([-.045, 0., .045], [-.035, 0., .035]), axis=-1).reshape(-1, 2)
    sites = candidates[:, None, :] + samples @ axes.T
    pixels = camera.project(np.c_[sites.reshape(-1, 2), np.full(sites.size // 2, TABLE_HEIGHT)])
    bright, _ = _table_masks(rgb)
    covers = _mask_at(bright, pixels, camera).reshape(len(candidates), -1)
    usable = np.flatnonzero(covers[:, 4] & (covers.sum(axis=1) >= 8))
    return None if not len(usable) else candidates[usable[0]]


def front_heading(table_yaw):
    """Convert a front-side table view to an inward heading."""
    return (table_yaw + np.pi) % np.pi - np.pi / 2


def table_chamber_estimate(table):
    if table is None or table.score < .36:
        return None
    heading = front_heading(table.yaw_rad)
    if abs(heading) > .60:
        return None
    offset = Rotation.from_euler("z", heading).apply([*TABLE_TO_CHAMBER, 0.])[:2]
    predicted = np.asarray(table.base_xyz_m[:2]) + offset
    return np.r_[predicted, DISK_Z], heading


def table_center_from_chamber(center, heading):
    """Predict the tabletop center from the observed chamber frame."""
    from_table = Rotation.from_euler("z", heading).apply([*TABLE_TO_CHAMBER, 0.])[:2]
    return np.asarray(center)[:2] - from_table


def find_wipe_chamber(rgb, camera, previous=None):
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


def dock_chamber_measurement(rgb, camera, center, heading, *, reacquire=False):
    """Locate the circular support that belongs to the visible raised lid."""
    from stage1_rgb_push import raised_lid_angle

    limit = .32 if reacquire else .095

    def corroborated(anchor, *, needs_support=True):
        if anchor is None:
            return None
        estimated, yaw = anchor
        if abs(yaw - heading) > .26 or np.linalg.norm(estimated[:2] - center[:2]) > limit + .12:
            return None
        support = find_support(rgb, camera, estimated[:2]) if needs_support else estimated[:2]
        if (support is None or np.linalg.norm(support - estimated[:2]) > .104
                or np.linalg.norm(support - center[:2]) > limit):
            return None
        angle = raised_lid_angle(rgb, camera, support, yaw, partial=True)
        if angle is None or angle < np.deg2rad(65.):
            angle = raised_lid_angle(rgb, camera, support, yaw, clipped=True)
        return None if angle is None or angle < np.deg2rad(65.) else (np.r_[support, DISK_Z], yaw)

    rim = open_chamber_anchor(rgb, camera, max_rim_slope=.78, max_lateral=.66)
    observed = corroborated(rim)
    if observed is not None:
        return observed
    observed = corroborated(table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT)))
    if observed is not None:
        return observed
    observed = corroborated(find_partial_rim(rgb, camera, center[:2]), needs_support=False)
    if observed is not None or reacquire:
        return observed
    # A loaded wrist can hide the rim. The visible support and raised lid
    # can still corroborate the center and heading carried by the tracker.
    support = find_support(rgb, camera, center[:2])
    if support is None or np.linalg.norm(support - center[:2]) > .045:
        return None
    return corroborated((np.r_[support, DISK_Z], heading), needs_support=False)


def press_targets(normal, plane_offset, bias, orientation, overtravel=.010, *, approach_clearance=0.):
    """Return an interior approach and a slightly overtravelled press."""
    normal = np.asarray(normal)
    tool = Rotation.from_quat(orientation)
    sponge = tool * SPONGE_ROTATION
    half_width = np.abs(sponge.inv().apply(normal)) @ HALF_SPONGE
    contact = np.asarray(bias) + (plane_offset - half_width + overtravel) * normal
    travel = max(.09, overtravel + approach_clearance)
    return contact - travel * normal, contact


def wipe_chamber(env, observation, output, *, chamber_anchor=None, completed_faces=None,
                 require_contact_confirmation=True):
    calibration = GalbotCalibration()
    _, joints = read_sensors(observation)
    arms = calibration.arm_poses(joints)
    action = np.r_[arms.ravel(), -1., -1., 0., 0., 0.][None].astype(np.float32)
    odometry = PlanarOdometry()
    pose = np.eye(3)
    steps = 0
    finished = False
    lost = 0
    trace = []
    unconfirmed_faces = []
    chamber_position = None
    chamber_orientation = None
    sponge_required = False
    grip_lost = False
    rear_support = None
    carry_orientation = None

    def measure():
        images, angles = read_sensors(observation)
        return images["head"], calibration.cameras(angles)["head"]

    def grip():
        return float(array(observation["policy"]["gripper_pos"])[0, 1])

    def wrist_sponge_area():
        frames = observation["policy"].get("right_hand_camera_rgb")
        if frames is None:
            return 0.
        rgb = array(frames)[0]
        count, _, stats, _ = cv2.connectedComponentsWithStats(sponge_color(rgb).astype(np.uint8))
        area = int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0
        return area / (rgb.shape[0] * rgb.shape[1])

    def sponge_area_change(before):
        after = wrist_sponge_area()
        return abs(after / before - 1.) if before > 0. and after > 0. else 0.

    def sponge_is_recessed():
        # A larger silhouette puts the foam closer to the wrist camera
        # and leaves less of it projecting beyond the jaws.
        return wrist_sponge_area() > .126

    def step(track=False):
        nonlocal observation, finished, steps, lost, pose, grip_lost
        if finished or grip_lost:
            return False
        observation, terminated, truncated = env.step(action)
        finished = bool(np.asarray(terminated).any() or np.asarray(truncated).any())
        steps += 1
        if track and not finished and steps % 5 == 0:
            delta = odometry.update(*measure())
            if delta is None:
                lost += 1
            else:
                pose = pose @ delta
                lost = 0
        if sponge_required and action[0, 15] < 0. and not stay_loaded():
            grip_lost = True
        if rear_support is not None and not finished and steps % 12 == 0:
            current = find_support(*measure(), rear_support)
            action[0, 16:] = hold_landmark_velocity(rear_support, current)
        return not finished and lost < 4 and not grip_lost

    def hold(count, track=False):
        for _ in range(count):
            if not step(track):
                return False
        return True

    def measured_wrist():
        _, measured_joints = read_sensors(observation)
        return calibration.arm_poses(measured_joints)[1]

    def wrist(position, orientation, count, normal=None, dwell=0, *, right_wall_extent=None,
              right_closing_limit=.029, stop_on_slip=None, sample_load=None):
        start = action[0, 7:14].copy()
        initial_grip = grip() if normal is not None else 0.
        settled_grip_change = 0.
        rear_limit = .020
        soften_until = 0
        right_contact_ticks = 0
        initial_sponge_area = wrist_sponge_area() if right_wall_extent is not None else 0.
        recessed_sponge = initial_sponge_area > .126
        area_change = 0.
        rear_press = normal is not None and normal[0] > .7
        left_press = normal is not None and chamber_anchor is not None and normal[1] > .7
        floor_press = normal is not None and normal[2] < -.7
        interp = Slerp([0., 1.], Rotation.from_quat([start[3:], orientation.as_quat()]))
        blend = np.linspace(0., 1., count + 1)[1:]
        for fraction in itertools.chain(blend, itertools.repeat(1., dwell)):
            if stop_on_slip is not None and (rear_press or left_press or floor_press or steps % 3 == 0) and stop_on_slip():
                break
            target = start[:3] + fraction * (position - start[:3])
            if normal is not None:
                measured = measured_wrist()
                if sample_load is not None and steps % 5 == 0 and sample_load(measured, fraction == 1.):
                    break
                actual = measured[:3]
                # Cap contact deflection along the wall normal. If the
                # gripper starts closing farther, reduce the pressure.
                gain = .14 if chamber_anchor is not None else .08
                limit = .020
                grip_change = max(0., grip() - initial_grip)
                if right_wall_extent is not None:
                    closing = grip() - initial_grip
                    grip_change = abs(closing)
                    if closing > right_closing_limit or closing < -.070:
                        # End pressure and retreat horizontally if the sponge shifts in the jaws.
                        trace.append({"step": steps, "right_wall_grip_shift_rad": closing,
                                      "right_wall_contact_ticks_at_shift": right_contact_ticks})
                        return None
                    clearance = sponge_wall_clearance((0., -1., 0.), right_wall_extent, measured)
                    if right_contact_ticks >= 18 and steps % 6 == 0:
                        area_change = max(area_change, sponge_area_change(initial_sponge_area))
                    weak_feedback = weak_right_wall_feedback(clearance, closing)
                    weak_contact = right_contact_ticks >= 40 and (weak_feedback or grip_change < .0045)
                    limit = .028 if recessed_sponge or weak_contact else .024
                    gain = .23
                    load = float((action[0, 7:10] - actual) @ normal)
                    contact = clearance <= RIGHT_WALL_CONTACT_GAP and load >= RIGHT_WALL_MIN_DEFLECTION
                    right_contact_ticks = right_contact_ticks + 1 if contact else 0
                    right_hold = 60 if recessed_sponge or grip_change < .0045 else 40
                    if weak_feedback:
                        right_hold = 72
                    if right_contact_ticks >= right_hold:
                        if clearance <= .012 and closing <= -.004:
                            # Wrist lag also accumulates on the way to the wall.
                            # Once the foam opens the jaws, hold this bounded
                            # command for a full contact interval without advancing.
                            loaded_grip = grip()
                            start_hold = steps
                            for _ in range(25):
                                if not step():
                                    return False
                                if grip() - loaded_grip >= .014 or initial_grip - grip() >= .070:
                                    break
                            trace.append({"step": steps, "right_wall_pose_hold_ticks": steps - start_hold})
                        trace.append({"step": steps, "right_wall_contact_ticks": right_contact_ticks,
                                      "sponge_recessed_in_grip": recessed_sponge,
                                      "right_wall_sponge_area_change": area_change})
                        break
                elif chamber_anchor is not None and normal[1] > .7:
                    limit = .034
                elif chamber_anchor is not None and normal[0] > .7:
                    # Back off during slip, then reload gradually once the
                    # jaws settle. A permanently softened stroke can bounce
                    # off the wall without maintaining continuous contact.
                    settled_grip_change = min(settled_grip_change, grip_change)
                    if grip_change - settled_grip_change >= .014:
                        settled_grip_change = grip_change
                        rear_limit = .008
                        soften_until = steps + 15
                    elif steps >= soften_until:
                        rear_limit = min(.020, rear_limit + .0006)
                    limit = rear_limit
                    grip_change -= settled_grip_change
                margin = max(.006, limit - gain * grip_change)
                excess = max(0., float((target - actual) @ normal) - margin)
                target -= excess * normal
            action[0, 7:10] = target
            action[0, 10:14] = interp(fraction).as_quat()
            if not step():
                return False
        measured = measured_wrist()
        trace.append({"step": steps, "target_wrist_m": position.tolist(), "measured_wrist_m": measured[:3].tolist(),
                      "gripper_rad": grip()})
        return True

    def move_sponge(position, orientation, ticks, normal=None, dwell=0, *, right_wall_extent=None,
                    right_closing_limit=.029, stop_on_slip=None, sample_load=None):
        tool = chamber_orientation * Rotation.from_quat(orientation)
        target = chamber_position + chamber_orientation.apply(position) - tool.apply(SPONGE_IN_TOOL)
        return wrist(target, tool, ticks, normal, dwell, right_wall_extent=right_wall_extent,
                     right_closing_limit=right_closing_limit, stop_on_slip=stop_on_slip, sample_load=sample_load)

    def stay_loaded():
        return .15 < grip() < 1.67

    def clear_wrist():
        actual = measured_wrist()
        orientation = Rotation.from_quat(actual[3:])
        raised = np.array([*actual[:2], max(1.465, actual[2])])
        tucked = np.array([.245, -.355, 1.465])
        # Rise inside the cavity before retracting across the front rim.
        return wrist(raised, orientation, 40) and wrist(tucked, orientation, 50) and hold(15) and stay_loaded()

    def recenter_before_press(name, retry):
        nonlocal chamber_position, chamber_orientation
        if not clear_wrist():
            return False
        if name == "back" and carry_orientation is not None:
            # Restore the initial carry angle before moving the base
            # between a side-wall or rear-wall stroke and the rear approach.
            if not wrist(np.array([.245, -.355, 1.465]), carry_orientation, 65) or not hold(18):
                return False
        rgb, camera = measure()
        heading = chamber_orientation.as_euler("xyz")[2]
        anchor = dock_chamber_measurement(rgb, camera, chamber_position, heading)
        if anchor is not None:
            center, heading = anchor
            chamber_orientation = Rotation.from_euler("z", heading)
            chamber_position = center + chamber_orientation.apply([.009, 0., -.005])
        # The right hand has more lateral travel when the base is beside
        # that wall instead of staying at the center of the cavity.
        lateral = -.170
        if name == "right":
            lateral = -.063 + .035 * retry
            if sponge_is_recessed():
                lateral += .025
        elif name == "left":
            lateral -= .043 * min(retry, 1)
            if retry == 2:
                lateral -= .025
            if retry and sponge_is_recessed():
                lateral -= .035
        elif name == "back":
            # The opposite lane keeps the arm away from the side tray.
            lateral = -.435 if retry else -.025
        return align_with_reacquisition(lateral=lateral)

    def settle_wrist_height(tolerance, limit, *, moving_extension=0):
        previous = float("inf")
        for tick in range(limit + moving_extension):
            error = abs(measured_wrist()[2] - action[0, 9])
            if error <= tolerance:
                return True
            if moving_extension and tick % 15 == 0:
                if tick >= limit and previous - error < .001:
                    break
                previous = error
            if not step() or not stay_loaded():
                break
        return False

    def sponge_wall_clearance(normal, extent, wrist=None):
        if wrist is None:
            wrist = measured_wrist()
        orientation = Rotation.from_quat(wrist[3:])
        center = wrist[:3] + orientation.apply(SPONGE_IN_TOOL)
        world_normal = chamber_orientation.apply(normal)
        half_width = np.abs((orientation * SPONGE_ROTATION).inv().apply(world_normal)) @ HALF_SPONGE
        return float(extent - (center - chamber_position) @ world_normal - half_width)

    def unload_wall(normal, distance, ticks):
        # Leave the wall before correcting any sideways tracking error or lifting.
        actual = measured_wrist()
        action[0, 7:14] = actual
        clear = actual[:3] - distance * chamber_orientation.apply(normal)
        return wrist(clear, Rotation.from_quat(actual[3:]), ticks, dwell=16)

    def wipe_face(name, normal, extent, bias, tool, retry):
        """Return contact confidence after a safe withdrawal, or None if interrupted."""
        nonlocal rear_support
        # Allow travel for wrist tracking lag and sponge compliance.
        overtravel = {"left": .055, "right": .070, "back": .057}.get(name, .010)
        if chamber_anchor is not None and name == "front":
            overtravel = .024 + .030 * retry
            if retry:
                # Move the second stroke up and across the front wall.
                # Repeating the first track can leave the same gap.
                bias = (bias[0], bias[1] + .045, bias[2] + .018)
        if chamber_anchor is not None and name == "left":
            overtravel = .066 + .014 * min(retry, 1)
            if retry and sponge_is_recessed():
                overtravel += .026
            if retry == 2:
                # Try a lower patch with the foam level, then sweep along the side.
                tool = LEFT_WALL_ALTERNATE_Q
                bias = (bias[0] - .045, bias[1], bias[2] - .038)
        if chamber_anchor is not None and name == "right":
            # Present more of the foam face to the wall so pressure does
            # not roll the leading edge out of the fingers.
            tool = (.42249, -.20285, .67069, .57492)
            overtravel = .064 + .008 * retry
            if retry:
                # Contact a different patch with the wrist less extended.
                bias = (bias[0] - .052, bias[1], bias[2] - .012)
        if chamber_anchor is not None and name == "floor":
            overtravel = .050 + .010 * retry
        if chamber_anchor is not None and name == "back" and retry:
            tool = BACK_WALL_RETRY_Q
            overtravel += .012
        # On a deeper left-wall retry the old fixed stroke could put the
        # descending foam inside the wall before pressure control started.
        entry_gap = .050 if chamber_anchor is not None and name == "left" and retry else 0.
        approach, target = press_targets(normal, extent, bias, tool, overtravel, approach_clearance=entry_gap)
        below_lid = name == "back" and chamber_anchor is not None
        if name == "floor":
            # Allow for forward lag while the wrist pitches down. Keep the
            # sponge clear of the raised disk support until load control starts.
            approach[:2] = target[:2] = [-.24 if chamber_anchor is not None else -.20, .10]
            if chamber_anchor is not None:
                if retry:
                    # Use a separate patch farther inside the floor and
                    # still clear of the raised disk support.
                    approach[:2] = target[:2] = [-.195, .145]
                approach[2] += .045
        if name == "back":
            # Lower the sponge in clear space before advancing under the hinge.
            approach[0] -= .065
            if below_lid:
                approach[1] = target[1] = .205 if retry else -.205
                drop = .064 + .032 * retry
                approach[2] -= drop
                target[2] -= drop
        if name == "right" and chamber_anchor is not None:
            approach[1] += .036
        if name == "left" and chamber_anchor is not None and retry:
            approach[2] -= .022
            target[2] -= .022
        # The back-wall press stays in the same lane as its approach and
        # retreat, clear of the raised support in the middle of the cavity.
        entry = approach + [-.12, 0., .012] if below_lid else approach
        high = np.r_[entry[:2], .26 if chamber_anchor is not None and name in {"back", "right", "left"} else .31]
        trace.append({"step": steps, "face": name, "sponge_target_m": target.tolist()})
        slow_descent = name == "back" or (name == "right" and chamber_anchor is not None)
        descent = 62 if slow_descent or chamber_anchor is not None else 42
        if chamber_anchor is not None:
            # Translate before changing orientation so the sponge can swing
            # clear of the robot and the rim.
            parking = np.array([.30, -.43, 1.49])
            current = Rotation.from_quat(measured_wrist()[3:])
            q = chamber_orientation * Rotation.from_quat(tool)
            if not (wrist(parking, current, 27) and wrist(parking, q, 72)):
                return None
        if not move_sponge(high, tool, 55 if chamber_anchor is not None else 44):
            return None
        if chamber_anchor is not None and not settle_wrist_height(.075, 34):
            return None
        descent_point = entry
        if below_lid:
            # Cross the front rim at clearance height on both lanes. Sliding
            # the low wrist forward can pin the forearm to the rim before
            # the sponge reaches the rear wall.
            inside_high = np.r_[approach[:2], high[2]]
            if not move_sponge(inside_high, tool, 60, dwell=15):
                return None
            descent_point = approach
        if not move_sponge(descent_point, tool, descent):
            return None
        if below_lid:
            reached_height = settle_wrist_height(.045, 90, moving_extension=45)
            if reached_height and measured_wrist()[2] - action[0, 9] > .025:
                # The elbow can remain high near the front rim. Extend into
                # the clear part of the lane and finish descending there so
                # the moving wrist cannot shear the foam off the rear wall.
                staging = approach + .35 * (target - approach)
                if not move_sponge(staging, tool, 44, dwell=18):
                    return None
                reached_height = settle_wrist_height(.030, 55, moving_extension=30)
            if not reached_height:
                escape = inside_high - [.08, 0., 0.]
                if not (unload_wall(normal, .078, 51)
                        and move_sponge(escape, tool, 58, dwell=20)
                        and move_sponge(high, tool, 57) and stay_loaded()):
                    return None
                trace.append({"step": steps, "back_withdrew_at_height_limit": True})
                return False
        elif chamber_anchor is not None:
            if not settle_wrist_height(.061, 45):
                return None
        elif slow_descent and measured_wrist()[2] - action[0, 9] > .075 and not hold(25):
            return None
        grip_before_press = grip()
        sponge_before_press = wrist_sponge_area() if chamber_anchor is not None and name in {"left", "right"} else 0.
        longitudinal = chamber_anchor is not None and name in {"front", "back"}
        guided_floor = chamber_anchor is not None and name == "floor"
        guided_front = chamber_anchor is not None and name == "front"
        unload_front = False
        unload_left = False
        left_grip_slipped = False
        rear_contact = False
        rear_hold_confirmed = False
        rear_grip_slipped = False
        right_shift_held = False
        right_visual_hold = False
        right_loaded_foam = False
        floor_loaded_long_enough = True

        def rear_grasp_at_risk():
            opening = grip_before_press - grip()
            return opening >= .085 or opening <= -.018

        if guided_floor:
            floor_normal = chamber_orientation.apply(normal)
            loaded_since = None
            previous_floor_grip = grip_before_press
            abrupt_floor_slip = False

            def floor_grasp_at_risk():
                nonlocal previous_floor_grip, abrupt_floor_slip
                current = grip()
                shift = current - grip_before_press
                abrupt_floor_slip |= abs(shift) >= .050 and abs(current - previous_floor_grip) >= .035
                previous_floor_grip = current
                return abrupt_floor_slip or shift >= .034 or shift <= -.085

            def observe_floor_load(wrist_pose, at_target):
                nonlocal loaded_since
                opening = grip_before_press - grip()
                gap = sponge_wall_clearance(normal, extent, wrist_pose)
                load = float((action[0, 7:10] - wrist_pose[:3]) @ floor_normal)
                if at_target and gap <= .025 and load >= .010 and opening >= .008:
                    loaded_since = steps if loaded_since is None else loaded_since
                    return steps - loaded_since >= 30
                loaded_since = None
                return False

            if not move_sponge(target, tool, 86, normal=floor_normal, dwell=110,
                               stop_on_slip=floor_grasp_at_risk, sample_load=observe_floor_load):
                return None
            loaded_ticks = 0 if loaded_since is None else steps - loaded_since
            floor_loaded_long_enough = loaded_ticks >= 30
            trace.append({"step": steps, "floor_loaded_ticks": loaded_ticks})
            # Friction during the tangential sweep can roll the foam into the
            # fingers. Unload vertically while it still projects beyond them.
            def edge():
                return exposed_sponge_edge(array(observation["policy"]["right_hand_camera_rgb"])[0])

            before = edge()
            sweep_grip = grip()
            slip_samples = 0

            def slipping():
                nonlocal slip_samples
                current = edge()
                if current is not None and before is not None and current - before > .020:
                    slip_samples += 1
                else:
                    slip_samples = 0
                return slip_samples >= 2 or abs(grip() - sweep_grip) >= .028

            shifted = floor_grasp_at_risk()
            press_opening = grip_before_press - grip()
            sweep_started = steps
            pressed = True
            if floor_loaded_long_enough and not shifted:
                # Continue from the settled wrist pose with a small lift to
                # reduce drag while sweeping away from the raised support.
                actual = measured_wrist()
                action[0, 7:14] = actual
                sweep = actual[:3] + chamber_orientation.apply([-.004, .028, .006])
                pressed = wrist(sweep, Rotation.from_quat(actual[3:]), 52,
                                normal=floor_normal, stop_on_slip=slipping)
            if not pressed or not stay_loaded():
                return None
            actual = measured_wrist()
            actual_sponge = actual[:3] + Rotation.from_quat(actual[3:]).apply(SPONGE_IN_TOOL)
            approach[:2] = high[:2] = chamber_orientation.inv().apply(actual_sponge - chamber_position)[:2]
            if shifted or slipping():
                if press_opening >= .053 and steps - sweep_started <= 20:
                    # The foam can bear on the front lip and give a strong
                    # press reading, then unload as soon as the sweep starts.
                    floor_loaded_long_enough = False
                trace.append({"step": steps, "floor_sweep_unloaded_on_slip": True})
                clearance, duration = (.052, 1) if shifted else (.024, 9)
                if not unload_wall(normal, clearance, duration):
                    return None
        elif name in {"left", "right", "back"}:
            wall_normal = chamber_orientation.apply(normal)
            load_sample = None
            slip_sample = rear_grasp_at_risk if below_lid else None
            foam_loaded = False
            center_gaps = []
            if chamber_anchor is not None and name == "left":
                def mask_at_jaws():
                    return held_sponge_mask(array(observation["policy"]["right_hand_camera_rgb"])[0])

                unloaded_mask = mask_at_jaws()
                load_start = None
                previous_left_grip = grip_before_press

                def left_grasp_at_risk():
                    nonlocal previous_left_grip, left_grip_slipped, unload_left
                    current = grip()
                    closing = current - grip_before_press
                    left_grip_slipped = closing >= .040 or (closing >= .020 and current - previous_left_grip >= .012)
                    previous_left_grip = current
                    if left_grip_slipped:
                        unload_left = True
                        trace.append({"step": steps, "left_wall_grip_shift_rad": closing})
                    return left_grip_slipped

                def observe_left(measured, at_target):
                    nonlocal load_start, foam_loaded, unload_left
                    # Compare the foam in its own wrist frame. Counting area
                    # alone misses sideways deformation under a wall load.
                    gap = sponge_wall_clearance(normal, extent, measured)
                    if gap > -.010 or foam_deformation(unloaded_mask, mask_at_jaws()) < .18:
                        load_start = None
                    elif load_start is None:
                        load_start = steps
                    elif steps - load_start >= 25:
                        foam_loaded = True
                    unload_left = foam_loaded and grip_before_press - grip() >= .055
                    return unload_left

                load_sample = observe_left
                slip_sample = left_grasp_at_risk
            elif chamber_anchor is not None and name == "right":
                right_load_start = None

                def observe_right(measured, at_target):
                    nonlocal right_visual_hold, right_load_start, right_loaded_foam
                    gap = sponge_wall_clearance(normal, extent, measured)
                    lag = float((action[0, 7:10] - measured[:3]) @ wall_normal)
                    opening = grip_before_press - grip()
                    # Near the front lip the head can lose sight of the foam.
                    # A stationary opening jaw and sustained wrist-image
                    # deformation corroborate the load in that view.
                    if (at_target and gap <= .046 and lag >= .018 and .0105 <= opening <= .050
                            and sponge_area_change(sponge_before_press) >= .20):
                        if right_load_start is None:
                            right_load_start = steps
                        elif steps - right_load_start >= 30 and not right_loaded_foam:
                            right_loaded_foam = True
                            trace.append({"step": steps, "right_wrist_loaded_foam_ticks": steps - right_load_start})
                    else:
                        right_load_start = None
                    if gap <= RIGHT_WALL_CONTACT_GAP:
                        images, joints = read_sensors(observation)
                        expected = measured[:3] + Rotation.from_quat(measured[3:]).apply(SPONGE_IN_TOOL)
                        center = triangulate_held_sponge(images, calibration.cameras(joints), expected)
                        if center is not None:
                            center_gaps.append((steps, float(extent - (center - chamber_position) @ wall_normal)))
                            right_visual_hold = right_foam_stopped_at_wall(
                                center_gaps, steps, grip() - grip_before_press, lag)
                            return right_visual_hold

                load_sample = observe_right
            elif below_lid:
                rear_load_start = None
                previous_gap = None
                initial_load_samples = 0
                edge_load_start = None
                deformation_load_start = None

                def rear_mask():
                    return held_sponge_mask(array(observation["policy"]["right_hand_camera_rgb"])[0])

                free_mask = rear_mask()
                free_edge = _edge_from_held_mask(free_mask)
                reference_edge = free_edge

                def observe_back(measured, at_target):
                    nonlocal rear_load_start, rear_contact, previous_gap, rear_grip_slipped, initial_load_samples
                    nonlocal edge_load_start, deformation_load_start, rear_hold_confirmed, rear_support
                    opening = grip_before_press - grip()
                    gap = sponge_wall_clearance(normal, extent, measured)
                    lag = float((action[0, 7:10] - measured[:3]) @ wall_normal)
                    settled = previous_gap is not None and abs(gap - previous_gap) <= .0025
                    previous_gap = gap
                    if rear_support is not None and gap <= .025 and lag >= .012 and opening >= .006:
                        # The sponge is beginning to load. A new support fit
                        # must not drive the chassis while the foam is pinned.
                        rear_support = None
                        action[0, 16:] = 0.
                        trace.append({"step": steps, "base_held_during_back_press": True})
                    # Under the hinge the head view can be occluded. A loaded
                    # sponge tips its free edge toward the wrist camera.
                    mask = rear_mask() if gap <= .048 and lag >= .006 else None
                    contour_edge = _edge_from_held_mask(mask)
                    edge = contour_edge if gap <= .022 else None
                    if edge is None or free_edge is None or free_edge - edge < .026:
                        edge_load_start = None
                    elif edge_load_start is None:
                        edge_load_start = steps
                    elif steps - edge_load_start >= 50 and settled:
                        # Foam can bend before continuous rear-wall contact.
                        # Wait through the initial compression before withdrawing.
                        rear_hold_confirmed = True
                        trace.append({"step": steps, "back_camera_loaded_ticks": steps - edge_load_start})
                        return True
                    # The rigid grasp model can overestimate clearance as the
                    # foam bends. Require the compressed contour to persist
                    # under a stationary wrist load and an intact grasp.
                    deformed = (.022 < gap <= .048 and settled and -.026 <= opening <= .050
                                and reference_edge is not None and contour_edge is not None
                                and reference_edge - contour_edge >= .026
                                and foam_deformation(free_mask, mask) >= .18)
                    if not deformed:
                        deformation_load_start = None
                    elif deformation_load_start is None:
                        deformation_load_start = steps
                    elif steps - deformation_load_start >= 30:
                        rear_hold_confirmed = True
                        trace.append({"step": steps, "back_deformed_foam_load_ticks": steps - deformation_load_start})
                        return True
                    # Capture the first loaded pose. Continuing to the nominal
                    # target can roll the foam past the contact that opened the jaws.
                    if not at_target and opening >= .022 and gap <= .002 and lag >= .011:
                        initial_load_samples += 1
                    else:
                        initial_load_samples = 0
                    # Tracking lag while advancing is not a wall load. Observe
                    # a stationary foam edge after reaching the commanded pose.
                    if not at_target or not settled or gap > .015 or (opening < .018 and lag < .016):
                        rear_load_start = None
                    elif rear_load_start is None:
                        rear_load_start = steps
                    elif steps - rear_load_start >= 30:
                        rear_contact = True
                    rear_grip_slipped = opening < -.050
                    return (initial_load_samples >= 2 or (rear_contact and opening >= .035)
                            or opening >= .095 or rear_grip_slipped)

                load_sample = observe_back

                def settle_rear_pressure():
                    nonlocal rear_hold_confirmed
                    if rear_hold_confirmed or rear_grasp_at_risk():
                        return True
                    actual = measured_wrist()
                    opening = grip_before_press - grip()
                    first_load = initial_load_samples >= 2
                    if opening < (.018 if first_load else .035) or sponge_wall_clearance(normal, extent, actual) > .015:
                        return True
                    # Retain the normal load and settle at the measured pose.
                    # A late, already compressed grasp needs less preload.
                    action[0, 7:14] = actual
                    action[0, 7:10] += (.016 if first_load else .005) * wall_normal
                    loaded_ticks = 0
                    added_preload = False
                    jaw_openings = []
                    for _ in range(75 if first_load else 36):
                        if not step() or not stay_loaded():
                            return False
                        opening = grip_before_press - grip()
                        gap = sponge_wall_clearance(normal, extent)
                        jaw_openings.append(opening)
                        loaded_ticks = loaded_ticks + 1 if opening >= .020 and gap <= .015 else 0
                        if first_load and not added_preload and loaded_ticks == 32 and .020 <= opening < .060:
                            action[0, 7:10] += .003 * wall_normal
                            added_preload = True
                        if loaded_ticks >= (50 if first_load else 25):
                            # An open jaw can bounce against the rear wall. Check
                            # a full contact interval before accepting this pose.
                            span = float(np.ptp(jaw_openings[-25:]))
                            if first_load and reference_edge is not None:
                                edge = _edge_from_held_mask(rear_mask())
                                if edge is not None and reference_edge - edge < .018:
                                    # The visible edge stayed extended while the
                                    # jaws moved. Try the lower track after unloading.
                                    trace.append({"step": steps, "back_preload_edge_shift": reference_edge - edge})
                                    break
                            rear_hold_confirmed = not first_load or span <= .016
                            if rear_hold_confirmed:
                                break
                            if loaded_ticks == 50:
                                trace.append({"step": steps, "back_unsteady_jaw_range_rad": span})
                        if rear_grasp_at_risk() or gap > .025:
                            break
                    trace.append({"step": steps, "back_preload_ticks": loaded_ticks,
                                  "back_held_first_load": first_load,
                                  "back_preload_jaw_opening_rad": opening})
                    return True

            press = 82 if name == "back" else 88 if slow_descent else 68
            dwell = 65
            if chamber_anchor is not None:
                dwell = {"left": 110, "right": 126, "back": 90}[name]
                if name == "right":
                    press = 122
            right_wall_extent = extent if chamber_anchor is not None and name == "right" else None
            right_closing_limit = .018 if retry and name == "right" else .029
            pressed = move_sponge(target, tool, press, normal=wall_normal, dwell=dwell,
                                  right_wall_extent=right_wall_extent, right_closing_limit=right_closing_limit,
                                  sample_load=load_sample, stop_on_slip=slip_sample)
            if (name == "right" and chamber_anchor is not None and not retry and pressed is None
                    and .025 < grip() - grip_before_press < .031 and sponge_wall_clearance(normal, extent) <= .024):
                # Stop tangential motion when the foam moves in the jaws.
                # Keep a bounded normal load to finish the press before retreat.
                actual = measured_wrist()
                action[0, 7:14] = actual
                action[0, 7:10] += .017 * wall_normal
                loaded_ticks = 0
                for _ in range(45):
                    if not step() or not stay_loaded():
                        return None
                    measured = measured_wrist()
                    shift = grip() - grip_before_press
                    gap = sponge_wall_clearance(normal, extent, measured)
                    if abs(shift) > .055 or gap > .035:
                        break
                    lag = float((action[0, 7:10] - measured[:3]) @ wall_normal)
                    loaded_ticks = loaded_ticks + 1 if .012 <= shift and lag >= .007 and gap <= .024 else 0
                    if loaded_ticks >= 30:
                        right_shift_held = True
                        pressed = True
                        break
                trace.append({"step": steps, "right_shift_hold_ticks": loaded_ticks})
            if pressed and chamber_anchor is not None and name == "left" and not foam_loaded and not unload_left:
                gap = sponge_wall_clearance(normal, extent)
                if -.015 < gap < .030 and abs(grip_before_press - grip()) < .090:
                    # A shallow press can still be creeping toward the wall
                    # with the foam turning in the jaws. Keep the same force
                    # limit and give it one more contact interval to settle.
                    def finish_left(measured, at_target):
                        return (observe_left(measured, at_target) or foam_loaded
                                or abs(grip_before_press - grip()) >= .090)

                    pressed = move_sponge(target, tool, 1, normal=wall_normal, dwell=65,
                                          sample_load=finish_left, stop_on_slip=slip_sample)
            if below_lid and pressed and not settle_rear_pressure():
                return None
            if pressed and chamber_anchor is not None and name == "left" and retry == 2 and not unload_left:
                sweep = target + [.068, 0., 0.]
                pressed = move_sponge(sweep, tool, 70, normal=wall_normal, dwell=38, stop_on_slip=slip_sample)
                approach[0] = high[0] = sweep[0]
        elif guided_front:
            wall_normal = chamber_orientation.apply(normal)
            if not move_sponge(target, tool, 42):
                return None
            loaded_ticks = 0
            for _ in range(70):
                actual = measured_wrist()
                lag = float((action[0, 7:10] - actual[:3]) @ wall_normal)
                gap = sponge_wall_clearance(normal, extent, actual)
                jaw_change = grip() - grip_before_press
                loaded_ticks = loaded_ticks + 1 if gap <= .025 and lag >= .015 else 0
                # Once the wall has resisted the sponge for a full contact
                # interval, continued pressure can roll it out of the jaws.
                if loaded_ticks >= 32 or jaw_change > .030:
                    unload_front = True
                    break
                if not step():
                    return None
            front_contact = loaded_ticks >= 25 or (jaw_change <= .030 and (lag >= .004 or abs(jaw_change) >= .004))
            trace.append({"step": steps, "front_wall_loaded_ticks": loaded_ticks,
                          "front_wall_wrist_deflection_m": lag, "front_wall_grip_change_rad": jaw_change})
            pressed = True
        else:
            pressed = move_sponge(target, tool, 42) and hold(70 if longitudinal else 45)
        if pressed is False or not stay_loaded():
            return None
        clearance = sponge_wall_clearance(normal, extent) if chamber_anchor is not None else 0.
        back_grip_shift = 0.
        if below_lid:
            back_grip_shift = abs(grip() - grip_before_press)
        if (below_lid and not rear_hold_confirmed and not rear_grip_slipped and not rear_grasp_at_risk()
                and (clearance > .015 or not rear_contact)):
            # Back off before rotating the sponge. The lower track presents
            # its broad face more directly to the wall beneath the hinge.
            _, lower = press_targets(normal, extent, bias, BACK_WALL_LOWER_Q, overtravel + .012)
            lower[1:] = target[1:]
            if not retry:
                lower[2] -= .030
            unloaded = lower - .115 * np.asarray(normal)
            rear_load_start = None
            previous_gap = None
            free_edge = None
            edge_load_start = None
            deformation_load_start = None
            if not (move_sponge(approach, tool, 48)
                    and move_sponge(unloaded, BACK_WALL_LOWER_Q, 64, dwell=16)):
                return None
            free_mask = rear_mask()
            reference_edge = _edge_from_held_mask(free_mask)
            if not (move_sponge(lower, BACK_WALL_LOWER_Q, 76, normal=wall_normal, dwell=88,
                                    sample_load=load_sample, stop_on_slip=rear_grasp_at_risk)
                    and settle_rear_pressure()
                    and stay_loaded()):
                return None
            tool = BACK_WALL_LOWER_Q
            lower_clearance = sponge_wall_clearance(normal, extent)
            back_grip_shift = max(back_grip_shift, abs(grip() - grip_before_press))
            trace.append({"step": steps, "back_lower_clearance_m": lower_clearance})
            clearance = min(clearance, lower_clearance)
        if chamber_anchor is not None:
            trace.append({"step": steps, "face_clearance_m": clearance, "measured_face": name})
        if pressed is not None and chamber_anchor is not None and abs(measured_wrist()[2] - action[0, 9]) > .078:
            return None
        reached_face = not (longitudinal or guided_floor) or clearance <= .031
        if guided_floor:
            reached_face = floor_loaded_long_enough
        if guided_front:
            reached_face = reached_face and front_contact
        if chamber_anchor is not None and name == "left":
            opening = grip_before_press - grip()
            area_change = sponge_area_change(sponge_before_press)
            # A turned sponge can appear to overlap the wall in the rigid
            # model. Confirm loading from jaw opening or foam movement.
            reached_face = clearance <= -.015 and (opening >= .007 or foam_loaded)
            trace.append({"step": steps, "left_wall_grip_opening_rad": opening,
                          "left_wall_sponge_area_change": area_change,
                          "left_wall_sustained_foam_deformation": foam_loaded,
                          "left_wall_contact_confirmed": reached_face})
        if chamber_anchor is not None and name == "right":
            wall_normal = chamber_orientation.apply(normal)
            deflection = float((action[0, 7:10] - measured_wrist()[:3]) @ wall_normal)
            grip_opening = grip_before_press - grip()
            area_change = sponge_area_change(sponge_before_press)
            # A grip-shift exit can happen before the press has settled.
            # Retry after the horizontal withdrawal in that case.
            # With visible deformation and signed jaw opening, the foam
            # can be loaded a few millimetres past the rigid clearance limit.
            gap_limit = .040 if grip_opening >= .020 and area_change >= .08 else RIGHT_WALL_CONTACT_GAP
            reached_face = right_visual_hold or right_shift_held or pressed is not None and (
                right_loaded_foam or clearance <= -.004
                or (clearance <= gap_limit and deflection >= RIGHT_WALL_MIN_DEFLECTION
                    and not weak_right_wall_feedback(clearance, grip_opening))
            )
            recent = [distance for tick, distance in center_gaps if steps - tick <= 45]
            visible_gap = float(np.median(recent)) if len(recent) >= 3 else None
            # The view can expose only one edge of the sponge. A small
            # disagreement with its visible centroid needs jaw corroboration.
            if visible_gap is None and abs(grip_opening) < .012 and area_change < .020 and not right_shift_held:
                # A blocked wrist can deflect even with the foam clear of the
                # wall. Retry if neither camera nor jaw motion confirms load.
                reached_face = False
            if visible_gap is not None and (visible_gap > .105
                    or visible_gap > .085 and grip_opening < .012 and not (right_shift_held and visible_gap <= .095)):
                reached_face = False
            trace.append({"step": steps, "right_wall_wrist_deflection_m": deflection,
                          "right_wall_grip_opening_rad": grip_opening,
                          "right_wall_visual_center_gap_m": visible_gap,
                          "right_wall_stable_foam": right_visual_hold,
                          "right_wall_final_area_change": area_change,
                          "right_wall_contact_confirmed": reached_face})
        if below_lid:
            opening = grip_before_press - grip()
            # A deflected wrist can stall short of the wall. An opening
            # jaw adds evidence that the foam is still under rear load.
            reached_face = rear_hold_confirmed or (clearance <= .015 and rear_contact and .014 <= opening <= .110)
            trace.append({"step": steps, "back_wall_grip_shift_rad": back_grip_shift,
                          "back_wall_grip_opening_rad": opening,
                          "back_wall_sustained_load": rear_contact,
                          "back_wall_contact_confirmed": reached_face})
        if reached_face and completed_faces is not None:
            completed_faces.add(name)
        if unload_front and not unload_wall(normal, .045, 40):
            return None
        if unload_left:
            if left_grip_slipped:
                if not unload_wall(normal, .032, 1) or not unload_wall(normal, .034, 29):
                    return None
            elif not unload_wall(normal, .050, 40):
                return None
        if chamber_anchor is not None and name == "right":
            if pressed is None and retry and grip_opening < -.018:
                if not unload_wall(normal, .034, 1) or not unload_wall(normal, .037, 31):
                    return None
            elif pressed is None and grip_opening <= -.031:
                # A rapidly closing grip can lose the foam in the first
                # few ticks of a slow retreat. Cancel the load immediately.
                if not unload_wall(normal, .022, 1) or not unload_wall(normal, .036, 32):
                    return None
            elif right_visual_hold or (pressed is None and grip_opening <= -.028):
                # The foam is already loaded and sliding in the fingers.
                # Clear the wall before the wrist starts to lift.
                if not unload_wall(normal, .022, 10) or not unload_wall(normal, .036, 32):
                    return None
            elif not unload_wall(normal, .058, 42 if pressed is None else 58):
                return None
        if below_lid:
            rear_support = None
            action[0, 16:] = 0.
            # A closing jaw can lose the sponge in a few ticks. Unload the
            # wall before the slower clearance path when the grasp shifts.
            if rear_grasp_at_risk():
                trace.append({"step": steps, "back_wall_unload_grip_rad": grip()})
                if not unload_wall(normal, .030, 1) or not unload_wall(normal, .042, 28):
                    return None
            elif not unload_wall(normal, .078, 51):
                return None
        retreat = 45 if name == "back" else 27
        if not move_sponge(approach, tool, retreat):
            return None
        if below_lid:
            # Reverse the entry path after unloading the sponge.
            if not (move_sponge(inside_high, tool, 75, dwell=15)
                    and settle_wrist_height(.060, 40)
                    and move_sponge(high, tool, 57)):
                return None
        elif not move_sponge(high, tool, 38):
            return None
        return reached_face

    refresh_grasp = False

    def wipe_contacts():
        nonlocal rear_support, refresh_grasp
        # Clean the low front while the sponge still has its pickup alignment.
        for name, normal, extent, bias, tool in PRESSES:
            if completed_faces is not None and name in completed_faces:
                continue
            attempts = 1 if chamber_anchor is None else {"left": 3}.get(name, 2)
            for retry in range(attempts):
                optional_rear_retry = name == "back" and retry and contact is False and not require_contact_confirmation
                if chamber_anchor is not None and not recenter_before_press(name, retry):
                    if optional_rear_retry and not finished and stay_loaded():
                        unconfirmed_faces.append(name)
                        return True
                    return False
                if name == "back" and chamber_anchor is not None and completed_faces is not None and grip() >= 1.39:
                    # A nearly closed grasp can still hold the sponge in free
                    # space but can lose it under the rear wall's load.
                    refresh_grasp = True
                    trace.append({"step": steps, "weak_grasp_before_back_rad": grip()})
                    return False
                if name == "back" and not move_closer_for_back_wall():
                    if optional_rear_retry and not finished and stay_loaded():
                        action[0, 16:] = 0.
                        unconfirmed_faces.append(name)
                        return True
                    return False
                if name == "back" and chamber_anchor is not None:
                    rear_support = find_support(*measure(), chamber_position[:2])
                try:
                    contact = wipe_face(name, normal, extent, bias, tool, retry)
                finally:
                    rear_support = None
                    action[0, 16:] = 0.
                if contact:
                    break
                if finished or not stay_loaded():
                    return False
                trace.append({"step": steps, "contact_retry": name})
            else:
                if contact is None:
                    return False
                # Keep working after an ambiguous contact if the wrist
                # withdrew safely and the gripper still holds the sponge.
                unconfirmed_faces.append(name)
        return True

    def drive(target, heading_offset=0., distance_tolerance=.026):
        for _ in range(80):
            error = pose[:2, :2].T @ (target - pose[:2, 2])
            yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
            target_yaw = chamber_orientation.as_euler("xyz")[2] + heading_offset
            if np.linalg.norm(error) <= distance_tolerance and abs(target_yaw - yaw) < .05:
                action[0, 16:] = 0.
                return hold(24, track=True)
            action[0, 16:] = [*np.clip(1.6 * error, -.20, .20), np.clip(1.8 * (target_yaw - yaw), -.28, .28)]
            if not hold(10, track=True) or not stay_loaded():
                return False
        return False

    def refresh_chamber_frame():
        nonlocal pose, odometry, chamber_position, chamber_orientation
        shift = pose[:2, :2].T @ (chamber_position[:2] - pose[:2, 2])
        yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
        chamber_position[:2] = shift
        chamber_orientation = Rotation.from_euler("z", -yaw) * chamber_orientation
        pose = np.eye(3)
        odometry = PlanarOdometry()

    def align_wipe_stance(*, lateral=-.170):
        nonlocal chamber_position, chamber_orientation
        heading = chamber_orientation.as_euler("xyz")[2]
        if (chamber_anchor is None and chamber_position[0] <= .652
                and abs(chamber_position[1] + .17) <= .095 and abs(heading) <= .12):
            return True
        heading_offset = -.065
        missing = 0
        docking_odometry = None
        if chamber_anchor is not None:
            docking_odometry = PlanarOdometry()
            docking_odometry.update(*measure())
        observed_chamber = False
        for sample in range(64 if docking_odometry is not None else 52):
            yaw_error = heading + heading_offset
            desired = Rotation.from_euler("z", yaw_error).apply([.638, lateral, 0.])[:2]
            error = chamber_position[:2] - desired
            tolerance = .018 if chamber_anchor is not None else .034
            stalled_near_stance = (docking_odometry is not None and observed_chamber and sample >= 16
                                   and np.linalg.norm(error) < .034 and abs(yaw_error) < .130)
            ready = np.linalg.norm(error) < tolerance and abs(yaw_error) < .080
            if missing == 0 and (ready or stalled_near_stance):
                action[0, 16:] = 0.
                if not hold(18):
                    return False
                if docking_odometry is not None:
                    final = dock_chamber_measurement(*measure(), chamber_position, heading)
                    if final is None:
                        missing += 1
                        continue
                    observed_chamber = True
                    center, measured_heading = final
                    measured_position = center + Rotation.from_euler("z", measured_heading).apply([.009, 0., -.005])
                    stable = (np.linalg.norm(measured_position[:2] - chamber_position[:2]) <= .025
                              and abs(measured_heading - heading) <= .035)
                    heading = measured_heading
                    chamber_orientation = Rotation.from_euler("z", heading)
                    chamber_position = measured_position
                    error = chamber_position[:2] - Rotation.from_euler(
                        "z", heading + heading_offset
                    ).apply([.638, lateral, 0.])[:2]
                    heading_limit = .130 if stalled_near_stance and stable else .095
                    if np.linalg.norm(error) > .034 or abs(heading + heading_offset) > heading_limit:
                        continue
                trace.append({"step": steps, "aligned_chamber_position_m": chamber_position.tolist(),
                              "aligned_chamber_yaw_rad": heading})
                return True
            speed = np.clip(1.7 * error, [-.125, -.16], [.125, .16])
            if chamber_anchor is not None and abs(error[1]) > .34:
                speed[0] = min(speed[0], 0.)
            if abs(yaw_error) > .22:
                speed[:] = 0.
            yaw_rate = np.clip(1.65 * yaw_error, -.23, .23)
            action[0, 16:] = [*speed, yaw_rate]
            if not hold(10) or not stay_loaded():
                return False
            rgb, camera = measure()
            delta = None if docking_odometry is None else docking_odometry.update(rgb, camera)
            if delta is not None and np.linalg.norm(delta[:2, 2]) <= .07:
                heading -= float(np.arctan2(delta[1, 0], delta[0, 0]))
                chamber_position[:2] = delta[:2, :2].T @ (chamber_position[:2] - delta[:2, 2])
            else:
                heading -= .20 * yaw_rate
                predict = Rotation.from_euler("z", -.20 * yaw_rate)
                chamber_position[:2] = predict.apply(np.r_[chamber_position[:2] - .20 * speed, 0.])[:2]
            if docking_odometry is not None:
                anchor = dock_chamber_measurement(
                    rgb, camera, chamber_position, heading, reacquire=not observed_chamber
                )
            else:
                anchor = open_chamber_anchor(rgb, camera, max_rim_slope=.70, max_lateral=.46)
                if anchor is None or np.linalg.norm(anchor[0][:2] - chamber_position[:2]) >= .14:
                    anchor = find_partial_rim(rgb, camera, chamber_position[:2])
                if anchor is not None and np.linalg.norm(anchor[0][:2] - chamber_position[:2]) >= .17:
                    anchor = None
            if anchor is None:
                missing += 1
                if missing in (4, 9):
                    trace.append({"step": steps, "chamber_tracking_gap": missing,
                                  "predicted_chamber_m": chamber_position.tolist(), "predicted_yaw_rad": heading})
                if missing >= (13 if chamber_anchor is not None else 7):
                    break
                continue
            missing = 0
            observed_chamber = True
            center, heading = anchor
            chamber_orientation = Rotation.from_euler("z", heading)
            chamber_position = center + chamber_orientation.apply([.009, 0., -.005])
        action[0, 16:] = 0.
        return False

    def align_with_reacquisition(*, lateral=-.170):
        nonlocal chamber_position, chamber_orientation
        if align_wipe_stance(lateral=lateral):
            return True
        if finished or not stay_loaded():
            return False
        # Open up the head-camera view before trying to redock with the sponge.
        action[0, 16:] = [-.10, 0., 0.]
        backed = hold(48)
        action[0, 16:] = 0.
        if not backed or not hold(15) or not stay_loaded():
            return False
        prior = chamber_position + [.096, 0., 0.]
        observed = dock_chamber_measurement(*measure(), prior, chamber_orientation.as_euler("xyz")[2])
        if observed is None:
            return False
        center, heading = observed
        chamber_orientation = Rotation.from_euler("z", heading)
        chamber_position = center + chamber_orientation.apply([.009, 0., -.005])
        trace.append({"step": steps, "chamber_redock_m": chamber_position.tolist()})
        return align_wipe_stance(lateral=lateral)

    def move_closer_for_back_wall():
        nonlocal chamber_position, chamber_orientation
        if chamber_anchor is not None:
            heading = chamber_orientation.as_euler("xyz")[2]
            velocity = np.zeros(3)
            for sample in range(20):
                forward = Rotation.from_euler("z", heading).apply([1., 0., 0.])
                distance = float(chamber_position[:2] @ forward[:2]) - .485
                if distance <= .025:
                    break
                speed = min(.105, 1.8 * distance) * forward[:2]
                yaw_rate = float(np.clip(1.5 * heading, -.13, .13))
                target_velocity = np.r_[speed, yaw_rate]
                travel = np.zeros(3)
                # Ease into the short drive while holding the sponge. The
                # camera still updates the target every ten control steps.
                for _ in range(10):
                    velocity += np.clip(target_velocity - velocity, -.005, .005)
                    action[0, 16:] = velocity
                    if not step():
                        return False
                    travel += .02 * velocity
                turn = Rotation.from_euler("z", -travel[2])
                chamber_position = turn.apply(chamber_position - np.r_[travel[:2], 0.])
                heading -= travel[2]
                anchor = find_wipe_chamber(*measure(), (chamber_position, heading))
                if anchor is not None and np.linalg.norm(anchor[0][:2] - chamber_position[:2]) <= .075:
                    center, heading = anchor
                    rotation = Rotation.from_euler("z", heading)
                    chamber_position = center + rotation.apply([.009, 0., -.005])
            action[0, 16:] = 0.
            chamber_orientation = Rotation.from_euler("z", heading)
            trace.append({"step": steps, "back_wall_approach_m": chamber_position.tolist(), "samples": sample + 1})
            return .44 <= chamber_position[0] <= .545 and hold(16)

        odometry.update(*measure())
        forward = chamber_orientation.apply([1., 0., 0.])[:2]
        distance = np.clip(chamber_position[:2] @ forward - .535, .095, .125)
        if not drive(distance * forward, distance_tolerance=.032):
            trace.append({"step": steps, "back_wall_alignment_failed": True,
                          "position_m": pose[:2, 2].tolist()})
            return False
        refresh_chamber_frame()
        trace.append({"step": steps, "back_wall_approach_m": chamber_position.tolist()})
        return True

    def dock_for_sponge_return(spot, heading):
        odometry = PlanarOdometry()
        odometry.update(*measure())

        def track_base_motion(ticks):
            nonlocal spot, heading
            if not (hold(ticks) and stay_loaded()):
                return False
            delta = odometry.update(*measure())
            if delta is not None and np.linalg.norm(delta[:2, 2]) <= .095:
                turn = delta[:2, :2].T
                displacement = delta[:2, 2]
                heading += float(np.arctan2(turn[1, 0], turn[0, 0]))
            else:
                displacement = .02 * ticks * action[0, 16:18]
                yaw = -.02 * ticks * float(action[0, 18])
                turn = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
                heading += yaw
            spot[:2] = turn @ (spot[:2] - displacement)
            return True

        # Clear the near corner before driving sideways past the chamber.
        action[0, 16:] = [-.16, 0., 0.]
        for _ in range(5):
            if not track_base_motion(18):
                return None
        stand_off = .61
        patch_offset = np.zeros(2)
        adjustments = 0
        missed_table = 0

        def landing_spot(table_xy, level):
            table_offset = np.array([-.27, -.36]) + patch_offset
            return np.r_[table_xy, TABLE_HEIGHT] + level.apply(np.r_[table_offset, 0.])

        def associate_table(table_xy, yaw, limit):
            nonlocal spot, heading
            observed_spot = landing_spot(table_xy, Rotation.from_euler("z", yaw))
            if abs(yaw) > .48 or np.linalg.norm(observed_spot[:2] - spot[:2]) > limit:
                return False
            spot, heading = observed_spot, yaw
            return True

        for sample in range(82):
            rgb, camera = measure()
            table = _table(rgb, camera, TABLE_HEIGHT)
            measured = False
            if table is not None and table.score >= .32:
                xy, yaw = np.asarray(table.base_xyz_m[:2]), front_heading(table.yaw_rad)
                measured = associate_table(xy, yaw, .32)
                if not measured and missed_table >= 3 and table.score >= .50 and abs(yaw) <= .25:
                    # After a regrasp, a partial rim can put the return spot on
                    # the wrong side of the table. Confirm the tabletop at rest.
                    action[0, 16:] = 0.
                    if not hold(18) or not stay_loaded():
                        return None
                    rgb, camera = measure()
                    confirmed = _table(rgb, camera, TABLE_HEIGHT)
                    if confirmed is not None and confirmed.score >= .48:
                        confirmed_yaw = front_heading(confirmed.yaw_rad)
                        level = Rotation.from_euler("z", confirmed_yaw)
                        site = landing_spot(confirmed.base_xyz_m[:2], level)
                        if (np.linalg.norm(confirmed.base_xyz_m[:2] - xy) < .065
                                and abs(confirmed_yaw - yaw) < .10
                                and find_sponge_return_spot(rgb, camera, site[:2], level) is not None):
                            measured = associate_table(confirmed.base_xyz_m[:2], confirmed_yaw, 1.05)
                            if measured:
                                trace.append({"step": steps, "return_table_reacquired_m": site[:2].tolist()})
            missed_table = 0 if measured else missed_table + 1
            if not measured:
                # The rest of the table can be clipped while the cavity is
                # still centered. Use its visible rim and support to keep
                # moving toward the drop area until the tabletop opens up.
                rim = open_chamber_anchor(rgb, camera, max_rim_slope=.75, max_lateral=.53)
                if rim is not None:
                    support = find_support(rgb, camera, rim[0][:2])
                    if support is not None and np.linalg.norm(support - rim[0][:2]) <= .11:
                        # A clipped rim can yield a plausible center and an
                        # incorrect yaw. Keep the tracked yaw in that case.
                        yaw = rim[1] if abs(rim[1] - heading) <= .16 else heading
                        measured = associate_table(table_center_from_chamber(support, yaw), yaw, .46)
            level = Rotation.from_euler("z", heading)
            desired = level.apply([stand_off, -.27, 0.])
            error = spot[:2] - desired[:2]
            if sample % 10 == 0:
                trace.append({"step": steps, "return_dock_error_m": error.tolist(),
                              "return_dock_heading_rad": heading, "return_table_measured": measured})
            if measured and np.linalg.norm(error) < .040 and abs(heading) < .095:
                action[0, 16:] = 0.
                if not hold(18):
                    return None
                odometry.update(*measure())
                landing = find_sponge_return_spot(*measure(), spot[:2], level)
                if landing is not None:
                    change = landing - spot[:2]
                    nominal_reach = level.apply([.61, -.27, 0.])[:2]
                    if np.linalg.norm(landing - nominal_reach) <= .055:
                        correction = change + level.apply(np.r_[patch_offset, 0.])[:2]
                        trace.append({"step": steps, "sponge_return_adjustment_xy_m": correction.tolist()})
                        return landing, level
                    if adjustments >= 2:
                        break
                    # Preserve the clear patch in table coordinates and
                    # re-dock until it lies under the calibrated wrist path.
                    patch_offset += level.inv().apply(np.r_[change, 0.])[:2]
                    spot[:2] = landing
                    stand_off = .61
                    adjustments += 1
                    trace.append({"step": steps, "return_patch_redock_xy_m": change.tolist()})
                else:
                    if stand_off >= .69:
                        break
                    # Back away and look again if the usable tabletop is clipped.
                    stand_off += .04
                error = spot[:2] - level.apply([stand_off, -.27, 0.])[:2]
            elif not measured and np.linalg.norm(error) < .045 and stand_off < .69:
                # Move back to expose the table edges if the last estimate
                # brings us to a viewpoint where the table cannot be seen.
                stand_off += .04
                error = spot[:2] - level.apply([stand_off, -.27, 0.])[:2]
            speed = np.clip(1.55 * error, [-.12, -.19], [.12, .19])
            if abs(error[1]) > .19:
                speed[0] = min(speed[0], 0.)
            yaw_rate = float(np.clip(1.55 * heading, -.17, .17))
            action[0, 16:] = [*speed, yaw_rate]
            if not track_base_motion(10):
                break
        action[0, 16:] = 0.
        return None

    def return_to_table():
        nonlocal sponge_required
        # A clear spot between the two trays, measured from the front rim.
        tabletop_spot = chamber_position + chamber_orientation.apply([-.04, -.89, 0.])
        if chamber_anchor is not None:
            if not clear_wrist():
                return False
            docked = dock_for_sponge_return(tabletop_spot, chamber_orientation.as_euler("xyz")[2])
            if docked is None:
                return False
            xy, level = docked
            table_visible = True
        else:
            desired = chamber_orientation.apply([.61, -.27, 0.])[:2]
            behind = chamber_orientation.apply([-.15, 0., 0.])[:2]
            pose_before = pose.copy()
            odometry.update(*measure())
            if not (drive(pose_before[:2, 2] + behind) and drive(tabletop_spot[:2] - desired + behind)
                    and drive(tabletop_spot[:2] - desired)):
                return False
            yaw = np.arctan2(pose[1, 0], pose[0, 0])
            table_yaw = chamber_orientation.as_euler("xyz")[2] - yaw
            level = Rotation.from_euler("z", table_yaw)
            xy = pose[:2, :2].T @ (tabletop_spot[:2] - pose[:2, 2])
            table = _table(*measure(), TABLE_HEIGHT)
            table_visible = table is not None
            if table_visible:
                visible_spot = np.asarray(table.base_xyz_m) + level.apply([-.27, -.36, 0.])
                if np.linalg.norm(visible_spot[:2] - xy) <= .18:
                    xy = visible_spot[:2]
        recorded_tool = Rotation.from_quat(RETURN_Q)
        tool = level * recorded_tool
        height = TABLE_HEIGHT + .055
        if chamber_anchor is not None:
            # Set the broad face on the table before opening the fingers.
            # Keep the recorded in-plane orientation and level the face.
            long_axis = (recorded_tool * SPONGE_ROTATION).apply([1., 0., 0.])
            yaw = np.arctan2(long_axis[1], long_axis[0])
            flat_sponge = Rotation.from_euler("z", yaw) * Rotation.from_euler("x", np.pi)
            tool = level * flat_sponge * SPONGE_ROTATION.inv()
            height = TABLE_HEIGHT + .016
        trace.append({"step": steps, "return_xy_m": xy.tolist(), "table_visible": table_visible})
        seat = np.r_[xy, height] - tool.apply(SPONGE_IN_TOOL)
        if not wrist(seat + [0., 0., .18], tool, 65):
            return False
        if chamber_anchor is None:
            if not (wrist(seat, tool, 74) and hold(45)):
                return False
        elif not (wrist(seat + [0., 0., .025], tool, 62)
                  and wrist(seat, tool, 35, normal=np.array([0., 0., -1.]), dwell=40)
                  and settle_wrist_height(.046, 25) and stay_loaded()):
            return False
        action[0, 15] = 1.
        sponge_required = False
        if not (hold(35) and wrist(seat + [-.10, 0., .19], tool, 63) and hold(66)):
            return False
        if chamber_anchor is None:
            return True

        forward = level.apply([1., 0., 0.])

        def settled_sponge_at(position):
            previous = None
            for _ in range(4):
                observed = find_table_sponge(*measure(), position, forward[:2], search_radius=.15, partial=True)
                center = None if observed is None else observed[0]
                if (center is not None and previous is not None and grip() <= .18
                        and np.linalg.norm(center[:2] - previous[:2]) <= .024):
                    return center
                previous = center
                if not hold(14):
                    return None
            return None

        center = settled_sponge_at(xy)
        if center is None:
            return False

        # Sweep above a flat sponge and below the top of one left on edge.
        # The fingers gently tip an upright sponge into the clear table patch.
        tip = np.r_[center[:2], TABLE_HEIGHT + .064]
        jaw_offset = tool.apply(SPONGE_IN_TOOL)
        before = tip - .092 * forward - jaw_offset
        after = tip + .049 * forward - jaw_offset
        if not wrist(before + [0., 0., .105], tool, 56):
            return False
        action[0, 15] = -1.
        if not (hold(22) and wrist(before, tool, 60)
                and wrist(after, tool, 77, normal=forward, dwell=26)
                and wrist(after + [0., 0., .13], tool, 49)):
            return False
        action[0, 15] = 1.
        if not (wrist(seat + [-.13, 0., .19], tool, 58) and hold(42)):
            return False
        final = settled_sponge_at(center[:2] + .030 * forward[:2])
        trace.append({"step": steps, "returned_sponge_m": None if final is None else final.tolist()})
        return final is not None

    reason = "missing_held_sponge"
    if hold(16) and stay_loaded():
        sponge_required = chamber_anchor is not None
        carry_orientation = Rotation.from_quat(measured_wrist()[3:])
        reason = "chamber_not_visible"
        anchor = chamber_anchor if chamber_anchor is not None else open_chamber_anchor(*measure())
        if chamber_anchor is not None:
            rgb, camera = measure()
            center, heading = chamber_anchor
            rim = open_chamber_anchor(rgb, camera, max_rim_slope=.78, max_lateral=.66)
            if rim is not None and (np.linalg.norm(rim[0][:2] - center[:2]) > .17 or abs(rim[1] - heading) > .20):
                # A transported sponge can arrive with a circle fit seeded
                # on the side tray. Confirm the rim and raised lid together.
                observed = dock_chamber_measurement(rgb, camera, *rim, reacquire=True)
                if observed is not None:
                    anchor = observed
                    trace.append({"step": steps, "chamber_reacquired_before_wipe_m": observed[0].tolist(),
                                  "chamber_reacquired_yaw_rad": observed[1]})
        if anchor is not None:
            chamber_position, chamber_yaw = anchor
            chamber_orientation = Rotation.from_euler("z", chamber_yaw)
            chamber_position += chamber_orientation.apply([.009, 0., -.005])
            trace.append({"step": steps, "chamber_position_m": chamber_position.tolist(), "chamber_yaw": chamber_yaw})
            reason = "wipe_alignment_failed"
            ready_to_return = completed_faces is not None and all(name in completed_faces for name, *_ in PRESSES)
            if not ready_to_return and (align_with_reacquisition() if chamber_anchor is not None else align_wipe_stance()):
                reason = "wipe_interrupted"
                ready_to_return = wipe_contacts()
                # Each uncertain face already received a local retry. In the
                # full service use the cleared wrist pose to return the sponge
                # before more chamber crossings can dislodge it.
                if (ready_to_return and unconfirmed_faces and completed_faces is not None
                        and require_contact_confirmation):
                    trace.append({"step": steps, "revisit_faces": list(unconfirmed_faces)})
                    unconfirmed_faces.clear()
                    ready_to_return = wipe_contacts()
                if unconfirmed_faces and require_contact_confirmation:
                    reason = "wipe_contacts_unconfirmed"
                    ready_to_return = False
                elif ready_to_return and unconfirmed_faces:
                    trace.append({"step": steps, "return_after_unconfirmed_faces": list(unconfirmed_faces)})
            if ready_to_return or refresh_grasp:
                reason = "return_interrupted"
                if return_to_table():
                    reason = "sponge_regrasp_requested" if refresh_grasp else "sponge_released"

    if grip_lost:
        reason = "sponge_lost_during_wipe"

    action[0, 16:] = 0.
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    (path / "wipe.json").write_text(json.dumps({"reason": reason, "steps": steps,
                                              "unconfirmed_faces": unconfirmed_faces, "trace": trace}, indent=2) + "\n")
    print(f"Wipe: {reason} at tick {steps}", flush=True)
    confirmed = not require_contact_confirmation or not unconfirmed_faces
    return reason == "sponge_released" and confirmed, finished
