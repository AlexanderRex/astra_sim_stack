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
from astra.perception.chamber_localization import DISK_Z, RIM_Z, open_chamber_anchor
from astra.perception.workcell_geometry import TABLE_HEIGHT, TABLE_TO_CHAMBER, find_support, front_heading


HALF_SPONGE = np.array([.05, .025, .015])
SPONGE_IN_TOOL = np.array([-.2753, -.0008, .0129])
SPONGE_ROTATION = Rotation.from_quat([.3278, .0087, -.9446, .0158])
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


def sponge_color(rgb):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    return (green - red > 18) & (blue - red > 12) & (green > 85) & (blue - green < 9)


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


def dock_chamber_measurement(rgb, camera, center, heading, *, reacquire=False):
    """Locate the circular support that belongs to the visible raised lid."""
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
    return corroborated(find_partial_rim(rgb, camera, center[:2]), needs_support=False)


def press_targets(normal, plane_offset, bias, orientation, overtravel=.010):
    """Return an interior approach and a slightly overtravelled press."""
    normal = np.asarray(normal)
    tool = Rotation.from_quat(orientation)
    sponge = tool * SPONGE_ROTATION
    half_width = np.abs(sponge.inv().apply(normal)) @ HALF_SPONGE
    contact = np.asarray(bias) + (plane_offset - half_width + overtravel) * normal
    return contact - .09 * normal, contact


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

    def weak_right_wall_feedback(clearance, grip_change, area_change):
        # Wrist lag can come from arm reach. A large gap with little
        # reaction at the jaws or sponge needs a more sustained press.
        return clearance > .026 and abs(grip_change) < .012 and area_change < .05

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
        if sponge_required and action[0, 15] < 0. and grip() >= 1.67:
            grip_lost = True
        return not finished and lost < 4 and not grip_lost

    def hold(count, track=False):
        for _ in range(count):
            if not step(track):
                return False
        return True

    def measured_wrist():
        _, measured_joints = read_sensors(observation)
        return calibration.arm_poses(measured_joints)[1]

    def wrist(position, orientation, count, normal=None, dwell=0, *, right_wall_extent=None):
        start = action[0, 7:14].copy()
        initial_grip = grip() if normal is not None else 0.
        right_contact_ticks = 0
        initial_sponge_area = wrist_sponge_area() if right_wall_extent is not None else 0.
        recessed_sponge = initial_sponge_area > .126
        area_change = 0.
        interp = Slerp([0., 1.], Rotation.from_quat([start[3:], orientation.as_quat()]))
        blend = np.linspace(0., 1., count + 1)[1:]
        for fraction in itertools.chain(blend, itertools.repeat(1., dwell)):
            target = start[:3] + fraction * (position - start[:3])
            if normal is not None:
                measured = measured_wrist()
                actual = measured[:3]
                # Cap contact deflection along the wall normal. If the
                # gripper starts closing farther, reduce the pressure.
                gain = .14 if chamber_anchor is not None else .08
                limit = .020
                grip_change = max(0., grip() - initial_grip)
                if right_wall_extent is not None:
                    closing = grip() - initial_grip
                    grip_change = abs(closing)
                    if closing > .029 or closing < -.070:
                        # End pressure and retreat horizontally if the sponge shifts in the jaws.
                        trace.append({"step": steps, "right_wall_grip_shift_rad": closing,
                                      "right_wall_contact_ticks_at_shift": right_contact_ticks})
                        return None
                    clearance = sponge_wall_clearance((0., -1., 0.), right_wall_extent, measured)
                    if right_contact_ticks >= 18 and steps % 6 == 0:
                        area_change = max(area_change, sponge_area_change(initial_sponge_area))
                    weak_feedback = weak_right_wall_feedback(clearance, closing, area_change)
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
                        # Clear a sustained press before additional travel can
                        # roll the foam out of the jaws.
                        trace.append({"step": steps, "right_wall_contact_ticks": right_contact_ticks,
                                      "sponge_recessed_in_grip": recessed_sponge,
                                      "right_wall_sponge_area_change": area_change})
                        break
                elif chamber_anchor is not None and normal[1] > .7:
                    limit = .034
                if chamber_anchor is not None and abs(normal[2]) > .7:
                    limit = .032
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

    def move_sponge(position, orientation, ticks, normal=None, dwell=0, *, right_wall_extent=None):
        tool = chamber_orientation * Rotation.from_quat(orientation)
        target = chamber_position + chamber_orientation.apply(position) - tool.apply(SPONGE_IN_TOOL)
        return wrist(target, tool, ticks, normal, dwell, right_wall_extent=right_wall_extent)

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
        return align_wipe_stance(lateral=lateral)

    def settle_wrist_height(tolerance, limit):
        for _ in range(limit):
            if abs(measured_wrist()[2] - action[0, 9]) <= tolerance:
                return True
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
        # Allow travel for wrist tracking lag and sponge compliance.
        overtravel = {"left": .055, "right": .070, "back": .057}.get(name, .010)
        if chamber_anchor is not None and name == "front":
            overtravel = .024 + .018 * retry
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
        approach, target = press_targets(normal, extent, bias, tool, overtravel)
        below_lid = name == "back" and chamber_anchor is not None
        if name == "floor":
            # The chamber has a raised disk support. Clean off-center.
            approach[:2] = target[:2] = [-.20, .10]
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
        if below_lid and retry:
            inside_high = np.r_[approach[:2], high[2]]
            if not move_sponge(inside_high, tool, 60, dwell=15):
                return None
            descent_point = approach
        if not move_sponge(descent_point, tool, descent):
            return None
        if below_lid:
            if not retry and not (settle_wrist_height(.039, 55) and move_sponge(approach, tool, 60, dwell=25)):
                return None
            if not settle_wrist_height(.045 if retry else .027, 90 if retry else 32):
                # Back away under the hinge before returning to the high lane.
                escape = inside_high - [.08, 0., 0.] if retry else entry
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
        if guided_floor:
            floor_normal = chamber_orientation.apply(normal)
            sweep = target + [.020, .078, 0.]
            pressed = (move_sponge(target, tool, 68, normal=floor_normal, dwell=95)
                       and move_sponge(sweep, tool, 72, normal=floor_normal, dwell=85))
            approach[:2] = high[:2] = sweep[:2]
        elif name in {"left", "right", "back"}:
            wall_normal = chamber_orientation.apply(normal)
            press = 82 if name == "back" else 88 if slow_descent else 68
            dwell = 65
            if chamber_anchor is not None:
                dwell = {"left": 110, "right": 126, "back": 90}[name]
                if name == "right":
                    press = 122
            right_wall_extent = extent if chamber_anchor is not None and name == "right" else None
            pressed = move_sponge(target, tool, press, normal=wall_normal, dwell=dwell,
                                  right_wall_extent=right_wall_extent)
            if pressed and chamber_anchor is not None and name == "left" and retry == 2:
                sweep = target + [.068, 0., 0.]
                pressed = move_sponge(sweep, tool, 70, normal=wall_normal, dwell=38)
                approach[0] = high[0] = sweep[0]
        else:
            pressed = move_sponge(target, tool, 42) and hold(70 if longitudinal else 45)
        if pressed is False or not stay_loaded():
            return None
        clearance = sponge_wall_clearance(normal, extent) if chamber_anchor is not None else 0.
        back_loaded = False
        back_grip_shift = 0.
        if below_lid:
            back_grip_shift = abs(grip() - grip_before_press)
            lag = float((action[0, 7:10] - measured_wrist()[:3]) @ wall_normal)
            back_loaded = back_grip_shift >= .018 or lag >= .016
        if below_lid and back_grip_shift <= .110 and not retry:
            # Back off before rotating the sponge. The lower track presents
            # its broad face more directly to the wall beneath the hinge.
            _, lower = press_targets(normal, extent, bias, BACK_WALL_LOWER_Q, overtravel + .012)
            lower[1:] = target[1:] - [0., .030]
            unloaded = lower - .115 * np.asarray(normal)
            if not (move_sponge(approach, tool, 48)
                    and move_sponge(unloaded, BACK_WALL_LOWER_Q, 64, dwell=16)
                    and move_sponge(lower, BACK_WALL_LOWER_Q, 76, normal=wall_normal, dwell=88)
                    and stay_loaded()):
                return None
            tool = BACK_WALL_LOWER_Q
            lower_clearance = sponge_wall_clearance(normal, extent)
            back_grip_shift = max(back_grip_shift, abs(grip() - grip_before_press))
            lag = float((action[0, 7:10] - measured_wrist()[:3]) @ wall_normal)
            back_loaded |= back_grip_shift >= .018 or lag >= .016
            trace.append({"step": steps, "back_lower_clearance_m": lower_clearance})
            clearance = min(clearance, lower_clearance)
        if chamber_anchor is not None:
            trace.append({"step": steps, "face_clearance_m": clearance, "measured_face": name})
        if pressed is not None and chamber_anchor is not None and abs(measured_wrist()[2] - action[0, 9]) > .078:
            return None
        reached_face = not (longitudinal or guided_floor) or clearance <= .031
        if chamber_anchor is not None and name == "left":
            opening = grip_before_press - grip()
            area_change = sponge_area_change(sponge_before_press)
            # A turned sponge can appear to overlap the wall in the rigid
            # model. Confirm loading from jaw opening or foam movement.
            reached_face = (clearance <= -.015 and (opening >= .007 or area_change >= .18)
                            or clearance <= -.004 and opening >= .032)
            trace.append({"step": steps, "left_wall_grip_opening_rad": opening,
                          "left_wall_sponge_area_change": area_change,
                          "left_wall_contact_confirmed": reached_face})
        if chamber_anchor is not None and name == "right":
            wall_normal = chamber_orientation.apply(normal)
            deflection = float((action[0, 7:10] - measured_wrist()[:3]) @ wall_normal)
            grip_opening = grip_before_press - grip()
            area_change = sponge_area_change(sponge_before_press)
            # A grip-shift exit can happen before the press has settled.
            # Retry after the horizontal withdrawal in that case.
            reached_face = pressed is not None and (
                clearance <= -.004
                or (clearance <= RIGHT_WALL_CONTACT_GAP and deflection >= RIGHT_WALL_MIN_DEFLECTION
                    and not weak_right_wall_feedback(clearance, grip_opening, area_change))
            )
            trace.append({"step": steps, "right_wall_wrist_deflection_m": deflection,
                          "right_wall_grip_opening_rad": grip_opening,
                          "right_wall_final_area_change": area_change,
                          "right_wall_contact_confirmed": reached_face})
        if below_lid:
            reached_face = clearance <= .015 and back_loaded and back_grip_shift <= .110
            trace.append({"step": steps, "back_wall_grip_shift_rad": back_grip_shift,
                          "back_wall_contact_confirmed": reached_face})
        if reached_face and completed_faces is not None:
            completed_faces.add(name)
        if chamber_anchor is not None and name == "right":
            if not unload_wall(normal, .058, 42 if pressed is None else 58):
                return None
        if below_lid and not unload_wall(normal, .078, 51):
            return None
        retreat = 45 if name == "back" else 27
        if not move_sponge(approach, tool, retreat):
            return None
        if below_lid and retry:
            # Reverse the alternate entry path. Lift inside the cavity before
            # pulling the sponge over the front rim.
            if not (move_sponge(inside_high, tool, 75, dwell=15)
                    and settle_wrist_height(.060, 40)
                    and move_sponge(high, tool, 57)):
                return None
        elif below_lid:
            if not (move_sponge(entry, tool, 55, dwell=25) and move_sponge(high, tool, 57)):
                return None
        elif not move_sponge(high, tool, 38):
            return None
        return reached_face

    def wipe_contacts():
        # Clean the low front while the sponge still has its pickup alignment.
        for name, normal, extent, bias, tool in PRESSES:
            if completed_faces is not None and name in completed_faces:
                continue
            attempts = 1 if chamber_anchor is None else {"left": 3}.get(name, 2)
            for retry in range(attempts):
                if chamber_anchor is not None and not recenter_before_press(name, retry):
                    return False
                if name == "back" and not move_closer_for_back_wall():
                    return False
                contact = wipe_face(name, normal, extent, bias, tool, retry)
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
        for _ in range(64 if docking_odometry is not None else 52):
            yaw_error = heading + heading_offset
            desired = Rotation.from_euler("z", yaw_error).apply([.638, lateral, 0.])[:2]
            error = chamber_position[:2] - desired
            tolerance = .018 if chamber_anchor is not None else .034
            if missing == 0 and np.linalg.norm(error) < tolerance and abs(yaw_error) < .080:
                action[0, 16:] = 0.
                if not hold(18):
                    return False
                if docking_odometry is not None:
                    final = dock_chamber_measurement(*measure(), chamber_position, heading)
                    if final is None:
                        missing += 1
                        continue
                    observed_chamber = True
                    center, heading = final
                    chamber_orientation = Rotation.from_euler("z", heading)
                    chamber_position = center + chamber_orientation.apply([.009, 0., -.005])
                    error = chamber_position[:2] - Rotation.from_euler(
                        "z", heading + heading_offset
                    ).apply([.638, lateral, 0.])[:2]
                    if np.linalg.norm(error) > .034 or abs(heading + heading_offset) > .095:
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

    def move_closer_for_back_wall():
        nonlocal chamber_position, chamber_orientation
        if chamber_anchor is not None:
            heading = chamber_orientation.as_euler("xyz")[2]
            for sample in range(20):
                forward = Rotation.from_euler("z", heading).apply([1., 0., 0.])
                distance = float(chamber_position[:2] @ forward[:2]) - .485
                if distance <= .025:
                    break
                speed = min(.105, 1.8 * distance) * forward[:2]
                yaw_rate = float(np.clip(1.5 * heading, -.13, .13))
                action[0, 16:] = [*speed, yaw_rate]
                if not hold(10) or not stay_loaded():
                    return False
                turn = Rotation.from_euler("z", -.20 * yaw_rate)
                chamber_position = turn.apply(chamber_position - np.r_[.20 * speed, 0.])
                heading -= .20 * yaw_rate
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

        def associate_table(table_xy, yaw, limit):
            nonlocal spot, heading
            rotation = Rotation.from_euler("z", yaw)
            table_offset = np.array([-.27, -.36]) + patch_offset
            observed_spot = np.r_[table_xy, TABLE_HEIGHT] + rotation.apply(np.r_[table_offset, 0.])
            if abs(yaw) > .48 or np.linalg.norm(observed_spot[:2] - spot[:2]) > limit:
                return False
            spot, heading = observed_spot, yaw
            return True

        for sample in range(82):
            rgb, camera = measure()
            table = _table(rgb, camera, TABLE_HEIGHT)
            measured = False
            if table is not None and table.score >= .32:
                measured = associate_table(table.base_xyz_m[:2], front_heading(table.yaw_rad), .32)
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
        reason = "chamber_not_visible"
        anchor = chamber_anchor if chamber_anchor is not None else open_chamber_anchor(*measure())
        if anchor is not None:
            chamber_position, chamber_yaw = anchor
            chamber_orientation = Rotation.from_euler("z", chamber_yaw)
            chamber_position += chamber_orientation.apply([.009, 0., -.005])
            trace.append({"step": steps, "chamber_position_m": chamber_position.tolist(), "chamber_yaw": chamber_yaw})
            reason = "wipe_alignment_failed"
            if align_wipe_stance():
                reason = "wipe_interrupted"
                if wipe_contacts():
                    reason = "return_interrupted"
                    if return_to_table():
                        reason = "sponge_released"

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
