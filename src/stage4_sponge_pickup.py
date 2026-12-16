"""Prepare the wiping handoff by picking up the sponge from the tabletop."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from astra.perception.galbot import read_sensors
from astra.perception.localization import _table
from stage2_extract import DISK_Z, find_support, open_chamber_anchor
from stage4_wipe import (
    PRESSES, SPONGE_IN_TOOL, TABLE_HEIGHT, TABLE_TO_CHAMBER, TABLE_TO_SPONGE_RETURN,
    dock_chamber_measurement, find_table_sponge,
    find_wipe_chamber,
    find_partial_rim, front_heading, held_sponge_mask, sponge_color, table_center_from_chamber,
    table_chamber_estimate, triangulate_held_sponge, wipe_chamber,
)
from workcell_motion import WorkcellMotion


SPONGE_TO_TABLE_CENTER = np.array([.48, .37])
CAVITY_FLOOR_Z = DISK_Z - .183
PICKUP_STANCES = ((.64, -.20), (.615, -.246), (.675, -.265))
PICKUP_Q = Rotation.from_quat([-.36, -.039, .929, .077])
LIFT_Q = Rotation.from_quat([-.104, -.247, -.949, -.166])


def pickup_axis(direction, table_heading):
    """Choose an end of the long axis accessible to the right arm from the aisle."""
    relative = (direction - table_heading + np.pi / 2) % np.pi - np.pi / 2
    # A crosswise sponge can be approached from either end. Turning left
    # leaves the right shoulder in the aisle instead of over the table edge.
    if relative < -1.10:
        relative += np.pi
    return relative


def tabletop_pinch_heading(direction):
    """Resolve the symmetric foam axis again in the stopped robot's frame."""
    return (direction + np.pi / 2) % np.pi - np.pi / 2


def cavity_pinch_height(foam_z, surface_z, *, upright):
    """Choose a pinch height from a stereo center consistent with the cavity floor."""
    # Allow half the foam thickness for camera error at the bottom surface.
    if not surface_z - .015 <= foam_z <= surface_z + .070:
        return None
    return float(np.clip(foam_z - .012, surface_z - .018, surface_z + (.018 if upright else .045)))


def cavity_foam_index(camera, pixels, areas, center, top):
    """Exclude reflections on the wall before ranking visible foam by area."""
    projected = camera.pixels_on_plane(pixels, top)[:, :2]
    nearby = np.flatnonzero(np.linalg.norm(projected - center[:2], axis=1) <= .055)
    return int(nearby[np.argmax(areas[nearby])]) if len(nearby) else None


def find_recovery_sponge(images, cameras, prediction, forward, *, partial=False, **options):
    """Prefer a full sponge outline from any camera when estimating its long axis."""
    for clipped in ((False, True) if partial else (False,)):
        for name in ("head", "right_wrist", "left_wrist"):
            if name in images:
                seen = find_table_sponge(images[name], cameras[name], prediction, forward,
                                         partial=clipped, **options)
                if seen is not None:
                    return seen
    return None


def find_table_pickup(images, cameras, center, frame, *, recover):
    forward = frame[:, 0]
    pickup = center - frame @ SPONGE_TO_TABLE_CENTER
    seen = find_recovery_sponge(images, cameras, pickup, forward)
    if seen is None and recover:
        # A premature release during regrasp can leave the sponge between
        # the trays, outside the search radius around its original spot.
        patch = center + frame @ TABLE_TO_SPONGE_RETURN
        seen = find_recovery_sponge(images, cameras, patch, forward, search_radius=.18)
    return seen


def look_down_at_sponge(motion, lateral, roll):
    """Point the wrist camera into the open cavity, then wait for a fresh frame."""
    down = Rotation.from_quat(PRESSES[0][-1])
    view = Rotation.from_euler("yx", [-.55, roll]) * down
    return motion.wrist(1, [.48, lateral, 1.47], view, 55) and motion.hold(8)


def scan_for_sponge(motion, observe):
    """Inspect the current images, then look across the workbench from above the rim."""
    motion.action[0, 16:] = 0.
    found = observe()
    right = motion.arm_poses()[1]
    if right[2] < 1.40:
        # Withdraw vertically before moving a wrist sideways across the rim.
        if not motion.wrist(1, [*right[:2], 1.45], Rotation.from_quat(right[3:]), 55):
            return None
        if not motion.hold(8):
            return None
        found = observe()
    if found is not None:
        return found

    # The floor-stroke wrist angle points the optical axis down. Sweep from
    # the right edge toward the center while leaving the head camera clear.
    for lateral, roll in ((-.39, .35), (-.09, .70)):
        if not look_down_at_sponge(motion, lateral, roll):
            return None
        found = observe()
        if found is not None:
            return found
    return None


def prepare_sponge(env, observation, output, *, recover=False, chamber_view=None):
    """Pick up the sponge from the workbench and bring it to the chamber."""
    motion = WorkcellMotion(env, observation)
    trace = []
    chamber_anchor = None
    recovery_chamber = None
    recovery_view = None
    last_pickup = None
    near_lip = False
    observed_side_offset = 0.
    shorten_cavity_reach = False
    tabletop_joint1_limited = False
    tabletop_pregrasp_blocked = False

    def raised_elbow():
        _, joints = read_sensors(motion.observation)
        indices = motion.calibration.joints
        return (joints[indices["right_arm_joint2"][0]] > np.deg2rad(75.)
                and joints[indices["right_arm_joint3"][0]] > np.deg2rad(110.))

    def tuck_arms():
        arms = motion.arm_poses()
        for arm, wrist in enumerate(arms):
            q = Rotation.from_quat(wrist[3:])
            position = np.array([.19, wrist[1], max(1.32, wrist[2])])
            if not motion.wrist(arm, position, q, 60):
                return False
        return True

    def observe_sponge(prediction, forward, *, partial=False, **options):
        images, joints = read_sensors(motion.observation)
        cameras = motion.calibration.cameras(joints)
        return find_recovery_sponge(images, cameras, prediction, forward, partial=partial, **options)

    def locate_sponge(table_center, heading):
        angle = heading - motion.yaw
        frame = Rotation.from_euler("z", angle).as_matrix()[:2, :2]
        images, joints = read_sensors(motion.observation)
        return find_table_pickup(images, motion.calibration.cameras(joints), motion.relative_xy(table_center),
                                 frame, recover=recover)

    def table_pose(rgb, camera):
        table = _table(rgb, camera, TABLE_HEIGHT)
        if table is not None:
            center, heading = np.asarray(table.base_xyz_m[:2]), front_heading(table.yaw_rad)
        else:
            # The lid check can leave the full tabletop out of frame. Its
            # rim still provides a coarse viewpoint for the sponge search.
            rim = open_chamber_anchor(rgb, camera, max_rim_slope=.70, max_lateral=.52)
            if rim is None or abs(rim[1]) > .40:
                return None
            chamber, heading = rim
            center = table_center_from_chamber(chamber, heading)
        position = motion.pose[:2, :2] @ center + motion.pose[:2, 2]
        world_heading = motion.yaw + heading
        if not recover and chamber_view is not None:
            chamber, confirmed_heading = chamber_view
            turn = (world_heading - confirmed_heading + np.pi) % (2 * np.pi) - np.pi
            if abs(turn) > .35:
                # A side edge can be mistaken for the front edge after
                # packing. The open-chamber view supplies the aisle heading.
                return table_center_from_chamber(chamber, confirmed_heading), confirmed_heading
        return position, world_heading

    def move_to_sponge_view(center, heading):
        observed = None
        for distance in (.82, .68, .82):
            frame = Rotation.from_euler("z", heading).as_matrix()[:2, :2]
            expected = center - frame @ SPONGE_TO_TABLE_CENTER if observed is None else observed
            target = expected - frame @ [distance, -.23]
            if not motion.drive(target, heading, tolerance=.042,
                                heading_tolerance=.090, speed_limit=.19) and motion.finished:
                return None
            measured = table_pose(*motion.head())
            if measured is not None:
                refined_center, refined_heading = measured
                if np.linalg.norm(refined_center - center) <= .23 and abs(refined_heading - heading) <= .24:
                    center, heading = refined_center, refined_heading
            relative = heading - motion.yaw
            forward = np.array([np.cos(relative), np.sin(relative)])
            sponge = None if observed is None else observe_sponge(motion.relative_xy(observed), forward, partial=True)
            if sponge is None:
                sponge = locate_sponge(center, heading)
            trace.append({"tick": motion.tick, "sponge_view_stand_off_m": distance,
                          "sponge_in_view": sponge is not None})
            if sponge is not None:
                observed = motion.pose[:2, :2] @ sponge[0][:2] + motion.pose[:2, 2]
                if abs(sponge[0][1] + .23) <= .38:
                    return heading, sponge, TABLE_HEIGHT
        return None

    def locate_workbench():
        nonlocal recovery_chamber, recovery_view, near_lip, observed_side_offset
        rgb, camera = motion.head()
        if last_pickup is not None:
            position, heading, surface_z = last_pickup
            yaw = heading - motion.yaw
            forward = np.array([np.cos(yaw), np.sin(yaw)])
            sponge = observe_sponge(motion.relative_xy(position), forward,
                                    surface_z=surface_z, search_radius=.13, partial=True)
            if sponge is not None:
                return heading, sponge, surface_z
        if recover:
            candidate = find_wipe_chamber(rgb, camera)
            if candidate is None:
                rim = open_chamber_anchor(rgb, camera, max_rim_slope=.65, max_lateral=.48)
                if rim is not None:
                    candidate = find_wipe_chamber(rgb, camera, rim)
            if candidate is None:
                visible_foam = observe_sponge(np.array([.78, -.16]), np.array([1., 0.]),
                                              surface_z=CAVITY_FLOOR_Z, search_radius=.52)
                if visible_foam is not None:
                    candidate = find_partial_rim(rgb, camera, visible_foam[0][:2])
            if candidate is not None:
                center, heading = candidate
                turn = Rotation.from_euler("z", heading).as_matrix()[:2, :2]
                recovery_view = motion.pose[:2, :2] @ center[:2] + motion.pose[:2, 2], motion.yaw + heading
                sponge = observe_sponge(center[:2], turn[:, 0],
                                        surface_z=CAVITY_FLOOR_Z, search_radius=.40, partial=True)
                offset = None if sponge is None else turn.T @ (sponge[0][:2] - center[:2])
                if offset is not None and np.all(np.abs(offset) < [.36, .37]):
                    near_lip = sponge[0][0] < .62 or offset[0] < -.16
                    observed_side_offset = offset[1]
                    recovery_chamber = recovery_view
                    return motion.yaw + heading, sponge, CAVITY_FLOOR_Z
            recovery_chamber = None
        table = table_pose(rgb, camera)
        if table is None and chamber_view is not None and not recover:
            center, heading = chamber_view
            table = table_center_from_chamber(center, heading), heading
        if table is None:
            return None
        center, heading = table
        sponge = locate_sponge(center, heading)
        if sponge is not None:
            return heading, sponge, TABLE_HEIGHT
        # The lid check can leave the sponge beyond the edge of the image.
        # Face its part of the table before trying to see the sponge again.
        return None if recover else move_to_sponge_view(center, heading)

    def recover_viewpoint():
        if recovery_view is None or motion.finished or not tuck_arms():
            return None
        center, heading = recovery_view
        frame = Rotation.from_euler("z", heading).as_matrix()[:2, :2]
        # Clear the rim before looking around the raised support from either side.
        targets = ((.83, -.30), (.83, .08))
        for stand_off, lateral in targets:
            target = center - frame @ [stand_off, lateral]
            if not motion.drive(target, heading, tolerance=.045, heading_tolerance=.09, speed_limit=.13):
                return None
            seen = scan_for_sponge(motion, locate_workbench)
            trace.append({"tick": motion.tick, "recovery_view_lateral_m": lateral,
                          "sponge_in_view": seen is not None})
            if seen is not None or motion.finished:
                return seen
            if not tuck_arms():
                return None
        return None

    def align_sponge(heading, initial, surface_z, stance):
        center, direction = initial
        position = motion.pose[:2, :2] @ center[:2] + motion.pose[:2, 2]
        in_cavity = recover and surface_z > TABLE_HEIGHT + .03

        if in_cavity:
            stance = np.array([.55, stance[1] - .080]) if near_lip else np.array([.72, stance[1]])
            if not near_lip and recovery_chamber is not None:
                origin, chamber_heading = recovery_chamber
                frame = Rotation.from_euler("z", chamber_heading - motion.yaw)
                offset = frame.inv().apply(np.r_[center[:2] - motion.relative_xy(origin), 0.])[1]
                if offset < -.29:
                    # A deep sponge beside the right wall needs a shorter,
                    # more outboard reach so the forearm clears the rim.
                    stance = np.array([.655, -.315])
            if shorten_cavity_reach and not near_lip:
                stance[0] = .59
        turn = 0.
        if not in_cavity:
            axis = pickup_axis(direction + motion.yaw, heading)
            turn = np.clip(axis, -.32, .85 if axis > 1.10 else .32)
        motion.start_tracking()
        missing = 0
        for sample in range(58):
            rgb, camera = motion.head()
            if sample % 6 == 0 and not in_cavity:
                table = _table(rgb, camera, TABLE_HEIGHT)
                if table is not None:
                    measured = motion.yaw + front_heading(table.yaw_rad)
                    correction = (measured - heading + np.pi / 2) % np.pi - np.pi / 2
                    if abs(correction) < .24:
                        heading += correction
            yaw = heading - motion.yaw
            heading_error = yaw + turn
            frame = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
            prediction = center[:2] if in_cavity else motion.relative_xy(position)

            def measure():
                return observe_sponge(prediction, frame[:, 0], surface_z=surface_z,
                                      partial=last_pickup is not None or recover)

            result = measure()
            if recover and result is None:
                result = scan_for_sponge(motion, measure)
                if result is None:
                    break
                motion.start_tracking()
            if in_cavity:
                # A close view can clip the floor features used by odometry.
                current = result[0] if result is not None else center
                heading_error = np.arctan2(current[1], current[0]) - np.arctan2(stance[1], stance[0])
            if result is None:
                missing += 1
                velocity = np.array([-.085, 0.])
                yaw_rate = 0.
            else:
                missing = 0
                center, direction = result
                position = motion.pose[:2, :2] @ center[:2] + motion.pose[:2, 2]
                # Keep the sponge in the right arm's reachable pinch region.
                # The camera reports its center directly in the current base frame.
                error = center[:2] - stance
                # The lip can stop the chassis a few centimetres short. In
                # the cavity the arm can cover this band from a stopped base.
                ready = np.linalg.norm(error) <= .020 and abs(heading_error) <= .10
                if in_cavity:
                    ready = abs(error[0]) <= .035 and abs(error[1]) <= (.030 if near_lip else .065)
                if ready:
                    motion.action[0, 16:] = 0.
                    if not motion.hold(15):
                        return None
                    measured = observe_sponge(center[:2], frame[:, 0], surface_z=surface_z,
                                              partial=last_pickup is not None or recover)
                    if measured is None:
                        continue
                    stopped = measured[0][:2] - stance
                    ready = np.linalg.norm(stopped) <= .028
                    if in_cavity:
                        ready = (abs(stopped[0]) <= .040 and abs(stopped[1]) <= (.035 if near_lip else .070)
                                 and np.linalg.norm(measured[0][:2] - center[:2]) < .030)
                    if ready:
                        if not in_cavity:
                            center, direction = measured
                            expected = yaw + axis
                            direction = expected + (direction - expected + np.pi / 2) % np.pi - np.pi / 2
                            measured = center, direction
                        return measured, yaw
                    continue
                velocity = np.clip(1.7 * error, [-.115, -.17], [.115, .17])
                yaw_rate = float(np.clip(1.5 * heading_error, -.24, .24))
                if abs(error[1]) > .15:
                    velocity[0] = min(velocity[0], 0.)
                    # Translate down the aisle while the sponge remains
                    # visible, then correct heading for the final grasp.
                    if not in_cavity:
                        yaw_rate = 0.
            motion.action[0, 16:] = [*velocity, yaw_rate]
            if missing >= 7:
                break
            if not motion.hold(10, track=True):
                if motion.finished:
                    break
                motion.start_tracking()
        motion.action[0, 16:] = 0.
        return None

    def grasp(center, heading, surface_z, attempt):
        nonlocal tabletop_joint1_limited, tabletop_pregrasp_blocked, shorten_cavity_reach
        inside_cavity = recover and surface_z > TABLE_HEIGHT + .03
        final_table_retry = not inside_cavity and attempt == len(PICKUP_STANCES)
        unwind = not inside_cavity and raised_elbow()
        reverse_turn = not inside_cavity and (
            np.cos(heading) < 0. or (tabletop_joint1_limited and abs(heading) < .25)
        )
        if not inside_cavity:
            heading = tabletop_pinch_heading(heading)
        direct_descent = (final_table_retry and not unwind and not reverse_turn
                          and (tabletop_pregrasp_blocked or tabletop_joint1_limited))
        side_offset = 0.
        if inside_cavity and recovery_chamber is not None:
            chamber, chamber_heading = recovery_chamber
            cavity_frame = Rotation.from_euler("z", chamber_heading - motion.yaw)
            side_offset = cavity_frame.inv().apply(np.r_[center[:2] - motion.relative_xy(chamber), 0.])[1]
            # A retry may see only the foam, with the rim occluded by the
            # forearm. Preserve the wall clearance from the last joint view.
            if attempt > 1 and abs(side_offset) < .20 and abs(observed_side_offset) >= .20:
                side_offset = observed_side_offset
        beside_wall = abs(side_offset) >= .20
        # Change the approach when the forearm blocks a diagonal descent.
        upright = inside_cavity and (near_lip or beside_wall or attempt > 1)
        if inside_cavity and upright:
            # The near wall blocks a diagonal pinch. Measure the long axis
            # from above before descending with the wrist over the fingers.
            if not look_down_at_sponge(motion, -.39, .35):
                return False
            images, joints = read_sensors(motion.observation)
            cameras = motion.calibration.cameras(joints)
            seen = find_table_sponge(images["right_wrist"], cameras["right_wrist"], center[:2],
                                     np.array([1., 0.]), surface_z=surface_z, search_radius=.12)
            if seen is not None:
                center, heading = seen
            trace.append({"tick": motion.tick, "overhead_axis_rad": heading, "surface_z_m": surface_z})
        facing = Rotation.from_euler("z", heading)
        item = facing * Rotation.from_euler("x", np.pi)
        pinch = item * PICKUP_Q
        if not inside_cavity and attempt > 1:
            # Reach down more steeply without forcing the tabletop wrist into
            # the vertical cavity posture, which can turn the fingers upward.
            pitch = Rotation.from_euler("y", .22 * (attempt - 1))
            pinch = facing * pitch * facing.inv() * pinch
        if upright:
            tilt = .12 if near_lip else -.28
            if shorten_cavity_reach and not near_lip:
                tilt = -.10
            pinch = (Rotation.from_euler("y", tilt) * facing
                     * Rotation.from_euler("y", -np.pi / 2) * Rotation.from_euler("x", np.pi))
            if beside_wall:
                # Keep the wrist inside the cavity while the open fingers
                # reach toward the foam beside the wall.
                roll = cavity_frame * Rotation.from_euler("x", np.copysign(.26 + .08 * (attempt > 1), side_offset))
                pinch = roll * cavity_frame.inv() * pinch
                trace.append({"tick": motion.tick, "cavity_pickup_lateral_offset_m": float(side_offset)})
        elif inside_cavity:
            pinch = facing * Rotation.from_euler("y", .55) * facing.inv() * pinch
            if center[0] > .68:
                pinch = Rotation.from_euler("y", -.48) * pinch
        if inside_cavity:
            center = center.copy()
            center[2] = surface_z + .024
        pinch_height = surface_z + .012
        stereo_pinch = False
        stereo_target = None
        # In a vertical pinch the target is the midpoint between the open pads.
        jaw_offset = np.array([SPONGE_IN_TOOL[0], 0., 0.]) if upright else SPONGE_IN_TOOL
        contact = center - pinch.apply(jaw_offset) - [0., 0., .004]
        high = contact + [0., 0., .34] if inside_cavity or upright else center + item.apply([-.24, .02, -.34])
        if direct_descent:
            high = contact + [0., 0., .19]
        pregrasp = contact + [0., 0., .100 if inside_cavity else .070]
        lift = center + item.apply([-.246, .046, -.59])
        trace.append({"tick": motion.tick, "grasp_wrist_m": contact.tolist()})

        def sponge_at_fingers():
            images, encoders = read_sensors(motion.observation)
            rgb = images["right_wrist"]
            height, width = rgb.shape[:2]
            pixels = sponge_color(rgb).astype(np.uint8)
            count, _, regions, centroids = cv2.connectedComponentsWithStats(pixels)
            if count < 2:
                return None
            index = 1 + int(np.argmax(regions[1:, cv2.CC_STAT_AREA]))
            camera = motion.calibration.cameras(encoders)["right_wrist"]
            if inside_cavity and count > 2:
                candidate = cavity_foam_index(camera, centroids[1:], regions[1:, cv2.CC_STAT_AREA],
                                              center, pinch_height + .020)
                if candidate is not None:
                    index = 1 + candidate
            pixel = centroids[index]
            fraction = regions[index, cv2.CC_STAT_AREA] / (width * height)
            return pixel, fraction, camera

        def grasp_alignment(observation):
            nonlocal pinch_height, stereo_pinch, stereo_target
            wrist = motion.arm_poses()[1]
            jaw_center = wrist[:3] + Rotation.from_quat(wrist[3:]).apply(jaw_offset)
            seen = None
            if inside_cavity and jaw_center[2] > surface_z + .065:
                images, joints = read_sensors(motion.observation)
                foam = triangulate_held_sponge(images, motion.calibration.cameras(joints), center)
                height = None if foam is None else cavity_pinch_height(foam[2], surface_z, upright=upright)
                if height is not None:
                    seen = foam[:2]
                    pinch_height = height
                    stereo_pinch = True
                    stereo_target = seen.copy()
                    trace.append({"tick": motion.tick, "stereo_sponge_m": foam.tolist()})
            if seen is None and observation is not None:
                pixel, fraction, camera = observation
                top = pinch_height + .020 if inside_cavity else surface_z + .030
                projected = camera.pixels_on_plane([pixel], top)[0, :2]
                # Inside the chamber the lid can shadow all but a thin edge
                # of the foam. Associate it more tightly to the measured
                # center, then keep the full verification after lifting.
                minimum_fraction = .0006 if inside_cavity else .011
                prior_tolerance = .055 if inside_cavity else .10
                if (fraction >= minimum_fraction and np.isfinite(projected).all()
                        and np.linalg.norm(projected - center[:2]) <= prior_tolerance):
                    seen = projected
            if seen is None:
                forward = facing.apply([1., 0., 0.])[:2]
                found = find_table_sponge(*motion.head(), center[:2], forward, surface_z=surface_z,
                                          search_radius=.14, partial=True)
                if found is not None:
                    seen = found[0][:2]
            if seen is None:
                return None
            error = seen - jaw_center[:2]
            trace.append({"tick": motion.tick, "jaw_error_xy_m": error.tolist(),
                          "jaw_height_m": float(jaw_center[2])})
            return error, float(jaw_center[2])

        def shallow_lip_probe(alignment, observed):
            return (near_lip and upright and stereo_pinch and observed is not None and observed[1] >= .065
                    and np.linalg.norm(alignment[0]) <= .024 and 0. <= alignment[1] - pinch_height <= .028)

        if inside_cavity and not upright:
            # Set the gripper angle in free space before moving it past the rim.
            parking = np.array([.30, -.43, 1.49])
            orientation = Rotation.from_quat(motion.arm_poses()[1, 3:])
            if not (motion.wrist(1, parking, orientation, 34) and motion.wrist(1, parking, pinch, 68)):
                return False
        if not inside_cavity:
            _, joints = read_sensors(motion.observation)
            shoulder = motion.calibration.joints["right_arm_joint2"][0]
            upper_arm = motion.calibration.joints["right_arm_joint3"][0]
            folded = joints[shoulder] < np.deg2rad(-75.) and joints[upper_arm] > np.deg2rad(125.)
            if unwind or reverse_turn or direct_descent or tabletop_joint1_limited or folded:
                # This folded posture drives joint 2 and 3 into their limits
                # on the diagonal approach. A joint 1 stall needs a forward
                # clearance pose and a pitch turn to move the elbow outward.
                wrist = motion.arm_poses()[1]
                if unwind:
                    # After a packing correction the elbow can be high on
                    # the opposite side. Unwind at clearance before aiming
                    # the fingers down, or joints 3 and 5 lock on descent.
                    aisle = np.array([.38, -.48, 1.46])
                    turn = Rotation.from_quat(wrist[3:]) * Rotation.from_euler("z", 175., degrees=True)
                    trace.append({"tick": motion.tick, "tabletop_elbow_unwind": True})
                elif reverse_turn:
                    # Clear the wrist stop before changing ends of the pinch
                    # or retrying a straight reach at the shoulder limit.
                    aisle = np.array([.50, -.45, 1.45])
                    roll = -150. if attempt == 1 else -130.
                    turn = Rotation.from_quat(wrist[3:]) * Rotation.from_euler("z", roll, degrees=True)
                    trace.append({"tick": motion.tick, "tabletop_reverse_turn_deg": roll})
                elif direct_descent:
                    aisle = np.array([.38, -.48, 1.46])
                    turn = pinch
                elif tabletop_joint1_limited:
                    aisle = np.array([.50, -.45, 1.45])
                    turn = pinch * Rotation.from_euler("y", 135., degrees=True)
                else:
                    aisle = np.array([.28, -.55, 1.47])
                    turn = pinch * Rotation.from_euler("z", -np.pi / 2)
                if not (motion.wrist(1, aisle, Rotation.from_quat(wrist[3:]), 55)
                        and motion.wrist(1, aisle, turn, 85) and motion.hold(15)):
                    return False
                trace.append({"tick": motion.tick, "tabletop_wrist_reoriented": True})
        if not (motion.wrist(1, high, pinch, 75) and motion.wrist(1, pregrasp, pinch, 46) and motion.hold(16)):
            return False
        # Recheck centering at clearance height. Lateral corrections made
        # during the final descent can push the sponge along the tabletop.
        for _ in range(5 if inside_cavity else 6):
            alignment = grasp_alignment(sponge_at_fingers())
            if alignment is None or np.linalg.norm(alignment[0]) > (.085 if inside_cavity else .22):
                if not inside_cavity and np.linalg.norm(motion.arm_poses()[1, :3] - pregrasp) > .10:
                    tabletop_pregrasp_blocked = True
                return False
            error, jaw_height = alignment
            if np.linalg.norm(error) <= .014:
                break
            if not inside_cavity and jaw_height <= surface_z + .055:
                return False
            adjustment = np.r_[np.clip(.8 * error, -.025, .025), 0.]
            pregrasp += adjustment
            contact += adjustment
            lift += adjustment
            if not (motion.wrist(1, pregrasp, pinch, 38) and motion.hold(10)):
                return False
        if not inside_cavity:
            alignment = grasp_alignment(sponge_at_fingers())
            if alignment is None or np.linalg.norm(alignment[0]) > .035:
                return False

        if inside_cavity:
            contact[2] = pinch_height - pinch.apply(jaw_offset)[2]
        if not (motion.wrist(1, contact, pinch, 50) and motion.hold(15)):
            return False
        observed = sponge_at_fingers()
        alignment = grasp_alignment(observed)
        pinch_height_tolerance = .020
        for _ in range(2):
            if alignment is None:
                break
            offset = np.linalg.norm(alignment[0])
            if offset > .040:
                # The wrist can run forward on the last descent beside the
                # lip. Correct at clearance only if the low view corroborates
                # the target measured in stereo above the lip.
                if not (inside_cavity and near_lip and upright and stereo_target is not None and offset <= .065):
                    break
                wrist = motion.arm_poses()[1]
                jaw = wrist[:3] + Rotation.from_quat(wrist[3:]).apply(jaw_offset)
                if np.linalg.norm(jaw[:2] + alignment[0] - stereo_target) > .020:
                    break
            if shallow_lip_probe(alignment, observed):
                # The lip can prevent the last few millimetres of descent.
                # Close over the visual target and verify the lift below.
                trace.append({"tick": motion.tick, "shallow_sponge_pinch_m": alignment[1] - pinch_height})
                break
            excess = alignment[1] - pinch_height
            visible_between_jaws = (observed is not None and observed[1] >= .052
                                    and np.linalg.norm(alignment[0]) <= .022)
            height_tolerance = pinch_height_tolerance if not inside_cavity and visible_between_jaws else .008
            blocked_above_table = not inside_cavity and excess > .024 and observed is not None and observed[1] >= .025
            shift = (inside_cavity and upright or blocked_above_table) and np.linalg.norm(alignment[0]) >= .016
            if excess <= height_tolerance and not shift:
                # Keep the tabletop pinch when the pads already overlap the
                # foam. Lowering farther can push it out from between them.
                break
            if shift:
                wrist = motion.arm_poses()[1]
                if not motion.wrist(1, wrist[:3] + [0., 0., .045], pinch, 28):
                    return False
                correction = np.clip(.85 * alignment[0], -.028, .028)
                contact[:2] += correction
                pregrasp[:2] += correction
                lift[:2] += correction
                if not motion.wrist(1, wrist[:3] + np.r_[correction, .045], pinch, 20):
                    return False
                trace.append({"tick": motion.tick, "pinch_recentered_m": correction.tolist()})
            # Add vertical travel when encoder feedback shows that the
            # fingers are still above the sponge after the nominal descent.
            contact[2] -= min(.018, .85 * max(0., excess))
            if not (motion.wrist(1, contact, pinch, 32) and motion.hold(14)):
                return False
            observed = sponge_at_fingers()
            alignment = grasp_alignment(observed)
        wrist_confirmed = observed is not None and observed[1] >= .052
        if (alignment is None or np.linalg.norm(alignment[0]) > .040
                or not (wrist_confirmed or inside_cavity)
                or (abs(alignment[1] - pinch_height) > pinch_height_tolerance
                    and not shallow_lip_probe(alignment, observed))):
            if inside_cavity and upright and alignment is not None and alignment[1] > pinch_height + .025:
                # A forearm resting on the rim pushes the jaws forward on
                # descent. Move closer before attempting a steeper pinch.
                shorten_cavity_reach = True
                trace.append({"tick": motion.tick, "blocked_cavity_pinch_m": alignment[1] - pinch_height})
            if not inside_cavity:
                _, joints = read_sensors(motion.observation)
                shoulder_yaw = joints[motion.calibration.joints["right_arm_joint1"][0]]
                tabletop_joint1_limited = shoulder_yaw < np.deg2rad(-170.)
                if tabletop_joint1_limited:
                    trace.append({"tick": motion.tick, "tabletop_joint1_limit_rad": float(shoulder_yaw)})
            motion.wrist(1, pregrasp, pinch, 40)
            return False
        if inside_cavity:
            # Keep the pinch orientation until the foam has followed the
            # jaws to two heights above the rim. The wipe parks it from here.
            if not motion.settle_gripper(1, -1., 35):
                return False
            loaded = True
            for height in (.15, .36):
                if not (motion.wrist(1, contact + [0., 0., height], pinch, 55) and motion.hold(14)):
                    return False
                images, _ = read_sensors(motion.observation)
                visible = held_sponge_mask(images["right_wrist"]) is not None
                trace.append({"tick": motion.tick, "lift_height_m": height,
                              "foam_in_jaws": visible, "gripper_rad": motion.grip()})
                if not (visible and .25 < motion.grip() < 1.65):
                    loaded = False
                    break
            if loaded:
                return True
            if motion.grip() < 1.65 and not motion.wrist(1, contact, pinch, 65):
                return False
            motion.settle_gripper(1, 1., 24)
            return False
        raised = contact + [0., 0., .140]
        if not (motion.settle_gripper(1, -1., 35) and motion.wrist(1, raised, pinch, 46) and motion.hold(10)):
            return False
        before_turn = sponge_at_fingers()
        loaded_grip = motion.grip()
        if not (motion.wrist(1, lift, item * LIFT_Q, 60) and motion.hold(23)):
            return False
        observed = sponge_at_fingers()
        ratio_before = 0. if before_turn is None else before_turn[1]
        ratio_after = 0. if observed is None else observed[1]
        final_grip = motion.grip()
        trace.append({"tick": motion.tick, "lifted_sponge_image_fraction": ratio_before,
                      "transport_sponge_image_fraction": ratio_after, "transport_gripper_rad": final_grip})
        # Turning the wrist can hide the foam behind a finger. Confirm it
        # in the air before the turn and check the loaded jaw gap afterward.
        retained = ratio_before >= .055 and abs(loaded_grip - final_grip) <= .045
        if .45 < final_grip < 1.29 and (ratio_after >= .073 or retained):
            return True

        # Return a shallow grip to the tabletop before trying again.
        if not motion.finished and observed is not None and observed[1] >= .025 and motion.grip() < 1.67:
            if not motion.wrist(1, pregrasp, pinch, 60) or not motion.wrist(1, contact, pinch, 46):
                return False
        motion.settle_gripper(1, 1., 24)
        return False

    def transport(sponge, table_heading):
        nonlocal chamber_anchor
        # Back into the aisle before following the visible table toward the
        # cavity. Keep the loaded wrist raised while the base is moving.
        motion.action[0, 16:] = [-.17, 0., 0.]
        if not motion.hold(55):
            return False
        room = Rotation.from_euler("z", table_heading)
        shift = room.apply([*(TABLE_TO_CHAMBER + SPONGE_TO_TABLE_CENTER), 0.])
        position = np.r_[sponge[:2] + shift[:2] + [.18, 0.], DISK_Z]
        prior = position, table_heading
        for sample in range(75):
            rgb, camera = motion.head()
            visual = table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT))
            if visual is not None:
                if np.linalg.norm(visual[0] - prior[0]) <= .38:
                    prior = visual
                elif sample % 5 == 0:
                    corrected = dock_chamber_measurement(rgb, camera, *visual, reacquire=True)
                    if corrected is not None and np.linalg.norm(corrected[0][:2] - visual[0][:2]) <= .11:
                        # The raised lid and support corroborate the camera
                        # pose when the carried approach has drifted sideways.
                        prior = corrected
                        trace.append({"tick": motion.tick, "transport_corrected_chamber_m": corrected[0].tolist(),
                                      "chamber_yaw_rad": corrected[1]})

            center, heading = prior
            support = find_support(rgb, camera, center[:2]) if abs(center[1]) <= .52 else None
            if support is not None and .70 <= support[0] <= .98 and -.22 <= support[1] <= .24 and abs(heading) < .20:
                motion.action[0, 16:] = 0.
                if not motion.hold(20):
                    return False
                anchor = find_wipe_chamber(*motion.head(), (np.r_[support, center[2]], heading))
                if anchor is not None:
                    chamber_anchor = anchor
                    trace.append({"tick": motion.tick, "chamber_seen_m": anchor[0].tolist(),
                                  "chamber_yaw_rad": anchor[1]})
                    return .45 < motion.grip() < 1.50

            desired = Rotation.from_euler("z", heading).apply([.84, .04, 0.])[:2]
            error = center[:2] - desired
            speed = np.clip(1.55 * error, [-.13, -.19], [.13, .19])
            if abs(error[1]) > .20:
                speed[0] = min(speed[0], 0.)
            yaw_rate = float(np.clip(1.55 * heading, -.19, .19))
            motion.action[0, 16:] = [*speed, yaw_rate]
            if not motion.hold(10) or not .45 < motion.grip() < 1.50:
                break
            turn = Rotation.from_euler("z", -.20 * yaw_rate)
            position = center - np.r_[.20 * speed, 0.]
            position[:2] = turn.apply(position)[:2]
            prior = position, heading - .20 * yaw_rate
        motion.action[0, 16:] = 0.
        return False

    def recover_transport():
        nonlocal chamber_anchor
        if motion.finished or not .45 < motion.grip() < 1.50 or not motion.hold(18):
            return False

        def observe_chamber():
            rgb, camera = motion.head()
            rim = open_chamber_anchor(rgb, camera, max_rim_slope=.55, max_lateral=.64)
            if rim is not None and abs(rim[1]) <= .26:
                measured = dock_chamber_measurement(rgb, camera, *rim, reacquire=True)
                if measured is not None:
                    return measured
            table = table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT))
            return None if table is None else dock_chamber_measurement(rgb, camera, *table, reacquire=True)

        # The predicted pose can settle even when the chamber is still to
        # one side. Only move again when the stopped camera locates its rim,
        # circular support, and raised lid together.
        first = observe_chamber()
        if first is None or not motion.hold(12):
            return False
        second = observe_chamber()
        if second is None:
            return False
        center, heading = second
        if (np.linalg.norm(center - first[0]) > .035 or abs(heading - first[1]) > .08
                or not .70 <= center[0] <= 1.05 or abs(center[1]) > .70 or abs(heading) > .26):
            return False
        trace.append({"tick": motion.tick, "transport_reacquired_chamber_m": center.tolist(),
                      "chamber_yaw_rad": heading})
        desired = Rotation.from_euler("z", heading).apply([.84, .04, 0.])
        frame = motion.pose[:2, :2]
        shift = center[:2] - desired[:2]
        target = motion.pose[:2, 2] + frame @ shift
        if not motion.drive(target, motion.yaw + heading, tolerance=.035, heading_tolerance=.08, speed_limit=.12):
            return False
        anchor = observe_chamber()
        if anchor is None or not .45 < motion.grip() < 1.50:
            return False
        center, yaw = anchor
        if not (.70 <= center[0] <= .98 and -.22 <= center[1] <= .24 and abs(yaw) < .20):
            return False
        chamber_anchor = anchor
        trace.append({"tick": motion.tick, "chamber_seen_m": center.tolist(), "chamber_yaw_rad": yaw})
        return True

    reason = "pickup_initialization_failed"
    change_recovery_view = False
    for attempt, stance in enumerate(PICKUP_STANCES, start=1):
        reason = "sponge_not_visible"
        if recover:
            if change_recovery_view:
                start = recover_viewpoint()
            else:
                start = scan_for_sponge(motion, locate_workbench)
            if start is None and not change_recovery_view and (attempt == 1 or recovery_view is not None):
                # A blocked descent can leave the wrist hiding the sponge.
                # Clear the rim and look from the side before giving up.
                start = recover_viewpoint()
        else:
            if not tuck_arms() or not motion.hold(16):
                break
            start = locate_workbench()
            if start is None and motion.drive(motion.pose[:2, 2] + motion.pose[:2, :2] @ [-.18, 0.], motion.yaw):
                start = locate_workbench()
        if start is None:
            break
        reason = "sponge_approach_failed"
        surface_z = start[2]
        if recover:
            trace.append({"tick": motion.tick, "recovery_observed_sponge_m": start[1][0].tolist(),
                          "surface_z_m": surface_z, "view_heading": start[0] - motion.yaw})
        known = start[1][0][:2]
        last_pickup = motion.pose[:2, :2] @ known + motion.pose[:2, 2], start[0], surface_z
        if surface_z <= TABLE_HEIGHT + .03 and attempt == len(PICKUP_STANCES) and raised_elbow():
            stance = (.58, -.23)
        elif not recover and tabletop_pregrasp_blocked and attempt == len(PICKUP_STANCES):
            stance = (.66, -.38)
            trace.append({"tick": motion.tick, "wider_tabletop_pickup_stance_m": list(stance)})
        elif tabletop_joint1_limited and surface_z <= TABLE_HEIGHT + .03:
            # At the shoulder stop the wrist can be centered above the
            # foam but swing past it on descent. Shorten the reach first.
            stance = (.56, -.21) if attempt == 2 else (.565, -.20)
            trace.append({"tick": motion.tick, "shorter_tabletop_reach_m": list(stance)})
        aligned = align_sponge(*start, stance)
        if aligned is None:
            if motion.finished or change_recovery_view:
                break
            if recover:
                # The near rim can hide the foam during alignment. Reacquire
                # from another angle before trying a different pinch stance.
                last_pickup = None
                change_recovery_view = True
            continue
        change_recovery_view = False
        (center, sponge_heading), table_heading = aligned
        last_pickup = (motion.pose[:2, :2] @ center[:2] + motion.pose[:2, 2],
                       motion.yaw + table_heading, surface_z)
        trace.append({"tick": motion.tick, "attempt": attempt,
                      "sponge_center_m": center.tolist(), "sponge_heading": sponge_heading, "surface_z_m": surface_z})
        reason = "sponge_grasp_failed"
        if not grasp(center, sponge_heading, surface_z, attempt):
            if motion.finished:
                break
            continue
        reason = "sponge_transport_failed"
        if recovery_chamber is not None:
            wrist = motion.arm_poses()[1]
            if wrist[0] > .40:
                # The cavity regrasp lifts in place. Clear the lip before
                # handing the sponge back to a controller that moves the base.
                orientation = Rotation.from_quat(wrist[3:])
                height = max(1.465, wrist[2])
                if not (motion.wrist(1, [*wrist[:2], height], orientation, 40)
                        and motion.wrist(1, [.245, -.355, height], orientation, 50)
                        and motion.hold(15) and motion.arm_poses()[1, 0] <= .40
                        and .25 < motion.grip() < 1.65):
                    reason = "recovered_sponge_wrist_blocked"
                    break
                trace.append({"tick": motion.tick, "recovery_clearance_wrist_m": motion.arm_poses()[1, :3].tolist()})
            origin, heading = recovery_chamber
            prior = np.r_[motion.relative_xy(origin), DISK_Z], heading - motion.yaw
            chamber_anchor = find_wipe_chamber(*motion.head(), prior)
            if chamber_anchor is not None:
                reason = "sponge_held_at_chamber"
        elif transport(center, table_heading) or recover_transport():
            reason = "sponge_held_at_chamber"
        break

    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    report = {"reason": reason, "steps": motion.tick, "gripper_rad": motion.grip(), "trace": trace}
    (path / "sponge_pickup.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Sponge pickup: {reason} at tick {motion.tick}", flush=True)
    return reason == "sponge_held_at_chamber", motion.finished, chamber_anchor


def wipe_from_table(env, observation, output, *, require_contact_confirmation=True, chamber_view=None):
    """Pick up, wipe, and return the sponge, resuming from confirmed faces after a drop."""
    completed_faces = set()
    folder = Path(output)
    logs = folder
    faces_at_drop = -1
    while True:
        picked_up, finished, chamber = prepare_sponge(
            env, observation, logs, recover=faces_at_drop >= 0, chamber_view=chamber_view if faces_at_drop < 0 else None,
        )
        if not picked_up or finished:
            return False, finished
        cleaned, finished = wipe_chamber(
            env, env.observation, logs, chamber_anchor=chamber, completed_faces=completed_faces,
            require_contact_confirmation=require_contact_confirmation,
        )
        if cleaned or finished:
            return cleaned, finished

        motion = WorkcellMotion(env, env.observation)
        if .15 < motion.grip() < 1.67 or len(completed_faces) == faces_at_drop:
            return False, False
        # A new drop after another confirmed contact can be recovered. Stop
        # if the same stroke drops the sponge again without making progress.
        logs = folder / ("recover_sponge" if faces_at_drop < 0 else f"recover_sponge_after_{len(completed_faces)}")
        faces_at_drop = len(completed_faces)
        observation = motion.observation
        print("Locating the sponge for another grasp", flush=True)
