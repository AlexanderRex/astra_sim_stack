"""Prepare the wiping handoff by picking up the sponge from the tabletop."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from astra.perception.galbot import read_sensors
from astra.perception.localization import _table
from astra.perception.chamber_localization import DISK_Z, open_chamber_anchor
from astra.perception.workcell_geometry import find_support
from stage4_wipe import (
    PRESSES, SPONGE_IN_TOOL, TABLE_HEIGHT, TABLE_TO_CHAMBER, find_table_sponge, find_wipe_chamber,
    find_partial_rim, front_heading, held_sponge_mask, sponge_color, table_center_from_chamber,
    table_chamber_estimate, triangulate_held_sponge, wipe_chamber,
)
from workcell_motion import WorkcellMotion


SPONGE_TO_TABLE_CENTER = np.array([.48, .37])
CAVITY_FLOOR_Z = DISK_Z - .183
PICKUP_STANCES = ((.64, -.20), (.615, -.246), (.606, -.294))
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


def cavity_pinch_height(foam_z, surface_z, *, upright):
    """Choose a pinch height from a stereo center consistent with the cavity floor."""
    # Allow half the foam thickness for camera error at the bottom surface.
    if not surface_z - .015 <= foam_z <= surface_z + .070:
        return None
    return float(np.clip(foam_z - .012, surface_z - .018, surface_z + (.018 if upright else .045)))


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
    last_pickup = None
    near_lip = False

    def tuck_arms():
        arms = motion.arm_poses()
        for arm, wrist in enumerate(arms):
            q = Rotation.from_quat(wrist[3:])
            position = np.array([.19, wrist[1], max(1.32, wrist[2])])
            if not motion.wrist(arm, position, q, 60):
                return False
        return True

    def observe_sponge(prediction, forward, *, partial=False, **options):
        if not recover:
            return find_table_sponge(*motion.head(), prediction, forward, partial=partial, **options)
        images, joints = read_sensors(motion.observation)
        cameras = motion.calibration.cameras(joints)
        return find_recovery_sponge(images, cameras, prediction, forward, partial=partial, **options)

    def locate_sponge(table_center, heading):
        angle = heading - motion.yaw
        frame = Rotation.from_euler("z", angle).as_matrix()[:2, :2]
        prediction = motion.relative_xy(table_center) - frame @ SPONGE_TO_TABLE_CENTER
        return observe_sponge(prediction, frame[:, 0])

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
        return position, motion.yaw + heading

    def move_to_sponge_view(center, heading):
        for distance in (.82, .68):
            frame = Rotation.from_euler("z", heading).as_matrix()[:2, :2]
            expected = center - frame @ SPONGE_TO_TABLE_CENTER
            target = expected - frame @ [distance, -.23]
            if not motion.drive(target, heading, tolerance=.042,
                                heading_tolerance=.090, speed_limit=.19) and motion.finished:
                return None
            measured = table_pose(*motion.head())
            if measured is not None:
                refined_center, refined_heading = measured
                if np.linalg.norm(refined_center - center) <= .23 and abs(refined_heading - heading) <= .24:
                    center, heading = refined_center, refined_heading
            sponge = locate_sponge(center, heading)
            trace.append({"tick": motion.tick, "sponge_view_stand_off_m": distance,
                          "sponge_in_view": sponge is not None})
            if sponge is not None:
                return heading, sponge, TABLE_HEIGHT
        return None

    def locate_workbench():
        nonlocal recovery_chamber, near_lip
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
                sponge = observe_sponge(center[:2], turn[:, 0],
                                        surface_z=CAVITY_FLOOR_Z, search_radius=.40, partial=True)
                offset = None if sponge is None else turn.T @ (sponge[0][:2] - center[:2])
                if offset is not None and np.all(np.abs(offset) < [.36, .37]):
                    near_lip = sponge[0][0] < .62 or offset[0] < -.16
                    recovery_chamber = motion.pose[:2, :2] @ center[:2] + motion.pose[:2, 2], motion.yaw + heading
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

    def align_sponge(heading, initial, surface_z, stance):
        center, direction = initial
        position = motion.pose[:2, :2] @ center[:2] + motion.pose[:2, 2]
        in_cavity = recover and surface_z > TABLE_HEIGHT + .03

        if in_cavity:
            stance = np.array([.55, stance[1] - .080]) if near_lip else np.array([.72, stance[1]])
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
                if abs(error[1]) > .15:
                    velocity[0] = min(velocity[0], 0.)
            motion.action[0, 16:] = [*velocity, np.clip(1.5 * heading_error, -.24, .24)]
            if missing >= 7:
                break
            if not motion.hold(10, track=True):
                if motion.finished:
                    break
                motion.start_tracking()
        motion.action[0, 16:] = 0.
        return None

    def grasp(center, heading, surface_z):
        inside_cavity = recover and surface_z > TABLE_HEIGHT + .03
        upright = inside_cavity and near_lip
        if upright:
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
        if inside_cavity:
            # Keep the jaw pointing down into the cavity so the wrist can
            # approach over the rim instead of reaching through its side.
            if upright:
                pinch = (Rotation.from_euler("y", .12) * facing
                         * Rotation.from_euler("y", -np.pi / 2) * Rotation.from_euler("x", np.pi))
            else:
                pinch = facing * Rotation.from_euler("y", .55) * facing.inv() * pinch
                if center[0] > .68:
                    pinch = Rotation.from_euler("y", -.48) * pinch
            center = center.copy()
            center[2] = surface_z + .024
        pinch_height = surface_z + .012
        # In a vertical pinch the target is the midpoint between the open pads.
        jaw_offset = np.array([SPONGE_IN_TOOL[0], 0., 0.]) if upright else SPONGE_IN_TOOL
        contact = center - pinch.apply(jaw_offset) - [0., 0., .004]
        high = contact + [0., 0., .34] if inside_cavity else center + item.apply([-.24, .02, -.34])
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
            pixel = centroids[index]
            fraction = regions[index, cv2.CC_STAT_AREA] / (width * height)
            camera = motion.calibration.cameras(encoders)["right_wrist"]
            return pixel, fraction, camera

        def grasp_alignment(observation):
            nonlocal pinch_height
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
                    trace.append({"tick": motion.tick, "stereo_sponge_m": foam.tolist()})
            if seen is None and observation is not None:
                pixel, fraction, camera = observation
                top = pinch_height + .020 if inside_cavity else surface_z + .030
                projected = camera.pixels_on_plane([pixel], top)[0, :2]
                if (fraction >= .011 and np.isfinite(projected).all()
                        and np.linalg.norm(projected - center[:2]) <= .10):
                    seen = projected
            if seen is None and inside_cavity:
                forward = facing.apply([1., 0., 0.])[:2]
                found = find_table_sponge(*motion.head(), center[:2], forward, surface_z=surface_z,
                                          search_radius=.11, partial=True)
                if found is not None:
                    seen = found[0][:2]
            if seen is None:
                return None
            error = seen - jaw_center[:2]
            trace.append({"tick": motion.tick, "jaw_error_xy_m": error.tolist(),
                          "jaw_height_m": float(jaw_center[2])})
            return error, float(jaw_center[2])

        if inside_cavity and not upright:
            # Set the gripper angle in free space before moving it past the rim.
            parking = np.array([.30, -.43, 1.49])
            orientation = Rotation.from_quat(motion.arm_poses()[1, 3:])
            if not (motion.wrist(1, parking, orientation, 34) and motion.wrist(1, parking, pinch, 68)):
                return False
        if not (motion.wrist(1, high, pinch, 75) and motion.wrist(1, pregrasp, pinch, 46) and motion.hold(16)):
            return False
        # Recheck centering at clearance height. Lateral corrections made
        # during the final descent can push the sponge along the tabletop.
        for _ in range(5 if inside_cavity else 3):
            alignment = grasp_alignment(sponge_at_fingers())
            if alignment is None or np.linalg.norm(alignment[0]) > .085:
                return False
            error = alignment[0]
            if np.linalg.norm(error) <= .014:
                break
            adjustment = np.r_[np.clip(.8 * error, -.025, .025), 0.]
            pregrasp += adjustment
            contact += adjustment
            lift += adjustment
            if not (motion.wrist(1, pregrasp, pinch, 38) and motion.hold(10)):
                return False

        if inside_cavity:
            contact[2] = pinch_height - pinch.apply(jaw_offset)[2]
        if not (motion.wrist(1, contact, pinch, 50) and motion.hold(15)):
            return False
        observed = sponge_at_fingers()
        alignment = grasp_alignment(observed)
        for _ in range(2):
            if alignment is None or np.linalg.norm(alignment[0]) > .040:
                break
            excess = alignment[1] - pinch_height
            if excess <= .008:
                break
            # Add vertical travel when encoder feedback shows that the
            # fingers are still above the sponge after the nominal descent.
            contact[2] -= min(.018, .85 * excess)
            if not (motion.wrist(1, contact, pinch, 32) and motion.hold(14)):
                return False
            observed = sponge_at_fingers()
            alignment = grasp_alignment(observed)
        wrist_confirmed = observed is not None and observed[1] >= .052
        if (alignment is None or np.linalg.norm(alignment[0]) > .040
                or not (wrist_confirmed or inside_cavity)
                or abs(alignment[1] - pinch_height) > .020):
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
        if not (motion.settle_gripper(1, -1., 35) and motion.wrist(1, raised, pinch, 46)
                and motion.wrist(1, lift, item * LIFT_Q, 60) and motion.hold(23)):
            return False
        observed = sponge_at_fingers()
        if observed is not None and observed[1] >= .073 and .45 < motion.grip() < 1.29:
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
        for _ in range(75):
            rgb, camera = motion.head()
            visual = table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT))
            if visual is not None and np.linalg.norm(visual[0] - prior[0]) <= .38:
                prior = visual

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

    reason = "pickup_initialization_failed"
    for attempt, stance in enumerate(PICKUP_STANCES, start=1):
        reason = "sponge_not_visible"
        if recover:
            start = scan_for_sponge(motion, locate_workbench)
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
        aligned = align_sponge(*start, stance)
        if aligned is None:
            break
        (center, sponge_heading), table_heading = aligned
        last_pickup = (motion.pose[:2, :2] @ center[:2] + motion.pose[:2, 2],
                       motion.yaw + table_heading, surface_z)
        trace.append({"tick": motion.tick, "attempt": attempt,
                      "sponge_center_m": center.tolist(), "sponge_heading": sponge_heading, "surface_z_m": surface_z})
        reason = "sponge_grasp_failed"
        if not grasp(center, sponge_heading, surface_z):
            if motion.finished:
                break
            continue
        reason = "sponge_transport_failed"
        if recovery_chamber is not None:
            origin, heading = recovery_chamber
            prior = np.r_[motion.relative_xy(origin), DISK_Z], heading - motion.yaw
            chamber_anchor = find_wipe_chamber(*motion.head(), prior)
            if chamber_anchor is not None:
                reason = "sponge_held_at_chamber"
        elif transport(center, table_heading):
            reason = "sponge_held_at_chamber"
        break

    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    report = {"reason": reason, "steps": motion.tick, "gripper_rad": motion.grip(), "trace": trace}
    (path / "sponge_pickup.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Sponge pickup: {reason} at tick {motion.tick}", flush=True)
    return reason == "sponge_held_at_chamber", motion.finished, chamber_anchor


def wipe_from_table(env, observation, output, *, require_contact_confirmation=True):
    """Pick up, wipe, and return the sponge, resuming from confirmed faces after a drop."""
    completed_faces = set()
    folder = Path(output)
    logs = folder
    faces_at_drop = -1
    while True:
        picked_up, finished, chamber = prepare_sponge(env, observation, logs, recover=faces_at_drop >= 0)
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
        print("Looking for the dropped sponge", flush=True)
