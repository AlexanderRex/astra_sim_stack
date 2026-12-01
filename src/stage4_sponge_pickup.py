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
    SPONGE_IN_TOOL, TABLE_HEIGHT, TABLE_TO_CHAMBER, find_table_sponge, find_wipe_chamber,
    front_heading, sponge_color, table_center_from_chamber, table_chamber_estimate, wipe_chamber,
)
from workcell_motion import WorkcellMotion


SPONGE_TO_TABLE_CENTER = np.array([.48, .37])
CAVITY_FLOOR_Z = DISK_Z - .183
PICKUP_STANCES = ((.64, -.20), (.615, -.246), (.606, -.294))
PICKUP_Q = Rotation.from_quat([-.36, -.039, .929, .077])
LIFT_Q = Rotation.from_quat([-.104, -.247, -.949, -.166])


def prepare_sponge(env, observation, output, *, recover=False, chamber_view=None):
    """Pick up the sponge from the workbench and bring it to the chamber."""
    motion = WorkcellMotion(env, observation)
    trace = []
    chamber_anchor = None
    recovery_chamber = None
    last_pickup = None

    def tuck_arms():
        arms = motion.arm_poses()
        for arm, wrist in enumerate(arms):
            q = Rotation.from_quat(wrist[3:])
            position = np.array([.19, wrist[1], max(1.32, wrist[2])])
            if not motion.wrist(arm, position, q, 60):
                return False
        return True

    def locate_sponge(table_center, heading):
        angle = heading - motion.yaw
        frame = Rotation.from_euler("z", angle).as_matrix()[:2, :2]
        prediction = motion.relative_xy(table_center) - frame @ SPONGE_TO_TABLE_CENTER
        return find_table_sponge(*motion.head(), prediction, frame[:, 0])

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
        nonlocal recovery_chamber
        rgb, camera = motion.head()
        if last_pickup is not None:
            position, heading, surface_z = last_pickup
            yaw = heading - motion.yaw
            forward = np.array([np.cos(yaw), np.sin(yaw)])
            sponge = find_table_sponge(rgb, camera, motion.relative_xy(position), forward,
                                       surface_z=surface_z, search_radius=.13, partial=True)
            if sponge is not None:
                return heading, sponge, surface_z
        if recover:
            candidate = find_wipe_chamber(rgb, camera)
            if candidate is None:
                rim = open_chamber_anchor(rgb, camera, max_rim_slope=.65, max_lateral=.48)
                if rim is not None:
                    candidate = find_wipe_chamber(rgb, camera, rim)
            if candidate is not None:
                center, heading = candidate
                turn = Rotation.from_euler("z", heading).as_matrix()[:2, :2]
                sponge = find_table_sponge(rgb, camera, center[:2], turn[:, 0],
                                           surface_z=CAVITY_FLOOR_Z, search_radius=.40, partial=True)
                if sponge is not None and np.all(np.abs(turn.T @ (sponge[0][:2] - center[:2])) < [.36, .37]):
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
        turn = 0.
        if not in_cavity:
            turn = np.clip((direction + motion.yaw - heading + np.pi) % (2. * np.pi) - np.pi, -.32, .32)
        motion.start_tracking()
        missing = 0
        for sample in range(58):
            rgb, camera = motion.head()
            if sample % 6 == 0 and not in_cavity:
                table = _table(rgb, camera, TABLE_HEIGHT)
                if table is not None:
                    heading = motion.yaw + front_heading(table.yaw_rad)
            yaw = heading - motion.yaw
            frame = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
            prediction = motion.relative_xy(position)
            result = find_table_sponge(rgb, camera, prediction, frame[:, 0], surface_z=surface_z,
                                       partial=last_pickup is not None or recover)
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
                if np.linalg.norm(error) <= .020 and abs(yaw + turn) <= .10:
                    motion.action[0, 16:] = 0.
                    if not motion.hold(15):
                        return None
                    measured = find_table_sponge(*motion.head(), center[:2], frame[:, 0], surface_z=surface_z,
                                                 partial=last_pickup is not None or recover)
                    if measured is not None and np.linalg.norm(measured[0][:2] - stance) <= .028:
                        return measured, yaw
                    continue
                velocity = np.clip(1.7 * error, [-.115, -.17], [.115, .17])
                if abs(error[1]) > .15:
                    velocity[0] = min(velocity[0], 0.)
            motion.action[0, 16:] = [*velocity, np.clip(1.5 * (yaw + turn), -.24, .24)]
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
        facing = Rotation.from_euler("z", heading)
        item = facing * Rotation.from_euler("x", np.pi)
        pinch = item * PICKUP_Q
        if inside_cavity:
            # Keep the jaw pointing down into the cavity so the wrist can
            # approach over the rim instead of reaching through its side.
            pinch = facing * Rotation.from_euler("y", .55) * facing.inv() * pinch
            center = center.copy()
            center[2] = surface_z + .024
        contact = center - pinch.apply(SPONGE_IN_TOOL) - [0., 0., .004]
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
            seen = None
            if observation is not None:
                pixel, fraction, camera = observation
                projected = camera.pixels_on_plane([pixel], surface_z + .030)[0, :2]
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
            wrist = motion.arm_poses()[1]
            jaw_center = wrist[:3] + Rotation.from_quat(wrist[3:]).apply(SPONGE_IN_TOOL)
            error = seen - jaw_center[:2]
            trace.append({"tick": motion.tick, "jaw_error_xy_m": error.tolist(),
                          "jaw_height_m": float(jaw_center[2])})
            return error, float(jaw_center[2])

        if inside_cavity:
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

        if not (motion.wrist(1, contact, pinch, 50) and motion.hold(15)):
            return False
        observed = sponge_at_fingers()
        alignment = grasp_alignment(observed)
        for _ in range(2):
            if alignment is None or np.linalg.norm(alignment[0]) > .040:
                break
            excess = alignment[1] - (surface_z + .012)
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
                or not surface_z - .008 <= alignment[1] <= surface_z + .032):
            motion.wrist(1, pregrasp, pinch, 40)
            return False
        raised = contact + [0., 0., .360 if inside_cavity else .140]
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
        if not tuck_arms() or not motion.hold(16):
            break
        reason = "sponge_not_visible"
        start = locate_workbench()
        if start is None and motion.drive(motion.pose[:2, 2] + motion.pose[:2, :2] @ [-.18, 0.], motion.yaw):
            start = locate_workbench()
        if start is None:
            break
        reason = "sponge_approach_failed"
        surface_z = start[2]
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
    """Pick up, wipe, and return the sponge, with one camera-guided regrasp."""
    completed_faces = set()
    folder = Path(output)
    for attempt in range(2):
        logs = folder if attempt == 0 else folder / "recover_sponge"
        picked_up, finished, chamber = prepare_sponge(env, observation, logs, recover=attempt > 0)
        if not picked_up or finished:
            return False, finished
        cleaned, finished = wipe_chamber(
            env, env.observation, logs, chamber_anchor=chamber, completed_faces=completed_faces,
            require_contact_confirmation=require_contact_confirmation,
        )
        if cleaned or finished or attempt == 1:
            return cleaned, finished

        motion = WorkcellMotion(env, env.observation)
        if motion.grip() < 1.67:
            return False, False
        actual = motion.arm_poses()[1]
        raised = [*actual[:2], max(actual[2], 1.43)]
        if not motion.wrist(1, raised, Rotation.from_quat(actual[3:]), 55):
            return False, motion.finished
        observation = motion.observation
        print("Recovering the sponge from the visible cavity", flush=True)
    return False, False
