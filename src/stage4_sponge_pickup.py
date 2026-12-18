"""Prepare the wiping handoff by picking up the sponge from the tabletop."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from astra.perception.galbot import read_sensors
from astra.perception.localization import _table
from motion_curves import pointing
from stage2_extract import DISK_Z, find_support, open_chamber_anchor
from stage4_wipe import (
    PRESSES, SHALLOW_PINCH, SPONGE_GRIP_RAD, SPONGE_IN_TOOL, STEEP_PINCH, TABLE_HEIGHT, TABLE_TO_CHAMBER,
    dock_chamber_measurement, find_table_sponge, find_wipe_chamber,
    find_partial_rim, front_heading, held_sponge_mask, sponge_color, table_center_from_chamber,
    table_chamber_estimate, triangulate_held_sponge, wipe_chamber,
)
from workcell_motion import LEFT, WorkcellMotion


SPONGE_TO_TABLE_CENTER = np.array([.48, .37])
CAVITY_FLOOR_Z = DISK_Z - .183
PICKUP_STANCES = ((.620, -.220), (.600, -.255), (.655, -.270))
PICKUP_Q = Rotation.from_quat([-.36, -.039, .929, .077])
LIFT_Q = Rotation.from_quat([-.104, -.247, -.949, -.166])

# Pickup with the left hand, see also SPONGE_IN_HAND.
PINCH_HEIGHT = .225                # of the approach and of the first lift
RESEAT_LIFT = .04                  # m, how high the hand carries the sponge while it turns it on the table
RESEAT_TURN_SPEED, RESEAT_TURN_RATE = .3, .8   # m/s and rad/s of the quarter turn, the sponge in the shallow pinch
# Base-frame poses of the left hand on the way from the lid to the table. They bring the elbow down, away from joint
# limits and from the straight shoulder. The last one is where the hand waits for the robot to get to the table and
# where it returns to with the sponge, so that wiping always starts the same way. The hand passes the first one
# without stopping. (Through it, the arm turns its joints to the posture over the sponge that it had after a stop at
# the one before, at (.424, .424, 1.226) and pointing(-12.3, -85.2, -175.3), within .04 rad, and the busiest joint
# turns half as far: 2.4 s instead of 3.9 s at 1.45 rad/s, as the IK model has it; found by a search over the first
# pose from the postures of five dev runs. It also keeps the hand higher over the chamber, 1.40 m against 1.29 m.)
PINCH_JOINT_SPEED = 1.45                   # rad/s, down around the sponge and up with it (the joints are held to 1.5)
LEFT_READY = ((np.array([.417, .308, 1.401]), Rotation.from_quat([-.24076, -.35054, -.69770, -.57651])),
              (np.array([.430, .201, 1.460]), pointing(-34.3, -41.3, 16.3)))


def pinch_waypoints(center, heading, rolled=False, pinch=STEEP_PINCH):
    """Left wrist above the sponge and around it.

    ``heading`` is either direction of the sponge's long side and ``rolled`` swaps the two fingers.
    """
    return pinch.waypoints(center, heading, rolled, PINCH_HEIGHT)


def reseat_waypoints(center, heading, rolled, turn):
    """Left wrist poses to turn the sponge on the table by a quarter (``turn`` +1 to the left, -1 to the right).

    The hand takes it with the shallow lean, lifts it a little, turns it about its middle and lays it down: above,
    around, lifted, three poses on the turn and down.
    """
    above, around = pinch_waypoints(center, heading, rolled, SHALLOW_PINCH)
    turning = [SHALLOW_PINCH.waypoints(center, heading + turn * np.pi / 2 * u, rolled, RESEAT_LIFT)[0] for u in (1 / 3, 2 / 3, 1.)]
    down = SHALLOW_PINCH.waypoints(center, heading + turn * np.pi / 2, rolled, .003)[0]
    return [above, around, (around[0] + [0., 0., RESEAT_LIFT], around[1]), *turning, down]


def holding_sponge(motion, arm=LEFT):
    """Whether the gripper reading says the jaws hold the sponge (closed on air, they read more)."""
    return SPONGE_GRIP_RAD[0] < motion.grip(arm) < SPONGE_GRIP_RAD[1]


def carry_sponge(motion, arm, waypoints, **options):
    """Behaviour: ``move`` with the sponge in the jaws that stops where they lose it; its value tells whether they
    still hold it at the end."""
    motion.send(arm, waypoints, **options)
    lost = 0
    while not motion._tasks[arm].done:
        lost = 0 if holding_sponge(motion, arm) else lost + 1
        if lost >= 3:
            motion.stay(arm)
            return False
        yield
    return holding_sponge(motion, arm)


def reseat_sponge(motion, outcome, center, heading, rolled, turn, *, arm=LEFT):
    """Behaviour: turn the sponge on the table by a quarter, for a sponge that cannot be taken with the steep lean.

    The hand has to be above it, at the first pose of ``reseat_waypoints``. ``outcome["reseated"]`` tells whether
    it laid the sponge down turned. A sponge that the jaws did not take, or that slipped out of them on the way
    (an eval episode dropped it as the turn set off, and the steep pinch then closed on air where it should have
    been), is left where it is, with the hand raised: the stage 4 pickup looks for it again.
    """
    _, around, lifted, *turning, down = reseat_waypoints(center, heading, rolled, turn)
    motion.grip_to(arm, 1.)
    yield from motion.move(arm, [around], speed=.8)
    yield from motion.until(lambda: motion.arrived(arm, .006, .05), .5)
    yield from close_jaws(motion, arm)
    motion.grip_to(arm, 1.)
    yield from motion.wait(.06)
    outcome["first_grip"] = yield from close_jaws(motion, arm)
    held = holding_sponge(motion, arm)
    if held:
        held = yield from carry_sponge(motion, arm, [lifted], speed=.4)
    if held:
        held = yield from carry_sponge(motion, arm, turning, speed=RESEAT_TURN_SPEED, turn=RESEAT_TURN_RATE)
    outcome["turn_grip"] = motion.grip(arm)
    if not held:
        outcome["dropped"] = True
        motion.grip_to(arm, 1.)
        yield from motion.wait(.2)
        yield from motion.move(arm, [(lifted[0] + [0., 0., .12], lifted[1])], speed=.5)
        return
    yield from motion.move(arm, [down], speed=.3)
    yield from motion.until(lambda: motion.arrived(arm, .006, .05), .4)
    motion.grip_to(arm, 1.)
    yield from motion.wait(.2)
    yield from motion.move(arm, [(down[0] + [0., 0., .06], down[1])], speed=.5)
    outcome["reseated"] = True


# Where the left hand keeps the sponge, relative to the robot, while the right one sets the new part in and closes the
# lid: up on the left, clear of the chamber and of the lid on its way down from every stance on the way.
SPONGE_PARK = (np.array([.10, .70, 1.42]), pointing(-45., 30., 75.))


def put_back_sponge(motion, outcome, center, heading, stance, rolled=False, *, arm=LEFT, pinch=STEEP_PINCH):
    """Behaviour: lay the sponge in the left hand back on the table, black side down, where it was taken from with
    ``pinch``, and raise the hand. The robot goes to ``stance`` (x, y, heading in the chamber frame) for it."""
    above, _ = pinch_waypoints(center, heading, rolled, pinch)
    down = pinch.waypoints(center, heading, rolled, .003)[0]
    motion.travel(*stance, speed=.9, acceleration=2.)
    yield from motion.until(lambda: motion.standing_at(stance, .05), 8.)
    motion.send(arm, [above], speed=1., turn=2.5, joint_speed=1.4)
    yield from motion.until(lambda: motion.standing_at(stance) and motion.arrived(arm, .01, .06), 5.)
    yield from motion.move(arm, [down], speed=.4)
    yield from motion.until(lambda: motion.arrived(arm, .006, .05), .4)
    motion.grip_to(arm, 1.)
    yield from motion.wait(.2)
    yield from motion.move(arm, [above], speed=.8)
    outcome["returned"] = True


def close_jaws(motion, arm):
    """Behaviour: close the hand until the fingers stop; its value is the reading of the gripper."""
    motion.grip_to(arm, -1.)
    yield from motion.wait(.14)
    grip, last = motion.grip(arm), None
    for _ in range(25):
        yield
        grip, last = motion.grip(arm), grip
        if abs(grip - last) < .006:
            break
    return motion.grip(arm)


def pinch_sponge(motion, outcome, center, heading, rolled=False, *, arm=LEFT, pinch=STEEP_PINCH):
    """Behaviour: close the hand around the sponge on the table and lift it.

    The finger that touches first pushes the sponge across and can leave it a little turned between the pads, from
    where it creeps out on the way. So the jaws let go of it once it is in the middle and close on it again.
    """
    above, around = pinch_waypoints(center, heading, rolled, pinch)
    motion.grip_to(arm, 1.)
    yield from motion.move(arm, [around], speed=.8, joint_speed=PINCH_JOINT_SPEED)
    yield from motion.until(lambda: motion.arrived(arm, .006, .05), .5)
    yield from close_jaws(motion, arm)
    motion.grip_to(arm, 1.)
    yield from motion.wait(.06)
    outcome["grip"] = yield from close_jaws(motion, arm)
    yield from motion.move(arm, [above], speed=.8, joint_speed=PINCH_JOINT_SPEED)
    outcome["grip"] = motion.grip(arm)
    outcome["held"] = SPONGE_GRIP_RAD[0] < outcome["grip"] < SPONGE_GRIP_RAD[1]


def pickup_axis(direction, table_heading):
    """Choose an end of the long axis accessible to the right arm from the aisle."""
    relative = (direction - table_heading + np.pi / 2) % np.pi - np.pi / 2
    # A crosswise sponge can be approached from either end. Turning left
    # leaves the right shoulder in the aisle instead of over the table edge.
    if relative < -1.10:
        relative += np.pi
    return relative


def tabletop_pinch_rotation(sponge_heading):
    """Pure-vertical (~8.6 deg) tabletop sponge pinch minimizing roll from Stage 3/4b."""
    facing = Rotation.from_euler("z", sponge_heading)
    cands = (
        Rotation.from_euler("y", -.15) * facing * Rotation.from_euler("y", -np.pi / 2) * Rotation.from_euler("x", np.pi),
        Rotation.from_euler("y", -.15) * facing * Rotation.from_euler("y", -np.pi / 2),
    )
    ref_s3 = Rotation.from_quat([.4822, -.5172, .5172, .4822])
    ref_floor = Rotation.from_quat([.7673, -.291, .4722, .3219])
    return min(cands, key=lambda r: (ref_s3.inv() * r).magnitude() + .35 * (ref_floor.inv() * r).magnitude())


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
    recovery_view = None
    last_pickup = None
    near_lip = False
    tabletop_joint1_limited = False
    tabletop_pregrasp_blocked = False

    def tuck_arms(*, blocking=True):
        targets = [
            (arm, np.array([.19, wrist[1], max(1.32, wrist[2])]), Rotation.from_quat(wrist[3:]))
            for arm, wrist in enumerate(motion.arm_poses())
        ]
        if blocking:
            return motion.wrists(targets, 30)
        motion.start_wrists(targets, 30)
        return True

    def observe_sponge(prediction, forward, *, partial=False, **options):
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
                                heading_tolerance=.090, speed_limit=.55) and motion.finished:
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
        nonlocal recovery_chamber, recovery_view, near_lip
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

    def align_sponge(heading, initial, surface_z, stance, *, preorient_vertical=False):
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
        # Pure-vertical tabletop pickup spins the wrist directly around vertical,
        # eliminating base yaw turning before grasping!
        turn = 0.
        if preorient_vertical and not in_cavity:
            yaw_now = heading - motion.yaw
            canonical = yaw_now + (direction - yaw_now + np.pi / 2) % np.pi - np.pi / 2
            pre_pinch = tabletop_pinch_rotation(canonical)
            # Keep the open right wrist raised and outboard of the head camera's
            # sightline to the sponge while rotating into vertical pinch alignment!
            motion.start_wrists([(1, np.array([.56, -.34, 1.32]), pre_pinch)], 36)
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
                    if not motion.hold(10 if not in_cavity else 15):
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
                            direction = yaw + (direction - yaw + np.pi / 2) % np.pi - np.pi / 2
                            measured = center, direction
                        if preorient_vertical and not motion.finish_wrists():
                            return None
                        return measured, yaw
                    continue
                velocity = np.clip(3.2 * error, [-.36, -.44], [.36, .44]) if not in_cavity else np.clip(2.8 * error, [-.26, -.36], [.26, .36])
                yaw_rate = float(np.clip(2.8 * heading_error, -.48, .48))
                if abs(error[1]) > .15:
                    velocity[0] = min(velocity[0], 0.)
                    # Translate down the aisle while the sponge remains
                    # visible, then correct heading for the final grasp.
                    if not in_cavity:
                        yaw_rate = 0.
            motion.action[0, 16:] = [*velocity, yaw_rate]
            if missing >= 7:
                break
            if not motion.hold(6, track=True):
                if motion.finished:
                    break
                motion.start_tracking()
        motion.action[0, 16:] = 0.
        return None

    def grasp(center, heading, surface_z, attempt, *, preoriented=False):
        nonlocal tabletop_joint1_limited, tabletop_pregrasp_blocked
        inside_cavity = recover and surface_z > TABLE_HEIGHT + .03
        wide_table_stance = not inside_cavity and tabletop_pregrasp_blocked and attempt == len(PICKUP_STANCES)
        side_offset = 0.
        if inside_cavity and recovery_chamber is not None:
            chamber, chamber_heading = recovery_chamber
            cavity_frame = Rotation.from_euler("z", chamber_heading - motion.yaw)
            side_offset = cavity_frame.inv().apply(np.r_[center[:2] - motion.relative_xy(chamber), 0.])[1]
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
        if not inside_cavity:
            # Pure-vertical (~8.6 deg) tabletop pinch with minimal wrist roll from
            # Stage 3's drop pose: eliminates joint1 limits and horizontal slip!
            pinch = tabletop_pinch_rotation(heading)
        if upright:
            tilt = .12 if near_lip else -.28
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
        jaw_offset = np.array([SPONGE_IN_TOOL[0], 0., 0.]) if (upright or not inside_cavity) else SPONGE_IN_TOOL
        contact = center - pinch.apply(jaw_offset) - [0., 0., .008 if not inside_cavity else .004]
        # Approach directly from above so the vertical gripper descends straight onto the sponge.
        high = contact + [0., 0., .30 if inside_cavity or upright else .22]
        if wide_table_stance:
            high = contact + [0., 0., .19]
        pregrasp = contact + [0., 0., .100 if inside_cavity else .070]
        lift = np.array([.28, -.38, 1.45]) if not inside_cavity else center + item.apply([-.246, .046, -.59])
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
            if wide_table_stance or tabletop_joint1_limited or folded:
                # This folded posture drives joint 2 and 3 into their limits
                # on the diagonal approach. A joint 1 stall needs a forward
                # clearance pose and a pitch turn to move the elbow outward.
                wrist = motion.arm_poses()[1]
                if wide_table_stance:
                    aisle = np.array([.38, -.48, 1.46])
                    turn = pinch
                elif tabletop_joint1_limited:
                    aisle = np.array([.44, -.44, 1.44])
                    turn = pinch
                else:
                    aisle = np.array([.28, -.55, 1.47])
                    turn = pinch * Rotation.from_euler("z", -np.pi / 2)
                if not (motion.wrist(1, aisle, Rotation.from_quat(wrist[3:]), 36)
                        and motion.wrist(1, aisle, turn, 52) and motion.hold(10)):
                    return False
                trace.append({"tick": motion.tick, "tabletop_wrist_reoriented": True})
        high_ticks = 30 if preoriented and not inside_cavity else 48
        pregrasp_ticks = 26 if not inside_cavity else 34
        if not (motion.wrist(1, high, pinch, high_ticks) and motion.wrist(1, pregrasp, pinch, pregrasp_ticks) and motion.hold(8)):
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
        if not (motion.wrist(1, contact, pinch, 36) and motion.hold(10)):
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
        if not (motion.settle_gripper(1, -1., 40) and motion.wrist(1, raised, pinch, 34) and motion.hold(6)):
            return False
        before_turn = sponge_at_fingers()
        loaded_grip = motion.grip()
        # Keep the sponge vertically gripped (no LIFT_Q horizontal flip!) while
        # smoothly raising to the outboard carry pose so base acceleration pushes
        # into the finger pads instead of out the open tips.
        if not (motion.wrist(1, lift, pinch, 42) and motion.hold(8)):
            return False
        observed = sponge_at_fingers()
        ratio_before = 0. if before_turn is None else before_turn[1]
        ratio_after = 0. if observed is None else observed[1]
        final_grip = motion.grip()
        trace.append({"tick": motion.tick, "lifted_sponge_image_fraction": ratio_before,
                      "transport_sponge_image_fraction": ratio_after, "transport_gripper_rad": final_grip})
        retained = ratio_before >= .055 and abs(loaded_grip - final_grip) <= .055
        if .45 < final_grip < 1.38 and (ratio_after >= .065 or retained):
            return True

        # Return a shallow grip to the tabletop before trying again.
        if not motion.finished and observed is not None and observed[1] >= .025 and motion.grip() < 1.67:
            if not motion.wrist(1, pregrasp, pinch, 60) or not motion.wrist(1, contact, pinch, 46):
                return False
        motion.settle_gripper(1, 1., 24)
        return False

    def transport(sponge, table_heading):
        nonlocal chamber_anchor
        # Vertically carried sponge resists horizontal shear cleanly; use
        # smooth slew-limited base velocity to cruise briskly to the chamber.
        slew = np.array([.012, .012, .024])

        def step_slew(desired, ticks):
            desired = np.asarray(desired, dtype=float)
            for _ in range(ticks):
                cur = np.asarray(motion.action[0, 16:], dtype=float)
                motion.action[0, 16:] = cur + np.clip(desired - cur, -slew, slew)
                if not motion.step() or not .45 < motion.grip() < 1.58:
                    return False
            return True

        if not step_slew([-.26, 0., 0.], 34):
            motion.action[0, 16:] = 0.
            return False
        room = Rotation.from_euler("z", table_heading)
        shift = room.apply([*(TABLE_TO_CHAMBER + SPONGE_TO_TABLE_CENTER), 0.])
        position = np.r_[sponge[:2] + shift[:2] + [.15, 0.], DISK_Z]
        prior = position, table_heading
        for sample in range(90):
            rgb, camera = motion.head()
            visual = table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT))
            if visual is not None:
                if np.linalg.norm(visual[0] - prior[0]) <= .38:
                    prior = visual
                elif sample % 5 == 0:
                    corrected = dock_chamber_measurement(rgb, camera, *visual, reacquire=True)
                    if corrected is not None and np.linalg.norm(corrected[0][:2] - visual[0][:2]) <= .11:
                        prior = corrected
                        trace.append({"tick": motion.tick, "transport_corrected_chamber_m": corrected[0].tolist(),
                                      "chamber_yaw_rad": corrected[1]})

            center, heading = prior
            support = find_support(rgb, camera, center[:2]) if abs(center[1]) <= .52 else None
            if support is not None and .70 <= support[0] <= .98 and -.22 <= support[1] <= .24 and abs(heading) < .20:
                if not step_slew([0., 0., 0.], 24):
                    motion.action[0, 16:] = 0.
                    return False
                motion.action[0, 16:] = 0.
                if not motion.hold(8):
                    return False
                anchor = find_wipe_chamber(*motion.head(), (np.r_[support, center[2]], heading))
                if anchor is not None:
                    chamber_anchor = anchor
                    trace.append({"tick": motion.tick, "chamber_seen_m": anchor[0].tolist(),
                                  "chamber_yaw_rad": anchor[1]})
                    return .45 < motion.grip() < 1.58

            desired = Rotation.from_euler("z", heading).apply([.84, .04, 0.])[:2]
            error = center[:2] - desired
            speed = np.clip(2.2 * error, [-.26, -.34], [.26, .34])
            if abs(error[1]) > .20:
                speed[0] = min(speed[0], 0.)
            yaw_rate = float(np.clip(2.2 * heading, -.28, .28))
            if not step_slew([*speed, yaw_rate], 8):
                break
            turn = Rotation.from_euler("z", -.16 * yaw_rate)
            position = center - np.r_[.16 * speed, 0.]
            position[:2] = turn.apply(position)[:2]
            prior = position, heading - .16 * yaw_rate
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
        direct_from_box = False
        if recover:
            if change_recovery_view:
                start = recover_viewpoint()
            else:
                start = scan_for_sponge(motion, locate_workbench)
            if start is None and attempt == 1:
                start = recover_viewpoint()
        else:
            # Right after Stage 3 drops the disk vertically into the box, the open
            # right gripper is already raised above the box — skip resetting arms
            # and directly locate/pickup the sponge!
            right_arm = motion.arm_poses()[1]
            direct_from_box = attempt == 1 and right_arm[2] >= 1.20 and motion.grip() < .20
            if not direct_from_box:
                tuck_arms(blocking=False)
            start = locate_workbench()
            if start is None and motion.drive(motion.pose[:2, 2] + motion.pose[:2, :2] @ [-.18, 0.], motion.yaw):
                start = locate_workbench()
            if not direct_from_box and not motion.finish_wrists():
                break
        if start is None:
            break
        reason = "sponge_approach_failed"
        surface_z = start[2]
        if recover:
            trace.append({"tick": motion.tick, "recovery_observed_sponge_m": start[1][0].tolist(),
                          "surface_z_m": surface_z, "view_heading": start[0] - motion.yaw})
        known = start[1][0][:2]
        last_pickup = motion.pose[:2, :2] @ known + motion.pose[:2, 2], start[0], surface_z
        if not recover and tabletop_pregrasp_blocked and attempt == len(PICKUP_STANCES):
            stance = (.66, -.38)
            trace.append({"tick": motion.tick, "wider_tabletop_pickup_stance_m": list(stance)})
        aligned = align_sponge(*start, stance, preorient_vertical=direct_from_box)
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
        if not grasp(center, sponge_heading, surface_z, attempt, preoriented=direct_from_box):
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


def wipe_from_table(env, observation, output, *, require_contact_confirmation=True,
                    require_sponge_return=True, chamber_view=None):
    """Pick up, wipe, and return the sponge, resuming from confirmed faces after a drop."""
    completed_faces = set()
    swept_faces = set()
    folder = Path(output)
    logs = folder
    faces_at_drop = -1
    transport_retried = False

    def best_effort_handoff(current_observation):
        motion = WorkcellMotion(env, current_observation)
        motion.action[0, 16:] = 0.
        motion.settle_gripper(1, 1., 24)
        actual = motion.arm_poses()[1]
        orientation = Rotation.from_quat(actual[3:])
        raised = np.array([min(actual[0], .25), actual[1], max(1.465, actual[2])])
        motion.wrist(1, raised, orientation, 45)
        # Park outboard and below head-camera sightline so the replacement tray stays visible.
        parked = np.array([.18, min(actual[1], -.42), 1.24])
        motion.wrist(1, parked, orientation, 55)
        motion.hold(18)
        print(f"Wipe: continuing to Stage 5 without sponge return ({len(swept_faces)} swept faces)",
              flush=True)
        return not motion.finished, motion.finished

    def last_pickup_reason(report_dir):
        report_file = Path(report_dir) / "sponge_pickup.json"
        if not report_file.is_file():
            return None
        try:
            return json.loads(report_file.read_text()).get("reason")
        except (OSError, json.JSONDecodeError):
            return None

    def record_unconfirmed_faces(report_dir):
        wipe_file = Path(report_dir) / "wipe.json"
        if not wipe_file.is_file():
            return
        try:
            swept_faces.update(json.loads(wipe_file.read_text()).get("unconfirmed_faces") or ())
        except (OSError, json.JSONDecodeError):
            pass

    while True:
        picked_up, finished, chamber = prepare_sponge(
            env, observation, logs, recover=faces_at_drop >= 0, chamber_view=chamber_view if faces_at_drop < 0 else None,
        )
        if finished:
            return False, True
        if not picked_up:
            if faces_at_drop < 0 and not transport_retried and last_pickup_reason(logs) == "sponge_transport_failed":
                # If the sponge slipped out during transport, try one recovery pickup.
                transport_retried = True
                logs = folder / "recover_after_transport"
                faces_at_drop = 0
                observation = env.observation
                print("Sponge slipped during transport; attempting recovery grasp", flush=True)
                continue
            if not require_sponge_return and len(swept_faces) >= 4:
                return best_effort_handoff(env.observation)
            return False, False
        cleaned, finished = wipe_chamber(
            env, env.observation, logs, chamber_anchor=chamber, completed_faces=completed_faces,
            require_contact_confirmation=require_contact_confirmation,
            require_sponge_return=require_sponge_return,
        )
        swept_faces.update(completed_faces)
        record_unconfirmed_faces(logs)
        if cleaned or finished:
            return cleaned, finished

        motion = WorkcellMotion(env, env.observation)
        if .15 < motion.grip() < 1.67 or len(completed_faces) == faces_at_drop:
            if not require_sponge_return and len(swept_faces) >= 4:
                return best_effort_handoff(motion.observation)
            return False, False
        # A new drop after another confirmed contact can be recovered. Stop
        # if the same stroke drops the sponge again without making progress.
        logs = folder / ("recover_sponge" if faces_at_drop < 0 else f"recover_sponge_after_{len(completed_faces)}")
        faces_at_drop = len(completed_faces)
        observation = motion.observation
        print("Locating the sponge for another grasp", flush=True)
