"""Pick up the replacement disk and install it in the open chamber."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from astra.perception.localization import _table
from motion_curves import circling, pose_matrix, rounded_curve, seen_from, smooth, wrap, wrist_at
from stage1_rgb_push import closed_lid_anchor, raised_lid_angle
from stage2_extract import (
    HANDLE_TIP_Z,
    PART_GRASP,
    PART_HELD_RAD,
    DISK_Z,
    GRIPPER_TIP,
    VERTICAL_DISK_CENTER,
    VERTICAL_GRASP_QUAT,
    VERTICAL_HANDLE_TIP,
    find_lifted_disk,
    find_partial_rim,
    find_support,
    fit_circle,
    open_chamber_anchor,
    lift_out_part,
)
from stage3_pack import box_center
from stage4_wipe import TABLE_HEIGHT, TABLE_TO_CHAMBER, front_heading, table_center_from_chamber
from workcell_motion import WorkcellMotion


TRAY_FROM_TABLE = np.array([-.432, -.010])
REPLACEMENT_Z = .733
PICKUP_STANCE = np.array([.532, -.128])
INSTALL_STANCE = np.array([.678, -.150])
# Pure vertical pickup & drop-off orientations (~13 deg from straight down,
# jaws closing front-to-back perpendicular to the left-right handle bar).
INSERT_Q = Rotation.from_quat(VERTICAL_GRASP_QUAT)
SEATED_Q = INSERT_Q
# +2.2 cm above seat so above_seat sits at DISK_Z + 1.2 cm and final target seats cleanly.
INSERT_OFFSET = np.array([-.056, 0., .324])
_VERT_Q = tuple(float(v) for v in VERTICAL_GRASP_QUAT)
TRAY_GRASP = (
    ((-.062, 0., .475), _VERT_Q, 34),
    ((-.062, 0., .370), _VERT_Q, 22),
    ((-.062, 0., .290), _VERT_Q, 22),
)
TRAY_LIFT = (
    ((-.056, 0., .345), _VERT_Q, 18),
    ((-.056, 0., .470), _VERT_Q, 22),
    ((-.080, -.090, .640), _VERT_Q, 36),
)

# The new part lies in its box 22 cm lower than the old one does in the chamber.
NEW_PART_TIP_Z = HANDLE_TIP_Z - .2235
OVER_WALL_TIP_Z = 1.24             # carries a held part over the chamber wall


# While the left hand wipes the chamber, the right one waits open over the new part, which it takes once the wiping
# is done. It may wait turned any way about the vertical, but its jaws have to close across the handle bar.
WAIT_TURNS = tuple(range(-140, 81, 20))
TAKE_TURNS = (-40, -20, 0, 20)
TAKE_END_TURNS = (-20, 0, 20)      # of the part over the support, to choose the turn to take it with
TAKE_SHOULDER_ALLOWANCE = np.deg2rad(3.)


def new_part_poses(tray, turn):
    """Wrist poses over the new part, around its handle, and up out of its box along a path that bends away from the
    chamber wall: the part just fits between the box and the chamber."""
    rotation = Rotation.from_euler("z", turn, degrees=True) * PART_GRASP
    places = ([*tray, NEW_PART_TIP_Z + .15], [*tray, NEW_PART_TIP_Z], [tray[0], tray[1] - .05, 1.02],
              [tray[0], tray[1] - .05, OVER_WALL_TIP_Z])
    return [(wrist_at(place, rotation), rotation) for place in places]


def new_part_turn(motion, tray, stance, *, take=False):
    """How to turn the hand over the new part for the right arm at ``stance``; with ``take`` also to take it and carry
    it on over the support (see carry_way)."""
    rooms = {}
    for turn in TAKE_TURNS if take else WAIT_TURNS:
        poses = new_part_poses(tray, turn)
        room, travel, (angles, _) = motion.rehearse(1, poses[:2] if take else poses[:1], stance=stance)
        if take and room > -.5:
            # The way down to the part passes near the straight shoulder whichever way the hand turns: what tells
            # the turns apart is the room on the carry after it.
            carry = carry_over(motion, poses[1], stance, INSTALL_STANCE_IN_CHAMBER, TAKE_END_TURNS, angles)[1]
            room = min(room + TAKE_SHOULDER_ALLOWANCE, carry)
        rooms[turn] = min(np.rad2deg(room), 20.) - 2. * max(travel - 3., 0.)
    return max(rooms, key=rooms.get)


def wait_over_new_part(motion, tray, stance, *, take=False):
    """Send the open right hand over the new part, where it stays while the robot goes to ``stance``; returns the
    turn of the hand (see new_part_turn)."""
    turn = new_part_turn(motion, tray, stance, take=take)
    motion.grip_to(1, 1.)
    motion.send(1, new_part_poses(tray, turn)[:1], speed=.9, turn=1.5)
    return turn


def lower_around_new_part(motion, tray, turn):
    """Behaviour: take the open right hand, waiting over the new part, down around its handle, ready to close."""
    yield from motion.until(lambda: motion.arrived(1, .015, .15), 1.)
    motion.send(1, new_part_poses(tray, turn)[1:2], speed=.5)


def reach_over_new_part(motion, tray, stance):
    """Behaviour: bring the open right hand over the new part while the robot is on its way to ``stance``."""
    turn = new_part_turn(motion, tray, stance)
    motion.grip_to(1, 1.)
    # Relative to the robot until it stands there: the part may be out of reach on the way.
    motion.send(1, [seen_from(stance, new_part_poses(tray, turn)[0])], frame="base", speed=.9)
    yield from motion.until(lambda: motion.standing_at(stance), 8.)
    motion.send(1, new_part_poses(tray, turn)[:1], speed=.5, turn=1.)
    return turn


# With the part, the hand goes on over the chamber wall to above the support in one move, while the robot goes to
# where it sets the part in: straight up out of the box, bending away from the wall as before, up over it and on over
# the support. At the end of the rise it makes sure that it holds the part; the robot sets off only after that.
CARRY_RISE = .13                   # m, straight up out of the box (its rim is 4 cm above the part)
CARRY_CORNER = (.07, .09)          # m; the hand turns from rising to crossing the wall that far below and beside the top
CARRY_SHARES = (.25, .5, .75)      # see rounded_curve: round the corners off widely
PRELIFT = True                     # rise straight up out of the box while the sponge is still in the chamber
CARRY_RATE = .7                    # of the way per second at most
CARRY_JOINT_SPEED = 1.4            # rad/s
# The robot turns no faster than that (rad/s) and speeds its turn up or down no faster than that (rad/s^2), as on its
# own moves (see BaseCurve): pushed harder it falls behind, and the arm, making up for it, swings the part about.
CARRY_BASE_TURN, CARRY_BASE_SPIN = .9, 2.5
# Once the part is out of its box the robot turns to the heading it installs from, early on the way and a little
# past it and back. Turning along with the whole way, as it goes there, the arm winds up on the way up and the
# wrist runs into its joint limit at speed: the jolt can shake the part loose. The turn is done at the first share of
# the way and goes the second share past.
CARRY_TURN = (.25, .4)
CARRY_END_TURNS = tuple(range(-40, 41, 10))    # deg, of the part over the support, as in turn_part_for
CARRY_SAMPLES = 61                             # along the way, to rehearse it
# The hand slows down evenly along the last leg, over the wall to above the support, and comes there already on its
# way down, at that share of its speed across: it goes on down to set the part in without stopping over the support.
CARRY_SINK = .25
# The hand comes over the support this high, not at OVER_WALL_TIP_Z: from where it crosses the wall it is already on
# its way down, over the whole last leg, so the way down to set the part in is shorter and slower (SET_DOWN_SPEED). The
# fingertips cross the chamber rim (1.12) some 5 cm over it, and the part rides 2 cm above them. None: OVER_WALL_TIP_Z.
CARRY_END_TIP_Z = 1.12


def carry_end_tip_z():
    return OVER_WALL_TIP_Z if CARRY_END_TIP_Z is None else CARRY_END_TIP_Z


def carry_way(start, over, here, stance):
    """The way from ``start`` (the right wrist around the handle of the new part in its box) to ``over`` (a wrist pose
    over the support), as functions of one variable from 0 to 1: the wrist (position, rotation in the chamber frame)
    and the stance, from ``here`` to ``stance``. Also the value of the variable at the end of the rise."""
    rotation = start[1]
    tip = start[0] - wrist_at(np.zeros(3), rotation)
    down, aside = CARRY_CORNER
    tips = (tip + [0., 0., CARRY_RISE], [tip[0], tip[1] - .05, 1.02], [tip[0], tip[1] - .05, OVER_WALL_TIP_Z - down])
    top = np.r_[tip[:2] + [0., -.05], OVER_WALL_TIP_Z]
    across = over[0] - wrist_at(np.zeros(3), over[1]) - top
    tips += (top + aside * across / np.linalg.norm(across),)
    curve, passing = rounded_curve([start, *[(wrist_at(place, rotation), rotation) for place in tips], over],
                                   CARRY_SHARES, end_velocity=(0., 0., -CARRY_SINK), brake=True)
    risen = passing[1] / passing[-1]
    here = np.asarray(here, dtype=float)
    shift = np.r_[np.asarray(stance[:2]) - here[:2], wrap(stance[2] - here[2])]
    done, past = CARRY_TURN

    def base(u):
        turned = (1. + past) * smooth(u, risen, done) - past * smooth(u, done, 1.)
        return np.r_[here[:2] + smooth(u, risen, 1.) * shift[:2], here[2] + turned * shift[2]]

    def wrist(u):
        pose = curve.at(u * curve.duration)
        return pose[:3, 3], Rotation.from_matrix(pose[:3, :3])

    return wrist, base, risen


def carry_room(motion, start, over, here, stance, angles=None):
    """Joint room (rad, see WorkcellMotion.rehearse_way) of the right arm on the carry from ``start`` to ``over`` (see
    carry_way) and on down to set the part on its support, from the joint angles ``angles`` (by default the measured
    ones)."""
    wrist, base, _ = carry_way(start, over, here, stance)
    way = np.linspace(0., 1., CARRY_SAMPLES)
    down = np.linspace(carry_end_tip_z(), SET_DOWN_TIP_Z, 6)[1:]
    poses = [pose_matrix(*wrist(u)) for u in way] + [pose_matrix(wrist_at([0., 0., z], over[1]), over[1]) for z in down]
    return motion.rehearse_way(1, poses, [base(u) for u in way] + [stance] * len(down), angles)[0]


def carry_over(motion, start, here, stance, turns=CARRY_END_TURNS, angles=None):
    """Wrist pose over the support to carry the part to from ``start`` (see carry_way): of the ``turns`` of the part,
    the one that leaves the arm the most joint room on the way. Also that room (rad)."""
    options = []
    for turn in turns:
        rotation = Rotation.from_euler("z", turn, degrees=True) * PART_GRASP
        over = (wrist_at([0., 0., carry_end_tip_z()], rotation), rotation)
        room = carry_room(motion, start, over, here, stance, angles)
        options.append((round(float(np.rad2deg(room))), -abs(turn), room, over))
    best = max(options, key=lambda option: option[:2])
    return best[3], best[2]


def take_new_part(motion, outcome, tray, turn, *, stance=None, clear=None, lowered=False):
    """Behaviour: take the new part out of its box with the right hand waiting over it, turned by ``turn``, and raise
    it above the chamber wall. ``outcome["held"]`` tells whether the hand has it.

    With a ``stance``, the hand carries the part on over the support in the chamber in the same move while the robot
    goes to ``stance``, once ``clear()``; the value of the behaviour is then the wrist pose it ends at (for
    install_new_part), else None. (If ``clear()`` does not come true in time, the hand raises the part as without a
    ``stance``.)
    """
    if turn not in TAKE_TURNS:
        turn, lowered = wait_over_new_part(motion, tray, motion.stance, take=True), False
    outcome["take_turn_deg"] = turn
    above, around, *up = new_part_poses(tray, turn)
    # Roughly over the part is enough: the hand goes down to it from there and settles before it closes.
    yield from motion.until(lambda: motion.arrived(1, .015, .15), 1.)
    if stance is None:
        yield from lift_out_part(motion, outcome, center=tray, tip_z=NEW_PART_TIP_Z, rotation=around[1], approach=.15,
                                 rise=.12)
        if outcome["held"]:
            yield from motion.move(1, [(position, None) for position, _ in up], speed=.8)
        return
    for _ in range(2):
        yield from lift_out_part(motion, outcome, center=tray, tip_z=NEW_PART_TIP_Z, rotation=around[1], approach=.15,
                                 rise=None, first_approach=0. if lowered else None)
        lowered = False
        if not outcome["held"]:
            return None
        lifted = None
        if PRELIFT and clear is not None and not clear():
            # Up the first, straight leg of the carry at once, while the sponge leaves the chamber; the carry then
            # goes on from there along the same way.
            grasp = motion.reference(1)
            grasp = (grasp[:3, 3], Rotation.from_matrix(grasp[:3, :3]))
            planned = carry_over(motion, grasp, motion.stance, stance)
            way = carry_way(grasp, planned[0], motion.stance, stance)
            yield from motion.sweep(0., way[2], CARRY_RATE, arms={1: way[0]}, joint_speed=CARRY_JOINT_SPEED)
            lifted = grasp, planned, way
        if clear is not None and not (yield from motion.until(clear, 4.)):
            tip = motion.reference(1)[:3, 3] - wrist_at(np.zeros(3), around[1])
            yield from motion.move(1, [(wrist_at(tip + [0., 0., .12], around[1]), None),
                                       *[(position, None) for position, _ in up]], speed=.8)
            return None
        if lifted is None:
            start = motion.reference(1)
            start = (start[:3, 3], Rotation.from_matrix(start[:3, :3]))
            over, room = carry_over(motion, start, motion.stance, stance)
            wrist, base, risen = carry_way(start, over, motion.stance, stance)
        else:
            start, (over, room), (wrist, base, risen) = lifted
        outcome["carry_room_deg"] = round(float(np.rad2deg(room)), 1)
        outcome["carry_turn_deg"] = round(float(np.rad2deg((over[1] * PART_GRASP.inv()).as_rotvec()[2])))
        outcome["prelifted"] = lifted is not None

        def slipped(u):
            if u < risen or "carry_grip" in outcome:
                return False
            outcome["carry_grip"] = outcome["grip"] = motion.grip(1)
            return not .15 < outcome["grip"] < PART_HELD_RAD

        # Not slowing down toward the end of the way: the hand does so along it (see CARRY_SINK).
        end = yield from motion.sweep(0. if lifted is None else risen, 1., CARRY_RATE, arms={1: wrist}, base=base, joint_speed=CARRY_JOINT_SPEED,
                                      final=CARRY_RATE, stop=slipped, base_turn=CARRY_BASE_TURN,
                                      base_spin=CARRY_BASE_SPIN)
        motion.stay(1)
        if end >= 1.:
            outcome["carried"] = True
            return over
        # The part slipped out of the fingers on the way up, before the robot set off: take it again.
        outcome["held"] = False
        outcome.pop("carry_grip")
        motion.carry(1, False)


def turn_part_for(motion, place, stance, *, height=OVER_WALL_TIP_Z):
    """Wrist pose that holds the part over ``place``, with the handle turned to suit the right arm at ``stance``."""
    options = []
    for turn in np.arange(-80., 61., 20.):
        rotation = Rotation.from_euler("z", turn, degrees=True) * PART_GRASP
        pose = wrist_at([*place, height], rotation), rotation
        room, travel, _ = motion.rehearse(1, [pose], stance=stance)
        options.append((min(np.rad2deg(room), 25.) - 4. * travel, turn, pose))
    return max(options, key=lambda option: option[:2])[2]


# Setting the new part in with the right hand, from in front of the chamber, as the old one came out.
INSTALL_STANCE_IN_CHAMBER = np.array([-.543, .062, 0.])     # x, y, heading (rad) in the chamber frame
SEAT_TIP_Z = HANDLE_TIP_Z + .004   # fingertips on the handle of a part resting on its support
# As a part hangs from the fingers, it touches its support with the fingertips 15 to 23 mm higher than that. The
# hand stops at about that height and lets go: lower down it pushes the part onto the support and the fingers slide
# up the handle until the part tips over.
SET_DOWN_TIP_Z = SEAT_TIP_Z + .019
SET_DOWN_BLEND_SHARE = .93     # of the fast way down after which the slow last bit takes over, at about its speed
SET_DOWN_SPEED = .5            # m/s, the fast way down
# The hole of the part leaves its post 3-5 mm all round, and the part comes down some 4 mm (sd, each way) off it: more
# than 4-5 mm off it sat on top of the post, tilted. Before it lets go, the hand takes the part once round a small
# circle, a little lower than where it set it down (see motion_curves.circling): where the hole comes over the post,
# the part goes down over it. The circle covers parts up to some 12 mm off; the part moves about half as far as the
# hand where it drags on the post top. (Stopping the circle where the fingertips come down let go of parts that had
# only tipped off the post top.) It seated the part flat 86% of the time against 63% without it, but a part tilted
# on the post top is still placed (its centre is well within 5 cm of where the old one was), and no part has failed
# to be placed for want of it. Once it tipped a part up 22 deg on the post top instead, and the hand lifted that one
# out of the chamber as it went up. It is left out, which saves 1.2 s.
SEAT_CIRCLE_RADIUS = 0.        # m; 0 for none (.008 to seat the part flat more often)
SEAT_CIRCLE_DROP = .008        # m
SEAT_CIRCLE_SECONDS = .9
# Letting go: the hand sets off up shortly after the fingers start to open, unless the part turned in them (the
# reading closes further than when it was carried, up to 1.627 rad; a part tipped 22 deg on the post top read
# 1.680 and was lifted out of the chamber by a hand that went up .15 s after letting go at .9 m/s): then it waits
# longer and goes up slower, as it did before.
RELEASE_SECONDS, RELEASE_RISE_SPEED = .15, .9
TURNED_PART_GRIP = 1.635                # rad
TURNED_RELEASE_SECONDS, TURNED_RISE_SPEED = .25, .6
LEAVE_RAISE = .10                       # m, the rise the lid closing would otherwise start with (stage6_close.SIDE_RAISE)
SINKING_SPEED = .03            # m/s down, at least, of a hand that comes over the support to go on down
SINKING_STANCE_ERROR = .03     # m (+ .4 m/rad of heading), at most, of the robot from where it sets the part in then


def install_new_part(motion, outcome, *, stance=INSTALL_STANCE_IN_CHAMBER, over=None, leave=None):
    """Behaviour: set the new part in the right hand on the support in the chamber, let go of it and raise the hand.

    The robot has to be on its way to ``stance``. ``over`` is the wrist pose over the support that the hand has been
    sent to already, if it has. If the hand has just come there on its way down (see take_new_part) with the robot
    about there, it goes straight on down. With ``leave``, called once the hand has let go and sets off up (unless
    the part turned in the fingers), the behaviour ends there: the hand goes on up LEAVE_RAISE higher than it
    otherwise would, while whatever ``leave`` started (the robot on its way to close the lid) gets under way;
    ``outcome["rising"]`` tells whether it did.
    """
    if over is None:
        over = turn_part_for(motion, (0., 0.), stance)
        motion.send(1, [over], speed=.8, turn=1.5)
        sinking = False
    else:
        sinking = motion.velocity(1)[2] < -SINKING_SPEED and motion.standing_at(stance, SINKING_STANCE_ERROR)
    outcome["went_on_down"] = sinking
    rotation = over[1]
    if not sinking:
        yield from motion.until(lambda: motion.standing_at(stance) and motion.arrived(1, .01, .06), 6.)
    # Down fast and on slowly for the last bit, without stopping in between (see BLEND_REACH: never below it).
    yield from motion.move(1, [(wrist_at([0., 0., SET_DOWN_TIP_Z + .025], rotation), rotation)], speed=SET_DOWN_SPEED,
                           share=SET_DOWN_BLEND_SHARE, blend=sinking)
    yield from motion.move(1, [(wrist_at([0., 0., SET_DOWN_TIP_Z], rotation), rotation)], speed=.12, blend=True)
    yield from motion.until(lambda: motion.arrived(1, .004, .05), .6)
    if SEAT_CIRCLE_RADIUS > 0.:
        # The circling starts and ends at rest by itself: no need to ease the sweep in and out.
        yield from motion.sweep(0., 1., 1. / SEAT_CIRCLE_SECONDS, arms={1: circling(
            [0., 0., SET_DOWN_TIP_Z], rotation, SEAT_CIRCLE_RADIUS, drop=SEAT_CIRCLE_DROP)}, acceleration=10.)
        motion.stay(1)
    outcome["grip"] = motion.grip(1)
    turned = outcome["grip"] > TURNED_PART_GRIP
    motion.grip_to(1, 1.)
    motion.carry(1, False)
    yield from motion.wait(TURNED_RELEASE_SECONDS if turned else RELEASE_SECONDS)
    outcome["rising"] = leave is not None and not turned
    if outcome["rising"]:
        motion.send(1, [(wrist_at([0., 0., SEAT_TIP_Z + .16 + LEAVE_RAISE], rotation), rotation)],
                    speed=RELEASE_RISE_SPEED)
        leave()
        return
    yield from motion.move(1, [(wrist_at([0., 0., SEAT_TIP_Z + .16], rotation), rotation)],
                           speed=TURNED_RISE_SPEED if turned else RELEASE_RISE_SPEED)


def find_replacement(rgb, camera, prediction, yaw):
    """Fit a circular disk outline near the measured replacement tray."""
    tray = box_center(rgb, camera, prediction, yaw)
    center = prediction if tray is None else tray
    offsets = np.linspace(-.10, .10, 29) if tray is None else np.linspace(-.06, .06, 25)
    fitted = fit_circle(rgb, camera, center, offsets, (.145, .149, .153, .157), REPLACEMENT_Z, 1.45, .49)
    return None if fitted is None else np.r_[fitted, REPLACEMENT_Z]


def find_seated_replacement(rgb, camera, center):
    """Find the larger replacement outline at the chamber's seating height."""
    offsets = np.linspace(-.085, .085, 19)
    radii = (.143, .149, .154, .160)
    return fit_circle(rgb, camera, center, offsets, radii, DISK_Z, .80, .46)


def retry_disk_center(rgb, camera, reference, yaw):
    """Recheck a large apparent jump against the disk outline without the tray rim."""
    tray_fit = find_replacement(rgb, camera, reference, yaw)
    if tray_fit is not None and np.linalg.norm(tray_fit[:2] - reference) <= .035:
        return tray_fit
    outline = fit_circle(rgb, camera, reference, np.linspace(-.035, .035, 15),
                         (.145, .149, .153, .157), REPLACEMENT_Z, 1.45, .49)
    if outline is not None and np.linalg.norm(outline - reference) <= .035:
        return np.r_[outline, REPLACEMENT_Z]
    return tray_fit


def consistent_seat_view(samples, disk, center, exposed_support, grip):
    """Allow one glare-obscured frame between two centered outline fits."""
    if exposed_support or grip > .18 or (disk is not None and np.linalg.norm(disk - center) > .055):
        samples.clear()
        return False
    if disk is not None and any(old is not None and np.linalg.norm(disk - old) <= .020 for old in samples):
        return True
    samples.append(disk)
    del samples[:-2]
    return False


def install_part(env, observation, output, *, refine_seating=True, require_open_lid=False,
                 chamber_view=None):
    """Run the camera-guided pickup, transfer, and seating of the new part."""
    motion = WorkcellMotion(env, observation)
    trace = []
    pinch_offset = np.zeros(3)

    def tuck():
        targets = []
        for arm, wrist in enumerate(motion.arm_poses()):
            q = Rotation.from_quat(wrist[3:])
            if arm == 1 and (wrist[1] > -.34 or wrist[2] > 1.38):
                # Keep the right forearm outboard and below the head camera
                # sightline so the replacement tray on the right stays visible.
                target = np.array([.17, min(wrist[1], -.42), 1.26])
            else:
                target = np.array([.17, wrist[1], max(1.32, wrist[2])])
            targets.append((arm, target, q))
        return motion.wrists(targets, 36) and motion.hold(8)

    table_prior = None
    if chamber_view is not None:
        center, yaw = chamber_view
        table_prior = table_center_from_chamber(center[:2], yaw), yaw

    def table_pose():
        table = _table(*motion.head(), TABLE_HEIGHT)
        if table is None:
            return None
        turn = motion.pose[:2, :2]
        center = turn @ np.asarray(table.base_xyz_m[:2]) + motion.pose[:2, 2]
        heading = motion.yaw + front_heading(table.yaw_rad)
        if table_prior is not None:
            expected, expected_heading = table_prior
            if np.linalg.norm(center - expected) > .24 or abs(heading - expected_heading) > .24:
                return None
        return center, heading

    def acquire(expected, heading, *, tracking=False):
        relative = motion.relative_xy(expected)
        found = find_replacement(*motion.head(), relative, heading - motion.yaw)
        max_error = .060 if tracking and relative[0] < .68 else .140
        if found is not None and np.linalg.norm(found[:2] - relative) > max_error:
            return None
        return found

    def holding_disk():
        return .15 < motion.grip() < 1.68

    def align_pickup(source_xy, heading):
        motion.start_tracking()
        invisible = 0
        for sample in range(55):
            if sample % 4 == 0:
                table = table_pose()
                if table is not None and abs(table[1] - heading) <= .14:
                    heading = table[1]
                    # The shiny chamber side and the tray can both fit a circle.
                    # Re-anchor a drifting disk track to the observed tabletop.
                    tray = table[0] + Rotation.from_euler("z", heading).apply([*TRAY_FROM_TABLE, 0.])[:2]
                    if np.linalg.norm(tray - source_xy) > .09:
                        trace.append({"tick": motion.tick, "tray_track_correction_m": (tray - source_xy).tolist()})
                        source_xy = tray
            yaw_error = (heading - motion.yaw + np.pi) % (2. * np.pi) - np.pi
            frame = Rotation.from_euler("z", yaw_error).as_matrix()[:2, :2]
            desired = frame @ PICKUP_STANCE
            source = acquire(source_xy, heading, tracking=True)
            if source is None:
                invisible += 1
                speed = np.array([-.10, 0.])
            else:
                invisible = 0
                source_xy = motion.pose[:2, :2] @ source[:2] + motion.pose[:2, 2]
                error = source[:2] - desired
                if np.linalg.norm(error) <= .036 and abs(yaw_error) <= .072:
                    motion.action[0, 16:] = 0.
                    if not motion.hold(18, track=True):
                        return None
                    measured = acquire(source_xy, heading, tracking=True)
                    stopped_yaw = (heading - motion.yaw + np.pi) % (2. * np.pi) - np.pi
                    stopped_target = Rotation.from_euler("z", stopped_yaw).apply([*PICKUP_STANCE, 0.])[:2]
                    if measured is None:
                        continue
                    position_error = float(np.linalg.norm(measured[:2] - stopped_target))
                    if (abs(stopped_yaw) <= .072 and position_error <= .045
                            and np.linalg.norm(measured[:2] - source[:2]) <= .030):
                        trace.append({"tick": motion.tick, "pickup_stance_error_m": position_error,
                                      "pickup_heading_error_rad": stopped_yaw})
                        return measured, heading
                    continue
                speed = np.clip(3.0 * error, [-.32, -.38], [.32, .38])
                if abs(error[1]) > .12:
                    speed[0] = min(speed[0], 0.)
            motion.action[0, 16:] = [*speed, np.clip(3.0 * yaw_error, -.50, .50)]
            if invisible >= 9:
                break
            if not motion.hold(6, track=True):
                if motion.finished:
                    break
                # A fresh disk observation still controls the next local move
                # when the ground tracker drops a brief sequence of frames.
                motion.start_tracking()
        motion.action[0, 16:] = 0.
        return None

    def grasp(target, heading):
        frame = Rotation.from_euler("z", heading - motion.yaw)

        def move_waypoint(xyz, quat, ticks):
            return motion.wrist(1, target + frame.apply(xyz), frame * Rotation.from_quat(quat), ticks)

        reference = target.copy()
        for attempt, bias in enumerate(((0., 0., 0.), (-.012, .014, -.008), (.012, -.014, -.008)), start=1):
            if attempt > 1:
                # The wrist is clear after the failed lift. Reacquire the
                # disk before applying a small correction to the pinch.
                if not motion.settle_gripper(1, 1., 24) or not tuck():
                    return False
                measured = retry_disk_center(*motion.head(), reference[:2], heading - motion.yaw)
                if measured is None or np.linalg.norm(measured[:2] - reference[:2]) > .075:
                    return False
                target = measured + frame.apply(bias)
            trace.append({"tick": motion.tick, "replacement_m": target.tolist(), "grasp_attempt": attempt})
            entry_xyz, entry_q, entry_ticks = TRAY_GRASP[0]
            entry_pos = target + frame.apply(entry_xyz)
            entry_rot = frame * Rotation.from_quat(entry_q)

            def unfold_at_clearance():
                actual = motion.arm_poses()[1]
                clearance = np.array([.25, -.46, 1.44])
                return (motion.wrist(1, clearance, Rotation.from_quat(actual[3:]), 36)
                        and motion.wrist(1, clearance, entry_rot, 40))

            if attempt > 1 and not unfold_at_clearance():
                return False
            if not move_waypoint(entry_xyz, entry_q, entry_ticks):
                return False
            actual_entry = motion.arm_poses()[1]
            angle_err = (entry_rot.inv() * Rotation.from_quat(actual_entry[3:])).magnitude()
            if np.linalg.norm(actual_entry[:3] - entry_pos) > .045 or angle_err > .25:
                # Re-enter via an outboard clearance turn to escape a folded elbow branch.
                trace.append({"tick": motion.tick, "grasp_entry_unfold_error_m": float(
                    np.linalg.norm(actual_entry[:3] - entry_pos)), "grasp_entry_angle_err_rad": float(angle_err)})
                if not (unfold_at_clearance() and move_waypoint(entry_xyz, entry_q, entry_ticks)):
                    return False
            if not all(move_waypoint(*waypoint) for waypoint in TRAY_GRASP[1:]):
                return False
            # Trim any low-Z arm reach droop so the vertical fingertips straddle the handle.
            tip_target = target + frame.apply(VERTICAL_HANDLE_TIP)
            wrist_cmd = target + frame.apply(TRAY_GRASP[-1][0])
            wrist_rot = frame * Rotation.from_quat(TRAY_GRASP[-1][1])
            correction = np.zeros(3)
            for _ in range(3):
                actual = motion.arm_poses()[1]
                tip = actual[:3] + Rotation.from_quat(actual[3:]).apply(GRIPPER_TIP)
                err = tip_target - tip
                if abs(err[2]) <= .008 and np.linalg.norm(err[:2]) <= .014:
                    break
                correction = np.clip(
                    correction + np.clip(.8 * err, -.025, .025),
                    [-.055, -.045, -.055], [.055, .045, .055],
                )
                if not motion.wrist(1, wrist_cmd + correction, wrist_rot, 16):
                    return False
            motion.action[0, 15] = -1.
            if not motion.hold(16):
                return False
            for waypoint in TRAY_LIFT[:-1]:
                if not move_waypoint(*waypoint):
                    return False
                trace.append({"tick": motion.tick, "contact_wrist_m": motion.arm_poses()[1, :3].tolist(),
                              "gripper_rad": motion.grip()})
            if not motion.hold(12):
                return False
            if holding_disk():
                # Queue the final high-carry lift so it runs simultaneously with transfer backup!
                carry_xyz, carry_q, carry_ticks = TRAY_LIFT[-1]
                motion.start_wrists([(1, target + frame.apply(carry_xyz), frame * Rotation.from_quat(carry_q))],
                                    carry_ticks)
                # Preserve the retry's off-center pinch in wrist coordinates.
                pinch_offset[:] = Rotation.from_quat(TRAY_GRASP[-1][1]).inv().apply(bias)
                return True
        return False

    def transfer(chamber, frame, heading):
        behind = frame @ np.array([-.20, 0.])
        backed_up = motion.drive(motion.pose[:2, 2] + behind, heading, heading_tolerance=.11, speed_limit=.46)
        if not motion.finish_wrists() or motion.finished or not holding_disk():
            return None
        motion.start_tracking()
        if not backed_up and not motion.hold(12):
            return None
        last_seen = None
        for _ in range(68):
            prior = motion.relative_xy(chamber)
            rgb, camera = motion.head()
            measured = open_chamber_anchor(rgb, camera, max_rim_slope=.85, max_lateral=.46)
            association_limit = .38 if last_seen is None else .20
            if measured is not None and np.linalg.norm(measured[0][:2] - prior) >= association_limit:
                measured = None
            if measured is None and (last_seen is None or motion.tick - last_seen > 20):
                measured = find_partial_rim(rgb, camera, prior)
            if measured is not None and np.linalg.norm(measured[0][:2] - prior) < association_limit:
                center, yaw = measured
                chamber = motion.pose[:2, :2] @ center[:2] + motion.pose[:2, 2]
                heading = motion.yaw + yaw
                if last_seen is None:
                    trace.append({"tick": motion.tick, "chamber_acquired_m": center.tolist()})
                last_seen = motion.tick
                prior = center[:2]

            yaw = (heading - motion.yaw + np.pi) % (2. * np.pi) - np.pi
            rotation = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
            stance = INSTALL_STANCE if last_seen is not None else INSTALL_STANCE + [.16, 0.]
            error = prior - rotation @ stance
            if last_seen is not None and np.linalg.norm(error) <= .032 and abs(yaw) <= .07:
                motion.action[0, 16:] = 0.
                if not motion.hold(12) or not holding_disk():
                    return None
                rgb, camera = motion.head()
                final = open_chamber_anchor(rgb, camera, max_rim_slope=.85, max_lateral=.46)
                if final is not None and np.linalg.norm(final[0][:2] - prior) <= .05:
                    return final
                support = find_support(rgb, camera, prior)
                if support is not None:
                    return np.r_[support, DISK_Z], yaw
                if motion.tick - last_seen <= 32:
                    return np.r_[prior, DISK_Z], yaw

            velocity = np.clip(2.8 * error, [-.26, -.36], [.26, .36])
            if last_seen is not None and abs(yaw) > .20:
                velocity[:] = 0.
            motion.action[0, 16:] = [*velocity, np.clip(2.8 * yaw, -.45, .45)]
            if not holding_disk():
                break
            if not motion.hold(6, track=True):
                if motion.finished:
                    break
                motion.start_tracking()
        motion.action[0, 16:] = 0.
        trace.append({"tick": motion.tick, "last_rim_tick": last_seen,
                      "final_chamber_prior_m": motion.relative_xy(chamber).tolist()})
        return None

    def confirm_seated_replacement(center):
        samples = []
        for _ in range(6):
            rgb, camera = motion.head()
            disk = find_seated_replacement(rgb, camera, center[:2])
            support = find_support(rgb, camera, center[:2])
            exposed_support = support is not None and np.linalg.norm(support - center[:2]) <= .050
            if consistent_seat_view(samples, disk, center[:2], exposed_support, motion.grip()):
                trace.append({"tick": motion.tick, "verified_replacement_xy_m": disk.tolist()})
                return True
            if not motion.hold(14):
                return False
        return False

    def release_replacement(position, orientation, center):
        if not (motion.settle_gripper(1, 1., 20)
                and motion.wrist(1, position + [0., 0., .21], orientation, 34) and motion.hold(54)):
            return "insertion_interrupted"
        if require_open_lid and not confirm_seated_replacement(center):
            rgb, camera = motion.head()
            support = find_support(rgb, camera, center[:2])
            wrist = motion.arm_poses()[1]
            raised_disk = find_lifted_disk(rgb, camera, wrist, held_offset=VERTICAL_DISK_CENTER)
            still_at_wrist = raised_disk is not None and bool(np.linalg.norm(raised_disk - center[:2]) <= .21)
            exposed_support = support is not None and np.linalg.norm(support - center[:2]) <= .050
            if still_at_wrist or exposed_support:
                # An open finger can remain threaded through the handle.
                # Lower the part, slide parallel to the seat, then lift.
                outward = orientation.apply([1., 0., 0.])
                outward[2] = 0.
                outward *= .115 / np.linalg.norm(outward)
                clear = position + outward
                trace.append({"tick": motion.tick, "retry_threaded_replacement_release": True,
                              "replacement_still_at_wrist": still_at_wrist})
                if not (motion.wrist(1, position + [0., 0., .060], orientation, 72)
                        and motion.wrist(1, position, orientation, 45) and motion.hold(24)
                        and motion.wrist(1, clear, orientation, 65) and motion.hold(20)
                        and motion.wrist(1, clear + [0., 0., .21], orientation, 64)):
                    return "insertion_interrupted"
            wrist = motion.arm_poses()[1]
            parked = [.24, min(wrist[1], -.37), max(1.34, wrist[2])]
            if not (motion.wrist(1, parked, Rotation.from_quat(wrist[3:]), 55)
                    and motion.hold(16) and confirm_seated_replacement(center)):
                return "replacement_seat_not_confirmed"
        return "replacement_released"

    def seat(center, heading):
        frame = Rotation.from_euler("z", heading)
        center = center + frame.apply([.009, 0., -.004])
        refined = find_support(*motion.head(), center[:2])
        if refined is not None:
            center[:2] = refined
        q = frame * INSERT_Q
        position = center + frame.apply(INSERT_OFFSET)
        # The tool turns between pickup and insertion. Compensate the pinch
        # in the seating plane without driving the wrist below release height.
        position[:2] += q.apply(pinch_offset)[:2]
        high = position + np.array([0., 0., .20])
        trace.append({"tick": motion.tick, "seat_m": center.tolist(), "support_visible": refined is not None,
                      "insert_wrist_m": position.tolist()})
        if not motion.wrist(1, high, q, 44):
            return "insertion_interrupted"
        if require_open_lid:
            rgb, camera = motion.head()
            roof = closed_lid_anchor(rgb, camera)
            if roof is not None and np.linalg.norm(roof[0] - center[:2]) <= .13:
                angle = raised_lid_angle(rgb, camera, center, heading, clipped=True)
                if angle is None:
                    return "lid_closed_at_insertion"
        if not (motion.wrist(1, position, q, 42) and motion.hold(14) and holding_disk()):
            return "insertion_interrupted"

        if not refine_seating:
            return release_replacement(position, q, center)

        flat = frame * SEATED_Q
        above_seat = position + frame.apply([.003, .005, -.010])
        if not motion.wrist(1, above_seat, flat, 48) or not motion.hold(18):
            return "insertion_interrupted"

        offsets = np.linspace(-.065, .065, 27)
        radii = (.143, .149, .154, .160)
        first = fit_circle(*motion.head(), center[:2], offsets, radii, DISK_Z + .014, .75, .42)
        if not motion.hold(12):
            return "insertion_interrupted"
        second = fit_circle(*motion.head(), center[:2], offsets, radii, DISK_Z + .014, .75, .42)
        correction = np.zeros(2)
        if first is not None and second is not None and np.linalg.norm(first - second) <= .015:
            offset = center[:2] - (first + second) / 2.
            if .009 <= np.linalg.norm(offset) <= .054:
                correction = .8 * offset
        target = above_seat + np.r_[correction, -.012]
        trace.append({"tick": motion.tick, "seating_correction_m": correction.tolist(),
                      "held_disk_center_m": None if second is None else second.tolist()})
        if not (motion.wrist(1, target, flat, 58) and motion.hold(26) and holding_disk()):
            return "insertion_interrupted"
        return release_replacement(target, flat, center)

    def run():
        # Overlap arm tuck with table lookup / initial drive to save time!
        tuck_targets = [
            (arm, np.array([.17, wrist[1], max(1.30, wrist[2])]), Rotation.from_quat(wrist[3:]))
            for arm, wrist in enumerate(motion.arm_poses())
        ]
        motion.start_wrists(tuck_targets, 32)
        table = table_pose() or table_prior
        if table is None and motion.drive(np.array([-.17, 0.]), 0., speed_limit=.48):
            table = table_pose()
        if not motion.finish_wrists():
            return "installation_initialization_failed"
        if table is None:
            return "table_not_visible_at_pickup"
        table_center, heading = table
        trace.append({"tick": motion.tick, "table_xy_m": table_center.tolist(), "table_heading_rad": heading})
        frame = Rotation.from_euler("z", heading).as_matrix()[:2, :2]
        expected = table_center + frame @ TRAY_FROM_TABLE
        def view_source(distance):
            nonlocal table_center, heading, frame, expected
            # The chamber can hide part of the tray. Shift sideways with the
            # wrists tucked, then verify the outline from the new viewpoint.
            viewing_stance = np.array([distance, PICKUP_STANCE[1]])
            viewing_position = expected - frame @ viewing_stance
            if not motion.drive(viewing_position, heading, tolerance=.040,
                                heading_tolerance=.090, speed_limit=.55) and motion.finished:
                return None
            latest = table_pose()
            if latest is not None:
                measured_center, measured_heading = latest
                if np.linalg.norm(measured_center - table_center) <= .21 and abs(measured_heading - heading) <= .24:
                    table_center, heading = measured_center, measured_heading
                    frame = Rotation.from_euler("z", heading).as_matrix()[:2, :2]
                    expected = table_center + frame @ TRAY_FROM_TABLE
            source = acquire(expected, heading)
            trace.append({"tick": motion.tick, "tray_view_stand_off_m": distance,
                          "expected_tray_xy_m": motion.relative_xy(expected).tolist(),
                          "replacement_in_view": source is not None})
            return source

        def approach_source(source):
            xy = motion.pose[:2, :2] @ source[:2] + motion.pose[:2, 2]
            pickup = xy - frame @ PICKUP_STANCE
            trace.append({"tick": motion.tick, "source_xy_m": xy.tolist(), "pickup_base_xy_m": pickup.tolist()})
            return align_pickup(xy, heading)

        source = acquire(expected, heading)
        pickup = None
        if source is not None:
            pickup = approach_source(source)
        saw_source = source is not None
        # A partial disk fit can start the alignment without surviving the
        # approach. Reuse the clear viewing stances before giving up.
        for distance in (.80, .65):
            if pickup is not None or motion.finished:
                break
            source = view_source(distance)
            if source is not None:
                saw_source = True
                pickup = approach_source(source)
        if pickup is None:
            if motion.finished:
                return "replacement_view_interrupted"
            return "replacement_alignment_failed" if saw_source else "replacement_not_visible"
        source, heading = pickup
        frame = Rotation.from_euler("z", heading).as_matrix()[:2, :2]
        if not grasp(source, heading):
            return "replacement_grasp_failed"

        chamber = table_center + frame @ TABLE_TO_CHAMBER
        cavity = transfer(chamber, frame, heading)
        if cavity is None:
            return "transfer_to_chamber_failed"
        return seat(*cavity)

    reason = run()
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    (path / "installation.json").write_text(json.dumps({"reason": reason, "steps": motion.tick,
        "gripper_rad": motion.grip(), "trace": trace}, indent=2, allow_nan=False) + "\n")
    print(f"Installation: {reason} at tick {motion.tick}", flush=True)
    return reason == "replacement_released", motion.finished
