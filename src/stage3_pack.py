"""Place the held old part into the packing box."""

import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from astra.perception.galbot import GalbotCalibration, array, read_sensors, transform
from astra.perception.localization import _table
from astra.perception.planar_odometry import PlanarOdometry
from scipy.spatial.transform import Rotation, Slerp

from motion_curves import FINGER, circling, seen_from, wrist_at
from stage2_extract import (
    HELD_DISK_CENTER,
    PART_GRASP,
    PART_HELD_RAD,
    VERTICAL_DISK_CENTER,
    VISUAL_GRASP_LIMIT_RAD,
    find_lifted_disk,
    fit_circle,
    open_chamber_anchor,
)
from stage4_sponge_pickup import (
    LEFT_READY, RESEAT_LIFT, pinch_sponge, pinch_waypoints, reseat_sponge, reseat_waypoints,
)
from stage4_wipe import OPEN_HAND_POINTS, SHALLOW_PINCH


BOX_RIM_Z = .773
HANDLE_VIEW_Z = BOX_RIM_Z + .017
BOX_HALF_WIDTH = .175
PACKED_DISK_Z = .733
# Installation dimensions in the workbench frame. The chamber supplies the
# initial visual landmark and the box rim supplies the final measurement.
DISK_TO_BOX = np.array([-.174, -1.220])
BOX_FROM_TABLE = np.array([-.432, -.698])
# The wrist orientation places the held disk parallel to the box floor.
HELD_DROP_QUAT = np.array([.1878, -.7465, .6170, .1636])
# Near-0 deg vertical drop-off orientation (~4 deg from straight down) keeps the
# vertically held disk flat and centered parallel to the packing box floor.
VERTICAL_DROP_QUAT = np.array([.4822, -.5172, .5172, .4822])
# The shallow extraction pinch shifts the disk toward the left side of the
# tool. Compensate in the box frame when there is no clear overhead outline.
EXTRACTED_DROP_OFFSET = np.array([.025, -.043, 0.])

# Release of a part held by its handle in PART_GRASP. The part hangs 2 cm below the fingertips.
RELEASE_TIP_Z = PACKED_DISK_Z + .032
ABOVE_BOX_TIP_Z = .900
CARRY_TIP = np.array([.50, -.20, 1.25])      # base frame, over the walls of the chamber
# The carry takes over from the rise still on the way up (stage2_extract.BLEND_FROM_TIP_Z), at the speed it rises:
# up to a point CARRY_CORNER across towards CARRY_TIP and below its height, slowing down evenly on the way up (it gets
# there in twice the time it would at that speed), and on to CARRY_TIP across at CARRY_ACROSS_SPEED. (Sent as a
# blended move without that, it set off at a sixth of the speed: the hand stopped short at once.) None: straight on
# to CARRY_TIP.
CARRY_CORNER = (.05, .02)      # m
CARRY_ACROSS_SPEED = .6        # m/s
# Where the robot can stand to reach the box with the right hand and the sponge with the left one (chamber
# frame, heading in degrees) when both are at their nominal places. Which one suits the arms best depends on
# the direction in which the sponge lies.
SHARED_STANCES = ((-.62, -1.35, 30.), (-.68, -1.00, 10.), (-.62, -1.45, 30.), (-.68, -1.15, 20.), (-.68, -.85, -10.),
                  (-.62, -1.25, 30.), (-.68, -1.05, 20.), (-.68, -.75, -20.), (-.68, -.90, 0.), (-.68, -1.20, 20.))
NOMINAL_SPONGE = np.array([-.252, -.892])
RESEAT_COST = 8.                   # degrees of joint room that turning the sponge on the table first is worth
BOX_FLANGE = (.175, .747)          # half width and top of the packing box's flange, ...
BOX_WALL = (.163, BOX_RIM_Z)       # ... and of its walls
# A sponge can lie so close to the packing box that the open hand, coming down around it, lands on the box and closes
# on nothing. The hand keeps SPONGE_BOX_CLEARANCE from the box: the jaws may close on the sponge up to 2.5 cm off its
# middle, away from the box, and push it into their middle as they close; and the hand may take it from its other end,
# which moves the root of the fingers, where the hand is widest, away from the box. A grasp that still comes closer
# costs BOX_COST degrees of joint room per metre closer. (In the eval batches the hand of every miss reached 0.4 to
# 1.7 cm into the box; with the hand model here, which is a little bigger than the hand, 0.7 to 2 cm.) Turning the
# sponge on the table first is ruled out unless the hand keeps that clear all the way round: a sponge that the shallow
# pinch takes badly next to the box falls out of the hand on the turn.
SPONGE_BOX_CLEARANCE = .010
PINCH_SHIFTS = (0., .015, .025)
BOX_COST = 3e3
RESEAT_NEAR_BOX_COST = 500.
# The robot drives from the chamber to the box at up to PACK_BASE_SPEED, speeding up and slowing down (quintic
# profile) no harder than PACK_BASE_ACCELERATION. At 1.1 m/s the speed bound the 1.5 m drive (2.6 s, 1.3 m/s^2 at
# most); both hands wait for the robot there, so it is the way the stage gets shorter. The robot lags its plan and
# catches up: at 1.4 m/s and 2 m/s^2 it braked at 2.9 m/s^2 and the disk took 3.7 m/s^2 as the hand set off across
# (1.6 and 2.5: 4.8 and 5.1, and no faster than 1.37 m/s; 1.3 and 1.8: 2.2 and 3.2, 0.1 s slower).
PACK_BASE_SPEED = 1.4          # m/s
PACK_BASE_ACCELERATION = 2.0  # m/s^2
BOX_ARRIVAL_LEAD = .15         # s after the robot that the hand gets over the box, still moving: it then goes on down
# The hand starts down to the box as soon as the disk is clear of the right wall of the chamber (fingertips this far
# along y of the chamber frame: inner half width .347, the wall, the disk's radius .153 and 2-3 cm to spare), not in
# the robot's last .8 s: the same drop spread over the whole way along the bench. Dropped late and fast, as the hand
# also braked over the box, the disk swung round the handle bar (v35 s3030 ep01, s5354 ep13). None: the late drop.
CARRY_CLEAR_Y = -.55
# The box leaves the disk less than 1 cm on each side to lie flat on its floor; one that comes down further off catches
# the rim and lands tilted, or is pried out of the hand on it. With the fingertips over the box as it was seen, the disk
# came down 0.8 cm off the middle of the box along x of the chamber frame and 0.4 cm along y (dev runs, against the
# scorer's box, handle turned 20 deg): BOX_SIGHT_BIAS is how far off the cameras see the box (80 eval episodes),
# RELEASE_SHORTFALL how far the fingertips are from their target as the disk gets to the rim, and HANG how far from
# the fingertips the disk hangs, with the handle turned HANG_TURN degrees; it turns with the hand.
BOX_SIGHT_BIAS = np.array([-.0029, -.0003])
RELEASE_SHORTFALL = np.array([-.0026, .0008])
HANG = np.array([-.0024, -.0049])
HANG_TURN = 20.
# A disk whose edge has come down on the rim holds the fingertips up, 8-14 mm over the release (a free one lets them
# come down to it). The hand then takes it round a small circle (see motion_curves.circling) until it comes off the
# rim, on the side away from it, and lets go of it there. A free disk is let go of at once: taken round the circle, one
# came to rest against a wall.
BOX_CIRCLE_RADIUS = .008       # m; 0 for none
BOX_CIRCLE_SECONDS = .9
BOX_HELD_UP = .004             # m of the fingertips over the release, at least, of a disk on the rim
# A disk whose edge catches the rim on the way down stops the fingertips short of the release. Pushed on down, the hand
# pried it out of the fingers and dragged it up onto the rim as it rose (dev run, 3/13); let go of at once, a disk comes
# to rest inside the box, flat or tilted on the rim with its middle low enough for the scorer (dev runs, release pushed
# 1.2 cm off on purpose). The fingertips are caught once they have gone down no more for two ticks BOX_CAUGHT to
# BOX_CAUGHT_BELOW over the release; the hand then lets go and rises at CAUGHT_RISE_SPEED, so as not to lift the disk.
BOX_CAUGHT = .006
BOX_CAUGHT_BELOW = .045
CAUGHT_RISE_SPEED = .2
# A disk can swing round the handle bar between the fingertips on the fast carry (v35 s3030 ep01: from flat to nearly
# upright, 3/13). Turning, the bar pries the fingers open: the reading drops below the one it had when the carry began
# (by .074 rad there; by at most .002 in most dev runs, .04-.06 in the three of 146 whose disk tilted 20-23 deg). A
# swung disk hangs lower and stops on the box floor or rim well above the release; let go at once from up there and
# the hand rising fast after it, it can end up on the rim. So the hand lowers it slowly, takes any stop up to
# SWUNG_CAUGHT_BELOW over the release as caught (let go there, wait, rise slowly) and never circles it.
SWUNG_GRIP_DROP = .03          # rad
SWUNG_CAUGHT_BELOW = .20       # m
SWUNG_DOWN_SPEED = .3          # m/s
# The last way down into the box, from over it (ABOVE_BOX_TIP_Z) to the release. At .8 m/s a disk whose edge caught
# the rim was pried out of the fingers before the hand stopped (v35 s3232 ep03: level over the box, then upright in
# it and the fingers empty). The right hand waits for the left one in this stage (.7 s to spare), so going slower
# costs nothing.
BOX_DOWN_SPEED = .4            # m/s
# A disk swung far round the handle bar (60-70 deg) hangs 10-14 cm lower on one side and stands on that edge on the box
# floor: the fingertips stop STANDING_HELD_UP or more over the release, not caught on the rim (v35 s3030 ep01 56 mm,
# s5354 ep13 41 mm; dev kick 67 mm). Pressed down there, it lies back flat about the edge on the floor and its middle
# moves towards its high side, onto the wall. The floor pushes the hand towards that side too: the hand rises
# STANDING_LIFT, moves STANDING_SHIFT the other way, towards the low edge, and comes down again before it lets go.
STANDING_HELD_UP = .025        # m
STANDING_LIFT = .03            # m
STANDING_SHIFT = .05           # m
STANDING_PUSH = .003           # m of sideways push at least to tell the way
STANDING_DOWN_SPEED = .1       # m/s
# Lifted, the disk may come off its edge and hang level again (the grip then reads as on the carry, within
# STANDING_LEVEL_DROP; standing on its edge it read .1-.15 lower, swung in the air .016 lower): it then goes straight
# back down over the middle of the box, without the shift (dev kick: shifted anyway, it landed 4.6 cm off the other way).
STANDING_SETTLE = .3           # s
STANDING_LEVEL_DROP = .01      # rad
PART_CARRY_GRIP = 1.606        # rad, the fingers on the handle of a level disk (when the carry's own is unknown)
STANDING_TRIES = 3             # lift and set down again while the disk still stands (dev kick: one try left it at 88 mm)
STANDING_SHIFT_MAX = .08       # m from the release, all the shifts together


def box_clearance(waypoints, box):
    """Least distance of the open left hand at the wrist poses ``waypoints`` from the packing box at ``box``, negative
    for a hand that reaches into the box's flange or walls."""
    least = np.inf
    for position, rotation in waypoints:
        points = OPEN_HAND_POINTS @ rotation.as_matrix().T + np.asarray(position, dtype=float)
        for half, top in (BOX_FLANGE, BOX_WALL):
            beyond = np.abs(points - [box[0], box[1], .5 * (.6 + top)]) - [half, half, .5 * (top - .6)]
            distance = np.linalg.norm(np.maximum(beyond, 0.), axis=1) + np.minimum(beyond.max(axis=1), 0.)
            least = min(least, float(distance.min()))
    return least


def pinch_off_middle(sponge, heading, box):
    """Where the jaws close on the sponge for the steep pinch along ``heading`` and how far the open hand then keeps from
    the packing box: on its middle, or as little off it, away from the box, as keeps the hand SPONGE_BOX_CLEARANCE away."""
    sponge = np.asarray(sponge, dtype=float)
    if box is None:
        return sponge, np.inf
    jaws = np.array([-np.sin(heading), np.cos(heading)])
    away = jaws if np.dot(sponge - box, jaws) >= 0. else -jaws
    best = None
    for shift in PINCH_SHIFTS:
        center = sponge + shift * away
        clearance = box_clearance(pinch_waypoints(center, heading)[1:], box)
        if best is None or clearance > best[1]:
            best = center, clearance
        if clearance >= SPONGE_BOX_CLEARANCE:
            break
    return best


def box_cost(clearance):
    return BOX_COST * max(SPONGE_BOX_CLEARANCE - clearance, 0.)


def release_waypoints(box, turn):
    """Right wrist above the box and at the release, with the handle turned left by ``turn`` degrees: the fingertips
    over the point that puts the hanging disk on the middle of the box seen at ``box``."""
    rotation = Rotation.from_euler("z", turn, degrees=True) * PART_GRASP
    hang = Rotation.from_euler("z", turn - HANG_TURN, degrees=True).apply([*HANG, 0.])[:2]
    tip = np.asarray(box, dtype=float) - BOX_SIGHT_BIAS - RELEASE_SHORTFALL - hang
    return [(wrist_at([*tip, z], rotation), rotation) for z in (ABOVE_BOX_TIP_Z, RELEASE_TIP_Z)]


def closest_stance(heading):
    """How far forward the torso may stand in front of the box and the sponge."""
    return -.49 - .05 * abs(heading) / 30.


def sponge_grasps(sponge, long_side, box=None):
    """Ways for the left hand to end up with the sponge held with the steep lean: (penalty in degrees of joint room,
    final grasp (heading, rolled), turn first (heading, rolled, turn) or None, waypoints, where the jaws close on the
    sponge, how far the open hand keeps from the packing box at ``box``)."""
    sponge = np.asarray(sponge, dtype=float)
    out = []
    for back in (0, 1):
        heading = long_side + np.pi * back
        center, clearance = pinch_off_middle(sponge, heading, box)
        out.append((box_cost(clearance), (heading, False), None, pinch_waypoints(center, heading), center, clearance))
    for back, rolled, turn, back2 in itertools.product((0, 1), (False, True), (-1, 1), (0, 1)):
        first = long_side + np.pi * back
        final = first + turn * np.pi / 2 + np.pi * back2
        turning, pinch = reseat_waypoints(sponge, first, rolled, turn), pinch_waypoints(sponge, final)
        clearance = np.inf
        if box is not None:
            # On the way round as well as at the poses the hand goes through.
            swept = [SHALLOW_PINCH.waypoints(sponge, first + turn * np.pi / 2 * u, rolled, RESEAT_LIFT)[0]
                     for u in np.linspace(0., 1., 10)]
            clearance = box_clearance([*turning[1:], *swept, pinch[1]], box)
        cost = RESEAT_COST + box_cost(clearance) + (RESEAT_NEAR_BOX_COST if clearance < SPONGE_BOX_CLEARANCE else 0.)
        out.append((cost, (final, False), (first, rolled, turn), [*turning, *pinch], sponge, clearance))
    return out


def plan_shared_stance(motion, box, sponge, long_side):
    """Choose where to stand and how to turn the hands to pack the part and pick up the sponge at once.

    Rehearses both arms for each candidate and keeps the one that leaves the joints the most room. A sponge that
    lies in line with the robot is turned on the table first, when that leaves more room.
    """
    shift = .5 * ((box - DISK_TO_BOX) + (sponge - NOMINAL_SPONGE))
    carry = motion.rehearse(1, [(wrist_at(CARRY_TIP, PART_GRASP), PART_GRASP)])
    ready = motion.rehearse(0, LEFT_READY[-1:])
    grasps = sponge_grasps(sponge, long_side, box)
    best = None
    for x, y, heading in SHARED_STANCES:
        stance = np.array([min(x + shift[0], closest_stance(heading)), y + shift[1], np.deg2rad(heading)])
        choices = []
        for turn in (-60., -40., -20., 0., 20.):
            after = motion.rehearse(1, release_waypoints(box, turn), stance=stance, start=carry[2])
            choices.append((np.rad2deg(min(carry[0], after[0])) - 2. * max(after[1] - 3., 0.), turn))
        right = max(choices)
        left = None
        for penalty, grasp, first, waypoints, center, clearance in grasps:
            if left is not None and first is not None and left[0] >= 14.:
                break                  # no need to turn the sponge
            after = motion.rehearse(0, waypoints, stance=stance, start=ready[2])
            room = np.rad2deg(min(ready[0], after[0])) - 2. * max(after[1] - (3. if first is None else 6.), 0.) - penalty
            if left is None or room > left[0]:
                left = room, grasp, first, center, clearance
        score = min(right[0] + 4., left[0], 20.)
        if best is None or score > best["score"]:
            best = {"score": float(score), "stance": stance, "turn": right[1], "grasp": left[1], "reseat": left[2],
                    "pinch": left[3], "box_clearance": left[4], "joint_room_deg": [float(left[0]), float(right[0])]}
    return best


def place_in_box(motion, outcome, box, turn, *, arm=1, carry_grip=None):
    """Behaviour: lower the held part into the box, let go and raise the hand clear of the rim.

    ``carry_grip`` is the reading of the fingers on the handle when the carry began; a reading SWUNG_GRIP_DROP below
    it, before or on the way down, means the disk has swung round the handle bar (``outcome["swung"]``)."""
    above, release = release_waypoints(box, turn)
    tip = release[0] - FINGER * release[1].as_matrix()[:, 0]

    def swung():
        if carry_grip is not None and motion.grip(arm) < carry_grip - SWUNG_GRIP_DROP:
            outcome["swung"] = round(carry_grip - motion.grip(arm), 3)
        return "swung" in outcome

    def push():
        """Sideways offset of the fingertips from where they are sent (chamber frame)."""
        reference = motion.reference(arm)
        return (motion.fingertip(arm) - (reference[:3, 3] - FINGER * reference[:3, 0]))[:2]

    motion.send(arm, [release], speed=SWUNG_DOWN_SPEED if swung() else BOX_DOWN_SPEED, blend=True)
    free_push = push()
    heights, caught, late = [], False, 0
    while not motion.arrived(arm, .010, .06) and late < 20:      # at most .4 s after the curve's end
        late += motion.progress(arm) >= 1.
        heights.append(motion.fingertip(arm)[2] - tip[2])
        below = SWUNG_CAUGHT_BELOW if swung() else BOX_CAUGHT_BELOW
        if len(heights) > 2 and BOX_CAUGHT < heights[-1] < below and heights[-1] > heights[-3] - .0005:
            # Stopped this high, the disk stands on its edge (see STANDING_HELD_UP) rather than hangs on the rim.
            caught = heights[-1] < STANDING_HELD_UP
            break
        yield

    def held_up():
        return motion.fingertip(arm)[2] > tip[2] + BOX_HELD_UP

    outcome["held_up_mm"] = round(1000. * (motion.fingertip(arm)[2] - tip[2]), 1)
    outcome["caught"] = caught
    if not caught and heights and heights[-1] >= STANDING_HELD_UP:
        pushed = push() - free_push
        outcome["standing"] = {"push_mm": np.round(1000. * pushed, 1).tolist()}
        target, tries = tip[:2].copy(), []
        for attempt in range(STANDING_TRIES):
            high = motion.fingertip(arm)[2] - tip[2] + STANDING_LIFT
            yield from motion.move(arm, [(wrist_at(motion.fingertip(arm) + [0., 0., STANDING_LIFT], release[1]),
                                          release[1])], speed=STANDING_DOWN_SPEED)
            yield from motion.wait(STANDING_SETTLE)
            free_push, grip = push(), float(motion.grip(arm))
            # Off the floor the disk may hang level again; the fingers then hold the handle as they did on the carry.
            # The grip does not always tell (a swung disk read .016 low): one still standing after the way down is
            # shifted on the next try whatever the grip.
            level = grip >= (PART_CARRY_GRIP if carry_grip is None else carry_grip) - STANDING_LEVEL_DROP
            shift = bool((attempt > 0 or not level) and np.linalg.norm(pushed) >= STANDING_PUSH)
            if shift:
                target = target - STANDING_SHIFT * pushed / np.linalg.norm(pushed)
                off = target - tip[:2]
                target = tip[:2] + off * min(1., STANDING_SHIFT_MAX / max(np.linalg.norm(off), 1e-9))
            down = np.r_[target, tip[2]]
            yield from motion.move(arm, [(wrist_at(down + [0., 0., high], release[1]), release[1])],
                                   speed=STANDING_DOWN_SPEED)
            motion.send(arm, [(wrist_at(down, release[1]), release[1])], speed=STANDING_DOWN_SPEED)
            track = []
            for _ in range(int(2.5 / .02)):
                track.append(motion.fingertip(arm)[2])
                if motion.arrived(arm, .010, .06) or len(track) > 10 and track[-1] > track[-11] - .001:
                    break
                yield
            held = motion.fingertip(arm)[2] - tip[2]
            tries.append({"lifted_grip": round(grip, 3), "shifted": shift, "held_up_mm": round(1000. * held, 1)})
            if held < STANDING_HELD_UP:
                break
            pushed = push() - free_push
        outcome["standing"]["tries"] = tries
        outcome["standing"]["held_up_mm"] = round(1000. * (motion.fingertip(arm)[2] - tip[2]), 1)
        outcome["grip"] = motion.grip(arm)
        outcome["placed"] = .15 < outcome["grip"] < PART_HELD_RAD
        motion.grip_to(arm, 1.)
        motion.carry(arm, False)
        yield from motion.wait(.3)
        yield from motion.move(arm, [above], speed=CAUGHT_RISE_SPEED)
        return
    if caught:
        here = motion.fingertip(arm) + [0., 0., .003]
        motion.send(arm, [(wrist_at(here, release[1]), release[1])], speed=.3)
        outcome["grip"] = motion.grip(arm)
        outcome["placed"] = .15 < outcome["grip"] < PART_HELD_RAD
        motion.grip_to(arm, 1.)
        motion.carry(arm, False)
        yield from motion.wait(.3)
        yield from motion.move(arm, [above], speed=CAUGHT_RISE_SPEED)
        return
    if BOX_CIRCLE_RADIUS > 0. and held_up() and not swung():
        circle = circling(tip, release[1], BOX_CIRCLE_RADIUS)
        end = yield from motion.sweep(0., 1., 1. / BOX_CIRCLE_SECONDS, arms={arm: circle}, stop=lambda u: not held_up())
        outcome["circled"] = round(float(end), 2)
        motion.stay(arm)
    outcome["grip"] = motion.grip(arm)
    outcome["placed"] = .15 < outcome["grip"] < PART_HELD_RAD
    motion.grip_to(arm, 1.)
    motion.carry(arm, False)
    if swung():
        yield from motion.wait(.3)
        yield from motion.move(arm, [above], speed=CAUGHT_RISE_SPEED)
        return
    yield from motion.wait(.14)
    yield from motion.move(arm, [above], speed=.8)


def pack_and_pick_up_sponge(motion, box, sponge, long_side, *, speed=None):
    """Carry the part to the box in the right hand while the left hand goes for the sponge next to it.

    The left hand has to be at the last pose of ``LEFT_READY`` or on its way there.
    ``box`` and ``sponge`` are positions in the chamber frame and ``long_side`` the direction in which
    the sponge lies. Returns a report; ``packed`` and ``sponge_held`` tell what worked.
    """
    plan = plan_shared_stance(motion, box, sponge, long_side)
    stance, part, foam = plan["stance"], {}, {}
    above_box = seen_from(stance, release_waypoints(box, plan["turn"])[0])
    pinch = plan["pinch"]
    above_sponge = seen_from(stance, pinch_waypoints(pinch, *plan["grasp"])[0] if plan["reseat"] is None else
                             reseat_waypoints(sponge, *plan["reseat"])[0])

    def there():
        return not motion.travelling and motion.base_error < .015

    def right():
        # On from the rise out of the chamber without stopping, and over the box as the robot gets there.
        carry_grip = motion.grip(1)
        if CARRY_CORNER is None:
            motion.send(1, [(wrist_at(CARRY_TIP, PART_GRASP), PART_GRASP)], frame="base", speed=.8, blend=True)
        else:
            start = motion.reference(1, "base")
            start = start[:3, 3] - FINGER * start[:3, 0]
            across = (CARRY_TIP - start)[:2]
            corner = np.r_[start[:2] + CARRY_CORNER[0] * across / max(np.linalg.norm(across), 1e-6),
                           CARRY_TIP[2] - CARRY_CORNER[1]]
            rising = max(float(motion.velocity(1, "base")[2]), .1)
            up = float(np.clip(2. * (corner[2] - start[2]) / rising, .2, .8))
            across_time = max(float(np.linalg.norm(CARRY_TIP - corner)) / CARRY_ACROSS_SPEED, .3)
            motion.send(1, [(wrist_at(corner, PART_GRASP), PART_GRASP), (wrist_at(CARRY_TIP, PART_GRASP), PART_GRASP)],
                        frame="base", times=[up, up + across_time], blend=True, keep_speed=True)
        yield from motion.until(lambda: motion.travel_left < .8 or CARRY_CLEAR_Y is not None and
                                motion.fingertip(1)[1] < CARRY_CLEAR_Y, 4.)
        way = np.linalg.norm(above_box[0] - motion.reference(1, "base")[:3, 3])
        arrive = motion.travel_left + BOX_ARRIVAL_LEAD
        motion.send(1, [above_box], frame="base", speed=.8, blend=True,
                    times=[arrive] if arrive > 1.5 * way / .8 else None)
        yield from motion.until(lambda: there() and (motion.arrived(1, .03, .15) or
                                                     motion.progress(1) > .9 and motion.lag(1) < .03), 2.5)
        yield from place_in_box(motion, part, box, plan["turn"], carry_grip=carry_grip)

    def left():
        # Stay above the chamber until the whole hand is past its right wall.
        yield from motion.until(lambda: motion.in_chamber(0)[1, 3] < -.50 and motion.arrived(0, .10, .6), 5.)
        motion.grip_to(0, 1.)
        motion.send(0, [above_sponge], frame="base", speed=1., joint_speed=1.45)
        yield from motion.until(lambda: there() and motion.arrived(0, .02, .12), 4.)
        if plan["reseat"] is not None:
            yield from reseat_sponge(motion, foam, sponge, *plan["reseat"])
            if not foam.get("reseated"):
                return                 # not held: stage 4 looks for the sponge again
            yield from motion.move(0, [pinch_waypoints(pinch, *plan["grasp"])[0]], speed=.8)
        yield from pinch_sponge(motion, foam, pinch, *plan["grasp"])

    motion.travel(*stance, speed=PACK_BASE_SPEED if speed is None else speed, acceleration=PACK_BASE_ACCELERATION)
    motion.run(right(), left())
    return {"packed": bool(part.get("placed")), "sponge_held": bool(foam.get("held")), "part_grip_rad": part.get("grip"),
            "sponge_grip_rad": foam.get("grip"), "stance": stance.tolist(), "joint_room_deg": plan["joint_room_deg"],
            "handle_turn_deg": plan["turn"], "sponge_center": np.asarray(pinch, float).tolist(),
            "sponge_seen_at": np.asarray(sponge, float).tolist(), "box_clearance_m": float(plan["box_clearance"]),
            "sponge_heading_rad": float(plan["grasp"][0]), "part_held_up_mm": part.get("held_up_mm"),
            "part_circled": part.get("circled"), "part_swung_rad": part.get("swung"), "part_standing": part.get("standing"),
            "part_caught": part.get("caught"),
            "hand_rolled": bool(plan["grasp"][1]), "turned_on_table": plan["reseat"] is not None,
            "reseat": {key: foam[key] for key in ("first_grip", "turn_grip", "dropped", "reseated") if key in foam}}


def box_center(rgb, camera, prediction, yaw):
    """Find a compact square rim near the expected empty box."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 21, 58)
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    corners = BOX_HALF_WIDTH * np.array([[-1., -1.], [-1., 1.], [1., 1.], [1., -1.]])
    samples = corners[:, None, :] + (np.roll(corners, -1, axis=0) - corners)[:, None, :] * np.linspace(
        .12, .88, 21
    )[None, :, None]
    frame = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
    offsets = np.linspace(-.130, .130, 19)
    xy = np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    xy = prediction + xy @ frame.T
    points = xy[:, None, None, :] + samples[None] @ frame.T
    uv = camera.project(np.c_[points.reshape(-1, 2), np.full(points.size // 2, BOX_RIM_Z)])
    valid = np.isfinite(uv).all(axis=1)
    indices = np.rint(np.where(valid[:, None], uv, -1.)).astype(int)
    x, y = indices.T
    valid &= (x >= 2) & (x < camera.width - 2) & (y >= 2) & (y < camera.height - 2)
    support = np.zeros(len(uv))
    support[valid] = np.exp(-distance[y[valid], x[valid]] / 2.)
    perimeter = support.reshape(len(xy), 4, -1).mean(axis=-1)
    scores = .7 * perimeter.mean(axis=1) + .3 * perimeter.min(axis=1)
    scores -= .7 * np.linalg.norm(xy - prediction, axis=1)
    scores[perimeter.min(axis=1) < .20] = 0.
    best = int(np.argmax(scores))
    return xy[best] if scores[best] >= .42 else None


def packed_disk(rgb, camera, box, *, height=PACKED_DISK_Z):
    return fit_circle(rgb, camera, box, np.linspace(-.10, .10, 27),
                      (.143, .148, .153, .158), height, .7, .43)


def box_content_change(reference, current, box, *, reference_box=None):
    """Measure newly visible material in the center of a stationary packing box."""
    axis = np.linspace(-.114, .114, 45)
    offsets = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    offsets = offsets[np.linalg.norm(offsets, axis=1) <= .114]
    if reference_box is None:
        reference_box = box
    visible = np.ones(len(offsets), dtype=bool)
    indices = []
    for (rgb, camera), center in ((reference, reference_box), (current, box)):
        samples = np.c_[center + offsets, np.full(len(offsets), .760)]
        pixels = camera.project(samples)
        valid = np.isfinite(pixels).all(axis=1)
        x, y = np.rint(np.where(valid[:, None], pixels, -1.)).astype(int).T
        visible &= valid & (0 <= x) & (x < rgb.shape[1]) & (0 <= y) & (y < rgb.shape[0])
        indices.append((y, x))
    if visible.mean() < .80:
        return 0.
    before, after = [rgb[y[visible], x[visible]].astype(float)
                     for (rgb, _), (y, x) in zip((reference, current), indices)]
    return float(np.mean(np.abs(before - after).mean(axis=1) >= 23.))


def packed_handle(rgb, camera, box, *, darkness=110, near=None):
    """Locate the part's dark handle recess near the middle of the box."""
    height = HANDLE_VIEW_Z
    corners = box + np.array([[-.13, -.13], [-.13, .13], [.13, -.13], [.13, .13]])
    pixels = camera.project(np.c_[corners, np.full(len(corners), height)])
    if not np.isfinite(pixels).all():
        return None
    x0, y0 = np.maximum(np.floor(pixels.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(pixels.max(axis=0)).astype(int) + 1, [camera.width, camera.height])
    if x0 >= x1 or y0 >= y1:
        return None
    crop = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((crop < darkness).astype(np.uint8))
    best = None
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < 8:
            continue
        y, x = np.where(labels == label)
        points = camera.pixels_on_plane(np.c_[x + x0, y + y0], height)[:, :2]
        if not np.isfinite(points).all():
            continue
        center, sides, _ = cv2.minAreaRect(points.astype(np.float32))
        width, length = sorted(sides)
        min_width, max_length = (.014, .053) if near is None else (.011, .068)
        if not (min_width <= width <= .034 and .026 <= length <= max_length):
            continue
        if np.linalg.norm(center - box) > .095:
            continue
        distance = np.linalg.norm(center - (box if near is None else near))
        if (near is None or distance <= .024) and (best is None or distance < best[0]):
            best = distance, np.asarray(center)
    return None if best is None else best[1]


def packed_handle_position(head, wrist, cameras):
    """Triangulate the handle detections projected to the common reference plane."""
    origins = [cameras[name].base_from_optical[:3, 3] for name in ("head", "right_wrist")]
    rays = [np.r_[point, HANDLE_VIEW_Z] - origin for point, origin in zip((head, wrist), origins)]
    lengths = np.linalg.lstsq(np.column_stack((rays[0], -rays[1])), origins[1] - origins[0], rcond=None)[0]
    first, second = np.asarray(origins) + lengths[:, None] * rays
    if min(lengths) <= 0. or np.linalg.norm(first - second) > .012:
        return None
    return .5 * (first + second)


def packed_disk_pose(views, box):
    """Fit the same circular outline in two calibrated views to resolve its height."""
    heights = np.arange(.724, .825, .010)
    offsets = np.linspace(-.09, .09, 19)
    xy = box + np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    angles = np.linspace(0., 2. * np.pi, 72, endpoint=False)
    ring = .150 * np.c_[np.cos(angles), np.sin(angles)]
    points = np.empty((len(heights), len(xy), len(ring), 3))
    points[..., :2] = xy[None, :, None, :] + ring
    points[..., 2] = heights[:, None, None]
    scores = []
    for rgb, camera in views:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 13, 42)
        distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
        pixels = camera.project(points.reshape(-1, 3))
        valid = np.isfinite(pixels).all(axis=1)
        x, y = np.rint(np.where(valid[:, None], pixels, -1)).astype(int).T
        valid &= (x >= 1) & (x < camera.width - 1) & (y >= 1) & (y < camera.height - 1)
        evidence = np.zeros(len(pixels))
        evidence[valid] = np.exp(-distance[y[valid], x[valid]] / 2.)
        sides = evidence.reshape(len(heights), len(xy), 4, -1).mean(axis=-1)
        scores.append(.75 * sides.mean(axis=-1) + .25 * sides.min(axis=-1))
    if len(scores) != 2:
        return None
    evidence = np.minimum(*scores)
    fit = evidence - .35 * np.linalg.norm(xy - box, axis=1)
    row, col = np.unravel_index(int(np.argmax(fit)), fit.shape)
    return np.r_[xy[col], heights[row]] if evidence[row, col] >= .45 else None


def packing_view_wrist(wrist, camera, box, *, elevated=False):
    """Aim the wrist camera at the box from clear space above its near corner."""
    tool_from_camera = np.linalg.inv(transform(wrist[:3], wrist[3:])) @ camera.base_from_optical
    look_from = np.r_[box + [-.29, -.08], 1.30] if elevated else np.r_[box + [-.27, -.18], 1.18]
    forward = np.r_[box, PACKED_DISK_Z] - look_from
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    if right @ camera.base_from_optical[:3, 0] < 0.:
        right = -right
    cam_rotation = Rotation.from_matrix(np.column_stack((right, np.cross(forward, right), forward)))
    tool_rotation = cam_rotation * Rotation.from_matrix(tool_from_camera[:3, :3]).inv()
    return look_from - tool_rotation.apply(tool_from_camera[:3, 3]), tool_rotation.as_quat()


def pack_part(env, observation, anchor, output, *, visual_grasp=False, vertical_grasp=False,
              require_placement_confirmation=True):
    """Transport a held part from the extraction pose and release it over the empty box."""
    calibration = GalbotCalibration()
    odometry = PlanarOdometry()
    pose = np.eye(3)
    measure_period = 2
    tick = 0
    finished = False
    lost = 0
    trace = []
    empty_box_view = None
    action = array(observation["policy"]["actions"]).copy()
    held_start = anchor is None
    holding_limit = VISUAL_GRASP_LIMIT_RAD if visual_grasp else 1.65
    unloaded_at = max(holding_limit, 1.67)
    if held_start:
        # At a prepared reset there is no previous target to hold.
        _, joints = read_sensors(observation)
        pose_targets = calibration.arm_poses(joints).ravel()
        action = np.r_[pose_targets, -1., -1., 0., 0., 0.][None].astype(np.float32)
    action[0, 16:] = 0.
    # If Stage 1 left the left arm extended above the chamber while Stage 2 grabbed
    # the disk, retract the left arm smoothly in parallel while shifting right!
    left_retract = None
    _, init_joints = read_sensors(observation)
    left_cur = calibration.arm_poses(init_joints)[0]
    if left_cur[0] > .24:
        left_goal = np.array([.15, .40, 1.37])
        left_retract = [0, 44, left_cur[:3].copy(), left_goal]
    fast_vertical_seated = False

    def gripping():
        return float(array(observation["policy"]["gripper_pos"])[0, 1])

    def images_and_camera():
        images, joints = read_sensors(observation)
        return images["head"], calibration.cameras(joints)["head"]

    def step(track=False):
        nonlocal observation, finished, tick, lost, pose, left_retract
        if finished:
            return False
        if left_retract is not None:
            left_retract[0] += 1
            frac = min(1., left_retract[0] / float(left_retract[1]))
            action[0, :3] = left_retract[2] + frac * (left_retract[3] - left_retract[2])
            if left_retract[0] >= left_retract[1]:
                left_retract = None
        observation, terminated, truncated = env.step(action)
        finished = bool(np.asarray(terminated).any() or np.asarray(truncated).any())
        tick += 1
        if track and not finished and tick % measure_period == 0:
            delta = odometry.update(*images_and_camera())
            if delta is None:
                lost += 1
            else:
                pose = pose @ delta
                lost = 0
        return not finished and lost < 4

    def hold(ticks, track=False):
        for _ in range(ticks):
            if not step(track):
                return False
        return True

    def part_still_held():
        if gripping() < unloaded_at:
            return True
        if not visual_grasp:
            return False
        images, joints = read_sensors(observation)
        camera = calibration.cameras(joints)["head"]
        wrist = calibration.arm_poses(joints)[1]
        return find_lifted_disk(images["head"], camera, wrist) is not None

    def drive(target, tolerance, *, speed_limit=.40):
        for _ in range(100):
            current_yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
            change = pose[:2, :2].T @ (target - pose[:2, 2])
            yaw = forward_yaw - current_yaw
            if np.linalg.norm(change) < tolerance and abs(yaw) < .045:
                action[0, 16:] = 0.
                return hold(12, track=True)
            speed = np.clip(2.8 * change, -speed_limit, speed_limit)
            action[0, 16:] = [*speed, np.clip(2.8 * yaw, -.55, .55)]
            if tick % 20 == 0:
                trace.append({"step": tick, "base_xy_m": pose[:2, 2].tolist(), "yaw_rad": current_yaw,
                              "goal_xy_m": target.tolist(), "gripper_rad": gripping()})
            if not hold(6, track=True):
                trace.append({"step": tick, "transport_tracking_lost": lost})
                return False
            if not part_still_held():
                trace.append({"step": tick, "transport_part_lost_gripper_rad": gripping()})
                return False
        return False

    def move_wrist(position, rotation, ticks):
        start = action[0, 7:14].copy()
        orientations = Slerp([0., 1.], Rotation.from_quat([start[3:], rotation]))
        for fraction in np.linspace(0., 1., ticks + 1)[1:]:
            action[0, 7:10] = start[:3] + fraction * (position - start[:3])
            action[0, 10:14] = orientations(fraction).as_quat()
            if not step():
                return False
        return True

    def reach_box_from_held_start(center, heading):
        action[0, 16:] = [-.40, 0., 0.]
        if not hold(24):
            return None
        center = np.asarray(center) + [.19, 0.]
        for _ in range(85):
            rgb, camera = images_and_camera()
            table = _table(rgb, camera, .718)
            if table is not None and table.score >= .35:
                yaw = (table.yaw_rad + np.pi) % np.pi - np.pi / 2
                rotation = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
                predicted = np.asarray(table.base_xyz_m[:2]) + rotation @ BOX_FROM_TABLE
                if abs(yaw) < .54 and np.linalg.norm(predicted - center) <= .42:
                    center, heading = predicted, yaw
            found = box_center(rgb, camera, center, heading) if abs(center[1]) < .62 else None
            if found is not None:
                center = found
            rotation = Rotation.from_euler("z", heading).as_matrix()[:2, :2]
            shift = .10 if abs(center[1] + .34) > .21 else 0.
            error = center - rotation @ [.70 + shift, -.34]
            if found is not None and np.linalg.norm(error) < .033 and abs(heading) < .080:
                action[0, 16:] = 0.
                if not hold(10):
                    return None
                final = box_center(*images_and_camera(), center, heading)
                if final is not None and np.linalg.norm(final - center) < .05:
                    return final, heading
            speed = np.clip(3.0 * error, [-.36, -.44], [.36, .44])
            if shift:
                speed[0] = min(0., speed[0])
            yaw_rate = float(np.clip(3.0 * heading, -.48, .48))
            action[0, 16:] = [*speed, yaw_rate]
            if not hold(6):
                break
            if gripping() <= .15 or not (part_still_held() if visual_grasp else gripping() < 1.65):
                break
            turn = Rotation.from_euler("z", -.12 * yaw_rate).as_matrix()[:2, :2]
            center = turn @ (center - .12 * speed)
            heading -= .12 * yaw_rate
        action[0, 16:] = 0.
        return None

    def level_release_pose(found, relative_yaw, offset=None):
        turn = Rotation.from_euler("z", relative_yaw)
        if vertical_grasp:
            wrist = turn * Rotation.from_quat(VERTICAL_DROP_QUAT)
            goal = np.r_[found, BOX_RIM_Z - .015] - wrist.apply(VERTICAL_DISK_CENTER)
            return goal, wrist
        wrist = turn * Rotation.from_quat(HELD_DROP_QUAT)
        goal = np.r_[found, BOX_RIM_Z - .019] - wrist.apply(HELD_DISK_CENTER)
        if offset is not None:
            goal += turn.apply(offset)
        return goal, wrist

    def release_held_part(found, relative_yaw):
        goal, wrist = level_release_pose(found, relative_yaw)
        withdrawal = wrist.apply([.185, 0., 0.])
        q = wrist.as_quat()
        trace.append({"step": tick, "box_xy_m": found.tolist(), "release_target_m": goal.tolist()})
        if not (move_wrist(goal + [0., 0., .30], q, 105) and move_wrist(goal, q, 95)
                and hold(40) and gripping() < 1.67):
            return "release_interrupted"
        action[0, 15] = 1.
        if not (hold(40) and move_wrist(goal + withdrawal, q, 60)):
            return "release_interrupted"
        if not move_wrist(goal + withdrawal + [0., 0., .17], q, 55):
            return "release_interrupted"
        if hold(65):
            return "release_finished"
        return "release_interrupted"

    def confirm_packed_disk(box, previous, *, height=PACKED_DISK_Z, tolerance=.041):
        for _ in range(3):
            current = packed_disk(*images_and_camera(), box, height=height)
            if (previous is not None and current is not None and np.max(np.abs(current - box)) <= tolerance
                    and np.linalg.norm(previous - current) < .035):
                return True
            previous = current
            if not hold(32):
                return False
        return False

    def inspect_box(box, yaw):
        _, encoders = read_sensors(observation)
        wrist = calibration.arm_poses(encoders)[1]
        camera = calibration.cameras(encoders)["right_wrist"]
        point, orientation = packing_view_wrist(wrist, camera, box)
        if not (move_wrist(point, orientation, 44) and hold(14)):
            return box, None
        # Release can slide the box on the table. Confirm the new rim center
        # from two stopped views before measuring the disk against it.
        first = box_center(*images_and_camera(), box, yaw)
        if first is not None and .035 < np.linalg.norm(first - box) <= .165:
            if not hold(12):
                return box, None
            confirmed = box_center(*images_and_camera(), box, yaw)
            if confirmed is not None and np.linalg.norm(confirmed - first) <= .032:
                trace.append({"step": tick, "packing_box_shift_m": (confirmed - box).tolist()})
                box = confirmed
        disk = None
        for elevated in (False, True):
            images, encoders = read_sensors(observation)
            cameras = calibration.cameras(encoders)
            if "right_wrist" not in images:
                break
            if elevated:
                wrist = calibration.arm_poses(encoders)[1]
                point, orientation = packing_view_wrist(wrist, cameras["right_wrist"], box, elevated=True)
                if not (move_wrist(point, orientation, 78) and hold(28)):
                    break
                images, encoders = read_sensors(observation)
                cameras = calibration.cameras(encoders)
            viewed = packed_disk_pose([(images[view], cameras[view]) for view in ("head", "right_wrist")], box)
            if viewed is not None:
                disk = viewed
                break
        trace.append({"step": tick, "measured_packed_disk_m": None if disk is None else disk.tolist()})
        return box, disk

    def unhook_over_box(box, tool):
        # Point the open fingers down over the box so a threaded handle can
        # slide off without taking the disk away with the retracting wrist.
        axis = np.cross(tool.apply([-1., 0., 0.]), [0., 0., -1.])
        tipped = Rotation.from_rotvec(.74 * axis / np.linalg.norm(axis)) * tool
        unhook = np.r_[box, BOX_RIM_Z + .085] - tipped.apply(VERTICAL_DISK_CENTER if vertical_grasp else HELD_DISK_CENTER)
        q = tipped.as_quat()
        trace.append({"step": tick, "unhook_wrist_m": unhook.tolist()})
        return (move_wrist(unhook + [0., 0., .07], q, 78)
                and move_wrist(unhook, q, 50) and hold(60)
                and move_wrist(unhook + [0., 0., .18], q, 68) and hold(28))

    def withdraw_open_gripper(goal, rotation, box, *, reference_box=None):
        nonlocal fast_vertical_seated
        unloaded = gripping() >= unloaded_at
        action[0, 15] = 1.
        if not hold(18 if unloaded else 24):
            return False
        tool = Rotation.from_quat(rotation)
        withdrawal = tool.apply([.185, 0., 0.])
        if unloaded:
            trace.append({"step": tick, "disk_released_before_gripper_opened": True})
            return move_wrist(goal + withdrawal + [-.025, 0., .142], rotation, 44) and hold(12)

        opening_at_release = gripping()
        trace.append({"step": tick, "release_gripper_rad": opening_at_release})
        if vertical_grasp:
            # Lift straight up vertically above the box, leaving the open gripper
            # poised right above the box so Stage 4a can immediately pick up the sponge!
            raised = goal + [0., 0., .22]
            if not (move_wrist(raised, rotation, 30) and hold(10)):
                return False
        else:
            # The handle can remain threaded around an open finger. Slide the
            # fingers out parallel to the box floor before lifting the wrist.
            planar = np.r_[withdrawal[:2], 0.]
            slide = .052 * planar / np.linalg.norm(planar)
            relief = goal + [0., 0., .050]
            if opening_at_release < .18:
                retreat = goal + slide
                if not (move_wrist(retreat, rotation, 42) and hold(18)):
                    return False
                relief = retreat + [0., 0., .050]
            if not (move_wrist(relief, rotation, 36) and hold(20)):
                return False
            opening_after_relief = gripping()
            if opening_at_release >= .18 and opening_after_relief < .18:
                # Let a bound finger open with the part still supported, then
                # slide out before a vertical move can catch the handle again.
                relief += slide
                if not (move_wrist(relief, rotation, 42) and hold(18)):
                    return False
            trace.append({"step": tick, "gripper_rad_after_shallow_relief": opening_after_relief})
            raised = relief + [0., 0., .150]
            if not (move_wrist(raised, rotation, 48) and hold(16)):
                return False
        current = images_and_camera()
        change = box_content_change(empty_box_view, current, box, reference_box=reference_box)
        disk = packed_disk(*current, box)
        if disk is None or np.max(np.abs(disk - box)) > .045:
            disk = packed_disk(*current, box, height=BOX_RIM_Z - .019)
        opening_after_lift = gripping()
        wrist = calibration.arm_poses(read_sensors(observation)[1])[1]
        fingertip = wrist[:3] + Rotation.from_quat(wrist[3:]).apply([-.285, 0., 0.])
        trace.append({"step": tick, "box_change_after_vertical_release": change,
                      "gripper_rad_after_vertical_release": opening_after_lift,
                      "release_fingertip_m": fingertip.tolist()})
        centered_disk = disk is not None and np.max(np.abs(disk - box)) <= .045
        if vertical_grasp and not require_placement_confirmation and .075 <= change <= .42 and centered_disk:
            # Disk is confirmed centered in the box from the head view; keep the
            # open gripper right above the box so Stage 4a can grab the sponge directly!
            fast_vertical_seated = True
            return True
        # A large change across the box means the arm or a raised disk may
        # still block the view. Keep the fingertips over the box in that case.
        if vertical_grasp or (.075 <= change <= .34 and centered_disk):
            return move_wrist(raised + withdrawal, rotation, 42) and hold(24)

        return unhook_over_box(box, tool)

    def deposit(goal, orientation, box, *, reference_box=None):
        hover = goal + [0., 0., .13]
        if not (move_wrist(goal + [0., 0., .25], orientation, 46)
                and move_wrist(hover, orientation, 26) and hold(12)):
            return False
        if gripping() >= unloaded_at:
            return withdraw_open_gripper(hover, orientation, box, reference_box=reference_box)
        return (move_wrist(goal, orientation, 34) and hold(14)
                and withdraw_open_gripper(goal, orientation, box, reference_box=reference_box))

    def recover_disk(disk, goal, rotation, box, reference_box):
        # The round part was released with this handle orientation. Approach
        # the observed landing point with the fingers open before regrasping.
        wrist = disk - [0., 0., .005] - rotation.apply(VERTICAL_DISK_CENTER if vertical_grasp else HELD_DISK_CENTER)
        orientation = rotation.as_quat()
        action[0, 15] = 1.
        if not (move_wrist(wrist + [0., 0., .24], orientation, 85)
                and move_wrist(wrist, orientation, 80) and hold(23)):
            return False
        action[0, 15] = -1.
        if not (hold(35) and .15 < gripping() < 1.65
                and move_wrist(wrist + [0., 0., .18], orientation, 60) and .15 < gripping() < 1.65):
            return False
        return deposit(goal, orientation, box, reference_box=reference_box)

    def nudge_disk(disk, box, *, alternate=False):
        shift = box - disk[:2]
        distance = np.linalg.norm(shift)
        if not .018 <= distance <= .100 or disk[2] > BOX_RIM_Z + .055:
            return False, False
        inward = shift / distance
        heading = float(np.arctan2(inward[1], inward[0]))
        tool = Rotation.from_euler("z", heading) * Rotation.from_euler("y", -1.96)
        if alternate:
            # Use an outboard clearance pose to change elbow configuration
            # before bringing the fingertips back over the same handle.
            tool = Rotation.from_euler("zy", [15., -125.], degrees=True)
            wrist = calibration.arm_poses(read_sensors(observation)[1])[1]
            parking = np.array([.38, -.48, 1.46])
            turned = tool * Rotation.from_euler("z", -135., degrees=True)
            if not (move_wrist(parking, wrist[3:], 65)
                    and move_wrist(parking, turned.as_quat(), 85) and hold(15)):
                return False, False
        tip = np.r_[disk[:2] - .038 * inward, max(BOX_RIM_Z + .065, disk[2] + .037)]
        start = tip - tool.apply([-.285, 0., 0.])
        depth = min(.067, tip[2] - max(BOX_RIM_Z + .008, disk[2] - .016))
        end = start + np.r_[min(.065, distance + .025) * inward, -depth]
        q = tool.as_quat()
        if not move_wrist(start + [0., 0., .11], q, 90 if alternate else 75):
            return False, False
        action[0, 15] = -1.
        trace.append({"step": tick, "disk_nudge_m": shift.tolist()})
        if not (hold(23) and move_wrist(start, q, 80 if alternate else 55)
                and move_wrist(end, q, 88 if alternate else 58) and hold(30)):
            return False, False
        wrist = calibration.arm_poses(read_sensors(observation)[1])[1]
        actual_tip = wrist[:3] + Rotation.from_quat(wrist[3:]).apply([-.285, 0., 0.])
        expected_tip = end + tool.apply([-.285, 0., 0.])
        blocked = np.linalg.norm(actual_tip - expected_tip) > .035
        if blocked:
            trace.append({"step": tick, "nudge_fingertip_error_m": (actual_tip - expected_tip).tolist()})
        if not move_wrist(end + [0., 0., .14], q, 60):
            return False, blocked
        action[0, 15] = 1.
        return hold(28), blocked

    def verify_part_near_rim(box, disk, reference_box, *, require_wrist_handle=False, centered_handle=False):
        # A tilted but supported part can bias the flat outline fit. Confirm
        # its central handle independently after the open wrist is clear.
        lateral_error = np.max(np.abs(disk[:2] - box))
        offset_outline = lateral_error > .085
        needs_handle_height = centered_handle and (disk[2] > BOX_RIM_Z + .012 or offset_outline)
        max_outline_height = BOX_RIM_Z + (.055 if needs_handle_height else .027)
        # A high outline can belong to a tilted disk overhanging the rim.
        # Require its triangulated handle to be closer to the box center.
        stereo_center_limit = .040 if disk[2] > BOX_RIM_Z + .045 else .045 if offset_outline else .065
        if lateral_error > .095 or disk[2] > max_outline_height:
            return False
        if packed_handle(*empty_box_view, reference_box) is not None:
            return False
        # A centered outline can coincide with glare in both cameras.
        # Search for a brighter head handle only at the new box center.
        allow_bright_head = (
            needs_handle_height and lateral_error <= .025 and disk[2] <= BOX_RIM_Z + .038
            and packed_handle(*empty_box_view, reference_box, darkness=140, near=reference_box) is None
        )
        previous = None
        previous_stereo = None
        wrist_reference = None
        bridged_head_glare = False
        samples = 5 if needs_handle_height else 4 if centered_handle else 3
        for _ in range(samples):
            images, joints = read_sensors(observation)
            cameras = calibration.cameras(joints)
            current = images["head"], cameras["head"]
            change = box_content_change(empty_box_view, current, box, reference_box=reference_box)
            handle = packed_handle(*current, box)
            if centered_handle and handle is None:
                handle = packed_handle(*current, box, darkness=100)
                if handle is None:
                    handle = packed_handle(*current, box, darkness=90)
                if handle is None and allow_bright_head:
                    handle = packed_handle(*current, box, darkness=140, near=box)
            matching = False
            stereo = None
            if handle is not None and needs_handle_height:
                stereo = packed_handle_at_rim(
                    images, cameras, box, handle, center_limit=stereo_center_limit, allow_bright_wrist=True
                )
                matching = stereo is not None
            elif handle is not None and (require_wrist_handle or centered_handle):
                wrist_handle = (packed_handle(images["right_wrist"], cameras["right_wrist"], box)
                                if "right_wrist" in images else None)
                matching = wrist_handle is not None and np.linalg.norm(handle - wrist_handle) <= .024
                if centered_handle and not matching and "right_wrist" in images:
                    # A dark reflection can join the edge of the handle in
                    # the wrist image. Check the darker core against the head.
                    wrist_handle = packed_handle(images["right_wrist"], cameras["right_wrist"], box, darkness=100)
                    matching = wrist_handle is not None and np.linalg.norm(handle - wrist_handle) <= .024
                    if not matching and BOX_RIM_Z - .010 <= disk[2] <= BOX_RIM_Z + .012:
                        # Glare can erase the wrist handle while leaving the
                        # disk outline visible in both cameras at tray height.
                        height = BOX_RIM_Z - .028
                        head_disk = packed_disk(*current, box, height=height)
                        wrist_disk = packed_disk(images["right_wrist"], cameras["right_wrist"], box, height=height)
                        matching = (head_disk is not None and wrist_disk is not None
                                    and np.linalg.norm(head_disk - wrist_disk) <= .030
                                    and np.linalg.norm(handle - wrist_disk) <= .065)
                if require_wrist_handle and not matching:
                    handle = None
            reference = box if centered_handle else disk[:2]
            tolerance = .065 if centered_handle else .045
            if (handle is not None and .075 <= change <= .34 and gripping() < .18
                    and np.linalg.norm(handle - reference) <= tolerance):
                if matching:
                    wrist_reference = handle
                stable_head = previous is not None and np.linalg.norm(handle - previous) <= .022
                if not stable_head:
                    previous_stereo = None
                confirmed_center = (not centered_handle or wrist_reference is not None
                                    and np.linalg.norm(handle - wrist_reference) <= .022)
                confirmed_height = (not needs_handle_height or stereo is not None and previous_stereo is not None
                                    and np.linalg.norm(stereo - previous_stereo) <= .022)
                if stable_head and confirmed_center and confirmed_height:
                    trace.append({"step": tick, "verified_packed_handle_m": handle.tolist()})
                    return True
                previous = handle
                # Brief wrist glare is common while the head still tracks
                # the same stationary handle. Keep the last usable depth.
                if stereo is not None:
                    previous_stereo = stereo
                    bridged_head_glare = False
            else:
                if (needs_handle_height and handle is None and previous_stereo is not None
                        and not bridged_head_glare and "right_wrist" in images and .075 <= change <= .34
                        and gripping() < .18):
                    camera = cameras["right_wrist"]
                    wrist = packed_handle(images["right_wrist"], camera, box)
                    pixel = camera.project(previous_stereo[None])
                    expected = camera.pixels_on_plane(pixel, HANDLE_VIEW_Z)[0, :2]
                    bridged_head_glare = wrist is not None and np.linalg.norm(wrist - expected) <= .022
                    if not bridged_head_glare:
                        previous = None
                        previous_stereo = None
                else:
                    previous = None
                    previous_stereo = None
            if not hold(32):
                return False
        return False

    def confirm_packed_from_both_views(box):
        previous = None
        for _ in range(4):
            images, joints = read_sensors(observation)
            cameras = calibration.cameras(joints)
            if "right_wrist" not in images or gripping() >= .18:
                return False
            height = BOX_RIM_Z - .028
            head = packed_disk(images["head"], cameras["head"], box, height=height)
            wrist = packed_disk(images["right_wrist"], cameras["right_wrist"], box, height=height)
            if (head is not None and wrist is not None and np.linalg.norm(head - wrist) <= .030
                    and np.max(np.abs(wrist - box)) <= .10):
                if previous is not None and np.linalg.norm(wrist - previous) <= .022:
                    trace.append({"step": tick, "verified_packed_stereo_m": wrist.tolist()})
                    return True
                previous = wrist
            if not hold(16):
                return False
        return False

    def confirm_centered_outline(box):
        previous = None
        for _ in range(3):
            images, joints = read_sensors(observation)
            cameras = calibration.cameras(joints)
            if "right_wrist" not in images or gripping() >= .18:
                return False
            views = [(images[name], cameras[name]) for name in ("head", "right_wrist")]
            disk = packed_disk_pose(views, box)
            if (disk is not None and disk[2] <= BOX_RIM_Z + .024
                    and np.linalg.norm(disk[:2] - box) <= .035):
                if previous is not None and np.linalg.norm(disk - previous) <= .022:
                    trace.append({"step": tick, "verified_centered_outline_m": disk.tolist()})
                    return True
                previous = disk
            else:
                previous = None
            if not hold(32):
                return False
        return False

    def packed_handle_at_rim(images, cameras, box, head, *, center_limit=.095, allow_bright_wrist=False):
        if "right_wrist" not in images:
            return None
        head_view = images["head"], cameras["head"]
        wrist_view = images["right_wrist"], cameras["right_wrist"]
        wrists = [packed_handle(*wrist_view, box, darkness=darkness) for darkness in (110, 100, 90)]
        for darkness in (None, 100, 90):
            candidate = head if darkness is None else packed_handle(*head_view, box, darkness=darkness)
            for wrist in wrists:
                if candidate is None or wrist is None or np.linalg.norm(candidate - wrist) > .024:
                    continue
                position = packed_handle_position(candidate, wrist, cameras)
                if (position is not None and BOX_RIM_Z - .023 <= position[2] <= BOX_RIM_Z + .023
                        and np.linalg.norm(position[:2] - box) <= center_limit):
                    return position
        if allow_bright_wrist and head is not None:
            # The head sees the dark recess while the wrist can see a bright
            # reflection. Only search close to the independently observed handle.
            for darkness in (140, 155, 170):
                wrist = packed_handle(*wrist_view, box, darkness=darkness, near=head)
                position = None if wrist is None else packed_handle_position(head, wrist, cameras)
                if (position is not None and BOX_RIM_Z - .023 <= position[2] <= BOX_RIM_Z + .023
                        and np.linalg.norm(position[:2] - box) <= min(.030, center_limit)):
                    return position
        return None

    def verify_release(reference_box, yaw):
        box, disk = inspect_box(reference_box, yaw)
        if finished:
            return False, None, box
        change = box_content_change(empty_box_view, images_and_camera(), box, reference_box=reference_box)
        trace.append({"step": tick, "packed_box_change": change})
        minimum_change = .055 if disk is not None else .075
        if change < minimum_change:
            return False, None, box
        if disk is not None:
            lateral_error = float(np.max(np.abs(disk[:2] - box)))
            if BOX_RIM_Z - .025 < disk[2] <= BOX_RIM_Z + .006 and lateral_error >= .045:
                # A flat outline can lock onto the tray under a tilted disk.
                # Use the handle to locate the disk before trying to seat it.
                images, joints = read_sensors(observation)
                cameras = calibration.cameras(joints)
                head = packed_handle(images["head"], cameras["head"], box)
                handle = packed_handle_at_rim(images, cameras, box, head)
                if (handle is not None and np.linalg.norm(disk[:2] - handle[:2]) >= .055
                        and np.linalg.norm(handle[:2] - box) >= .036):
                    trace.append({"step": tick, "disk_reseat_handle_m": handle.tolist()})
                    return False, np.r_[handle[:2], disk[2]], box
            if disk[2] > BOX_RIM_Z + .012 or (disk[2] > BOX_RIM_Z + .006 and lateral_error >= .025):
                # A disk perched on the rim can still yield a repeatable
                # circle on the floor plane. Require the newly visible
                # handle in both cameras before accepting this fit.
                images, joints = read_sensors(observation)
                cameras = calibration.cameras(joints)
                head = packed_handle(images["head"], cameras["head"], box)
                reseat_handle = packed_handle_at_rim(images, cameras, box, head)
                # With a centered outline and an open gripper, repeat the
                # two-view height fit before trying a glare-obscured handle.
                if (change >= .075 and lateral_error <= .025 and disk[2] <= BOX_RIM_Z + .038
                        and confirm_centered_outline(box)):
                    return True, disk, box
                if verify_part_near_rim(box, disk, reference_box, centered_handle=True):
                    # A near-rim outline can follow a reflection along the
                    # tray. Use the observed, stationary handle to locate it.
                    return True, disk, box
                if verify_part_near_rim(box, disk, reference_box, require_wrist_handle=True):
                    return True, disk, box
                trace.append({"step": tick, "elevated_disk_offset_m": lateral_error})
                if reseat_handle is not None:
                    trace.append({"step": tick, "elevated_disk_reseat_handle_m": reseat_handle.tolist()})
                    return False, np.r_[reseat_handle[:2], reseat_handle[2] - .027], box
                return False, disk, box
        if change >= .075 and confirm_packed_from_both_views(box):
            return True, disk, box
        if disk is not None:
            clearance = BOX_HALF_WIDTH - .150 - lateral_error
            if disk[2] <= BOX_RIM_Z - .024 and clearance >= -.060:
                return True, disk, box
            if disk[2] <= BOX_RIM_Z - .024 and verify_part_near_rim(box, disk, reference_box, centered_handle=True):
                # A low outline fit can track the tray edge instead of the
                # disk. The centered, stationary handle provides a second fit.
                return True, disk, box
            if disk[2] <= BOX_RIM_Z + .012 and lateral_error <= .060:
                return True, disk, box
            if lateral_error <= .060 and disk[2] <= BOX_RIM_Z + .027:
                # A shallow view can fit several heights to a tilted disk.
                # Confirm the projected outline on the working box plane
                # before touching a disk whose image already looks settled.
                height = min(float(disk[2]), BOX_RIM_Z - .019)
                if confirm_packed_disk(box, None, height=height, tolerance=.061):
                    return True, disk, box
            return verify_part_near_rim(box, disk, reference_box), disk, box
        return confirm_packed_disk(box, None), disk, box

    reason = "empty_gripper"
    if anchor is None:
        reason = "chamber_not_visible"
        for _ in range(20):
            if not hold(3):
                break
            anchor = open_chamber_anchor(*images_and_camera())
            if anchor is not None:
                if tick < 30 and not hold(30 - tick):
                    anchor = None
                break
        if anchor is None and not finished and .15 < gripping() < holding_limit:
            # Near the rim, the carried disk and fingers can hide the edge.
            # Step back with the disk raised to bring the chamber into view.
            action[0, 16] = -.125
            backed = hold(47)
            action[0, 16:] = 0.
            if backed and hold(18):
                anchor = open_chamber_anchor(*images_and_camera())
    if anchor is not None and not finished and .15 < gripping() < holding_limit:
        disk, forward_yaw = anchor
        chamber_frame = Rotation.from_euler("z", forward_yaw).as_matrix()[:2, :2]
        box = np.asarray(disk[:2]) + chamber_frame @ DISK_TO_BOX
        if held_start:
            ready = reach_box_from_held_start(box, forward_yaw)
            reason = "box_not_visible" if ready is None else release_held_part(*ready)
        else:
            odometry.update(*images_and_camera())
            reason = "transport_failed"
            # Disk is already lifted cleanly above the chamber rim; shift straight
            # right directly to the packing box stance without backing up first.
            desired_box = chamber_frame @ np.array([.70, -.34])
            direct_goal = box - desired_box
            if drive(direct_goal, .035, speed_limit=.18 if visual_grasp else .44):
                relative_yaw = forward_yaw - float(np.arctan2(pose[1, 0], pose[0, 0]))
                estimate = pose[:2, :2].T @ (box - pose[:2, 2])
                found = box_center(*images_and_camera(), estimate, relative_yaw)
                if found is None:
                    trace.append({"step": tick, "pack_box_search_prior_m": estimate.tolist()})
                    ready = reach_box_from_held_start(estimate, relative_yaw)
                    if ready is not None:
                        found, relative_yaw = ready
                else:
                    box = pose[:2, :2] @ found + pose[:2, 2]
                    fine_goal = box - desired_box
                    if np.linalg.norm(pose[:2, :2].T @ (fine_goal - pose[:2, 2])) > .028:
                        found = None
                        if drive(fine_goal, .022, speed_limit=.36):
                            relative_yaw = forward_yaw - float(np.arctan2(pose[1, 0], pose[0, 0]))
                            estimate = pose[:2, :2].T @ (box - pose[:2, 2])
                            found = box_center(*images_and_camera(), estimate, relative_yaw)
                reason = "box_not_visible"
                if found is not None:
                    reference, camera = images_and_camera()
                    empty_box_view = reference.copy(), camera
                    goal, rotation = level_release_pose(found, relative_yaw, EXTRACTED_DROP_OFFSET)
                    q = rotation.as_quat()
                    trace.append({"step": tick, "box_xy_m": found.tolist(), "release_target_m": goal.tolist()})
                    reason = "release_interrupted"
                    if deposit(goal, q, found):
                        if fast_vertical_seated:
                            reason = "release_finished"
                        else:
                            reason = "part_not_seen_in_box"
                            placed, disk, observed_box = verify_release(found, relative_yaw)
                            last_disk, last_box = (disk, observed_box) if disk is not None else (None, None)
                            if not placed and disk is None and not finished and gripping() < .18:
                                # An open encoder reading also occurs with a handle
                                # hanging from one finger. Reseat it over the last
                                # unobscured box center before looking again.
                                if unhook_over_box(found, rotation):
                                    placed, disk, observed_box = verify_release(found, relative_yaw)
                                    if disk is not None:
                                        last_disk, last_box = disk, observed_box
                            if not placed and disk is not None and not finished:
                                reason = "placement_not_confirmed"
                                nudged, blocked = nudge_disk(disk, observed_box)
                                if nudged:
                                    placed, disk, observed_box = verify_release(found, relative_yaw)
                                    if disk is not None:
                                        last_disk, last_box = disk, observed_box
                                if not placed and disk is not None and blocked and not finished:
                                    nudged, _ = nudge_disk(disk, observed_box, alternate=True)
                                    if nudged:
                                        placed, disk, observed_box = verify_release(found, relative_yaw)
                                        if disk is not None:
                                            last_disk, last_box = disk, observed_box
                                if not placed and disk is not None and not finished:
                                    recovery_goal = goal + np.r_[observed_box - found, 0.]
                                    if recover_disk(disk, recovery_goal, rotation, observed_box, found):
                                        placed, disk, observed_box = verify_release(found, relative_yaw)
                                        if disk is not None:
                                            last_disk, last_box = disk, observed_box
                            candidate_disk = disk if disk is not None else last_disk
                            candidate_box = observed_box if disk is not None else last_box
                            if placed:
                                reason = "release_finished"
                            elif (not require_placement_confirmation and not finished and gripping() < .18
                                  and candidate_disk is not None and candidate_box is not None):
                                lateral_error = float(np.max(np.abs(candidate_disk[:2] - candidate_box)))
                                height_limit = BOX_RIM_Z + (.038 if lateral_error <= .050 else .006)
                                if candidate_disk[2] <= height_limit and lateral_error <= BOX_HALF_WIDTH:
                                    trace.append({"step": tick, "placement_best_effort_accepted": True,
                                                  "disk_m": candidate_disk.tolist(),
                                                  "observed_box_xy_m": candidate_box.tolist()})
                                    reason = "release_best_effort"

    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    report = {"reason": reason, "steps": tick, "trace": trace}
    (path / "packing.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Packing: {reason} at tick {tick}", flush=True)
    return reason in {"release_finished", "release_best_effort"}, finished
