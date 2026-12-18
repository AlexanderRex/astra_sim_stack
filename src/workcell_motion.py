"""Cartesian wrist targets and base moves on the Galbot interface.

The base pose comes from the robot's own state (reported hand poses and arm encoders, see
base_drive.Odometry). Where the workcell is comes from the cameras: ``anchor`` stores a camera
measurement of the chamber, and from then on ``stance`` and ``chamber_view`` follow the base.

There are two ways to move. ``wrist``, ``hold`` and ``drive`` send one move and wait for it. ``send``
and ``travel`` start smooth curves that run in the background of every ``step``, so both arms and the
base can work at the same time; ``run`` advances several scripted behaviours side by side and
``sweep`` moves arms and base together along one variable, such as the angle of the lid.
"""

import functools
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from astra.perception.bench_fit import fit_bench
from astra.perception.galbot import GalbotCalibration, array, read_sensors
from astra.perception.planar_odometry import PlanarOdometry
from base_drive import Odometry
from motion_curves import (
    DT, FINGER, ArmCurve, ArmKinematics, BaseCurve, compose, invert, planar_matrix, pose_matrix, wrap,
)

LEFT, RIGHT = 0, 1
# For finding where the time goes: with this on, every timed behaviour (see _timed) that lasts two ticks or more is
# recorded in ``timeline`` as [name, calling file:line, first tick, tick after it].
TIMELINE = False


def _timed(method):
    """Record the span of a behaviour of WorkcellMotion in its ``timeline`` when TIMELINE is on."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        behaviour = method(self, *args, **kwargs)
        if not TIMELINE:
            return behaviour
        frame = sys._getframe(1)
        return self._timing(method.__name__, f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}",
                            behaviour)
    return wrapper
ARM_LAG = .234          # s, how far an arm trails its commanded pose
PRESS_SHORT = .006      # m before the expected touch from which a hand that stops is taken to touch
PRESS_BOOST = .012      # m that a hand stopped short of that may be pushed on, ...
PRESS_BOOST_RATE = .03  # m/s ... and how fast
# A hand still stopped short this long (s) after the whole boost is taken to touch after all: the face is nearer
# than expected (one 13.5 mm early pushed on for the whole patience, 6 s, though its contact had counted at once).
PRESS_STUCK = .3
# The hand eases off toward the expected touch at this rate (1/s) and comes on at its slow pace (see press) from this
# far (m) before it: the faces were found within 6 mm of where they were expected (100 eval episodes).
PRESS_EASE_RATE, PRESS_EASE = 6., .005
# A push starts once what it takes to hold the hand up (see press) has kept within this much (m) for that many ticks
# with the hand slower than that (m/s), or after the last of these seconds.
PRESS_HOLD_SPREAD, PRESS_HOLD_TICKS, PRESS_HOLD_SPEED, PRESS_SETTLE = .0005, 5, .010, .8
BASE_SMOOTHING = .1     # per tick, applied to base velocity commands by the interface
# A base that is asked to move but hardly does is held by something, as when a hand or what it holds is caught in
# the chamber. Its stance error then grows and the command climbs to its limit: in an eval run (2026-12-17) the turn
# stayed at 1.3 rad/s for 4 s with the old part in the hand at the rim, the robot then also set off sideways, and it
# tipped over. So once the base has fallen this short of what it is asked (turn rad/s, speed m/s, share of either)
# for this many ticks in a row with a hand at the chamber (within this far, m, outside its walls), it is stopped
# where it is and held there for a while. In 144 dev runs the longest such spell was 13 ticks (pushing the lid).
BLOCKED_TURN, BLOCKED_SPEED, BLOCKED_SHARE = .6, .5, .35
BLOCKED_TICKS, BLOCKED_HOLD_TICKS = 25, 50
BLOCKED_NEAR_CHAMBER = .15
CHAMBER_HALF = .35      # m, half the inner width of the chamber
ARM_SAG = np.array([0., 0., .0105])     # m, how far an arm hangs below its commanded pose under its own weight
BASE_HEIGHT = .032      # m, height of the level base frame in the fixed frame of the reported hand poses
PART_SAG = np.array([0., 0., .008])     # more with one of the disks in the hand
DISK_Z = .961           # height used for chamber centers by the stage scripts
JOINT_STIFFNESS = 1400. # N m/rad, of the arm drives
STRAIGHT_SHOULDER = np.deg2rad(8.)      # of the second joint; at zero the first and third one turn about the same axis
# A blended move (see WorkcellMotion.send) sets off at no more than this many times the speed it takes, on average, to
# cover its way: a cubic that starts faster than three times that goes past its end and back.
BLEND_REACH = 2.5
BLEND_SWAY = .05        # share of its length by which a blended move may swing off its way (at least 4 mm)


class _ArmTask:
    """Background reference of one arm: a curve, a fixed pose, or a live function."""

    def __init__(self, frame, reference):
        self.frame = frame
        self.curve = self.goal = self.source = None
        self.pace = None               # (times, speed factor) that keeps the joints within their limits
        self.clock = 0.
        self.push = None               # (force, point of the hand where it acts, speed until it meets something,
                                       #  direction in which the hand is free to go)
        self.pushing = False
        self.measured = reference      # last measured wrist pose
        self.load = np.zeros(3)        # sag caused by what the hand carries
        self.offset = np.zeros(3)      # slow correction for what is left of the sag
        self.reference = reference     # last reference in the base frame
        self.velocity = np.zeros(3)    # of the reference, base frame (m/s)
        self.error = self.turn_error = self.speed = 0.

    @property
    def done(self):
        return self.source is None and (self.curve is None or self.clock >= self.curve.duration - 1e-9)


class WorkcellMotion:
    def __init__(self, env, observation, grippers=(-1., 1.), *, chamber=None):
        self.env = env
        self.observation = observation
        self.calibration = GalbotCalibration()
        self.action = np.r_[self.arm_poses().ravel(), grippers, 0., 0., 0.][None].astype(np.float32)
        # Without hand poses in the observation, fall back to tracking the floor in the head images.
        self.hands = Odometry() if "eef_pos" in observation["policy"] else None
        self.odometry = PlanarOdometry()
        self._local = np.eye(3)        # frame in which ``pose`` is expressed
        self._visual_pose = np.eye(3)
        self.pose = np.eye(3)
        self.lost = 0
        self.tick = 0
        self.timeline = []
        self.terminated = False
        self.finished = False
        self._wrist_plan = None
        self.chamber = chamber         # chamber pose (x, y, yaw) in the hand-pose world frame
        self._tasks = [None, None]
        self._kinematics = None
        self._base_goal = None
        self._base_curve = None
        self._base_source = self._base_ahead = None
        self._base_clock = 0.
        self._base_velocity = np.zeros(3)
        self._base_offset = np.zeros(3)     # velocity that holds the base against contact forces
        self.base_error = 0.
        self._base_seen = None              # last measured stance and its tick, for how fast the base moves
        self._base_moving = np.zeros(3)     # measured base velocity in the base frame, smoothed
        self._blocked = 0                   # ticks in a row the base fell short of what it was asked
        self._base_hold = 0                 # tick until which a blocked base is held where it stopped
        self.base_stops = []                # ticks at which a blocked base was stopped

    # -- state ---------------------------------------------------------------------------------
    def world_pose(self):
        """Base pose (x, y, yaw) in the fixed frame of the reported hand poses."""
        state, _ = self.hands.read(self.observation)
        return np.array([state.x, state.y, state.yaw])

    def tilt(self):
        """How the chassis leans away from its level pose while a hand pushes against something."""
        if self.hands is None:
            return np.eye(4)
        x, y, yaw = self.world_pose()
        real = np.eye(4)
        real[:3, 3] = np.mean([frame[:3, 3] for frame in self.hands.frames], axis=0) - [0., 0., BASE_HEIGHT]
        real[:3, :3] = Rotation.from_matrix([frame[:3, :3] for frame in self.hands.frames]).mean().as_matrix()
        return planar_matrix(invert(np.array([x, y, yaw]))) @ real

    @property
    def pose(self):
        """Base pose as a homogeneous transform in the local frame last set by assignment."""
        if self.hands is None:
            return self._visual_pose
        return self._local @ _homogeneous(self.world_pose())

    @pose.setter
    def pose(self, value):
        if self.hands is None:
            self._visual_pose = np.array(value, dtype=float)
        else:
            self._local = np.asarray(value, dtype=float) @ np.linalg.inv(_homogeneous(self.world_pose()))

    def arm_poses(self):
        _, joints = read_sensors(self.observation)
        return self.calibration.arm_poses(joints)

    def head(self):
        images, joints = read_sensors(self.observation)
        return images["head"], self.calibration.cameras(joints)["head"]

    def grip(self, arm=1):
        return float(array(self.observation["policy"]["gripper_pos"])[0, arm])

    # -- chamber frame: origin at the chamber center, x away from the robot, y to its left ------
    def anchor(self, view, weight=1.):
        """Remember the chamber at a camera measurement (center, heading) in the current base frame."""
        center, yaw = view
        measured = compose(self.world_pose(), np.array([center[0], center[1], yaw]))
        if self.chamber is None or weight >= 1.:
            self.chamber = measured
            return
        # Blend at the robot, where the measurement was made.
        current, observed = self.stance, invert(np.array([center[0], center[1], yaw]))
        blended = current + weight * np.array([*(observed[:2] - current[:2]), wrap(observed[2] - current[2])])
        self.chamber = compose(self.world_pose(), invert(blended))

    def locate(self, *, guess=None, spread=None, lid_angle=0., minimum_score=.55):
        """Find the workbench in the current head image and anchor the chamber frame to it."""
        for _ in range(6):
            fit = fit_bench(*self.head(), guess=guess, spread=spread, lid_angle=lid_angle) if self.tick > 1 else None
            if fit is not None and fit.score >= minimum_score and fit.rms_px < 1.2:
                self.anchor(fit.view)
                return True
            if not self.step():
                break
        return False

    @property
    def stance(self):
        """Base pose (x, y, yaw) in the chamber frame."""
        return compose(invert(self.chamber), self.world_pose())

    def chamber_view(self):
        """Chamber center and heading in the current base frame, as a camera detection reports them."""
        x, y, yaw = invert(self.stance)
        return np.array([x, y, DISK_Z]), float(yaw)

    def in_chamber(self, arm):
        """Measured wrist pose as a homogeneous transform in the chamber frame."""
        wrist = self.arm_poses()[arm]
        return planar_matrix(self.stance) @ self.tilt() @ pose_matrix(wrist[:3], Rotation.from_quat(wrist[3:]))

    def fingertip(self, arm):
        """Measured position between the fingertips in the chamber frame."""
        wrist = self.in_chamber(arm)
        return wrist[:3, 3] - FINGER * wrist[:3, 0]

    # -- background wrist interpolation --------------------------------------------------------
    def start_wrists(self, targets, ticks):
        """Queue non-blocking multi-arm interpolation that advances in parallel with base motion."""
        if ticks <= 0 or not targets:
            self._wrist_plan = None
            return
        starts = []
        paths = []
        for arm, position, orientation in targets:
            offset = arm * 7
            current = self.action[0, offset:offset + 7]
            starts.append((offset, current[:3].copy(), np.asarray(position, dtype=np.float32)))
            paths.append(Slerp([0., 1.], Rotation.from_quat([current[3:], orientation.as_quat()])))
        self._wrist_plan = [0, int(ticks), starts, paths]

    def finish_wrists(self, track=False):
        """Finish any remaining ticks of an active background wrist move."""
        while self._wrist_plan is not None:
            if not self.step(track=track):
                return False
        return True

    def _advance_wrist_plan(self):
        if self._wrist_plan is None:
            return
        self._wrist_plan[0] += 1
        step_idx, total, starts, paths = self._wrist_plan
        fraction = min(1., step_idx / float(total))
        for (offset, start_pos, end_pos), path in zip(starts, paths):
            self.action[0, offset:offset + 3] = start_pos + fraction * (end_pos - start_pos)
            self.action[0, offset + 3:offset + 7] = path(fraction).as_quat()
        if step_idx >= total:
            self._wrist_plan = None

    # -- one control tick ----------------------------------------------------------------------
    def step(self, track=False):
        if self.finished:
            return False
        self._advance_wrist_plan()
        self._advance_tasks()
        self.observation, terminated, truncated = self.env.step(self.action)
        self.terminated = bool(np.asarray(terminated).any())
        self.finished = self.terminated or bool(np.asarray(truncated).any())
        self.tick += 1
        if self.finished:
            return False
        if self.hands is not None:
            self.hands.read(self.observation)
            return True
        if track and self.tick % 2 == 0:
            delta = self.odometry.update(*self.head())
            if delta is None:
                self.lost += 1
            else:
                self._visual_pose = self._visual_pose @ delta
                self.lost = 0
        return self.lost < 4

    def _timing(self, name, where, behaviour):
        start = self.tick
        result = yield from behaviour
        if self.tick - start >= 2:
            self.timeline.append([name, where, start, self.tick])
        return result

    def hold(self, ticks, track=False):
        return all(self.step(track=track) for _ in range(ticks))

    def settle_gripper(self, arm, command, ticks):
        self.action[0, 14 + arm] = command
        return self.hold(ticks)

    def wrist(self, arm, position, orientation, ticks):
        self._wrist_plan = None
        self._tasks[arm] = None
        offset = arm * 7
        target = self.action[0, offset:offset + 7]
        start_position = target[:3].copy()
        path = Slerp([0., 1.], Rotation.from_quat([target[3:], orientation.as_quat()]))
        for fraction in np.linspace(0., 1., ticks + 1)[1:]:
            target[:3] = start_position + fraction * (position - start_position)
            target[3:] = path(fraction).as_quat()
            if not self.step():
                return False
        return True

    def wrists(self, targets, ticks):
        """Move multiple arms in parallel over a single interpolation."""
        self.start_wrists(targets, ticks)
        return self.finish_wrists()

    def start_tracking(self):
        self.lost = 0
        if self.hands is None:
            self.odometry = PlanarOdometry()
            self.odometry.update(*self.head())

    @property
    def yaw(self):
        pose = self.pose
        return float(np.arctan2(pose[1, 0], pose[0, 0]))

    def relative_xy(self, location):
        pose = self.pose
        return pose[:2, :2].T @ (location - pose[:2, 2])

    def drive(self, target, yaw, tolerance=.025, heading_tolerance=.04, speed_limit=.45, *, stop_at_goal=True):
        self.start_tracking()
        recoveries = 0
        for _ in range(110):
            delta = self.relative_xy(target)
            heading = (yaw - self.yaw + np.pi) % (2 * np.pi) - np.pi
            if np.linalg.norm(delta) <= tolerance and abs(heading) <= heading_tolerance:
                if not stop_at_goal:
                    return True
                self.action[0, 16:] = 0.
                settled = self.hold(8, track=True)
                if not settled and not self.finished:
                    self.start_tracking()
                    settled = self.hold(6)
                return settled
            speed = np.clip(3.2 * delta, -speed_limit, speed_limit)
            self.action[0, 16:] = [*speed, np.clip(3.2 * heading, -.70, .70)]
            if not self.hold(5, track=True):
                if self.finished or recoveries >= 3:
                    break
                recoveries += 1
                self.action[0, 16:] = 0.
                self.start_tracking()
                if not self.hold(6):
                    break
                self.start_tracking()
        self.action[0, 16:] = 0.
        return False

    # -- overlapping moves ---------------------------------------------------------------------
    def send(self, arm, waypoints, *, frame="chamber", speed=.7, turn=2., acceleration=3.5, times=None,
             joint_speed=1.25, blend=False, keep_speed=False):
        """Start an arm through (position, rotation) waypoints; a rotation of None keeps the last one.

        The curve runs in the background of every step and ends at rest. Returns its duration in
        seconds. ``times`` fixes the arrival times; otherwise they follow from the limits. With
        ``blend`` it sets off at the speed the arm's reference has (else from rest), so that a move
        sent while another one is still under way takes over from it without stopping. It then sets off slower if its
        speed would carry it past its end or off its way, unless ``keep_speed`` (give ``times`` to suit that speed).
        """
        task = self._task(arm)
        start = self.reference(arm, frame)
        velocity = None
        if blend:
            velocity = task.velocity if frame == "base" else planar_matrix(self.stance)[:3, :3] @ task.velocity
        positions, rotations = [start[:3, 3]], [Rotation.from_matrix(start[:3, :3])]
        for position, rotation in waypoints:
            positions.append(np.asarray(position, dtype=float))
            rotations.append(rotations[-1] if rotation is None else rotation)
        if times is None:
            steps = [max(np.linalg.norm(b - a) / speed, (p.inv() * q).magnitude() / turn, .04)
                     for a, b, p, q in zip(positions, positions[1:], rotations, rotations[1:])]
        else:
            steps = np.diff(np.r_[0., times])
        curve = ArmCurve(positions, rotations, np.r_[0., np.cumsum(steps)], velocity)
        if times is None:
            peak_speed, peak_turn, peak_acceleration = curve.peaks()
            curve = curve.stretched(max(peak_speed / speed, peak_turn / turn,
                                        np.sqrt(peak_acceleration / acceleration), .2))
        if velocity is not None and not keep_speed:
            # Going on at that speed for the whole move would carry the hand past its end and back, and going
            # sideways to its way would swing it off that way (by up to 4/27 of the speed times the duration): set
            # off slower if need be.
            way = positions[-1] - positions[0]
            length = float(np.linalg.norm(way))
            along = way / max(length, 1e-9)
            ahead = float(velocity @ along)
            side = float(np.linalg.norm(velocity - ahead * along))
            scale = min(1., BLEND_REACH * length / max(ahead * curve.duration, 1e-9),
                        max(BLEND_SWAY * length, .004) / max(4. / 27. * side * curve.duration, 1e-9))
            if scale < 1.:
                velocity = velocity * scale
                curve = ArmCurve(positions, rotations, curve.times, velocity)
        if task.source is not None and task.push is None:
            task.offset = np.zeros(3)                       # learned while something held the hand back
        task.frame, task.curve, task.clock, task.goal, task.source, task.push = frame, curve, 0., None, None, None
        times = np.arange(0., curve.duration + .04, .04)
        stances = None if frame == "base" else [self._base_at(time) for time in times]
        speeds = self._joint_speeds(arm, [curve.at(time) for time in times], stances) / .04
        task.pace = times, _eased(np.clip(joint_speed / np.maximum(speeds, 1e-6), .15, 1.))
        return float(np.sum(.04 / task.pace[1]))

    def follow(self, arm, source, *, frame="chamber"):
        """Let ``source()`` give the wrist pose (4x4) every tick until something else moves the arm."""
        task = self._task(arm)
        task.frame, task.curve, task.goal, task.source, task.push, task.pushing = frame, None, None, source, None, False

    def stay(self, arm, frame="chamber"):
        """Keep the arm's current reference fixed to the chamber or to the base."""
        task = self._task(arm)
        task.goal = self.reference(arm, frame).copy()
        task.frame, task.curve, task.source, task.push = frame, None, None, None

    def reference(self, arm, frame="chamber"):
        """Last commanded wrist pose, without lead and sag corrections."""
        reference = self._task(arm).reference
        return reference if frame == "base" else planar_matrix(self.stance) @ reference

    def lag(self, arm):
        """Distance between an arm and its reference at the last tick."""
        return 0. if self._tasks[arm] is None else self._tasks[arm].error

    def carry(self, arm, part=True):
        """Tell the arm that its hand holds one of the disks, or that it let go of it."""
        self._task(arm).load = PART_SAG if part else np.zeros(3)

    def arrived(self, arm, tolerance=.008, turn=.06):
        task = self._tasks[arm]
        return task is None or (task.done and task.error < tolerance and task.turn_error < turn)

    def grip_to(self, arm, command):
        self.action[0, 14 + arm] = command

    def travel(self, x, y, yaw=0., *, speed=.9, acceleration=1.8, turn=.9):
        """Start a straight base move to a stance in the chamber frame; returns its duration."""
        start, self._base_source = self.stance if self._base_goal is None else self._base_at(0.), None
        c, s = np.cos(self.stance[2]), np.sin(self.stance[2])
        velocity = np.array([[c, -s], [s, c]]) @ self._base_velocity[:2]
        self._base_goal = np.array([x, y, yaw], dtype=float)
        self._base_curve = BaseCurve(start, self._base_goal, speed, acceleration, turn,
                                     velocity if np.linalg.norm(velocity) > .08 else (0., 0.))
        self._base_clock = 0.
        return self._base_curve.duration

    @_timed
    def sweep(self, start, end, rate, *, arms, base=None, acceleration=3., final=0., joint_speed=1.2,
              watch=None, samples=26, stop=None, base_turn=None, base_spin=None):
        """Behaviour: move arms and base along poses given as functions of one variable.

        ``arms`` maps an arm to a function that gives its wrist (position, rotation) in the chamber
        frame, ``base`` gives the stance. The variable runs from ``start`` to ``end`` at up to ``rate``
        per second; it slows down where a joint would have to turn faster than ``joint_speed``, where
        the robot would have to turn faster than ``base_turn`` (rad/s) or speed its turn up or down
        faster than ``base_spin`` (rad/s^2), if given, and while a hand in ``watch`` (by default all of
        them) lags behind. ``stop(value)``, if given, ends it where it is as soon as it comes true. The
        value of the behaviour is where it ended.
        """
        points, covered, limit = self.sweep_pace(start, end, rate, arms=arms, base=base, acceleration=acceleration,
                                                 final=final, joint_speed=joint_speed, samples=samples,
                                                 base_turn=base_turn, base_spin=base_spin)
        spacing = abs(end - start) / (samples - 1)
        value = {"now": start}
        for arm, wrist in arms.items():
            self.follow(arm, lambda wrist=wrist: pose_matrix(*wrist(value["now"])))
        if base is not None:
            self._base_goal, self._base_curve = self._base_at(0.), None
            self._base_source = lambda: np.asarray(base(value["now"]), dtype=float)
            # Expected time at each point, for planning other moves meanwhile.
            schedule = np.r_[0., np.cumsum(2. * spacing / (limit[1:] + limit[:-1]))]
            self._base_ahead = lambda ahead: np.asarray(base(float(np.interp(
                np.interp(abs(value["now"] - start), covered, schedule) + ahead, schedule, points))), dtype=float)
        watch, direction = tuple(arms) if watch is None else watch, np.sign(end - start)
        while direction * (end - value["now"]) > 1e-9 and not (stop is not None and stop(value["now"])):
            pace = float(np.interp(abs(value["now"] - start), covered, limit))
            lag = max(self.lag(arm) for arm in watch)
            pace *= np.clip(1.6 - lag / .05, .1, 1.)
            value["now"] += direction * min(pace * DT, abs(end - value["now"]))
            yield value["now"]
        if base is not None:
            self._base_goal, self._base_source = np.asarray(base(value["now"]), dtype=float), None
        return value["now"]

    def sweep_pace(self, start, end, rate, *, arms, base=None, acceleration=3., final=0., joint_speed=1.2,
                   samples=26, base_turn=None, base_spin=None):
        """The points of a sweep (see there), how far along each is and the pace (per second) at most there."""
        points = np.linspace(start, end, samples)
        spacing = abs(end - start) / (samples - 1)
        stances = [self.stance if base is None else np.asarray(base(u), dtype=float) for u in points]
        limit = np.full(samples, rate, dtype=float)
        for arm, wrist in arms.items():
            steps = self._joint_speeds(arm, [pose_matrix(*wrist(u)) for u in points], stances) / spacing
            limit = np.minimum(limit, joint_speed / np.maximum(steps, 1e-6))
        if base is not None and (base_turn is not None or base_spin is not None):
            # The turn of the robot per unit of the variable and its change, the most of them around each point.
            fine = 8
            values = np.linspace(start, end, fine * (samples - 1) + 1)
            heading = np.unwrap([float(base(u)[2]) for u in values])
            step = spacing / fine
            turn = np.abs(np.gradient(heading, step))
            spin = np.abs(np.gradient(np.gradient(heading, step), step))
            around = [slice(max(0, fine * i - fine), fine * i + fine + 1) for i in range(samples)]
            if base_turn is not None:
                limit = np.minimum(limit, base_turn / np.maximum([turn[s].max() for s in around], 1e-9))
            if base_spin is not None:
                limit = np.minimum(limit, np.sqrt(base_spin / np.maximum([spin[s].max() for s in around], 1e-9)))
        limit = rate * _eased(limit / rate)
        covered = np.abs(points - start)
        limit = np.minimum(limit, np.sqrt((.2 * rate) ** 2 + 2. * acceleration * covered))
        limit = np.minimum(limit, np.sqrt(max(final, .2 * rate) ** 2 + 2. * acceleration * covered[::-1]))
        return points, covered, limit

    @property
    def travelling(self):
        return self._base_curve is not None

    @property
    def travel_left(self):
        """Seconds until the base move ends."""
        return 0. if self._base_curve is None else self._base_curve.duration - self._base_clock

    def standing_at(self, stance, tolerance=.012):
        """Whether the base is at rest at a stance (x, y, yaw) in the chamber frame."""
        error = np.asarray(stance, dtype=float) - self.stance
        return not self.travelling and np.linalg.norm(error[:2]) + .4 * abs(wrap(error[2])) < tolerance

    def release(self):
        """End the background moves; arms and base keep their last commands for the blocking calls."""
        for arm in (LEFT, RIGHT):
            task = self._tasks[arm]
            if task is not None:
                offset = 7 * arm
                self.action[0, offset:offset + 3] = task.reference[:3, 3]
                self.action[0, offset + 3:offset + 7] = Rotation.from_matrix(task.reference[:3, :3]).as_quat()
        self._tasks = [None, None]
        self._base_goal = self._base_curve = self._base_source = None
        self._base_velocity[:] = self._base_offset[:] = 0.
        self.action[0, 16:] = 0.

    def run(self, *behaviours):
        """Advance generators side by side, one step per yield, until all have ended.

        Returns False as soon as the episode is over.
        """
        active = list(behaviours)
        while True:
            for behaviour in list(active):
                try:
                    next(behaviour)
                except StopIteration:
                    active.remove(behaviour)
            if not active:
                return not self.finished
            if not self.step():
                return False

    @_timed
    def move(self, arm, waypoints, *, share=1., **options):
        """``send`` as a behaviour that ends when the curve does, or once the arm's reference has covered ``share``
        of it: then a move sent with blend takes over from it without stopping."""
        self.send(arm, waypoints, **options)
        while not self._tasks[arm].done and self.progress(arm) < share:
            yield

    def velocity(self, arm, frame="chamber"):
        """Velocity (m/s) of the arm's reference at the last tick."""
        task = self._tasks[arm]
        velocity = np.zeros(3) if task is None else task.velocity
        return velocity if frame == "base" else planar_matrix(self.stance)[:3, :3] @ velocity

    def progress(self, arm):
        """Share of its current curve that the arm's reference has covered (1 without one)."""
        task = self._tasks[arm]
        if task is None or task.curve is None or task.curve.duration <= 0.:
            return 1.
        return min(task.clock / task.curve.duration, 1.)

    @_timed
    def press(self, arm, wrist, force, point, *, distance, seconds, beyond=.03, speed=.025, patience=6.,
              stroke=None, stroke_speed=.15, friction=.5, on_pressed=None):
        """Behaviour: move the hand along ``force`` until something stops it and press with that force (N).

        The hand starts free at the pose ``wrist`` (position, rotation), where it is about to arrive, and keeps to
        it sideways and in its turn. ``point`` is where it touches, in the wrist frame. It should touch after about
        ``distance`` (m) and slows down shortly before that, to ``speed`` or to the pace at which it would meet the
        surface with no more than the force. Stopping well short of that is not taken for a touch: the hand is
        pushed on a little (``PRESS_BOOST``). With a ``stroke`` (m, chamber frame, along the surface) it slides that
        far, one way, once it has pressed for ``seconds`` without a break, pushing ``friction`` times the force along
        the way, and stays at the end of it. Ends after ``seconds`` of pressing and the stroke, or when there was
        nothing up to ``beyond`` that distance. Returns the longest time it pressed without a break and how far it went.
        """
        pose, force = pose_matrix(*wrist), np.asarray(force, dtype=float)
        direction, spot = force / np.linalg.norm(force), np.r_[point, 1.]
        target = {"pose": pose}

        def advance():
            return float(direction @ ((self.in_chamber(arm) - target["pose"]) @ spot)[:3])

        # What it takes to hold the hand here: what the command is ahead of the hand along the push, apart from its
        # speed (as _push_lead takes it when the push begins). For a few ticks after a quick move the hand swings about
        # where it stopped and that is off by up to 10 mm; taken as the hand first passed through rest, it came out up
        # to 5 mm off, and the hand crept up to the face and pressed it with half the force or less, or pressed it
        # twice as hard. Then it keeps within half a millimetre, even while the hand still creeps on for a second
        # (some hands keep a few degrees off the turn asked of them all along, which does not change that either).
        hold = []

        def settled():
            task = self._task(arm)
            measured = self.arm_poses()[arm][:3]
            along = planar_matrix(self.stance)[:3, :3].T @ direction
            ahead = self.action[0, 7 * arm:7 * arm + 3] - measured - ARM_LAG / DT * (measured - task.measured[:3, 3])
            hold.append(float(along @ ahead))
            return (steady(hold, PRESS_HOLD_TICKS, PRESS_HOLD_SPREAD) and task.speed < PRESS_HOLD_SPEED
                    and self.arrived(arm, .004, .09))

        # (And as near where it is sent as before: let the push begin with the hand up to 10 mm off, it touched up to
        # 8 mm earlier or later than it should, and a face 6 mm early is taken for a misjudged hold, pushed on at 60 N
        # for the whole patience and never counted as pressed.)
        yield from self.until(settled, PRESS_SETTLE)
        self.follow(arm, lambda: target["pose"])
        to_base = planar_matrix(self.stance)[:3, :3].T
        wrist_now = self.arm_poses()[arm]
        lead = self._wrench_lead(arm, to_base @ force, Rotation.from_quat(wrist_now[3:]).apply(point))
        slow = float(np.clip((to_base @ direction) @ lead[:3] / ARM_LAG, .006, speed))
        length = 0. if stroke is None else float(np.linalg.norm(stroke))
        span = 1.875 * length / stroke_speed            # one way, a minimum-jerk move
        task, track, pressed, longest, sliding = self._task(arm), [advance()], 0, 0, None
        earliest, boost, stuck = distance - PRESS_SHORT, 0., 0

        def busy():
            if length:
                return sliding is None or sliding < span
            return pressed < seconds / DT

        while len(track) < patience / DT and track[-1] < distance + beyond and busy():
            push = force
            if sliding is None and length and pressed * DT >= seconds:
                sliding = 0.
                if on_pressed is not None:
                    on_pressed()
            if sliding is not None and sliding < span:
                sliding += DT
                where, rate = _one_way(min(sliding / span, 1.))
                target["pose"] = pose.copy()
                target["pose"][:3, 3] += where * np.asarray(stroke)
                drag = np.tanh(rate / .4) if sliding < span else 0.
                push = force + friction * np.linalg.norm(force) * drag * np.asarray(stroke) / length
            pace = max(slow, min(PRESS_EASE_RATE * (distance - PRESS_EASE - track[-1]), .05))
            task.push = push, np.asarray(point), 0. if pressed else pace, direction
            yield
            track.append(advance())
            stopped = len(track) > 10 and track[-1] - track[-6] < .25 * 5 * DT * slow
            if stopped and boost >= PRESS_BOOST and stuck * DT < PRESS_STUCK:
                stuck += 1
            if sliding is None and track[-1] < earliest and (stopped or pressed) and stuck * DT < PRESS_STUCK:
                # Stopped, or pushed back, short of where the face can be: what it takes to hold the hand up was
                # misjudged when the push began (the hand was still settling), so it leans on a little more.
                stopped, pressed = False, 0
                if boost < PRESS_BOOST:
                    boost += PRESS_BOOST_RATE * DT
                    task.offset = task.offset + PRESS_BOOST_RATE * DT * (to_base @ direction)
            pressed = pressed + 1 if stopped else 0
            longest = max(longest, pressed)
        return DT * longest, track[-1]

    @_timed
    def go(self, x, y, yaw=0., *, tolerance=.012, patience=.5, **options):
        """``travel`` as a behaviour that ends once the base has arrived."""
        self.travel(x, y, yaw, **options)
        while self.travelling:
            yield
        yield from self.until(lambda: self.base_error < tolerance, patience)

    @_timed
    def wait(self, seconds):
        for _ in range(int(round(seconds / DT))):
            yield

    @_timed
    def until(self, condition, timeout):
        """Wait for a condition; the behaviour's value tells whether it came true in time."""
        for _ in range(int(round(timeout / DT))):
            if condition():
                return True
            yield
        return bool(condition())

    def rehearse(self, arm, waypoints, *, stance=None, start=None):
        """What the joints would do on straight moves through wrist ``waypoints``.

        Waypoints are (position, rotation) pairs in the chamber frame for a base at ``stance``, or in
        the base frame without one. Returns the joint room on the way (rad, negative if a waypoint is
        out of reach): the smallest distance to a joint limit or to the straight shoulder, near which
        the elbow may swing to either side. Also returns how far the busiest joints travel (rad) and the end
        state, from which another rehearsal can ``start``. The first one starts where the arm is or
        where its current move in the base frame will end.
        """
        kinematics = self._arm_kinematics(arm)
        if start is None:
            _, joints = read_sensors(self.observation)
            task, start = self._task(arm), (joints[kinematics.index], self.reference(arm, "base"))
            if task.curve is not None and task.frame == "base":
                rest = [task.curve.at(time) for time in (*np.arange(task.clock, task.curve.duration, .08), np.inf, np.inf)]
                start = kinematics.follow(start[0], rest)[-1], rest[-1]
        (q, pose), margin, travel = start, np.inf, 0.
        for position, rotation in waypoints:
            goal = pose_matrix(position, rotation)
            if stance is not None:
                goal = planar_matrix(invert(stance)) @ goal
            first, shift = Rotation.from_matrix(pose[:3, :3]), goal[:3, 3] - pose[:3, 3]
            turn = (first.inv() * Rotation.from_matrix(goal[:3, :3])).as_rotvec()
            count = int(np.ceil(max(np.linalg.norm(shift) / .05, np.linalg.norm(turn) / .15, 1.)))
            path = kinematics.follow(q, [pose_matrix(pose[:3, 3] + u * shift, first * Rotation.from_rotvec(u * turn))
                                         for u in np.r_[np.linspace(0., 1., count + 1)[1:], 1., 1.]])
            margin = min(margin, float(np.minimum(path - kinematics.lower, kinematics.upper - path).min()),
                         float(np.abs(path[:, 1]).min()) - STRAIGHT_SHOULDER)
            travel += float(np.abs(np.diff(path, axis=0)).max(axis=1).sum())
            q, pose = path[-1], goal
            if np.linalg.norm(kinematics.jacobian(q)[0][:3, 3] - goal[:3, 3]) > .015:
                return -1., travel, (q, pose)
        return margin, travel, (q, pose)

    def rehearse_way(self, arm, poses, stances, start=None):
        """Room (rad) that the joints keep on a way through wrist ``poses`` (chamber frame) with the robot at
        ``stances``, from the joint angles ``start`` (by default the measured ones): the least distance to a joint
        limit or to the straight shoulder. The joints are followed past their limits (where the simulator stops one
        with a jolt, which can shake what the hand holds loose), so the room is negative on a way that needs that. A
        joint that starts at its limit and only moves off it does not count. Also returns the joint angles at the
        end."""
        kinematics = self._arm_kinematics(arm)
        start = np.asarray(read_sensors(self.observation)[1][kinematics.index] if start is None else start,
                           dtype=float)
        path = kinematics.follow(start, [planar_matrix(invert(np.asarray(stance, dtype=float))) @ pose
                                         for stance, pose in zip(stances, poses)], limits=False)[1:]
        room = np.minimum(path - kinematics.lower, kinematics.upper - path)
        first = np.minimum(start - kinematics.lower, kinematics.upper - start)
        closer = room < first - 1e-3
        joints = room[closer].min() if closer.any() else np.inf
        return min(joints, float(np.abs(path[:, 1]).min()) - STRAIGHT_SHOULDER), path[-1]

    def link_frames(self, arm, angles=None, stance=None):
        """Poses of the seven links of an arm (see ArmKinematics.link_frames) in the chamber frame: for the measured
        joint angles or ``angles``, with the robot where it stands or at ``stance``."""
        kinematics = self._arm_kinematics(arm)
        if angles is None:
            angles = read_sensors(self.observation)[1][kinematics.index]
        return planar_matrix(self.stance if stance is None else stance) @ kinematics.link_frames(angles)

    # -- background moves, internals -----------------------------------------------------------
    def _task(self, arm):
        if self._tasks[arm] is None:
            wrist = self.arm_poses()[arm]
            self._tasks[arm] = _ArmTask("base", pose_matrix(wrist[:3], Rotation.from_quat(wrist[3:])))
            self._tasks[arm].goal = self._tasks[arm].reference
        return self._tasks[arm]

    def _arm_kinematics(self, arm):
        if self._kinematics is None:
            _, joints = read_sensors(self.observation)
            self._kinematics = [ArmKinematics(self.calibration, joints, side) for side in (LEFT, RIGHT)]
        return self._kinematics[arm]

    def _joint_speeds(self, arm, poses, stances=None):
        """Largest joint step between successive wrist poses, starting from the current posture."""
        kinematics = self._arm_kinematics(arm)
        _, joints = read_sensors(self.observation)
        if stances is not None:
            poses = [planar_matrix(invert(stance)) @ pose for stance, pose in zip(stances, poses)]
        path = kinematics.follow(joints[kinematics.index], poses)
        steps = np.abs(np.diff(path, axis=0)).max(axis=1)
        steps[0] = steps[1] if len(steps) > 1 else 0.   # the first step also closes the current lag
        return steps

    def _base_at(self, ahead):
        """Planned stance a while from now."""
        if self._base_source is not None and ahead > 0.:
            return self._base_ahead(ahead)
        if self._base_curve is None:
            return self.stance if self._base_goal is None else self._base_goal
        return self._base_curve(min(self._base_clock + ahead, self._base_curve.duration))

    def _advance_tasks(self):
        busy = any(task is not None for task in self._tasks)
        if not busy and self._base_goal is None:
            return
        now = following = self.stance if self.chamber is not None else np.zeros(3)
        if self._base_goal is not None:
            following = self._base_command(now)
        level = np.linalg.inv(self.tilt())
        for arm, task in enumerate(self._tasks):
            if task is not None:
                to_base, to_next = (level @ planar_matrix(invert(stance)) for stance in (now, following))
                self.action[0, 7 * arm:7 * arm + 7] = self._arm_command(arm, task, to_base, to_next)

    def _hand_at_chamber(self):
        reach = CHAMBER_HALF + BLOCKED_NEAR_CHAMBER
        return any(np.all(np.abs(self.fingertip(arm)[:2]) < reach) for arm in (LEFT, RIGHT))

    def _base_blocked(self, stance):
        """Whether the base has fallen well short of what it is asked for BLOCKED_TICKS in a row with a hand at the
        chamber (see BLOCKED_TURN); ``stance`` is the measured one."""
        if self._base_seen is not None and self.tick > self._base_seen[1]:
            before, tick = self._base_seen
            moved = np.array([*(stance[:2] - before[:2]), wrap(stance[2] - before[2])]) / ((self.tick - tick) * DT)
            c, s = np.cos(stance[2]), np.sin(stance[2])
            body = np.array([c * moved[0] + s * moved[1], -s * moved[0] + c * moved[1], moved[2]])
            self._base_moving = .8 * self._base_moving + .2 * body
        self._base_seen = np.array(stance, dtype=float), self.tick
        asked, moving = self._base_velocity, self._base_moving
        short = ((abs(asked[2]) > BLOCKED_TURN and abs(moving[2]) < BLOCKED_SHARE * abs(asked[2]))
                 or (np.linalg.norm(asked[:2]) > BLOCKED_SPEED
                     and np.linalg.norm(moving[:2]) < BLOCKED_SHARE * np.linalg.norm(asked[:2])))
        self._blocked = self._blocked + 1 if short else 0
        if self._blocked < BLOCKED_TICKS or not self._hand_at_chamber():
            return False
        self.timeline.append(["base_blocked", "workcell_motion", self.tick - self._blocked, self.tick])
        self.base_stops.append(self.tick)
        print(f"[workcell_motion] tick {self.tick}: the base fell short of its command for {self._blocked} ticks "
              f"with a hand at the chamber (asked {np.round(asked, 2).tolist()}, moving "
              f"{np.round(moving, 2).tolist()}); stopping it", flush=True)
        self._blocked = 0
        return True

    def _base_command(self, stance):
        if self.chamber is not None and self._base_blocked(stance):
            self._base_hold = self.tick + BLOCKED_HOLD_TICKS
        if self.tick < self._base_hold:
            # Stopped where it is: whatever base move starts meanwhile is dropped.
            self._base_goal, self._base_curve, self._base_source = np.array(stance, dtype=float), None, None
            self._base_velocity[:] = self._base_offset[:] = 0.
            self.action[0, 16:] = 0.
            return stance
        now = self._base_at(0.)
        after = now
        if self._base_source is not None:
            after = self._base_goal = self._base_source()
        elif self._base_curve is not None:
            self._base_clock += DT
            after = self._base_at(0.)
            if self._base_clock >= self._base_curve.duration:
                self._base_curve = None
        feed = np.array([*(after[:2] - now[:2]), wrap(after[2] - now[2])]) / DT
        error = np.array([*(now[:2] - stance[:2]), wrap(now[2] - stance[2])])
        self.base_error = float(np.linalg.norm(error[:2]) + .4 * abs(error[2]))
        if np.all(np.abs(error) < [.06, .06, .2]):
            self._base_offset = np.clip(self._base_offset + 14. * DT * error, [-.3, -.3, -.8], [.3, .3, .8])
        wanted = feed + 7. * error + self._base_offset
        c, s = np.cos(stance[2]), np.sin(stance[2])
        body = np.clip([c * wanted[0] + s * wanted[1], -s * wanted[0] + c * wanted[1], wanted[2]],
                       [-1.2, -1.2, -1.3], [1.2, 1.2, 1.3])
        # Undo the interface's smoothing so the base starts and stops when the plan says so.
        command = np.clip((body - (1. - BASE_SMOOTHING) * self._base_velocity) / BASE_SMOOTHING,
                          [-2.5, -2.5, -3.], [2.5, 2.5, 3.])
        self._base_velocity = (1. - BASE_SMOOTHING) * self._base_velocity + BASE_SMOOTHING * command
        self.action[0, 16:] = command
        # What holds the base against a contact force does not move it.
        return stance + DT * np.clip(feed + 7. * error, -1.3, 1.3)

    def _arm_command(self, arm, task, to_base, to_next):
        wrist = self.arm_poses()[arm]
        measured = pose_matrix(wrist[:3], Rotation.from_quat(wrist[3:]))
        if task.frame == "base":
            to_base = to_next = np.eye(4)
        if task.source is not None:
            now, after = task.reference, to_next @ task.source()
        elif task.curve is not None and task.clock < task.curve.duration:
            # Let a lagging arm catch up before the reference runs on.
            rate = np.clip(1.5 - task.error / .06 - .25 * task.turn_error / .35, .15, 1.)
            rate *= np.interp(task.clock, *task.pace)
            now = to_base @ task.curve.at(task.clock)
            task.clock = min(task.clock + rate * DT, task.curve.duration)
            after = to_next @ task.curve.at(task.clock)
        else:
            if task.curve is not None:
                task.goal, task.curve = task.curve.at(task.curve.duration), None
            now, after = to_base @ task.goal, to_next @ task.goal
        lead = np.zeros(6) if task.push is None else self._push_lead(arm, task, to_base[:3, :3], measured)
        if task.push is not None:
            # Along the force the reference goes with the hand.
            direction = to_base[:3, :3] @ task.push[3]
            shift = np.eye(4)
            shift[:3, 3] = (direction @ (measured - after)[:3, 3]) * direction
            now = after = shift @ after
        error = now[:3, 3] - measured[:3, 3]
        turn_error = Rotation.from_matrix(now[:3, :3] @ measured[:3, :3].T).as_rotvec()
        task.error, task.turn_error = float(np.linalg.norm(error)), float(np.linalg.norm(turn_error))
        velocity = (after[:3, 3] - now[:3, 3]) / DT
        spin = Rotation.from_matrix(after[:3, :3] @ now[:3, :3].T).as_rotvec() / DT
        speed = np.linalg.norm(velocity)
        velocity *= min(1., 1.4 / max(speed, 1e-9))
        spin *= min(1., 3. / max(np.linalg.norm(spin), 1e-9))
        if (task.source is None or task.push is not None) and speed < .35 and task.error < .03:
            task.offset = np.clip(task.offset + 5. * DT * error, -.02, .02)
        position = after[:3, 3] + ARM_LAG * velocity + ARM_SAG + task.load + task.offset + np.clip(1.5 * error, -.05, .05)
        turn = ARM_LAG * spin + np.clip(1.2 * turn_error, -.3, .3)
        task.speed = float(np.linalg.norm((measured - task.measured)[:3, 3])) / DT
        task.velocity = (after[:3, 3] - task.reference[:3, 3]) / DT
        task.reference, task.measured = after, measured
        return np.r_[position + lead[:3],
                     (Rotation.from_rotvec(turn + lead[3:]) * Rotation.from_matrix(after[:3, :3])).as_quat()]

    def _push_lead(self, arm, task, to_base, measured):
        """How far (m, rad) the command has to be ahead of a hand that pushes against something."""
        force, point, speed, direction = (to_base @ task.push[0], measured[:3, :3] @ task.push[1], task.push[2],
                                          to_base @ task.push[3])
        if not task.pushing:
            # What the command is ahead of the hand now, apart from its speed, only holds its weight.
            task.pushing = True
            ahead = self.action[0, 7 * arm:7 * arm + 3] - measured[:3, 3] - ARM_LAG / DT * (measured - task.measured)[:3, 3]
            task.offset = task.offset + direction @ (ahead - ARM_SAG - task.load - task.offset) * direction
        if speed > 0.:
            return np.r_[ARM_LAG * speed * direction, 0., 0., 0.]
        return self._wrench_lead(arm, force, point)

    def _wrench_lead(self, arm, force, point):
        """Lead (m, rad) of the command for the hand to push with ``force`` at ``point`` (base frame, from the wrist)."""
        _, joints = read_sensors(self.observation)
        kinematics = self._arm_kinematics(arm)
        _, jacobian = kinematics.jacobian(joints[kinematics.index])
        return jacobian @ (jacobian.T @ np.r_[force, np.cross(point, force)]) / JOINT_STIFFNESS


def steady(values, ticks, spread):
    """Whether the last ``ticks`` of ``values`` keep within ``spread`` of each other."""
    recent = values[-ticks:]
    return len(recent) == ticks and max(recent) - min(recent) < spread


def _one_way(u):
    """Position (0 to 1) and its rate per unit of ``u`` on a minimum-jerk stroke."""
    return 10. * u ** 3 - 15. * u ** 4 + 6. * u ** 5, 30. * u ** 2 - 60. * u ** 3 + 30. * u ** 4


def _eased(pace):
    """Slow down ahead of a limit and speed up gently after it."""
    padded = np.pad(pace, 2, mode="edge")
    lowest = np.min([padded[i:len(pace) + i] for i in range(5)], axis=0)
    padded = np.pad(lowest, 2, mode="edge")
    return np.mean([padded[i:len(pace) + i] for i in range(5)], axis=0)


def _homogeneous(pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.array([[c, -s, pose[0]], [s, c, pose[1]], [0., 0., 1.]])
