"""Smooth arm and base curves for moves that overlap on the Galbot interface."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

DT = .02
FINGER = .302            # m from the wrist frame to the fingertips
JOINT_LOWER = np.deg2rad([[-172.1, -92.1, -167.1, -147.1, -167.1, -47.1, -88.1],
                          [-172.1, -92.1, -167.1, -107.1, -167.1, -42.1, -88.1]])
JOINT_UPPER = np.deg2rad([[172.1, 92.1, 167.1, 107.1, 167.1, 42.1, 88.1],
                          [172.1, 92.1, 167.1, 147.1, 167.1, 47.1, 88.1]])


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def compose(a, b):
    """Planar pose b, given in the frame of planar pose a, in a's parent frame."""
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])])


def invert(a):
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], wrap(-a[2])])


def planar_matrix(pose):
    matrix = np.eye(4)
    c, s = np.cos(pose[2]), np.sin(pose[2])
    matrix[:2, :2] = [[c, -s], [s, c]]
    matrix[:2, 3] = pose[:2]
    return matrix


def pose_matrix(position, rotation):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.as_matrix()
    matrix[:3, 3] = position
    return matrix


def tool_rotation(fingers, closing):
    """Wrist rotation whose fingers point along ``fingers`` and close along ``closing``."""
    a = np.asarray(fingers, dtype=float)
    a = a / np.linalg.norm(a)
    c = np.asarray(closing, dtype=float)
    c = c - (c @ a) * a
    c = c / np.linalg.norm(c)
    return Rotation.from_matrix(np.column_stack([-a, c, np.cross(-a, c)]))


def pointing(down, yaw, roll):
    """Wrist rotation with the fingers ``down`` degrees below horizontal, turned left by ``yaw``.

    At zero ``roll`` the fingers close sideways.
    """
    down, yaw, roll = np.deg2rad([down, yaw, roll])
    fingers = np.array([np.cos(down) * np.cos(yaw), np.cos(down) * np.sin(yaw), -np.sin(down)])
    return Rotation.from_rotvec(roll * fingers) * tool_rotation(fingers, [-np.sin(yaw), np.cos(yaw), 0.])


def pointing_down(lean, towards, yaw):
    """Wrist rotation for a grasp from above: fingers lean by ``lean`` degrees, jaws close along ``yaw``."""
    lean, towards, yaw = np.deg2rad([lean, towards, yaw])
    return tool_rotation([np.sin(lean) * np.cos(towards), np.sin(lean) * np.sin(towards), -np.cos(lean)],
                         [-np.cos(yaw), -np.sin(yaw), 0.])


def wrist_at(tip, rotation, length=FINGER):
    """Wrist position that puts the point ``length`` along the fingers at ``tip``."""
    return np.asarray(tip, dtype=float) + length * rotation.as_matrix()[:, 0]


def seen_from(stance, wrist):
    """A (position, rotation) given in the chamber frame, relative to a robot at ``stance`` (x, y[, yaw])."""
    pose = planar_matrix(invert(np.r_[stance, 0.][:3])) @ pose_matrix(*wrist)
    return pose[:3, 3], Rotation.from_matrix(pose[:3, :3])


def smooth(value, start, end):
    """0 before ``start``, 1 after ``end`` and a smooth step in between."""
    u = np.clip((value - start) / (end - start), 0., 1.)
    return float(u * u * (3. - 2. * u))


CIRCLE_LEAD = .25                       # of a turn, on the spiral out to a circle and on the one back in
CIRCLE_DOWN = CIRCLE_LEAD / (1. + 2. * CIRCLE_LEAD)     # of the way along a circling, where it has come down


def circling(tip, rotation, radius, *, drop=0., lead=CIRCLE_LEAD):
    """Wrist (position, rotation) as a function of one variable from 0 to 1 that takes the fingertips (see wrist_at)
    from ``tip`` once round a level circle of ``radius`` about it and back, from rest to rest: out to the circle on a
    spiral over the first ``lead`` of a turn, all the way round it and in again over another ``lead``. On the way out
    they also go down by ``drop`` and stay that low."""
    tip, turns = np.asarray(tip, dtype=float), 1. + 2. * lead

    def wrist(u):
        turn = turns * float(u)
        out = smooth(turn, 0., lead) * (1. - smooth(turn, 1. + lead, turns))
        angle = 2. * np.pi * turn
        point = tip + [radius * out * np.cos(angle), radius * out * np.sin(angle), -drop * smooth(turn, 0., lead)]
        return wrist_at(point, rotation), rotation

    return wrist


class ArmKinematics:
    """Forward kinematics and Jacobian of one arm for a fixed torso posture."""

    def __init__(self, calibration, joints, arm):
        side = ("left", "right")[arm]
        self.lower, self.upper = JOINT_LOWER[arm], JOINT_UPPER[arm]
        self.index = [calibration.joints[f"{side}_arm_joint{i}"][0] for i in range(1, 8)]
        base, self.links = np.eye(4), []
        for joint in calibration.chains[f"{side}_wrist"]:
            index, fixed = calibration.joints[joint]
            if index in self.index:
                self.links.append(fixed)
            else:
                base = base @ fixed @ pose_matrix(np.zeros(3), Rotation.from_rotvec([0., 0., joints[index]]))
        self.links[0] = base @ self.links[0]

    def jacobian(self, q):
        pose, origins, axes = np.eye(4), [], []
        for link, angle in zip(self.links, q):
            pose = pose @ link
            origins.append(pose[:3, 3])
            axes.append(pose[:3, 2])
            c, s = np.cos(angle), np.sin(angle)
            x, y = pose[:3, 0].copy(), pose[:3, 1].copy()
            pose[:3, 0], pose[:3, 1] = c * x + s * y, c * y - s * x
        axes = np.array(axes)
        return pose, np.vstack([np.cross(axes, pose[:3, 3] - np.array(origins)).T, axes.T])

    def link_frames(self, q):
        """Poses (base frame) of the seven links that the joints turn, for the angles ``q``; the last is the wrist."""
        pose, frames = np.eye(4), []
        for link, angle in zip(self.links, q):
            pose = pose @ link @ pose_matrix(np.zeros(3), Rotation.from_rotvec([0., 0., angle]))
            frames.append(pose)
        return np.array(frames)

    def follow(self, q, poses, damping=.01, passes=2, limits=True):
        """Joint path that the interface's damped least-squares controller takes through wrist poses. The joints
        stop at their limits, as in the simulator; without ``limits`` they go on, to show how far past one a path
        would take them."""
        path = [np.asarray(q, dtype=float)]
        low, high = (self.lower, self.upper) if limits else (-np.inf, np.inf)
        for target in poses:
            q = path[-1]
            for _ in range(passes):
                pose, jacobian = self.jacobian(q)
                error = np.r_[target[:3, 3] - pose[:3, 3],
                              Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).as_rotvec()]
                q = np.clip(q + jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping ** 2 * np.eye(6), error),
                            low, high)
            path.append(q)
        return np.array(path)


class ArmCurve:
    """Smooth wrist path through waypoints, at rest at both ends; or setting off at ``velocity`` and ending at
    ``end_velocity`` (per unit of ``times``) if given."""

    def __init__(self, positions, rotations, times, velocity=None, end_velocity=None):
        self.times = np.asarray(times, dtype=float)
        self.velocity = np.zeros(3) if velocity is None else np.asarray(velocity, dtype=float)
        self.end_velocity = np.zeros(3) if end_velocity is None else np.asarray(end_velocity, dtype=float)
        self.reference = rotations[0]
        turns = [np.zeros(3)]
        for rotation in rotations[1:]:
            vector = (self.reference.inv() * rotation).as_rotvec()
            angle = np.linalg.norm(vector)
            if angle > 1e-6:
                # Keep the rotation vector on the branch nearest to the one before it.
                vector = min((vector, vector * (1. - 2 * np.pi / angle)), key=lambda v: np.linalg.norm(v - turns[-1]))
            turns.append(vector)
        self.position = CubicSpline(self.times, np.asarray(positions, dtype=float),
                                    bc_type=((1, self.velocity), (1, self.end_velocity)))
        self.turn = CubicSpline(self.times, np.asarray(turns), bc_type="clamped")

    @property
    def duration(self):
        return float(self.times[-1])

    def at(self, time):
        time = min(max(time, 0.), self.duration)
        return pose_matrix(self.position(time), self.reference * Rotation.from_rotvec(self.turn(time)))

    def peaks(self):
        samples = np.linspace(0., self.duration, max(int(self.duration / DT), 8))
        return [np.linalg.norm(values, axis=1).max()
                for values in (self.position(samples, 1), self.turn(samples, 1), self.position(samples, 2))]

    def stretched(self, factor):
        """The same path, ``factor`` times slower (it still sets off and ends at the speeds it had)."""
        result = object.__new__(ArmCurve)
        result.times, result.reference, result.velocity = self.times * factor, self.reference, self.velocity
        result.end_velocity = self.end_velocity
        result.position = CubicSpline(result.times, self.position(self.times),
                                      bc_type=((1, self.velocity), (1, self.end_velocity)))
        result.turn = CubicSpline(result.times, self.turn(self.times), bc_type="clamped")
        return result


def rounded_curve(poses, shares=(.1, .5, .9), end_velocity=None, brake=False):
    """ArmCurve through wrist poses (position, rotation) that keeps close to the straight legs between them and rounds
    them off where they meet: it passes the points ``shares`` of the way along each leg, at times in proportion to the
    way (so at about unit speed), and ends at rest or at ``end_velocity``. With ``brake`` it slows down evenly along
    the whole last leg rather than within its last bit. Also returns the times at which it passes the poses."""
    points = [poses[0]]
    for a, b in zip(poses, poses[1:]):
        turn = Slerp([0., 1.], Rotation.concatenate([a[1], b[1]]))
        points += [(a[0] + share * (np.asarray(b[0]) - a[0]), turn(share)) for share in shares] + [b]
    times = np.r_[0., np.cumsum([max(np.linalg.norm(np.asarray(b[0]) - a[0]), .3 * (a[1].inv() * b[1]).magnitude(), .02)
                                 for a, b in zip(points, points[1:])])]
    if brake:
        # Braking evenly from unit speed, the curve passes the share s of a last leg of length L at 2 L (1 - sqrt(1 - s)).
        leg = len(shares) + 1
        start, length = times[-leg - 1], times[-1] - times[-leg - 1]
        times[-leg:] = start + 2. * length * (1. - np.sqrt(1. - np.r_[np.asarray(shares, dtype=float), 1.]))
    curve = ArmCurve([np.asarray(position, dtype=float) for position, _ in points], [turn for _, turn in points], times,
                     end_velocity=end_velocity)
    return curve, times[::len(shares) + 1]


class BaseCurve:
    """Straight base move with limited speed and acceleration, continuous with the current velocity."""

    def __init__(self, start, target, speed, acceleration, turn, velocity=(0., 0.)):
        self.start, self.target = np.asarray(start, dtype=float), np.asarray(target, dtype=float)
        distance = np.linalg.norm(self.target[:2] - self.start[:2])
        self.angle = wrap(self.target[2] - self.start[2])
        # Time of a quintic profile whose peak speed and acceleration stay within the limits.
        self.duration = max(1.875 * distance / speed, np.sqrt(5.7735 * distance / acceleration),
                            1.875 * abs(self.angle) / turn, np.sqrt(5.7735 * abs(self.angle) / 2.5), .1)
        self.velocity = np.asarray(velocity, dtype=float)

    def __call__(self, time):
        u = min(max(time / self.duration, 0.), 1.)
        s = u ** 3 * (10 - 15 * u + 6 * u * u)
        # Carry the velocity at the start of the move and bring it to zero by the end.
        carry = self.duration * (u - 6 * u ** 3 + 8 * u ** 4 - 3 * u ** 5)
        position = self.start[:2] + s * (self.target[:2] - self.start[:2]) + carry * self.velocity
        return np.array([*position, wrap(self.start[2] + s * self.angle)])
