"""Cartesian wrist targets and camera-tracked base moves on the Galbot interface."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from astra.perception.galbot import GalbotCalibration, array, read_sensors
from astra.perception.planar_odometry import PlanarOdometry


class WorkcellMotion:
    def __init__(self, env, observation, grippers=(-1., 1.)):
        self.env = env
        self.observation = observation
        self.calibration = GalbotCalibration()
        self.action = np.r_[self.arm_poses().ravel(), grippers, 0., 0., 0.][None].astype(np.float32)
        self.odometry = PlanarOdometry()
        self.pose = np.eye(3)
        self.lost = 0
        self.tick = 0
        self.terminated = False
        self.finished = False

    def arm_poses(self):
        _, joints = read_sensors(self.observation)
        return self.calibration.arm_poses(joints)

    def head(self):
        images, joints = read_sensors(self.observation)
        return images["head"], self.calibration.cameras(joints)["head"]

    def grip(self, arm=1):
        return float(array(self.observation["policy"]["gripper_pos"])[0, arm])

    def step(self, track=False):
        if self.finished:
            return False
        self.observation, terminated, truncated = self.env.step(self.action)
        self.terminated = bool(np.asarray(terminated).any())
        self.finished = self.terminated or bool(np.asarray(truncated).any())
        self.tick += 1
        if track and not self.finished and self.tick % 5 == 0:
            delta = self.odometry.update(*self.head())
            if delta is None:
                self.lost += 1
            else:
                self.pose = self.pose @ delta
                self.lost = 0
        return not self.finished and self.lost < 4

    def hold(self, ticks, track=False):
        return all(self.step(track=track) for _ in range(ticks))

    def settle_gripper(self, arm, command, ticks):
        self.action[0, 14 + arm] = command
        return self.hold(ticks)

    def wrist(self, arm, position, orientation, ticks):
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

    def start_tracking(self):
        self.odometry = PlanarOdometry()
        self.odometry.update(*self.head())
        self.lost = 0

    @property
    def yaw(self):
        return float(np.arctan2(self.pose[1, 0], self.pose[0, 0]))

    def relative_xy(self, location):
        return self.pose[:2, :2].T @ (location - self.pose[:2, 2])

    def drive(self, target, yaw, tolerance=.025, heading_tolerance=.04, speed_limit=.20):
        self.start_tracking()
        recoveries = 0
        for _ in range(75):
            delta = self.relative_xy(target)
            heading = (yaw - self.yaw + np.pi) % (2 * np.pi) - np.pi
            if np.linalg.norm(delta) <= tolerance and abs(heading) <= heading_tolerance:
                self.action[0, 16:] = 0.
                settled = self.hold(18, track=True)
                if not settled and not self.finished:
                    self.start_tracking()
                    settled = self.hold(12)
                return settled
            speed = np.clip(1.65 * delta, -speed_limit, speed_limit)
            self.action[0, 16:] = [*speed, np.clip(1.8 * heading, -.30, .30)]
            if not self.hold(10, track=True):
                if self.finished or recoveries >= 3:
                    break
                recoveries += 1
                self.action[0, 16:] = 0.
                self.start_tracking()
                if not self.hold(12):
                    break
                self.start_tracking()
        self.action[0, 16:] = 0.
        return False
