import cv2
import numpy as np
import pytest
from astra.perception.galbot import JOINT_DEFAULT_POS

from astra.perception.galbot import GalbotCalibration
from stage1_rgb_push import LidPushPolicy, closed_lid_anchor, planar_rotation, raised_lid_angle


@pytest.mark.parametrize("roof_value", [58, 201, 252])
def test_closed_roof_pose_with_the_table_outside_the_frame(roof_value):
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    yaw = -.16
    center = np.array([.93, -.09])
    outline = center + np.array([[-.339, -.35], [-.339, .35], [.361, .35], [.361, -.35]]) @ planar_rotation(yaw).T
    uv = np.rint(camera.project(np.c_[outline, np.full(4, 1.127)])).astype(np.int32)
    rgb = np.full((camera.height, camera.width, 3), [59, 81, 115], dtype=np.uint8)
    cv2.fillConvexPoly(rgb, uv, (roof_value,) * 3, cv2.LINE_AA)

    assert closed_lid_anchor(rgb, camera) is None

    panel = center + np.array([[-.339, -.26], [-.339, .26], [-.339, .26], [-.339, -.26]]) @ planar_rotation(yaw).T
    projected_panel = camera.project(np.c_[panel, [.81, .81, 1.064, 1.064]])
    cv2.fillConvexPoly(rgb, np.rint(projected_panel).astype(np.int32), (58, 58, 58), cv2.LINE_AA)
    result = closed_lid_anchor(rgb, camera)

    assert result is not None
    np.testing.assert_allclose(result[0], center, atol=.020)
    np.testing.assert_allclose(result[1], yaw, atol=.025)


def test_raised_lid_fit_rejects_a_partially_open_lid():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    center = np.array([.91, -.06])
    heading = -.07

    def render(angle):
        theta = np.deg2rad(angle)
        fore = np.array([.359, .359, .359 - .698 * np.cos(theta), .359 - .698 * np.cos(theta)])
        xy = center + np.c_[fore, [-.35, .35, .35, -.35]] @ planar_rotation(heading).T
        z = 1.122 + np.array([0., 0., .698, .698]) * np.sin(theta)
        uv = np.rint(camera.project(np.c_[xy, z])).astype(np.int32)
        rgb = np.full((camera.height, camera.width, 3), 180, dtype=np.uint8)
        cv2.fillConvexPoly(rgb, uv, (65, 65, 65), cv2.LINE_AA)
        return rgb

    angle = raised_lid_angle(render(77.5), camera, center, heading)

    assert angle is not None
    np.testing.assert_allclose(np.rad2deg(angle), 77.5, atol=2.5)
    assert raised_lid_angle(render(40.), camera, center, heading) is None


def test_upright_lid_remains_visible_through_its_sides_when_the_top_is_cut_off():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    center = np.array([.49, -.06])
    heading = .01

    def render(angle):
        theta = np.deg2rad(angle)
        edge = np.array([0., 0., .698, .698])
        x = .359 - edge * np.cos(theta)
        xy = center + np.c_[x, [-.352, .352, .352, -.352]] @ planar_rotation(heading).T
        uv = camera.project(np.c_[xy, 1.122 + edge * np.sin(theta)])
        rgb = np.full((camera.height, camera.width, 3), [65, 87, 120], dtype=np.uint8)
        cv2.fillConvexPoly(rgb, np.rint(uv).astype(np.int32), (155, 155, 155), cv2.LINE_AA)
        return rgb, uv

    upright, outline = render(90.)
    assert np.all(outline[2:, 1] < 0)
    assert raised_lid_angle(upright, camera, center, heading) is None
    angle = raised_lid_angle(upright, camera, center, heading, clipped=True)
    assert angle is not None
    np.testing.assert_allclose(np.rad2deg(angle), 90., atol=2.5)
    low, _ = render(37.5)
    assert raised_lid_angle(low, camera, center, heading, clipped=True) is None


@pytest.mark.parametrize("final_angle, expected", [(90., True), (87.5, True), (82.5, False), (None, False)])
def test_opening_requires_an_upright_lid_after_wrist_withdrawal(monkeypatch, final_angle, expected):
    class StationaryMotion:
        def head(self):
            return None, None

        def hold(self, ticks):
            return True

    center = np.array([.84, 0., .961])
    angles = iter((90., 90., 90., final_angle))

    def observe(*_):
        angle = next(angles)
        return center, None if angle is None else np.deg2rad(angle)

    policy = LidPushPolicy.__new__(LidPushPolicy)
    monkeypatch.setattr(policy, "opening_observation", observe)
    monkeypatch.setattr("stage1_rgb_push.closed_lid_anchor", lambda *_: None)
    assert policy.observe_opening(StationaryMotion()) is expected


def test_panel_dock_tracks_turn_while_only_disk_is_visible(monkeypatch):
    class TurningMotion:
        action = np.zeros((1, 19))
        heading = .264
        ticks = 0

        def head(self):
            return None, None

        def hold(self, ticks):
            self.heading -= ticks * .02 * self.action[0, 18]
            self.ticks += ticks
            return True

    motion = TurningMotion()
    policy = LidPushPolicy.__new__(LidPushPolicy)

    def observe(rgb, camera, previous):
        assert previous[1] == pytest.approx(motion.heading)
        if motion.ticks <= 80:
            return np.array([.75, -.16, .961]), previous[1]
        return np.array([.49, -.235, .961]), motion.heading

    monkeypatch.setattr(policy, "panel_dock_measurement", observe)
    dock = policy.dock_for_panel_press(motion, np.array([.78, .05, .961]), motion.heading)
    assert dock is not None and abs(dock[1]) < .08
    np.testing.assert_array_equal(motion.action[0, 16:], 0.)


def test_low_panel_entry_clears_the_edge_before_turning_a_folded_arm(monkeypatch):
    calibration = GalbotCalibration()
    joints = np.array(JOINT_DEFAULT_POS, dtype=float)
    for joint, degrees in [(1, 32), (4, -107), (5, 166)]:
        joints[calibration.joints[f"right_arm_joint{joint}"][0]] = np.deg2rad(degrees)
    poses = np.array([[.2, .3, 1.6, 0., 0., 0., 1.], [.25, -.3, 1.7, 0., 0., 0., 1.]])
    targets = []

    class Motion:
        observation = None
        action = np.zeros((1, 19))

        def arm_poses(self):
            return poses

        def hold(self, ticks):
            return True

        def wrist(self, arm, position, orientation, ticks):
            targets.append(np.asarray(position))
            return len(targets) < 3

    motion = Motion()
    motion.calibration = calibration
    policy = LidPushPolicy.__new__(LidPushPolicy)
    monkeypatch.setattr("stage1_rgb_push.read_sensors", lambda obs: ({}, joints))
    monkeypatch.setattr(policy, "dock_for_panel_press", lambda m, center, yaw: (center, yaw))
    assert not policy.push_mid_panel(motion, (np.array([.514, -.236, .961]), .006, np.deg2rad(47.5)))
    high, low, entry = targets
    assert high[1] < -.65 and low[1] == high[1]
    assert high[2] > 1.60 and low[2] < 1.35 and entry[1] > low[1]
