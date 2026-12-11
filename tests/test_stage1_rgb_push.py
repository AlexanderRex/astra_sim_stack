import cv2
import numpy as np
import pytest
from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS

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


def test_raised_lid_fit_and_table_fallback(monkeypatch):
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

    monkeypatch.setattr("stage1_rgb_push.open_chamber_anchor", lambda *_, **__: None)
    monkeypatch.setattr("stage1_rgb_push.find_disk", lambda *_, **__: None)
    monkeypatch.setattr("stage1_rgb_push.table_chamber_estimate", lambda _: (center, heading))

    observed = LidPushPolicy.observed_open_lid(render(77.5), camera)
    assert observed is not None
    np.testing.assert_allclose(np.rad2deg(observed[2]), 77.5, atol=2.5)
    assert LidPushPolicy.observed_open_lid(render(0.), camera) is None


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


@pytest.mark.parametrize(("samples", "stable", "ticks"), [
    ([90.] * 9, True, 400),
    ([87.5] * 9, True, 400),
    ([90., 90., 87.5, 85., 82.5], False, 200),
    ([90.] + [None] * 10, False, 500),
    ([90.] * 6 + [87.5] * 3, True, 400),
    ([87.5] * 8 + [82.5, 87.5], True, 450),
])
def test_stationary_opening_check_requires_a_sustained_angle(monkeypatch, samples, stable, ticks):
    class Motion:
        action = np.ones((1, 19))
        elapsed = 0

        def head(self):
            return None, None

        def hold(self, frames):
            self.elapsed += frames
            return True

    estimates = iter(samples)

    def observe(_rgb, _camera, *, prior):
        angle = next(estimates)
        if angle is not None:
            return np.array([.86, -.08, 1.]), .04, np.deg2rad(angle)
        return None

    policy = LidPushPolicy.__new__(LidPushPolicy)
    monkeypatch.setattr(policy, "observed_open_lid", observe)
    monkeypatch.setattr("stage1_rgb_push.closed_lid_anchor", lambda *_: None)
    motion = Motion()
    verified, _ = policy.observe_opening(motion)

    assert verified == stable
    assert motion.elapsed == ticks
    np.testing.assert_array_equal(motion.action[0, 16:], 0.)
