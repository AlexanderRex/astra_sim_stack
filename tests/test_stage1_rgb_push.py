import cv2
import numpy as np
import pytest
from astra.perception.bench_fit import _project, fit_bench_position
from astra.perception.galbot import JOINT_DEFAULT_POS

from astra.perception.galbot import GalbotCalibration
from motion_curves import invert
from stage1_rgb_push import (
    LEFT_ELBOW, LIFT_FIT_BIAS, LIFT_STANCE, LidPushPolicy, backing_off, closed_lid_anchor, lift_stance_fit,
    planar_rotation, raised_lid_angle,
)


def _elbow_x(stance):
    x, _, yaw = stance
    return x + LEFT_ELBOW[0] * np.cos(yaw) - LEFT_ELBOW[1] * np.sin(yaw)


def test_the_base_backs_off_first_where_the_left_elbow_would_catch_on_the_chamber():
    # Its surface touches the chamber's front right corner (x -.365) with its center 7.5 cm in front of it.
    touching = -.365 - .075
    # From the nominal start the base drives straight to the handle.
    assert backing_off((-.602, -.922, 0.)) is None
    # The eval start that failed: 13 cm closer than nominal, turned 6.7 degrees to the right.
    start = np.array([-.471, -.849, np.deg2rad(-6.71)])
    assert _elbow_x(start) > touching
    back = backing_off(start)
    assert back[0] < start[0] and back[1] == start[1] and back[2] == 0.
    assert _elbow_x(back) < touching - .035
    # Over the start range of the eval (10 cm, 10 degrees, and 15 cm in local runs) the base never moves towards the
    # chamber first, and drives on to the handle with the elbow clear of the corner.
    for x in np.linspace(-.752, -.452, 13):
        for yaw in np.deg2rad(np.linspace(-10., 10., 9)):
            stance = np.array([x, -.922, yaw])
            back = backing_off(stance)
            first = stance if back is None else back
            assert first[0] <= x
            assert _elbow_x(first) < touching - .035
            assert first[0] > LIFT_STANCE[0]


def test_bench_position_fit_holds_the_heading_and_finds_x_and_y():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    truth = np.array([LIFT_STANCE[0], LIFT_STANCE[1], np.deg2rad(.4)])
    rgb = np.full((camera.height, camera.width, 3), (62, 88, 120), dtype=np.uint8)
    x0, x1, y0, y1 = -.352, .8475, -1.4215, .65
    faces = (([[x0, y0, .687], [x0, y1, .687], [x0, y1, .718], [x0, y0, .718]], 150),       # front of the tabletop
             ([[x0, y0, .718], [x1, y0, .718], [x1, y1, .718], [x0, y1, .718]], 235),       # tabletop
             ([[-.355, .35, .775], [.349, .35, .775], [.349, .35, 1.118], [-.355, .35, 1.118]], 170),       # chamber
             ([[-.355, -.35, .775], [-.355, .35, .775], [-.355, .35, 1.118], [-.355, -.35, 1.118]], 195),
             ([[-.355, -.35, 1.118], [-.355, .35, 1.118], [-.355, .35, 1.137], [-.355, -.35, 1.137]], 120),  # lid
             ([[-.355, -.35, 1.137], [.35, -.35, 1.137], [.35, .35, 1.137], [-.355, .35, 1.137]], 215))
    for corners, shade in faces:
        uv = _project(np.asarray(corners, dtype=float), truth, camera)
        cv2.fillConvexPoly(rgb, np.rint(uv).astype(np.int32), (shade,) * 3, cv2.LINE_AA)

    fit = fit_bench_position(rgb, camera, truth + [.006, -.005, 0.])

    assert fit is not None
    assert fit.stance[2] == truth[2]
    # A pixel of the head camera is some 5 mm at the chamber.
    np.testing.assert_allclose(fit.stance[:2], truth[:2], atol=.003)


def test_the_lift_stance_fit_takes_the_heading_from_the_roof_and_x_and_y_from_the_bench(monkeypatch):
    class Fit:
        def __init__(self, stance, score=.7, rms_px=.6):
            self.stance, self.score, self.rms_px = np.asarray(stance, dtype=float), score, rms_px

    belief = np.array([-.806, .247, 0.])
    truth = np.array([-.816, .240, np.deg2rad(.5)])
    held = {}

    def position(rgb, camera, start):
        held["start"] = np.array(start)
        return Fit([truth[0] + LIFT_FIT_BIAS, truth[1], start[2]])

    roof = invert(truth)
    monkeypatch.setattr("stage1_rgb_push.fit_bench", lambda *_, **__: Fit(truth + [LIFT_FIT_BIAS, .003, -.006]))
    monkeypatch.setattr("stage1_rgb_push.closed_lid_anchor", lambda *_: (roof[:2], roof[2]))
    monkeypatch.setattr("stage1_rgb_push.fit_bench_position", position)

    stance = lift_stance_fit(None, None, belief)

    np.testing.assert_allclose(stance, truth, atol=1e-9)
    np.testing.assert_allclose(held["start"], [truth[0] + LIFT_FIT_BIAS, truth[1] + .003, truth[2]], atol=1e-9)
    # A measurement far from the belief, or a poor fit of the bench, leaves the belief alone.
    assert lift_stance_fit(None, None, belief + [.035, 0., 0.]) is None
    assert lift_stance_fit(None, None, belief + [0., 0., np.deg2rad(2.5)]) is None
    monkeypatch.setattr("stage1_rgb_push.fit_bench", lambda *_, **__: Fit(truth, score=.45))
    assert lift_stance_fit(None, None, belief) is None
    monkeypatch.setattr("stage1_rgb_push.fit_bench", lambda *_, **__: Fit(truth))
    monkeypatch.setattr("stage1_rgb_push.closed_lid_anchor", lambda *_: None)
    assert lift_stance_fit(None, None, belief) is None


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
