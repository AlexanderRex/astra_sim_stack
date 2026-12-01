import cv2
import numpy as np
from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS

from astra.perception.galbot import GalbotCalibration
from stage1_rgb_push import closed_lid_anchor, planar_rotation, raised_lid_angle


def test_closed_roof_pose_with_the_table_outside_the_frame():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    yaw = -.16
    center = np.array([.93, -.09])
    outline = center + np.array([[-.339, -.35], [-.339, .35], [.361, .35], [.361, -.35]]) @ planar_rotation(yaw).T
    uv = np.rint(camera.project(np.c_[outline, np.full(4, 1.127)])).astype(np.int32)
    rgb = np.full((camera.height, camera.width, 3), [59, 81, 115], dtype=np.uint8)
    cv2.fillConvexPoly(rgb, uv, (201, 201, 201), cv2.LINE_AA)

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
