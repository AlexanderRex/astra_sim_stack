import cv2
import numpy as np
from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS
from scipy.spatial.transform import Rotation

from astra.perception.galbot import GalbotCalibration
from astra.perception.localization import Detection
from astra.perception.chamber_localization import DISK_Z
from astra.perception.circle_localization import OUTLINE_RING
from stage4_sponge_pickup import find_table_sponge
from stage4_wipe import HALF_SPONGE, PRESSES, SPONGE_ROTATION, TABLE_HEIGHT, find_wipe_chamber, press_targets


def test_each_press_enters_and_retracts_along_its_face_normal():
    assert len(PRESSES) == 5
    for _, normal, offset, bias, quat in PRESSES:
        n = np.asarray(normal)
        start, touch = press_targets(n, offset, bias, quat)
        np.testing.assert_allclose(touch - start, .09 * n)
        sponge = Rotation.from_quat(quat) * SPONGE_ROTATION
        extent = np.abs(sponge.inv().apply(n)) @ HALF_SPONGE
        np.testing.assert_allclose(touch @ n + extent, offset + .01)


def test_top_rectangle_recovers_sponge_center_and_long_axis():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    rgb = np.full((camera.height, camera.width, 3), 205, dtype=np.uint8)
    center = np.array([.72, -.19, TABLE_HEIGHT + .030])
    angle = -1.05
    offsets = np.array([[-.05, -.025, 0.], [-.05, .025, 0.], [.05, .025, 0.], [.05, -.025, 0.]])
    points = center + Rotation.from_euler("z", angle).apply(offsets)
    corners = np.rint(camera.project(points)).astype(np.int32)
    cv2.fillConvexPoly(rgb, corners, (104, 167, 156))

    location, yaw = find_table_sponge(rgb, camera, center[:2] + [.04, -.02], np.array([1., 0.]))

    np.testing.assert_allclose(location, center - [0., 0., .015], atol=.007)
    np.testing.assert_allclose(yaw, angle, atol=.08)


def test_wipe_uses_the_support_inside_the_chamber(monkeypatch):
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    rgb = np.full((camera.height, camera.width, 3), 70, dtype=np.uint8)
    for center in ([.82, .31], [.64, -.12]):
        points = np.c_[center + .112 * OUTLINE_RING, np.full(len(OUTLINE_RING), DISK_Z)]
        outline = np.rint(camera.project(points)).astype(np.int32)
        cv2.fillConvexPoly(rgb, outline, (196, 196, 196), cv2.LINE_AA)
    table = Detection("table", (1.078, -.212, TABLE_HEIGHT), np.pi / 2, np.pi, .62, "head", [])
    monkeypatch.setattr("stage4_wipe._table", lambda *_: table)

    center, heading = find_wipe_chamber(rgb, camera)

    np.testing.assert_allclose(center, [.82, .31, DISK_Z], atol=.012)
    np.testing.assert_allclose(heading, 0., atol=.01)
