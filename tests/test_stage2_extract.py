"""Exercise metric part recognition with projected RGB geometry."""

import cv2
import numpy as np
import pytest
from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS

from astra.perception.galbot import GalbotCalibration
from astra.perception.chamber_localization import DISK_Z, RIM_Z
from astra.perception.disk_localization import find_disk, find_front_yaw
from stage2_extract import HELD_DISK_CENTER, find_lifted_disk


@pytest.mark.parametrize("heading", [-.35, .0, .18])
@pytest.mark.parametrize("reflects_dark", [False, True])
def test_disk_and_rim_in_metric_coordinates(heading, reflects_dark):
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    floor, disk_value = (155, 67) if reflects_dark else (43, 199)
    gray = np.full((camera.height, camera.width), floor, dtype=np.uint8)
    center = np.array([.87, -.11, DISK_Z])
    t = np.linspace(0., 2 * np.pi, 180, endpoint=False)
    points = center + .1506 * np.c_[np.cos(t), np.sin(t), np.zeros(len(t))]
    cv2.fillConvexPoly(gray, np.rint(camera.project(points)).astype(np.int32), disk_value, cv2.LINE_AA)

    front = np.array([np.cos(heading), np.sin(heading)])
    lateral = np.array([-front[1], front[0]])
    ends = center[:2] - .36 * front + np.array([[-.34], [.34]]) * lateral
    pixels = np.rint(camera.project(np.c_[ends, np.full(2, RIM_Z)])).astype(int)
    cv2.line(gray, tuple(pixels[0]), tuple(pixels[1]), 242, 3, cv2.LINE_AA)

    prior = center[:2] + [.025, -.008] if reflects_dark else None
    disk = find_disk(gray, camera, near=prior)
    assert disk == pytest.approx(center, abs=.012)
    assert find_front_yaw(gray, camera, disk) == pytest.approx(heading, abs=.025)


def test_empty_view_has_no_disk():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    gray = np.full((camera.height, camera.width), 100, dtype=np.uint8)
    assert find_disk(gray, camera) is None


def test_lifted_disk_is_seen_near_the_raised_wrist():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    wrist = np.array([1.05, -.20, 1.34, 0., 0., 0., 1.])
    center = wrist[:3] + HELD_DISK_CENTER + [0., 0., .030]
    rgb = np.full((camera.height, camera.width, 3), 180, dtype=np.uint8)
    circle = np.linspace(0., 2 * np.pi, 96, endpoint=False)
    offsets = .153 * np.c_[np.cos(circle), np.sin(circle), np.zeros(len(circle))]

    assert find_lifted_disk(rgb, camera, wrist) is None
    seated = center.copy()
    seated[2] = DISK_Z
    outline = np.rint(camera.project(seated + offsets)).astype(np.int32)
    cv2.fillConvexPoly(rgb, outline, (65, 65, 65), cv2.LINE_AA)
    assert find_lifted_disk(rgb, camera, wrist) is None
    outline = np.rint(camera.project(center + offsets)).astype(np.int32)
    cv2.fillConvexPoly(rgb, outline, (65, 65, 65), cv2.LINE_AA)
    np.testing.assert_allclose(find_lifted_disk(rgb, camera, wrist), center[:2], atol=.020)
