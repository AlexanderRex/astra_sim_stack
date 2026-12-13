import cv2
import numpy as np
from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS
from scipy.spatial.transform import Rotation

from astra.perception.galbot import GalbotCalibration
from astra.perception.chamber_localization import DISK_Z, RIM_Z, open_chamber_anchor
from astra.perception.circle_localization import OUTLINE_RING
from astra.perception.workcell_geometry import find_support
from stage5_install import REPLACEMENT_Z, find_partial_rim, find_replacement, find_seated_replacement


def test_disk_fit_uses_the_outline_to_correct_the_tray_prior():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    center = np.array([.68, .08])
    circle = np.c_[center + .15 * OUTLINE_RING, np.full(len(OUTLINE_RING), REPLACEMENT_Z)]
    image = np.full((camera.height, camera.width, 3), 205, dtype=np.uint8)
    outline = np.rint(camera.project(circle)).astype(np.int32)
    cv2.polylines(image, [outline], True, (100, 100, 100), 2, cv2.LINE_AA)

    result = find_replacement(image, camera, center + [.045, -.040], .04)

    np.testing.assert_allclose(result, np.r_[center, REPLACEMENT_Z], atol=.012)
    assert find_replacement(np.full_like(image, 205), camera, center, 0.) is None


def test_support_fit_corrects_an_occluded_rim_estimate():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    center = np.array([.66, -.073])
    circle = np.c_[center + .112 * OUTLINE_RING, np.full(len(OUTLINE_RING), DISK_Z)]
    image = np.full((camera.height, camera.width, 3), 85, dtype=np.uint8)
    outline = np.rint(camera.project(circle)).astype(np.int32)
    cv2.fillConvexPoly(image, outline, (170, 170, 170), cv2.LINE_AA)

    result = find_support(image, camera, center + [.021, -.066])

    np.testing.assert_allclose(result, center, atol=.013)


def test_seated_replacement_fit_rejects_the_bare_support():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    seat = np.array([.68, -.14])
    disk = seat + [.018, -.015]
    chamber = np.full((camera.height, camera.width, 3), 55, dtype=np.uint8)
    support = np.c_[seat + .112 * OUTLINE_RING, np.full(len(OUTLINE_RING), DISK_Z)]
    cv2.fillConvexPoly(chamber, np.rint(camera.project(support)).astype(np.int32), (150, 150, 150))

    assert find_seated_replacement(chamber, camera, seat) is None

    outline = np.c_[disk + .151 * OUTLINE_RING, np.full(len(OUTLINE_RING), DISK_Z)]
    cv2.fillConvexPoly(chamber, np.rint(camera.project(outline)).astype(np.int32), (175, 175, 175))

    np.testing.assert_allclose(find_seated_replacement(chamber, camera, seat), disk, atol=.015)


def test_installation_acquires_the_rim_from_an_oblique_view():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    center = np.array([.815, -.232, RIM_Z])
    yaw = -.465
    offset = Rotation.from_euler("z", yaw).apply([[-.36, -.348, 0.], [-.36, .348, 0.]])
    ends = np.rint(camera.project(center + offset)).astype(int)
    image = np.full((camera.height, camera.width, 3), 85, dtype=np.uint8)
    cv2.line(image, tuple(ends[0]), tuple(ends[1]), (230, 230, 230), 2, cv2.LINE_AA)

    location, heading = open_chamber_anchor(image, camera, max_rim_slope=.85, max_lateral=.46)

    np.testing.assert_allclose(location[:2], center[:2], atol=.027)
    np.testing.assert_allclose(heading, yaw, atol=.035)


def test_partial_rim_and_visible_support_recover_the_chamber_pose():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    center = np.array([.83, -.17])
    yaw = -.46
    offsets = .35 * np.array([[1., 1., 0.], [-1., 1., 0.], [-1., -.47, 0.]])
    edges = Rotation.from_euler("z", yaw).apply(offsets) + np.r_[center, RIM_Z]
    circle = np.c_[center + .112 * OUTLINE_RING, np.full(len(OUTLINE_RING), DISK_Z)]
    image = np.full((camera.height, camera.width, 3), 45, dtype=np.uint8)
    cv2.fillConvexPoly(image, np.rint(camera.project(circle)).astype(np.int32), (155, 155, 155))
    cv2.polylines(image, [np.rint(camera.project(edges)).astype(np.int32)], False, (220, 220, 220), 3)

    location, heading = find_partial_rim(image, camera, center + [.04, .08])

    np.testing.assert_allclose(location[:2], center, atol=.025)
    np.testing.assert_allclose(heading, yaw, atol=.045)
