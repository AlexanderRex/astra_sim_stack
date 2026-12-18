from dataclasses import replace

import cv2
import numpy as np
from astra.perception.galbot import JOINT_DEFAULT_POS
from scipy.spatial.transform import Rotation

from astra.perception.galbot import GalbotCalibration
from stage2_extract import RIM_Z
from stage2_extract import open_chamber_anchor
from motion_curves import FINGER
from stage2_extract import PART_GRASP
from stage3_pack import (
    BOX_HALF_WIDTH, BOX_RIM_Z, BOX_SIGHT_BIAS, HANG, RELEASE_SHORTFALL, SPONGE_BOX_CLEARANCE, box_center, box_clearance,
    box_content_change, packed_disk_pose, packed_handle, release_waypoints, sponge_grasps,
)
from stage4_sponge_pickup import pinch_waypoints


def test_the_sponge_is_taken_so_that_the_open_hand_keeps_clear_of_the_packing_box():
    # An eval episode: the sponge 23 cm from the middle of the box, lying 25 degrees off the robot's heading. Taken from
    # its middle as planned (205 degrees), the open hand came down on the box and closed on nothing.
    sponge, box, long_side = np.array([-.2165, -.9315]), np.array([-.1762, -1.1640]), np.deg2rad(25.)
    assert box_clearance(pinch_waypoints(sponge, long_side + np.pi)[1:], box) < -.01
    direct = sponge_grasps(sponge, long_side, box)[:2]
    near, far = direct
    # From its other end, and with the jaws 1.5 cm off its middle, away from the box, the hand keeps clear and that
    # grasp costs nothing.
    assert near[0] == 0. and near[5] >= SPONGE_BOX_CLEARANCE
    shift = near[4] - sponge
    np.testing.assert_allclose(np.linalg.norm(shift), .015, atol=1e-9)
    jaws = np.array([-np.sin(long_side), np.cos(long_side)])
    assert abs(shift @ jaws) > .0149 and (near[4] - box) @ shift > (sponge - box) @ shift
    # The other way round it still reaches into the box with the most the jaws may move, and pays for it.
    assert far[5] < 0. and far[0] > 20.
    # Far from the box the jaws close on its middle.
    for grasp in sponge_grasps(sponge + [0., .10], long_side, box):
        assert grasp[0] in (0., 8.)
    np.testing.assert_allclose(sponge_grasps(sponge + [0., .10], long_side, box)[1][4], sponge + [0., .10])


def test_the_hand_lets_go_of_the_disk_where_it_comes_down_on_the_middle_of_the_box():
    # With the fingertips over the box as the cameras saw it, the disk came down 0.8 cm short of the middle of the box
    # along x and 0.4 cm along y, with the handle turned 20 degrees: the hand goes that much further.
    box = np.array([-.20, -1.20])
    for turn in (20., -40.):
        rotation = Rotation.from_euler("z", turn, degrees=True) * PART_GRASP
        tips = [wrist - FINGER * rotation.as_matrix()[:, 0] for wrist, _ in release_waypoints(box, turn)]
        # Straight down from over the box to the release.
        np.testing.assert_allclose(tips[0][:2], tips[1][:2], atol=1e-12)
        hang = Rotation.from_euler("z", turn - 20., degrees=True).apply([*HANG, 0.])[:2]
        np.testing.assert_allclose(tips[1][:2] + hang + RELEASE_SHORTFALL + BOX_SIGHT_BIAS, box, atol=1e-12)
        if turn == 20.:
            np.testing.assert_allclose(tips[1][:2] - box, [.0079, .0044], atol=1e-9)
        else:
            # Where the disk hangs from the fingertips turns with the hand.
            assert np.linalg.norm(tips[1][:2] - box - [.0079, .0044]) > .004


def test_rim_fit_corrects_the_prior():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    center = np.array([.72, -.30])
    yaw = .09
    offsets = BOX_HALF_WIDTH * np.array([[-1., -1., 0.], [-1., 1., 0.], [1., 1., 0.], [1., -1., 0.]])
    points = Rotation.from_euler("z", yaw).apply(offsets) + np.r_[center, BOX_RIM_Z]
    corners = np.rint(camera.project(points)).astype(np.int32)
    rgb = np.full((camera.height, camera.width, 3), 190, dtype=np.uint8)
    cv2.polylines(rgb, [corners], True, (90, 90, 90), 2, cv2.LINE_AA)

    measurement = box_center(rgb, camera, center + [.05, -.04], yaw)

    np.testing.assert_allclose(measurement, center, atol=.015)
    assert box_center(np.full_like(rgb, 190), camera, center, yaw) is None


def test_box_contents_must_change_after_releasing_part():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    box = np.array([.72, -.30])
    rgb = np.full((camera.height, camera.width, 3), 170, dtype=np.uint8)
    angles = np.linspace(0., 2. * np.pi, 72, endpoint=False)
    xy = box + .105 * np.c_[np.cos(angles), np.sin(angles)]
    outline = np.rint(camera.project(np.c_[xy, np.full(len(xy), .760)])).astype(np.int32)
    cv2.polylines(rgb, [outline], True, (60, 60, 60), 2, cv2.LINE_AA)
    occupied = rgb.copy()
    cv2.fillConvexPoly(occupied, outline, (60, 60, 60), cv2.LINE_AA)

    assert box_content_change((rgb, camera), (rgb + 5, camera), box) < .075
    assert box_content_change((rgb, camera), (occupied, camera), box) >= .075


def test_box_translation_does_not_count_as_new_contents():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    original = np.array([.72, -.25])
    moved = original + [-.09, -.08]
    corners = np.array([[-.08, -.15], [.15, -.15], [.15, .15], [-.08, .15]])

    def view(center, *, occupied=False):
        rgb = np.full((camera.height, camera.width, 3), 200, dtype=np.uint8)
        points = np.c_[center + corners, np.full(4, .760)]
        cv2.fillConvexPoly(rgb, np.rint(camera.project(points)).astype(np.int32), (90, 90, 90))
        if occupied:
            disk = center + .07 * np.array([[-1., -1.], [-1., 1.], [1., 1.], [1., -1.]])
            points = np.c_[disk, np.full(4, .760)]
            cv2.fillConvexPoly(rgb, np.rint(camera.project(points)).astype(np.int32), (150, 150, 150))
        return rgb, camera

    before = view(original)
    assert box_content_change(before, view(moved), moved, reference_box=original) < .055
    assert box_content_change(before, view(moved, occupied=True), moved, reference_box=original) >= .075


def test_two_camera_outline_fit_distinguishes_the_floor_from_the_rim():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    matrix = camera.base_from_optical.copy()
    matrix[:3, 3] += [.03, -.32, -.19]
    other = replace(camera, base_from_optical=matrix)
    box = np.array([.75, -.15])
    center = box + [.02, -.01]
    angles = np.linspace(0., 2. * np.pi, 72, endpoint=False)
    xy = center + .15 * np.c_[np.cos(angles), np.sin(angles)]

    def observations(z):
        results = []
        for view in (camera, other):
            rgb = np.full((view.height, view.width, 3), 180, dtype=np.uint8)
            outline = np.rint(view.project(np.c_[xy, np.full(len(xy), z)])).astype(np.int32)
            cv2.fillConvexPoly(rgb, outline, (75, 75, 75), cv2.LINE_AA)
            results.append((rgb, view))
        return results

    for height in (.734, .794):
        np.testing.assert_allclose(packed_disk_pose(observations(height), box), np.r_[center, height], atol=.011)


def test_packed_handle_requires_a_new_compact_dark_recess():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    box = np.array([.70, -.33])
    center = box + [-.05, -.047]
    rgb = np.full((camera.height, camera.width, 3), 224, dtype=np.uint8)

    def cover(image, xy, half_width, half_length):
        corners = xy + np.array([[-half_length, -half_width], [-half_length, half_width],
                                [half_length, half_width], [half_length, -half_width]])
        outline = camera.project(np.c_[corners, np.full(len(corners), BOX_RIM_Z + .017)])
        cv2.fillConvexPoly(image, np.rint(outline).astype(np.int32), (65, 65, 65), cv2.LINE_AA)

    cover(rgb, box + [.06, -.035], .008, .043)
    assert packed_handle(rgb, camera, box) is None
    cover(rgb, center, .012, .020)
    np.testing.assert_allclose(packed_handle(rgb, camera, box), center, atol=.010)


def test_chamber_anchor_remains_available_after_removing_the_disk():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    center = np.array([.78, -.11])
    yaw = -.14
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    tangent = np.array([-forward[1], forward[0]])
    ends = center - .36 * forward + np.array([[-.35], [.35]]) * tangent
    pixels = np.rint(camera.project(np.c_[ends, np.full(2, RIM_Z)])).astype(int)
    rgb = np.full((camera.height, camera.width, 3), 70, dtype=np.uint8)
    cv2.line(rgb, tuple(pixels[0]), tuple(pixels[1]), (240, 240, 240), 3, cv2.LINE_AA)

    measurement = open_chamber_anchor(rgb, camera)

    assert measurement is not None
    np.testing.assert_allclose(measurement[0][:2], center, atol=.015)
    np.testing.assert_allclose(measurement[1], yaw, atol=.025)


def test_open_chamber_uses_lower_hinge_edge_when_front_is_occluded():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    rgb = np.full((camera.height, camera.width, 3), 70, dtype=np.uint8)
    for x, half in ((1.015, .328), (1.085, .35)):
        ends = np.array([[x, -.16 - half, RIM_Z], [x, -.16 + half, RIM_Z]])
        pixels = np.rint(camera.project(ends)).astype(int)
        cv2.line(rgb, tuple(pixels[0]), tuple(pixels[1]), (240, 240, 240), 2, cv2.LINE_AA)
    result = open_chamber_anchor(rgb, camera)
    assert result is not None
    np.testing.assert_allclose(result[0][:2], [.655, -.16], atol=.026)
