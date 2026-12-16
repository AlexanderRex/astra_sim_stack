from dataclasses import replace

import cv2
import numpy as np
from astra.perception.galbot import JOINT_DEFAULT_POS
from scipy.spatial.transform import Rotation

from astra.perception.galbot import GalbotCalibration
from stage2_extract import RIM_Z
from stage2_extract import open_chamber_anchor
from stage3_pack import (
    BOX_HALF_WIDTH, BOX_RIM_Z, box_center, box_content_change, packed_disk_pose, packed_handle,
    centered_packed_handle, perched_handle, settled_box_and_handle,
)


def test_settled_box_requires_the_rim_and_handle_to_agree_after_a_push():
    samples = [([.568, -.434], [.591, -.388, .776]),
               ([.582, -.434], [.587, -.387, .781]),
               ([.568, -.434], [.586, -.389, .780])]
    box, disk = settled_box_and_handle(samples)
    np.testing.assert_allclose(box, [.568, -.434])
    np.testing.assert_allclose(disk, [.587, -.388, .753])
    assert settled_box_and_handle(samples[:2]) is None
    assert settled_box_and_handle(samples[:2] + [([.698, -.347], samples[2][1])]) is None
    assert settled_box_and_handle([(rim, [*handle[:2], .798]) for rim, handle in samples]) is None


def test_perched_handle_requires_repeated_elevation_and_lateral_offset():
    box = np.array([.695, -.340])
    raised = np.r_[box + [-.013, .016], .792]
    samples = [raised, raised + [.001, .003, .006], raised + [-.002, -.007, .002]]
    assert perched_handle(samples[:2], box) is None
    np.testing.assert_allclose(perched_handle(samples, box), [*raised[:2], .794])
    assert perched_handle([p - [0., 0., .014] for p in samples], box) is None
    assert perched_handle(samples, raised[:2]) is None
    assert perched_handle([*samples[:2], raised + [.045, 0., 0.]], box) is None


def test_centered_handle_after_box_shift_requires_consistent_height_and_position():
    box = np.array([.659, -.420])
    points = np.array([[.666, -.433, .781], [.663, -.433, .783], [.659, -.433, .786]])
    assert centered_packed_handle(points, box)
    assert not centered_packed_handle(points[:2], box)
    assert not centered_packed_handle(points, box + [.044, .057])
    assert not centered_packed_handle(points + [0., 0., .012], box)


def test_centered_handle_tolerates_small_stereo_jitter_but_rejects_drift():
    box = np.array([.656, -.411])
    samples = np.array([[.672, -.420, .776], [.665, -.417, .786], [.669, -.422, .779]])
    assert centered_packed_handle(samples, box)
    assert not centered_packed_handle(samples + [.010, 0., 0.], box)
    samples[0, 0] += .012
    assert not centered_packed_handle(samples, box)


def test_small_height_error_requires_a_stationary_handle_near_box_center():
    box = np.array([.684, -.401])
    points = np.array([[.682, -.408, .787], [.685, -.409, .788], [.682, -.410, .787]])
    assert centered_packed_handle(points, box)
    assert not centered_packed_handle(points, box + [.0, .008])
    assert not centered_packed_handle(points + [0., 0., .005], box)
    points[0, 0] += .011
    assert not centered_packed_handle(points, box)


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
