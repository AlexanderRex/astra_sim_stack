import cv2
import numpy as np
import pytest
from astra.perception.galbot import JOINT_DEFAULT_POS
from scipy.spatial.transform import Rotation

from astra.perception.galbot import GalbotCalibration
from stage2_extract import RIM_Z
from stage2_extract import DISK_Z, OUTLINE_RING, find_partial_rim, find_support, open_chamber_anchor
from motion_curves import FINGER, smooth, wrist_at
from stage2_extract import PART_GRASP
from stage3_pack import BOX_RIM_Z
from stage5_install import (
    CARRY_TURN, INSTALL_STANCE_IN_CHAMBER, NEW_PART_TIP_Z, OVER_WALL_TIP_Z, REPLACEMENT_Z, TAKE_TURNS, WAIT_TURNS, carry_way,
    consistent_seat_view, find_replacement, find_seated_replacement, new_part_poses, retry_disk_center,
)


def test_repeated_seat_fits_can_bridge_one_glare_frame_only():
    center = np.array([.665, -.139])
    disk = center + [-.009, -.028]
    samples = []
    assert not consistent_seat_view(samples, disk, center, False, 0.)
    assert not consistent_seat_view(samples, center + [.038, -.019], center, False, 0.)
    assert consistent_seat_view(samples, disk, center, False, 0.)
    for reading, exposed, grip in ((disk, True, 0.), (disk, False, 1.5), (center + [.08, 0.], False, 0.)):
        assert not consistent_seat_view(samples, reading, center, exposed, grip)
        assert not consistent_seat_view(samples, disk, center, False, 0.)
    for reading in (None, None, disk):
        assert not consistent_seat_view(samples, reading, center, False, 0.)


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


def test_retry_checks_a_shifted_tray_fit_against_the_disk(monkeypatch):
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    center = np.array([.53, -.14])
    circle = np.c_[center + .15 * OUTLINE_RING, np.full(len(OUTLINE_RING), REPLACEMENT_Z)]
    image = np.full((camera.height, camera.width, 3), 205, dtype=np.uint8)
    cv2.polylines(image, [np.rint(camera.project(circle)).astype(np.int32)], True, (100, 100, 100), 2, cv2.LINE_AA)
    shifted = np.r_[center + [0., .055], REPLACEMENT_Z]
    monkeypatch.setattr("stage5_install.find_replacement", lambda *_: shifted)
    fit = retry_disk_center(image, camera, center + [.005, -.005], 0.)
    np.testing.assert_allclose(fit, np.r_[center, REPLACEMENT_Z], atol=.012)
    assert retry_disk_center(np.full_like(image, 205), camera, center, 0.) is shifted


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


def test_the_hand_waits_over_the_new_part_and_raises_it_away_from_the_chamber_wall():
    tray = np.array([-.184, -.532])
    poses = new_part_poses(tray, -20)
    tips = [position - FINGER * rotation.as_matrix()[:, 0] for position, rotation in poses]
    np.testing.assert_allclose(tips[0], [*tray, NEW_PART_TIP_Z + .15], atol=1e-9)
    np.testing.assert_allclose(tips[1], [*tray, NEW_PART_TIP_Z], atol=1e-9)
    assert tips[2][1] < tray[1] and tips[3][2] == pytest.approx(OVER_WALL_TIP_Z)
    assert all(np.allclose(rotation.as_matrix(), poses[0][1].as_matrix()) for _, rotation in poses)
    assert set(TAKE_TURNS) <= set(WAIT_TURNS)


@pytest.mark.parametrize("tray, turns", [((-.184, -.532), (-20, 20)), ((-.178, -.524), (0, -60)), ((-.19, -.56), (20, 0))])
def test_the_new_part_goes_up_out_of_its_box_and_over_the_wall_to_the_support_in_one_move(tray, turns):
    tray = np.array(tray)
    grasp, turned = (Rotation.from_euler("z", turn, degrees=True) * PART_GRASP for turn in turns)
    start, over = (wrist_at([*tray, NEW_PART_TIP_Z], grasp), grasp), (wrist_at([0., 0., OVER_WALL_TIP_Z], turned), turned)
    here = np.array([-.706, -.425, .41])
    wrist, base, risen = carry_way(start, over, here, INSTALL_STANCE_IN_CHAMBER)
    for u, (position, rotation) in ((0., start), (1., over)):
        np.testing.assert_allclose(wrist(u)[0], position, atol=1e-9)
        assert (wrist(u)[1].inv() * rotation).magnitude() < 1e-6
    np.testing.assert_allclose(base(risen), here)
    np.testing.assert_allclose(base(1.), INSTALL_STANCE_IN_CHAMBER, atol=1e-9)
    # The hand comes over the support on its way down, not across, to go on down from there (see install_new_part).
    ahead = (wrist(1.)[0] - wrist(.999)[0]) / .001
    assert ahead[2] < -.1 and np.linalg.norm(ahead[:2]) < .05 * -ahead[2]
    # The robot turns to its install heading early on the way, a little past it, before it gets there.
    done, past = CARRY_TURN
    turn = INSTALL_STANCE_IN_CHAMBER[2] - here[2]
    assert base(done)[2] == pytest.approx(here[2] + (1. + past) * turn)
    np.testing.assert_allclose(base(done)[:2], here[:2] + smooth(done, risen, 1.) * (INSTALL_STANCE_IN_CHAMBER[:2] - here[:2]))
    wall = np.array([[-.372, -.372], [.372, -.3245]])          # top of the chamber wall next to the box
    for u in np.linspace(0., 1., 801):
        position, rotation = wrist(u)
        tip = position - FINGER * rotation.as_matrix()[:, 0]
        bottom, edge = tip[2] - .035, .125                    # of the disk hanging under the fingertips
        if bottom < BOX_RIM_Z + .02:
            # In the box, which has 5 cm to spare around the disk, the hand goes straight up and the robot stays.
            assert np.abs(tip[:2] - tray).max() < .015 and u <= risen
        gap = np.linalg.norm(np.maximum(wall[0] - tip[:2], 0.) + np.maximum(tip[:2] - wall[1], 0.)) - edge
        if gap < .01:
            assert bottom > 1.12 + .05
