import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from astra.perception.galbot import JOINT_DEFAULT_POS
from scipy.spatial.transform import Rotation

from astra.perception.galbot import Camera, GalbotCalibration
from astra.perception.localization import Detection
from stage2_extract import DISK_Z, OUTLINE_RING
import stage4_sponge_pickup as pickup
from stage4_sponge_pickup import find_recovery_sponge, find_table_sponge, pickup_axis, scan_for_sponge
from motion_curves import planar_matrix, pose_matrix
from stage4_sponge_pickup import LEFT_READY
from stage4_wipe import (
    ABOVE_RIM, CAVITY, ENTRY_DROPS, HALF_SPONGE, PINCH_REACH, PRESSES, SPONGE_ROTATION, STEEP_PINCH, TABLE_HEIGHT,
    HeldSponge, entry_way,
    exposed_sponge_edge, find_wipe_chamber, press_targets, foam_deformation, held_sponge_mask, hold_landmark_velocity,
    triangulate_held_sponge, weak_right_wall_feedback, dropped_sponge_on_table, rear_edge_folding,
    steady_rear_compression, wipe_chamber, wipe_route,
)
from workcell_motion import _one_way, steady


def test_crosswise_sponge_uses_the_same_grasp_from_either_axis_direction():
    for heading in (0., .3, -2.9):
        for angle in (np.pi / 2 - .03, np.pi / 2 + .03):
            np.testing.assert_allclose(pickup_axis(heading + angle, heading), angle)
            np.testing.assert_allclose(pickup_axis(heading + angle - np.pi, heading), angle)
        np.testing.assert_allclose(pickup_axis(heading - .30, heading), -.30)


@pytest.mark.parametrize("empty_gripper", [0., 1.70])
def test_wipe_regrasp_keeps_confirmed_faces_and_refreshes_the_camera_prior(monkeypatch, tmp_path, empty_gripper):
    env = SimpleNamespace(observation=object())
    entry_view = (np.array([.83, .04, .96]), .02)
    attempts = []

    def prepare(current_env, observation, folder, *, recover, chamber_view):
        assert current_env is env
        attempts.append((recover, chamber_view))
        return True, False, entry_view

    def wipe(current_env, observation, folder, *, chamber_anchor, completed_faces,
             require_contact_confirmation, require_sponge_return=True):
        assert require_contact_confirmation
        assert require_sponge_return
        assert chamber_anchor is entry_view
        if len(attempts) == 1:
            completed_faces.add("floor")
            return False, False
        assert completed_faces == {"floor"}
        return True, False

    motion = SimpleNamespace(
        grip=lambda: empty_gripper, arm_poses=lambda: [None, np.array([.40, -.2, 1.1, 0., 0., 0., 1.])],
        wrist=lambda *args: True, observation=env.observation,
    )
    monkeypatch.setattr(pickup, "prepare_sponge", prepare)
    monkeypatch.setattr(pickup, "wipe_chamber", wipe)
    monkeypatch.setattr(pickup, "WorkcellMotion", lambda *args: motion)
    assert pickup.wipe_from_table(env, env.observation, tmp_path, chamber_view=entry_view) == (True, False)
    assert attempts[0][0] is False and attempts[0][1] is entry_view
    assert attempts[1] == (True, None)


def test_wipe_from_table_best_effort_continues_after_four_faces_when_recovery_fails(monkeypatch, tmp_path):
    env = SimpleNamespace(observation=object())
    entry_view = (np.array([.83, .04, .96]), .02)
    calls = {"prepare": 0, "opened": 0, "lifted": 0}

    def prepare(current_env, observation, folder, *, recover, chamber_view):
        calls["prepare"] += 1
        if calls["prepare"] == 1:
            return True, False, entry_view
        assert recover is True
        return False, False, None

    def wipe(current_env, observation, folder, *, chamber_anchor, completed_faces,
             require_contact_confirmation, require_sponge_return=True):
        assert not require_sponge_return
        completed_faces.update({"floor", "front", "left", "right"})
        return False, False

    class DummyMotion:
        def __init__(self, *_args):
            self.action = np.zeros((1, 19), dtype=np.float32)
            self.observation = env.observation
            self.finished = False

        def grip(self):
            return 0.0

        def settle_gripper(self, arm, cmd, ticks):
            calls["opened"] += 1
            assert arm == 1 and cmd == 1.
            return True

        def arm_poses(self):
            return [None, np.array([.45, -.2, 1.1, 0., 0., 0., 1.])]

        def wrist(self, arm, pos, rot, ticks):
            calls["lifted"] += 1
            assert arm == 1 and pos[0] <= .25
            if calls["lifted"] == 1:
                assert pos[2] >= 1.465
            else:
                assert pos[1] <= -.42 and pos[2] <= 1.25
            return True

        def hold(self, ticks):
            return True

    monkeypatch.setattr(pickup, "prepare_sponge", prepare)
    monkeypatch.setattr(pickup, "wipe_chamber", wipe)
    monkeypatch.setattr(pickup, "WorkcellMotion", DummyMotion)
    assert pickup.wipe_from_table(
        env, env.observation, tmp_path, require_contact_confirmation=False,
        require_sponge_return=False, chamber_view=entry_view,
    ) == (True, False)
    assert calls == {"prepare": 2, "opened": 1, "lifted": 2}


def test_wipe_from_table_best_effort_still_fails_when_fewer_than_four_faces(monkeypatch, tmp_path):
    env = SimpleNamespace(observation=object())
    entry_view = (np.array([.83, .04, .96]), .02)
    calls = {"prepare": 0}

    def prepare(current_env, observation, folder, *, recover, chamber_view):
        calls["prepare"] += 1
        return (True, False, entry_view) if calls["prepare"] == 1 else (False, False, None)

    def wipe(current_env, observation, folder, *, chamber_anchor, completed_faces,
             require_contact_confirmation, require_sponge_return=True):
        completed_faces.update({"floor", "front"})
        return False, False

    motion = SimpleNamespace(grip=lambda: 0.0, observation=env.observation)
    monkeypatch.setattr(pickup, "prepare_sponge", prepare)
    monkeypatch.setattr(pickup, "wipe_chamber", wipe)
    monkeypatch.setattr(pickup, "WorkcellMotion", lambda *args: motion)
    assert pickup.wipe_from_table(
        env, env.observation, tmp_path, require_contact_confirmation=False,
        require_sponge_return=False, chamber_view=entry_view,
    ) == (False, False)


def test_wipe_from_table_retries_once_after_transport_drop(monkeypatch, tmp_path):
    env = SimpleNamespace(observation=object())
    entry_view = (np.array([.83, .04, .96]), .02)
    attempts = []

    def prepare(current_env, observation, folder, *, recover, chamber_view):
        attempts.append(recover)
        if len(attempts) == 1:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "sponge_pickup.json").write_text(json.dumps({"reason": "sponge_transport_failed"}))
            return False, False, None
        return True, False, entry_view

    def wipe(current_env, observation, folder, *, chamber_anchor, completed_faces,
             require_contact_confirmation, require_sponge_return=True):
        return True, False

    monkeypatch.setattr(pickup, "prepare_sponge", prepare)
    monkeypatch.setattr(pickup, "wipe_chamber", wipe)
    assert pickup.wipe_from_table(env, env.observation, tmp_path, chamber_view=entry_view) == (True, False)
    assert attempts == [False, True]


def test_wipe_from_table_best_effort_counts_unconfirmed_swept_faces(monkeypatch, tmp_path):
    env = SimpleNamespace(observation=object())
    entry_view = (np.array([.83, .04, .96]), .02)
    calls = {"prepare": 0}

    def prepare(current_env, observation, folder, *, recover, chamber_view):
        calls["prepare"] += 1
        return (True, False, entry_view) if calls["prepare"] == 1 else (False, False, None)

    def wipe(current_env, observation, folder, *, chamber_anchor, completed_faces,
             require_contact_confirmation, require_sponge_return=True):
        completed_faces.update({"floor", "front", "left"})
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "wipe.json").write_text(json.dumps({"unconfirmed_faces": ["right"]}))
        return False, False

    class DummyMotion:
        def __init__(self, *_args):
            self.action = np.zeros((1, 19), dtype=np.float32)
            self.observation = env.observation
            self.finished = False

        def grip(self):
            return 0.0

        def settle_gripper(self, arm, cmd, ticks):
            return True

        def arm_poses(self):
            return [None, np.array([.45, -.2, 1.1, 0., 0., 0., 1.])]

        def wrist(self, arm, pos, rot, ticks):
            return True

        def hold(self, ticks):
            return True

    monkeypatch.setattr(pickup, "prepare_sponge", prepare)
    monkeypatch.setattr(pickup, "wipe_chamber", wipe)
    monkeypatch.setattr(pickup, "WorkcellMotion", DummyMotion)
    assert pickup.wipe_from_table(
        env, env.observation, tmp_path, require_contact_confirmation=False,
        require_sponge_return=False, chamber_view=entry_view,
    ) == (True, False)


def test_regrasp_rejects_a_stereo_center_below_the_cavity_floor():
    from stage4_sponge_pickup import cavity_pinch_height

    floor = .778
    for center in (.724, .735, .885):
        assert cavity_pinch_height(center, floor, upright=True) is None
    assert np.isclose(cavity_pinch_height(.794, floor, upright=True), .782)
    assert np.isclose(cavity_pinch_height(.779, floor, upright=False), .767)


def test_clear_wrist_outline_wins_over_partially_hidden_head_view():
    intrinsic = np.array([[210., 0., 112.], [0., 210., 112.], [0., 0., 1.]])
    center = np.array([.60, -.15, TABLE_HEIGHT + .030])
    cameras, images = {}, {}
    for name, lateral in (("head", 0.), ("right_wrist", -.10), ("left_wrist", .10)):
        transform = np.diag([1., -1., -1., 1.])
        transform[:3, 3] = center + [0., lateral, .50]
        camera = Camera(name, 224, 224, intrinsic, transform)
        rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        if name != "right_wrist":
            # The head sees only one end. The left wrist sees the long side.
            half_x, half_y = (.013, .026) if name == "head" else (.050, .025)
            corners = center + [[-half_x, -half_y, 0.], [-half_x, half_y, 0.],
                                [half_x, half_y, 0.], [half_x, -half_y, 0.]]
            cv2.fillConvexPoly(rgb, np.rint(camera.project(corners)).astype(np.int32), (104, 167, 156))
        cameras[name], images[name] = camera, rgb
    forward = np.array([1., 0.])
    assert find_table_sponge(images["head"], cameras["head"], center[:2], forward, partial=True) is not None
    position, heading = find_recovery_sponge(images, cameras, center[:2], forward, partial=True)
    np.testing.assert_allclose(position, center - [0., 0., .015], atol=.004)
    np.testing.assert_allclose(heading, 0., atol=.02)


def test_drop_search_observes_first_and_stops_the_base_until_acquisition():
    class Motion:
        def __init__(self, height):
            self.action = np.ones((1, 19))
            self.right = np.array([.4, -.1, height, 0., 0., 0., 1.])
            self.views = []

        def arm_poses(self):
            return np.stack([self.right, self.right])

        def wrist(self, arm, position, orientation, ticks):
            np.testing.assert_array_equal(self.action[0, 16:], 0.)
            assert arm == 1
            self.right[:3] = position
            self.views.append(self.right[:3].copy())
            return True

        def hold(self, ticks):
            np.testing.assert_array_equal(self.action[0, 16:], 0.)
            return True

    # Includes a visible sponge, a sighting from the second wrist viewpoint
    # and an unsuccessful search that exhausts both views and stops.
    for height, readings in [(1.45, [True]), (1.1, [False, False, False, True]),
                             (1.45, [False, False, False])]:
        motion = Motion(height)
        seen = iter(readings)

        def observe():
            np.testing.assert_array_equal(motion.action[0, 16:], 0.)
            return "sponge" if next(seen) else None

        assert scan_for_sponge(motion, observe) == ("sponge" if readings[-1] else None)
        assert len(motion.views) == len(readings) - 1
        if height < 1.40:
            np.testing.assert_allclose(motion.views[0][:2], [.4, -.1])


def test_wipe_regrasps_again_only_after_another_confirmed_face(monkeypatch, tmp_path):
    import stage4_sponge_pickup as pickup

    class Env:
        observation = {"policy": {"joint_pos": np.zeros((1, len(JOINT_DEFAULT_POS))),
                                  "first_person_camera_rgb": np.zeros((1, 8, 8, 3), np.uint8),
                                  "gripper_pos": np.array([[0., 1.70]])}}

    env = Env()
    starts = []

    def prepare(env, observation, logs, *, recover, **kwargs):
        starts.append(recover)
        return True, False, None

    def wipe(env, observation, logs, *, completed_faces, **kwargs):
        completed_faces.add("floor" if not completed_faces else "front")
        return False, False

    monkeypatch.setattr(pickup, "prepare_sponge", prepare)
    monkeypatch.setattr(pickup, "wipe_chamber", wipe)
    assert pickup.wipe_from_table(env, env.observation, tmp_path) == (False, False)
    assert starts == [False, True, True]


def test_recovered_sponge_goes_to_return_only_after_every_face_is_confirmed(tmp_path):
    observation = {"policy": {"joint_pos": np.zeros((1, len(JOINT_DEFAULT_POS))),
                              "first_person_camera_rgb": np.zeros((1, 480, 640, 3), np.uint8),
                              "gripper_pos": np.array([[0., 1.15]])}}

    class StopAtFirstMove:
        ticks = 0

        def step(self, action):
            self.ticks += 1
            return observation, np.array([self.ticks > 16]), np.array([False])

    faces = {name for name, *_ in PRESSES}
    for completed, expected in [(faces, "return_interrupted"), (faces - {"floor"}, "wipe_alignment_failed")]:
        anchor = np.array([.75, -.12, DISK_Z]), 0.
        result = wipe_chamber(StopAtFirstMove(), observation, tmp_path,
                              chamber_anchor=anchor, completed_faces=completed)
        assert result == (False, True)
        assert json.loads((tmp_path / "wipe.json").read_text())["reason"] == expected


def test_wrist_edge_measures_foam_retreat_into_the_jaws():
    rgb = np.full((224, 224, 3), 50, dtype=np.uint8)
    rgb[25:33, 10:18] = (100, 165, 150)
    assert exposed_sponge_edge(rgb) is None
    rgb[70:160, 97:156] = (100, 165, 150)
    initial = exposed_sponge_edge(rgb)
    rgb[70:92, 97:156] = 50
    np.testing.assert_allclose(exposed_sponge_edge(rgb) - initial, 22 / 224)


def test_right_wall_unloads_only_after_a_continuous_camera_hold_and_jaw_shift():
    from stage4_wipe import right_foam_stopped_at_wall

    # The near-rim regrasp started to slip just after this stereo sequence.
    samples = list(zip(range(0, 31, 5), [.062, .058, .059, .058, .057, .056, .058]))
    assert right_foam_stopped_at_wall(samples, 30, .011, .022)
    assert not right_foam_stopped_at_wall(samples[1:], 30, .011, .022)
    assert not right_foam_stopped_at_wall(samples, 35, .011, .022)
    assert not right_foam_stopped_at_wall(samples, 30, .002, .022)
    assert not right_foam_stopped_at_wall(samples, 30, .011, .006)
    assert not right_foam_stopped_at_wall([(0, .082), *samples[1:]], 30, .011, .022)


def test_right_wall_needs_jaw_response_when_the_sponge_is_still_short():
    assert weak_right_wall_feedback(.0274, .0067)
    assert not weak_right_wall_feedback(.0084, -.0049)
    assert not weak_right_wall_feedback(.024, -.020)


def test_wrist_silhouette_detects_a_shift_with_the_same_visible_foam_area():
    rgb = np.full((224, 224, 3), 50, dtype=np.uint8)
    rgb[75:155, 100:150] = (100, 165, 150)
    reference = held_sponge_mask(rgb)
    moved = held_sponge_mask(np.roll(rgb, 9, axis=1))
    assert moved.sum() == reference.sum()
    assert foam_deformation(reference, reference) == 0.
    assert foam_deformation(reference, None) == 0.
    assert foam_deformation(reference, moved) > .18


def test_two_views_locate_the_held_foam_and_reject_mismatched_sightlines():
    intrinsic = np.array([[200., 0., 112.], [0., 200., 112.], [0., 0., 1.]])
    target = np.array([.05, 0., 1.])
    cameras, images = {}, {}
    for name, x in (("head", 0.), ("right_wrist", .2)):
        transform = np.eye(4)
        transform[0, 3] = x
        camera = Camera(name, 224, 224, intrinsic, transform)
        rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        cv2.circle(rgb, tuple(np.rint(camera.project([target])[0]).astype(int)), 9, (100, 165, 150), -1)
        cameras[name], images[name] = camera, rgb
    np.testing.assert_allclose(triangulate_held_sponge(images, cameras, target), target, atol=.001)
    images["right_wrist"] = np.roll(images["right_wrist"], 12, axis=0)
    assert triangulate_held_sponge(images, cameras, target) is None


def test_rear_press_counters_measured_range_and_bearing_drift():
    reference = np.array([.5, 0.])
    np.testing.assert_allclose(hold_landmark_velocity(reference, reference), 0.)
    np.testing.assert_allclose(hold_landmark_velocity(reference, None), 0.)
    forward, _, turn = hold_landmark_velocity(reference, [.52, .04])
    assert forward > 0. and turn > 0.


def test_each_press_enters_and_retracts_along_its_face_normal():
    assert len(PRESSES) == 5
    for _, normal, offset, bias, quat in PRESSES:
        n = np.asarray(normal)
        start, touch = press_targets(n, offset, bias, quat)
        np.testing.assert_allclose(touch - start, .09 * n)
        sponge = Rotation.from_quat(quat) * SPONGE_ROTATION
        extent = np.abs(sponge.inv().apply(n)) @ HALF_SPONGE
        np.testing.assert_allclose(touch @ n + extent, offset + .01)


def test_deeper_left_press_keeps_the_descending_sponge_clear_of_the_wall():
    _, normal, plane, bias, quat = next(face for face in PRESSES if face[0] == "left")
    q = Rotation.from_quat(quat) * SPONGE_ROTATION
    half_width = np.abs(q.inv().apply(normal)) @ HALF_SPONGE
    for overtravel in (.080, .106):
        approach, press = press_targets(normal, plane, bias, quat, overtravel, approach_clearance=.050)
        np.testing.assert_allclose(plane - approach @ normal - half_width, .050)
        np.testing.assert_allclose(press @ normal + half_width - plane, overtravel)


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


def test_folding_foam_requires_both_a_deformed_outline_and_wall_load():
    free = np.zeros((100, 100), dtype=bool)
    free[20:80, 30:70] = True
    folded = free.copy()
    folded[20:35] = False
    assert rear_edge_folding(.20, .35, free, folded, .022, .019)
    assert not rear_edge_folding(.20, .35, free, folded, .065, .019)
    assert not rear_edge_folding(.20, .35, free, folded, .022, .003)
    assert not rear_edge_folding(.20, .35, free, free, .022, .019)
    assert not rear_edge_folding(None, .35, None, folded, .022, .019)


def test_rear_compression_requires_a_stationary_loaded_wrist():
    jaws = [.04] * 50
    positions = np.tile([.605, -.237, 1.085], (50, 1))
    assert steady_rear_compression(jaws, positions)
    assert not steady_rear_compression(jaws[:-1], positions[:-1])
    assert not steady_rear_compression(jaws[:-1] + [.020], positions)
    assert not steady_rear_compression(jaws[:-1] + [.060], positions)
    positions[-1, 1] += .005
    assert not steady_rear_compression(jaws, positions)


@pytest.mark.parametrize("height, landed", [(.030, True), (.160, False), (-.350, False)])
def test_return_requires_both_views_at_table_height(monkeypatch, height, landed):
    table = Detection("table", (.98, -.09, TABLE_HEIGHT), np.pi / 2, np.pi, .62, "head", [])
    monkeypatch.setattr("stage4_wipe._table", lambda *_: table)
    center = np.array([.78, -.43, TABLE_HEIGHT + height])
    cameras, images = {}, {}
    for name, y in (("head", -.30), ("right_wrist", -.56)):
        transform = np.diag([1., -1., -1., 1.])
        transform[:3, 3] = [.78, y, TABLE_HEIGHT + .70]
        intrinsic = np.array([[210., 0., 112.], [0., 210., 112.], [0., 0., 1.]])
        camera = Camera(name, 224, 224, intrinsic, transform)
        rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        corners = center + [[-.05, -.025, 0.], [-.05, .025, 0.], [.05, .025, 0.], [.05, -.025, 0.]]
        cv2.fillConvexPoly(rgb, np.rint(camera.project(corners)).astype(np.int32), (104, 167, 156))
        cameras[name], images[name] = camera, rgb
    assert (dropped_sponge_on_table(images, cameras) is not None) == landed
    images["right_wrist"].fill(0)
    assert dropped_sponge_on_table(images, cameras) is None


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


def test_route_lays_the_black_side_flat_on_every_face_and_strokes_along_it():
    sponge = HeldSponge()
    _, route, ways = wipe_route(sponge)
    assert sorted(face for face, *_ in route) == sorted(CAVITY) and len(ways) == len(route) - 1
    for number, (face, rotation, center, stroke, inside, out, lift, _) in enumerate(route):
        normal, offset = CAVITY[face]
        assert -rotation.apply(sponge.axes[:, 2]) @ normal > np.cos(np.deg2rad(1.))
        assert abs(stroke @ normal) < 1e-9 and np.linalg.norm(stroke) == pytest.approx(.06)
        assert center @ normal + sponge.reach(rotation, normal) == pytest.approx(offset)
        np.testing.assert_allclose(out[0] - inside[0], stroke)
        # Straight down from over the rim to the first face and straight up from the last, the whole sponge above it.
        if number in (0, len(route) - 1):
            start = inside if number == 0 else out
            assert sponge.bottom(pose_matrix(start[0] + [0., 0., lift], rotation)) > ABOVE_RIM
    for position, rotation in ways:
        # Half way from one face to the next the sponge is in the chamber, below its rim.
        middle = position + rotation.apply(sponge.center)
        assert np.abs(middle[:2]).max() < .26 and .87 < middle[2] < 1.06


def test_on_the_floor_the_sponge_trails_the_hand_back_toward_the_wrist():
    # Pushed across the fingers, the sponge sticks to the floor and the hand twists it out of the jaws.
    sponge = HeldSponge()
    _, route, _ = wipe_route(sponge)
    _, rotation, center, stroke, *_ = next(entry for entry in route if entry[0] == "floor")
    wrist, _ = sponge.wrist(center, rotation)
    back = (wrist - center) * [1., 1., 0.]
    assert stroke @ back / (np.linalg.norm(stroke) * np.linalg.norm(back)) > np.cos(np.deg2rad(20.))
    # The sponge stays clear of the support in the middle of the floor and inside the lip of the walls.
    for point in (center, center + stroke):
        inward = -point * [1., 1., 0.] / np.hypot(*point[:2])
        assert np.hypot(*point[:2]) - sponge.reach(rotation, inward) > .15
        for axis in np.eye(3)[:2]:
            assert abs(point @ axis) + sponge.reach(rotation, axis) < CAVITY["right"][1] - .025


@pytest.mark.parametrize("heading", [0., .7, -2.3])
def test_steep_pinch_holds_the_middle_of_the_sponge_with_the_tips_off_the_table(heading):
    above, around = STEEP_PINCH.waypoints([.1, -.2], heading)
    tip = around[0] - PINCH_REACH * around[1].as_matrix()[:, 0]
    assert tip[2] == pytest.approx(STEEP_PINCH.tip_z) and tip[2] > TABLE_HEIGHT
    center = around[0] + around[1].apply(STEEP_PINCH.in_hand[0][0])
    np.testing.assert_allclose(center, [.1, -.2, TABLE_HEIGHT + HALF_SPONGE[2]], atol=1e-9)
    assert above[0][2] > around[0][2]


def test_a_stroke_goes_one_way_smoothly():
    assert _one_way(0.) == (0., 0.)
    assert _one_way(.5) == (pytest.approx(.5), pytest.approx(1.875))
    assert _one_way(1.)[0] == pytest.approx(1.) and _one_way(1.)[1] == pytest.approx(0., abs=1e-9)
    assert all(_one_way(u)[1] > 0. for u in (.1, .3, .7, .9))


@pytest.mark.parametrize("start, here", [
    (((.289, .271, 1.124), (-.858, -2.413, -.256)), (-.661, -1.194, .351)),
    (((.391, .377, 1.123), (-.287, -2.522, -.083)), (-.620, -1.444, .527)),
])
def test_the_way_in_keeps_the_sponge_low_but_clear_of_the_walls_and_the_robot_still_as_it_dips_in(start, here):
    sponge = HeldSponge()
    hub, route, _ = wipe_route(sponge)
    first, ready = route[0], LEFT_READY[-1]
    legs = [(ready[0] - [0., 0., ENTRY_DROPS[0]], ready[1]), (hub[0] - [0., 0., ENTRY_DROPS[1]], hub[1])]
    start, here = (np.array(start[0]), Rotation.from_rotvec(start[1])), np.array(here)
    wrist, base = entry_way(start, here, legs, first)
    np.testing.assert_allclose(pose_matrix(*wrist(0.)), planar_matrix(here) @ pose_matrix(*start), atol=1e-9)
    np.testing.assert_allclose(wrist(1.)[0], first[4][0], atol=1e-9)
    np.testing.assert_allclose(base(0.), here)
    highest = 0.
    for u in np.linspace(0., 1., 401):
        pose = pose_matrix(*wrist(u))
        center, bottom = pose[:3, :3] @ sponge.center + pose[:3, 3], sponge.bottom(pose)
        if np.abs(center[:2]).max() < .372 + .1 and base(u) is not None and not np.allclose(base(u), first[-1]):
            # Over the walls while the robot is still on its way, the whole sponge is above them.
            assert bottom > ABOVE_RIM
        highest = max(highest, bottom)
    # Only then does it dip into the chamber, with the robot standing.
    np.testing.assert_allclose(base(.9), first[-1])
    assert highest < 1.40


def test_press_waits_until_the_hold_estimate_is_steady():
    # After a quick move the hold estimate swings by millimetres for a few ticks; then it creeps by a fraction of one.
    swing = [.018, .012, .0064, .0050]
    assert not steady(swing, 5, .0005)
    assert not steady(swing + [.0049], 5, .0005)
    settled = swing + [.0049, .0050, .0049, .0048, .0049]
    assert steady(settled, 5, .0005)
    assert not steady(settled + [.0056], 5, .0005)
