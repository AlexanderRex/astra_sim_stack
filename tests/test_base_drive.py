"""Offline controller/IPC-contract tests. The test plant is not a physics simulator."""

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party/task_repo")]
from base_drive import (  # noqa: E402 -- run directly against the source checkout
    BaseState, DriveConfig, DriveToPoint, Goal, Odometry, resolve_goals, run_episode,
)
from astra.perception.galbot import GalbotCalibration  # noqa: E402
from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS  # noqa: E402

CALIBRATION = GalbotCalibration()
HOLD = CALIBRATION.arm_poses(JOINT_DEFAULT_POS)


def packet(state, relative_joints=np.zeros(77)):
    """The standard observation fields for a base at (x, y, yaw); hands as the simulator reports them."""
    hands = CALIBRATION.arm_poses(JOINT_DEFAULT_POS + relative_joints)
    base = Rotation.from_euler("z", state.yaw)
    position = [state.x, state.y, 0.] + base.apply(hands[:, :3])
    quat = (base * Rotation.from_quat(hands[:, 3:]) * Odometry.LINK7_FROM_EEF.inv()).as_quat()
    return {"policy": {"joint_pos": relative_joints[None], "eef_pos": position[None], "eef_quat": quat[None]}}


class Plant:
    def __init__(self, *, legacy=False, jam=False, done_at=None, truncated=False):
        self.state = BaseState(0, 0, 1.1, 0, 0, 0, 0)
        self.filtered = np.zeros(3)
        self.commands = []
        self.legacy, self.jam = legacy, jam
        self.done_at, self.truncated = done_at, truncated

    def step(self, action):
        assert action.shape == (1, 19) and action.dtype == np.float32
        assert np.isfinite(action).all()
        np.testing.assert_allclose(action[0, :14], HOLD.reshape(-1), atol=1e-6)
        np.testing.assert_array_equal(action[0, 14:16], [1, 1])
        command = action[0, 16:].copy()
        self.commands.append(command)
        self.filtered += 0.1 * (command - self.filtered)
        vx, vy, wz = self.filtered if not self.jam else np.zeros(3)
        old = self.state
        c, s = math.cos(old.yaw), math.sin(old.yaw)
        wx, wy = c * vx - s * vy, s * vx + c * vy
        self.state = BaseState(old.x + wx * 0.02, old.y + wy * 0.02,
                               old.yaw + wz * 0.02, wx, wy, wz, old.seconds + 0.02)
        done = self.done_at is not None and len(self.commands) >= self.done_at
        term, trunc = np.array([done and not self.truncated]), np.array([done and self.truncated])
        observation = packet(self.state)
        return (observation, 0.0, term, trunc, {}) if self.legacy else (observation, term, trunc)


def settings(**controller):
    return {"waypoint_frame": "world", "waypoints": [
        {"name": "first", "x": 0.35, "y": 0.15, "yaw": math.pi / 2},
        {"name": "second", "x": 0.05, "y": -0.1, "yaw": -0.1}],
        "controller": controller}


@pytest.mark.parametrize("legacy", [False, True])
def test_reaches_both_points_and_measured_stop_with_smoothed_actuation(legacy):
    plant = Plant(legacy=legacy)
    report = run_episode(plant.step, packet(plant.state), settings(), clock=lambda: 0)
    assert report["success"] and report["stopped"]
    assert [g["name"] for g in report["waypoints_reached"]] == ["first", "second"]
    assert np.linalg.norm(np.array(report["final_pose"][:2]) - [0.05, -0.1]) <= 0.04
    assert abs(report["final_pose"][2] + 0.1) <= 0.06
    assert report["final_speed"] <= 0.015 and abs(report["final_yaw_rate"]) <= 0.025
    commands = np.array(plant.commands)
    assert np.linalg.norm(commands[:, :2], axis=1).max() <= 0.200001
    assert np.abs(commands[:, 2]).max() <= 0.350001
    np.testing.assert_array_equal(commands[-1], [0, 0, 0])
    json.dumps(report, allow_nan=False)


def test_position_match_at_high_velocity_is_not_success():
    controller = DriveToPoint([Goal(0, 0, 0)])
    for i in range(60):
        command = controller.update(BaseState(0, 0, 0, 0.1, 0, 0, i * 0.02))
        np.testing.assert_array_equal(command, [0, 0, 0])
        assert controller.status == "SETTLE"
    assert not controller.reached
    for i in range(60, 100):
        controller.update(BaseState(0, 0, 0, 0, 0, 0, i * 0.02))
    assert controller.status == "DONE"


def test_leaving_tolerance_restarts_stationary_dwell():
    controller = DriveToPoint([Goal(0, 0, 0)], DriveConfig(settle_seconds=0.5))
    for t in [0, 0.1, 0.2, 0.3]:
        controller.update(BaseState(0, 0, 0, 0, 0, 0, t))
    controller.update(BaseState(0.1, 0, 0, 0, 0, 0, 0.4))
    for t in [0.5, 0.6, 0.7, 0.8]:
        controller.update(BaseState(0, 0, 0, 0, 0, 0, t))
        assert controller.status == "SETTLE"
    controller.update(BaseState(0, 0, 0, 0, 0, 0, 1.1))
    assert controller.status == "DONE"


def test_world_to_body_rotation_and_shortest_yaw():
    controller = DriveToPoint([Goal(1, 0, math.pi / 2)])
    controller.update(BaseState(0, 0, math.pi / 2, 0, 0, 0, 0))
    velocity = controller.update(BaseState(0, 0, math.pi / 2, 0, 0, 0, 0.1))
    assert abs(velocity[0]) < 1e-8 and velocity[1] < 0
    controller = DriveToPoint([Goal(0, 0, -math.pi + 0.1)])
    controller.update(BaseState(0, 0, math.pi - 0.1, 0, 0, 0, 0))
    assert controller.update(BaseState(0, 0, math.pi - 0.1, 0, 0, 0, 0.1))[2] > 0


def test_relative_waypoints_are_relative_to_initial_heading_and_position():
    initial = BaseState(2, 3, math.pi / 2, 0, 0, 0, 0)
    goal = resolve_goals([{"x": 1, "y": 0, "yaw": 0.2}], "relative_to_start", initial)[0]
    np.testing.assert_allclose([goal.x, goal.y, goal.yaw], [2, 4, math.pi / 2 + 0.2])


def test_stalled_plant_fails_and_zeroes_commands():
    plant = Plant(jam=True)
    report = run_episode(plant.step, packet(plant.state), settings(stall_seconds=0.5), clock=lambda: 0)
    assert not report["success"] and report["reason"] == "no_measured_progress"
    assert report["stopped"]
    assert not report["waypoints_reached"]
    np.testing.assert_array_equal(plant.commands[-1], [0, 0, 0])
    json.dumps(report, allow_nan=False)


def test_waypoint_timeout_is_failure():
    plant = Plant(jam=True)
    report = run_episode(plant.step, packet(plant.state), settings(
        waypoint_timeout=0.8, settle_seconds=0.1, stall_seconds=10), clock=lambda: 0)
    assert not report["success"] and report["reason"] == "waypoint_timeout"


@pytest.mark.parametrize("truncated", [False, True])
def test_episode_end_is_not_navigation_success(truncated):
    plant = Plant(done_at=10, truncated=truncated)
    report = run_episode(plant.step, packet(plant.state), settings(), clock=lambda: 0)
    assert not report["success"] and not report["stopped"]
    assert report["reason"] == ("environment_truncated" if truncated else "environment_terminated")
    assert len(plant.commands) == 10


def test_initial_missing_telemetry_sends_no_action():
    plant = Plant()
    with pytest.raises(ValueError, match="joint_pos"):
        run_episode(plant.step, {"policy": {}}, settings())
    assert not plant.commands


def test_stale_telemetry_requests_stop_and_never_succeeds():
    observation = packet(BaseState(0, 0, 0, 0, 0, 0, 0))
    commands = []

    def step(action):
        commands.append(action.copy())
        return observation, False, False

    report = run_episode(step, observation, settings(), clock=lambda: 0)
    assert report["reason"] == "invalid_or_stale_telemetry" and not report["success"]
    np.testing.assert_array_equal(commands[-1][0, 16:], [0, 0, 0])


@pytest.mark.parametrize("transport_error", [True, False])
def test_broken_step_protocol_requests_stop_without_claiming_stationary(transport_error):
    commands = []

    def step(action):
        commands.append(action.copy())
        if transport_error:
            raise OSError("unavailable")
        return (None,)

    report = run_episode(step, packet(BaseState(0, 0, 0, 0, 0, 0, 0)), settings(), clock=lambda: 0)
    assert report["reason"] == "step_error" and not report["success"] and not report["stopped"]
    assert len(commands) == 2
    np.testing.assert_array_equal(commands[-1][0, 16:], [0, 0, 0])


def test_wall_watchdog_requests_braking_and_reports_failure():
    plant = Plant()
    calls = iter(np.arange(0, 100, 0.1))
    report = run_episode(plant.step, packet(plant.state), settings(wall_timeout=0.5),
                         clock=lambda: float(next(calls)))
    assert not report["success"] and report["reason"] == "wall_timeout"
    np.testing.assert_array_equal(plant.commands[-1], [0, 0, 0])


@pytest.mark.parametrize("change", ["nan", "zero_quaternion", "wrong_shape"])
def test_invalid_observations_are_rejected(change):
    policy = packet(BaseState(0, 0, 0, 0, 0, 0, 0))["policy"]
    if change == "nan":
        policy["eef_pos"][0, 0, 0] = math.nan
    elif change == "zero_quaternion":
        policy["eef_quat"][0, 1] = 0
    else:
        policy["joint_pos"] = policy["joint_pos"][0]
    with pytest.raises(ValueError):
        Odometry().read({"policy": policy})


@pytest.mark.parametrize("setting", [{"max_speed": 0}, {"position_gain": math.nan},
                                     {"max_acceleration": -1}, {"waypoint_timeout": 0.1}])
def test_invalid_controller_config_is_rejected(setting):
    with pytest.raises(ValueError):
        DriveConfig(**setting)


def test_reset_means_new_controller_and_no_old_dwell_or_targets():
    state = BaseState(0, 0, 0, 0, 0, 0, 0)
    first = DriveToPoint([Goal(0, 0, 0)])
    first.update(state)
    first.update(BaseState(0, 0, 0, 0, 0, 0, 1))
    assert first.status == "DONE"
    second = DriveToPoint([Goal(1, 0, 0)])
    second.update(state)
    assert second.status == "DRIVE" and not second.reached


def test_odometry_recovers_base_pose_velocity_and_hold_with_moved_arms():
    odometry = Odometry()
    relative = np.zeros(77)
    relative[odometry.arm_ids] = np.linspace(-.4, .5, 14)
    state, hold = odometry.read(packet(BaseState(2, 3, 2.5, 0, 0, 0, 0), relative))
    np.testing.assert_allclose([state.x, state.y, state.yaw, state.speed, state.seconds], [2, 3, 2.5, 0, 0], atol=1e-9)
    np.testing.assert_allclose(hold, odometry.hand_poses(odometry.arm_joints()))
    np.testing.assert_allclose(odometry.arm_joints(), (JOINT_DEFAULT_POS + relative)[odometry.arm_ids])
    state, _ = odometry.read(packet(BaseState(2.01, 3, 2.502, 0, 0, 0, 0), relative))
    np.testing.assert_allclose([state.vx, state.vy, state.wz, state.seconds], [.5, 0, .1, .02], atol=1e-6)


def test_precision_capture_has_margin_and_preserves_outer_acceptance():
    cfg = DriveConfig(position_tolerance=0.005, yaw_tolerance=math.radians(0.5))
    controller = DriveToPoint([Goal(0, 0, 0)], cfg)
    controller.update(BaseState(0.0049, 0, 0, 0, 0, 0, 0))
    assert controller.status == "DRIVE"
    assert controller.update(BaseState(0.0049, 0, 0, 0, 0, 0, 0.02))[0] < 0
    controller.update(BaseState(0.001, 0, 0, 0, 0, 0, 0.04))
    assert controller.status == "SETTLE"
    controller.update(BaseState(0.004, 0, 0, 0, 0, 0, 0.2))
    assert controller.status == "SETTLE"
    controller.update(BaseState(0.0051, 0, 0, 0, 0, 0, 0.3))
    assert controller.status == "DRIVE" and not controller.reached


def test_precision_route_reaches_both_tolerances_with_smoothed_actuation():
    plant = Plant()
    report = run_episode(plant.step, packet(plant.state), settings(
        position_tolerance=0.005, yaw_tolerance=math.radians(0.5)), clock=lambda: 0)
    assert report["success"] and report["stopped"]
    assert len(report["waypoints_reached"]) == 2
    for point in report["waypoints_reached"]:
        assert point["position_error"] <= 0.005
        assert point["yaw_error"] <= math.radians(0.5)


def test_local_integral_is_bounded_and_clears_in_capture_zone():
    cfg = DriveConfig(stall_seconds=100, waypoint_timeout=120)
    controller = DriveToPoint([Goal(0, 0, 0)], cfg)
    for i in range(300):
        controller.update(BaseState(0.04, 0, 0.1, 0, 0, 0, i * 0.02))
    assert 0 < np.linalg.norm(controller.integral[:2]) <= cfg.integral_speed_limit
    assert 0 < abs(controller.integral[2]) <= cfg.integral_yaw_rate_limit
    # Position captured while heading still needs correction: no stored push.
    controller.update(BaseState(0, 0, 0.1, 0, 0, 0, 6.0))
    np.testing.assert_array_equal(controller.integral[:2], [0, 0])
    # Heading captured while translation still needs correction.
    controller.update(BaseState(0.04, 0, 0, 0, 0, 0, 6.02))
    assert controller.integral[2] == 0


def test_slow_approach_within_acceptance_can_finish_without_inner_capture():
    controller = DriveToPoint([Goal(0, 0, 0)])
    for i in range(100):
        controller.update(BaseState(0.003, 0, math.radians(0.3), 0, 0, 0, i * 0.02))
    assert controller.status == "DONE"
    assert controller.reached[0]["position_error"] <= 0.005
    assert controller.reached[0]["yaw_error"] <= math.radians(0.5)
