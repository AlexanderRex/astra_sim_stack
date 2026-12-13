"""Schema, rotations, forward kinematics."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from fakes import LEFT_ARM, RIGHT_ARM
from robofinals.distributed.chamber_schema import JOINT_DEFAULT_POS, JOINT_NAMES

from astra.adapter import rotations as R
from astra.perception.galbot import GalbotCalibration
from astra.schema import check_runtime_rates, schema_from_dict
from astra.types import STATE_DIM

from conftest import REPO


def test_schema_resolves_state_layout(schema):
    assert list(schema.state_joint_groups["left_arm_q"]) == LEFT_ARM
    assert list(schema.state_joint_groups["right_arm_q"]) == RIGHT_ARM
    assert list(schema.state_joint_groups["gripper"]) == [65, 69]
    assert len(schema.joint_names) == 77 and schema.joint_index["left_arm_joint1"] == 50
    assert schema.eef_world_groups == {"left_eef_world": 0, "right_eef_world": 1}
    assert schema.eef_base_groups == {"left_eef_base": 0, "right_eef_base": 1}
    assert schema.state_slices["right_eef_base"] == slice(43, 52)
    assert sum(s.stop - s.start for s in schema.state_slices.values()) == STATE_DIM
    assert schema.cameras["head"].hw == (480, 640)


def test_rl_state_slices_match_schema(schema):
    """RL rollouts hand GR00T the same state groups as eval (checkpoint-25000 decodes against *_eef_base)."""
    from astra.rl.rlinf_env import state_slices

    assert state_slices() == dict(schema.state_slices)


def test_schema_rejects_bad_layouts(schema):
    raw = dict(schema.raw)
    bad = dict(raw, state={**raw["state"], "gripper": {"joints": ["left_gripper_joint"], "dim": 2}})
    with pytest.raises(ValueError, match="joints, dim"):
        schema_from_dict(bad)
    unknown = dict(raw, state={**raw["state"], "gripper": {"joints": ["left_gripper", "right_gripper"], "dim": 2}})
    with pytest.raises(ValueError, match="unknown joints"):
        schema_from_dict(unknown)
    swapped = dict(raw, state={k: raw["state"][k] for k in reversed(list(raw["state"]))})
    with pytest.raises(ValueError, match="in this order"):
        schema_from_dict(swapped)
    with pytest.raises(ValueError, match="action_quat_order"):
        schema_from_dict(dict(raw, action_quat_order="zyxw"))


def test_runtime_rate_check(schema):
    check_runtime_rates(schema, {"decimation": 4})
    with pytest.raises(ValueError, match="differs"):
        check_runtime_rates(schema, {"decimation": 2})
    with pytest.raises(ValueError, match="decimation"):
        check_runtime_rates(schema, {})


def _converter():
    spec = importlib.util.spec_from_file_location("convert_dataset", REPO / "scripts" / "convert_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rotations_match_the_dataset_converter(rng):
    cd = _converter()
    q = rng.normal(size=(300, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for order in ("xyzw", "wxyz"):
        M = R.quat_to_matrix(q, order)
        np.testing.assert_allclose(M, cd.quat_to_mat(q, order), atol=1e-12)
        q2 = R.matrix_to_quat(M, order)
        np.testing.assert_allclose(np.abs(np.sum(q2 * cd.mat_to_quat(M, order), axis=1)), 1.0, atol=1e-9)
        np.testing.assert_allclose(R.quat_to_matrix(q2, order), M, atol=1e-9)
    r6 = R.matrix_to_rot6d(M)
    np.testing.assert_allclose(r6, cd.mat_to_rot6d(M))
    noisy = r6 + rng.normal(scale=0.05, size=r6.shape)
    np.testing.assert_allclose(R.rot6d_to_matrix(noisy), cd.rot6d_to_mat(noisy), atol=1e-12)


def test_rot6d_gram_schmidt_gives_proper_rotations(rng):
    out = R.rot6d_to_matrix(rng.normal(size=(50, 6)))
    np.testing.assert_allclose(out @ np.swapaxes(out, 1, 2), np.tile(np.eye(3), (50, 1, 1)), atol=1e-9)
    np.testing.assert_allclose(np.linalg.det(out), 1.0, atol=1e-9)


def test_hemisphere_and_angles(rng):
    q = np.array([0.0, 0.0, 0.0, -1.0])
    np.testing.assert_allclose(R.make_hemisphere_consistent(q, None, "xyzw"), [0, 0, 0, 1])
    np.testing.assert_allclose(R.make_hemisphere_consistent(q, np.array([0, 0, 0.1, 0.99])), [0, 0, 0, 1])
    a = R.rotvec_to_matrix(np.array([0.0, 0.0, 0.3]))
    b = R.rotvec_to_matrix(np.array([0.0, 0.0, -0.2]))
    assert R.rotation_angle_between(a, b) == pytest.approx(0.5)
    limited, hit = R.limit_rotation_step(a, b, 0.1)
    assert hit and R.rotation_angle_between(a, limited) == pytest.approx(0.1)
    same, hit = R.limit_rotation_step(a, a, 0.1)
    assert not hit
    rv = rng.normal(size=(20, 3))
    rv *= (np.pi * 0.99 / np.maximum(np.linalg.norm(rv, axis=1, keepdims=True), np.pi)) * 3
    np.testing.assert_allclose(R.rotvec_to_matrix(R.matrix_to_rotvec(R.rotvec_to_matrix(rv))),
                               R.rotvec_to_matrix(rv), atol=1e-9)


# A recorded demo frame with the arms nearly still (one teleoperated batch-4 episode, step 3162):
# absolute joint angles and the arm poses commanded at that step (base frame, xyzw).
DEMO_JOINTS = {
    "leg_joint1": 0.928121, "leg_joint2": 2.499568, "leg_joint3": 1.560216, "leg_joint4": -0.000172,
    "leg_joint5": 0.000294,
    "left_arm_joint1": 0.983061, "left_arm_joint2": -1.56618, "left_arm_joint3": -0.995264,
    "left_arm_joint4": -2.329736, "left_arm_joint5": -0.13135, "left_arm_joint6": 0.691492,
    "left_arm_joint7": 0.516653,
    "right_arm_joint1": -0.391234, "right_arm_joint2": -0.278849, "right_arm_joint3": -0.555195,
    "right_arm_joint4": 2.117257, "right_arm_joint5": 1.377528, "right_arm_joint6": 0.171755,
    "right_arm_joint7": 0.526511,
}
DEMO_COMMAND = np.array([
    [0.253944, 0.32754, 1.274338, 0.061647, 0.99312, -0.017943, 0.097934],
    [0.256811, -0.437772, 1.274365, -0.049128, -0.983547, 0.150423, 0.087151],
])


def test_forward_kinematics_matches_a_recorded_command():
    """FK of arm_link7 lands on the DiffIK command of a still demo frame (same frame, same quaternion order)."""
    jp = np.asarray(JOINT_DEFAULT_POS, dtype=np.float64).copy()
    for name, value in DEMO_JOINTS.items():
        jp[JOINT_NAMES.index(name)] = value
    T = GalbotCalibration().arm_transforms(jp)
    for i in (0, 1):
        assert np.linalg.norm(T[i, :3, 3] - DEMO_COMMAND[i, :3]) < 0.01
        assert np.degrees(R.rotation_angle_between(T[i, :3, :3], R.quat_to_matrix(DEMO_COMMAND[i, 3:], "xyzw"))) < 4.0
