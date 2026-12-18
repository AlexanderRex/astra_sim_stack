import numpy as np

from grpc_runner import valid_actions


def _row(left=(0.3, 0.3, 1.0), right=(0.3, -0.3, 1.0), base=(0.0, 0.0, 0.0)):
    q = [0.0, 0.0, 0.0, 1.0]
    return np.array([*left, *q, *right, *q, -1.0, -1.0, *base], dtype=np.float32)


def test_valid_rows_pass_unchanged():
    rows = np.stack([_row(base=(0.5, -1.2, 1.3))])
    assert np.array_equal(valid_actions(rows, None), rows)


def test_runaway_arm_keeps_its_last_accepted_target():
    last = np.stack([_row()])
    rows = np.stack([_row(right=(12.0, -0.3, 1.0))])
    out = valid_actions(rows, last)
    assert np.array_equal(out[0, 7:14], last[0, 7:14])
    assert np.array_equal(out[0, 0:7], rows[0, 0:7])


def test_non_finite_values_and_zero_rotation_without_history():
    row = _row()
    row[0] = np.nan
    row[10:14] = 0.0
    row[17] = np.inf
    out = valid_actions(np.stack([row]), None)
    assert np.isfinite(out).all()
    assert np.linalg.norm(out[0, 3:7]) >= 1e-6 and np.linalg.norm(out[0, 10:14]) >= 1e-6
    assert np.abs(out[0, (0, 1, 2, 7, 8, 9)]).max() <= 9.9


def test_base_velocity_is_clipped():
    out = valid_actions(np.stack([_row(base=(30.0, -30.0, 0.5))]), None)
    assert np.allclose(out[0, 16:], [9.9, -9.9, 0.5])
