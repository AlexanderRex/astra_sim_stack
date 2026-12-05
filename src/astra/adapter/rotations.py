"""Rotation conversions with one fixed convention for the whole stack.

Purpose
-------
The models predict rotations as rot6d, the sim's DiffIK command takes a quaternion, and FK produces
rotation matrices. Mixing conventions silently (row vs column rot6d, xyzw vs wxyz, q vs -q) is a
common source of large orientation errors, so all conversions go through here. Quaternions,
rotation vectors and angles are scipy's (``scipy.spatial.transform.Rotation``); rot6d is GR00T's.

Conventions
-----------
- rot6d = first two **rows** of the 3×3 rotation matrix, flattened ``[r00 r01 r02 r10 r11 r12]``.
  This matches GR00T N1.7 (``gr00t/data/state_action/pose.py`` ``_matrix_to_rot6d``); the dataset
  builder must use the same function.
- Quaternion order is a parameter ("xyzw" or "wxyz") taken from ``schema.action_quat_order``.
- Quaternions sent to the sim are unit length and hemisphere-consistent: sign chosen so the dot
  product with the previous command is ≥ 0 (no 360° flips between ticks).

Inputs / outputs: numpy arrays; leading batch dimensions are allowed on every function.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

_EPS = 1e-12


def _check_order(order: str) -> None:
    if order not in ("xyzw", "wxyz"):
        raise ValueError(f"quaternion order must be 'xyzw' or 'wxyz', got {order!r}")


def _rotations(values: np.ndarray, trailing: tuple[int, ...], make) -> tuple[Rotation, tuple[int, ...]]:
    """Flatten leading batch dimensions for scipy; returns (Rotation, batch shape)."""
    arr = np.asarray(values, dtype=np.float64)
    batch = arr.shape[: arr.ndim - len(trailing)]
    return make(arr.reshape(-1, *trailing)), batch


def matrix_to_rot6d(rotmat: np.ndarray) -> np.ndarray:
    """Rotation matrix → rot6d.

    Args:
        rotmat: (..., 3, 3) rotation matrices.

    Returns:
        (..., 6) first two rows flattened.
    """
    rotmat = np.asarray(rotmat)
    return rotmat[..., :2, :].reshape(*rotmat.shape[:-2], 6)


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """rot6d → rotation matrix via Gram-Schmidt.

    Functionality:
        Take the two 3-vectors, normalise the first, remove its component from the second and
        normalise, third row = cross product. Robust to the non-orthonormal rot6d a network outputs.

    Args:
        rot6d: (..., 6).

    Returns:
        (..., 3, 3) proper rotation matrices.
    """
    r6 = np.asarray(rot6d, dtype=np.float64)
    a = r6[..., 0:3]
    b = r6[..., 3:6]
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), _EPS)
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), _EPS)
    c = np.cross(a, b)
    return np.stack([a, b, c], axis=-2)


def matrix_to_quat(rotmat: np.ndarray, order: str = "xyzw") -> np.ndarray:
    """Rotation matrix (..., 3, 3) → unit quaternion (..., 4) in the requested component order.

    The sign is not canonicalised; see ``make_hemisphere_consistent``.
    """
    _check_order(order)
    rot, batch = _rotations(rotmat, (3, 3), Rotation.from_matrix)
    return rot.as_quat(scalar_first=order == "wxyz").reshape(*batch, 4)


def quat_to_matrix(quat: np.ndarray, order: str = "xyzw") -> np.ndarray:
    """Quaternion (..., 4) in the given order → rotation matrix (..., 3, 3); normalised, ~0 → identity."""
    _check_order(order)
    q = np.asarray(quat, dtype=np.float64)
    zero = np.linalg.norm(q, axis=-1) < _EPS
    if zero.any():
        q = q.copy()
        q[zero] = [0.0, 0.0, 0.0, 1.0] if order == "xyzw" else [1.0, 0.0, 0.0, 0.0]
    rot, batch = _rotations(q, (4,), lambda v: Rotation.from_quat(v, scalar_first=order == "wxyz"))
    return rot.as_matrix().reshape(*batch, 3, 3)


def make_hemisphere_consistent(quat: np.ndarray, reference: np.ndarray | None, order: str = "xyzw") -> np.ndarray:
    """Flip quaternion sign so it lies in the same hemisphere as ``reference``.

    Functionality:
        If ``dot(quat, reference) < 0`` return ``-quat``. With ``reference=None`` use the
        convention "scalar part ≥ 0". Used by the action codec on every tick (reference = the
        previous command) and by the dataset builder (reference = previous frame).

    Args:
        quat: (..., 4).
        reference: (..., 4) or None.
        order: component order, needed only to find the scalar part when ``reference`` is None.

    Returns:
        (..., 4) sign-adjusted quaternion.
    """
    q = np.asarray(quat, dtype=np.float64)
    if reference is None:
        _check_order(order)
        scalar = q[..., 3] if order == "xyzw" else q[..., 0]
        sign = np.where(scalar < 0, -1.0, 1.0)
    else:
        dot = np.sum(q * np.asarray(reference, dtype=np.float64), axis=-1)
        sign = np.where(dot < 0, -1.0, 1.0)
    return q * sign[..., None]


def rotation_angle_between(rot_a: np.ndarray, rot_b: np.ndarray) -> np.ndarray:
    """Geodesic angle in [0, π] between rotation matrices (..., 3, 3); safety filter step limit and tests."""
    rel = np.swapaxes(np.asarray(rot_a, dtype=np.float64), -1, -2) @ np.asarray(rot_b, dtype=np.float64)
    rot, batch = _rotations(rel, (3, 3), Rotation.from_matrix)
    return rot.magnitude().reshape(batch)


def matrix_to_rotvec(rotmat: np.ndarray) -> np.ndarray:
    """Rotation matrix (..., 3, 3) → rotation vector (..., 3), axis × angle with angle in [0, π]."""
    rot, batch = _rotations(rotmat, (3, 3), Rotation.from_matrix)
    return rot.as_rotvec().reshape(*batch, 3)


def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Rotation vector (..., 3) → rotation matrix (..., 3, 3)."""
    rot, batch = _rotations(rotvec, (3,), Rotation.from_rotvec)
    return rot.as_matrix().reshape(*batch, 3, 3)


def limit_rotation_step(rot_from: np.ndarray, rot_to: np.ndarray, max_angle: float) -> tuple[np.ndarray, bool]:
    """Rotate from ``rot_from`` toward ``rot_to`` (3, 3) by at most ``max_angle`` radians (geodesic).

    Returns:
        (rotation (3, 3), limited) where ``limited`` is True if the target was not reached.
    """
    start = Rotation.from_matrix(np.asarray(rot_from, dtype=np.float64))
    rv = (start.inv() * Rotation.from_matrix(np.asarray(rot_to, dtype=np.float64))).as_rotvec()
    angle = float(np.linalg.norm(rv))
    if angle <= max_angle:
        return np.asarray(rot_to, dtype=np.float64), False
    return (start * Rotation.from_rotvec(rv * (max_angle / angle))).as_matrix(), True


def pose_to_xyz_rot6d(pos: np.ndarray, quat: np.ndarray, order: str = "xyzw") -> np.ndarray:
    """Position (..., 3) + quaternion (..., 4) → (..., 9) xyz + rot6d (the state and action layout)."""
    return np.concatenate([np.asarray(pos, dtype=np.float64), matrix_to_rot6d(quat_to_matrix(quat, order))], axis=-1)
