"""Locate the square packing-box rim from RGB."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


BOX_RIM_Z = .773
BOX_HALF_WIDTH = .175


def box_center(rgb, camera, prediction, yaw):
    """Find a compact square rim near the expected empty box."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 21, 58)
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    corners = BOX_HALF_WIDTH * np.array([[-1., -1.], [-1., 1.], [1., 1.], [1., -1.]])
    samples = corners[:, None, :] + (np.roll(corners, -1, axis=0) - corners)[:, None, :] * np.linspace(
        .12, .88, 21
    )[None, :, None]
    frame = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
    offsets = np.linspace(-.130, .130, 19)
    xy = np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    xy = prediction + xy @ frame.T
    points = xy[:, None, None, :] + samples[None] @ frame.T
    uv = camera.project(np.c_[points.reshape(-1, 2), np.full(points.size // 2, BOX_RIM_Z)])
    valid = np.isfinite(uv).all(axis=1)
    indices = np.rint(np.where(valid[:, None], uv, -1.)).astype(int)
    x, y = indices.T
    valid &= (x >= 2) & (x < camera.width - 2) & (y >= 2) & (y < camera.height - 2)
    support = np.zeros(len(uv))
    support[valid] = np.exp(-distance[y[valid], x[valid]] / 2.)
    perimeter = support.reshape(len(xy), 4, -1).mean(axis=-1)
    scores = .7 * perimeter.mean(axis=1) + .3 * perimeter.min(axis=1)
    scores -= .7 * np.linalg.norm(xy - prediction, axis=1)
    scores[perimeter.min(axis=1) < .20] = 0.
    best = int(np.argmax(scores))
    return xy[best] if scores[best] >= .42 else None
