"""Fit circular outlines in calibrated RGB views."""

import cv2
import numpy as np

OUTLINE_ANGLES = np.linspace(0., 2 * np.pi, 96, endpoint=False)
OUTLINE_RING = np.c_[np.cos(OUTLINE_ANGLES), np.sin(OUTLINE_ANGLES)]


def fit_circle(rgb, camera, center, offsets, radii, height, weight, minimum_score):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 13, 42)
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    centers = center + np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    best = None
    for radius in radii:
        points = centers[:, None, :] + radius * OUTLINE_RING
        pixels = camera.project(np.c_[points.reshape(-1, 2), np.full(points.size // 2, height)])
        valid = np.isfinite(pixels).all(axis=1)
        x, y = np.rint(np.where(valid[:, None], pixels, -1.)).astype(int).T
        valid &= (x >= 1) & (x < camera.width - 1) & (y >= 1) & (y < camera.height - 1)
        d = np.full(len(pixels), 12.)
        d[valid] = distance[y[valid], x[valid]]
        support = np.exp(-d.reshape(len(centers), -1) / 2.)
        perimeter = support.reshape(len(centers), 4, -1).mean(axis=2)
        score = support.mean(axis=1) - weight * np.linalg.norm(centers - center, axis=1)
        score[perimeter.min(axis=1) < .23] = 0.
        index = int(np.argmax(score))
        if best is None or score[index] > best[0]:
            best = score[index], centers[index]
    return None if best[0] < minimum_score else best[1]
