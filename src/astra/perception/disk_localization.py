"""Locate the disk and resolve its chamber heading in RGB."""

import cv2
import numpy as np

from .chamber_localization import DISK_Z, RIM_Z

PIXEL_M = .0025
GRID_X = .21 + np.arange(514) * PIXEL_M
GRID_Y = .65 - np.arange(521) * PIXEL_M
ANGLES = np.linspace(0., 2 * np.pi, 72, endpoint=False)
RING = np.c_[np.cos(ANGLES), np.sin(ANGLES)]


def find_disk(gray, camera, *, near=None):
    """Find the known 30 cm disk in a top-down projection of the RGB frame."""
    xx, yy = np.meshgrid(GRID_X, GRID_Y)
    plane = np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, DISK_Z)]
    pixels = camera.project(plane).reshape(*xx.shape, 2).astype(np.float32)
    bird = cv2.remap(gray, pixels, None, cv2.INTER_LINEAR)
    smooth = cv2.GaussianBlur(bird, (5, 5), 1.4)
    high, votes = (70, 16) if near is None else (60, 13)
    circles = cv2.HoughCircles(smooth, cv2.HOUGH_GRADIENT, 1, 30, param1=high, param2=votes,
                               minRadius=54, maxRadius=66)
    if circles is None:
        return None

    best = None
    for u, v, radius in circles[0]:
        center = np.array([GRID_X[0] + u * PIXEL_M, GRID_Y[0] - v * PIXEL_M, DISK_Z])
        distance = 0. if near is None else float(np.linalg.norm(center[:2] - near))
        if distance > .09:
            continue
        inside = np.rint([u, v] + (radius - 4) * RING).astype(int)
        outside = np.rint([u, v] + (radius + 4) * RING).astype(int)
        if (np.any(outside < 0) or np.any(outside[:, 0] >= bird.shape[1])
                or np.any(outside[:, 1] >= bird.shape[0])):
            continue
        inner = bird[inside[:, 1], inside[:, 0]].astype(float)
        outer = bird[outside[:, 1], outside[:, 0]].astype(float)
        change = inner - outer
        support = float(np.mean(change > 12.))
        if near is None:
            if support < .46 or np.median(inner) < 120.:
                continue
        else:
            # The seated disk can appear brighter or darker as the camera
            # moves. With the rim as a prior, either edge polarity is valid.
            support = max(support, float(np.mean(change < -12.)))
            if support < .33 or np.mean(np.abs(change) > 12.) < .49:
                continue
            support -= distance + .012 * abs(radius - 60.)
        if best is None or support > best[0]:
            best = support, center
    return None if best is None else best[1]


def find_front_yaw(gray, camera, center):
    """Resolve chamber heading from the long rim segment in front of the disk."""
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return None
    best = None
    for line in lines.reshape(-1, 2, 2):
        if np.linalg.norm(line[1] - line[0]) < 75:
            continue
        ends = camera.pixels_on_plane(line, RIM_Z)[:, :2]
        if not np.isfinite(ends).all():
            continue
        delta = ends[1] - ends[0]
        length = np.linalg.norm(delta)
        if not .19 < length < .80 or abs(delta[0]) > .60 * abs(delta[1]):
            continue
        tangent = np.sign(delta[1]) * delta / length
        forward = np.array([tangent[1], -tangent[0]])
        separation = center[:2] - ends.mean(axis=0)
        if not .25 < separation @ forward < .46 or abs(separation @ tangent) > .5 * length + .08:
            continue
        if best is None or length > best[0]:
            best = length, float(np.arctan2(forward[1], forward[0]))
    return None if best is None else best[1]
