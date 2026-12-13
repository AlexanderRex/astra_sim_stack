"""Locate the chamber rim in a calibrated RGB view."""

import cv2
import numpy as np

DISK_Z = .961
RIM_Z = 1.12


def open_chamber_anchor(rgb, camera, *, max_rim_slope=.35, max_lateral=.32):
    """Recover the chamber center and direction from a visible transverse rim."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detected = cv2.createLineSegmentDetector().detect(gray)[0]
    if detected is None:
        return None
    front_hits = []
    back_hits = []
    for line in detected.reshape(-1, 2, 2):
        if np.linalg.norm(line[1] - line[0]) < 120:
            continue
        ends = camera.pixels_on_plane(line, RIM_Z)[:, :2]
        if not np.isfinite(ends).all():
            continue
        delta = ends[1] - ends[0]
        length = np.linalg.norm(delta)
        midpoint = ends.mean(axis=0)
        front = .21 < midpoint[0] < .55
        back = .82 < midpoint[0] < 1.30
        if not .51 < length < .76 or not (front or back) or abs(midpoint[1]) > max_lateral:
            continue
        if abs(delta[0]) > max_rim_slope * abs(delta[1]):
            continue
        tangent = np.sign(delta[1]) * delta / length
        forward = np.array([tangent[1], -tangent[0]])
        center = midpoint + (.36 if front else -.36) * forward
        score = -abs(length - .70)
        yaw = float(np.arctan2(forward[1], forward[0]))
        (front_hits if front else back_hits).append((score, np.r_[center, DISK_Z], yaw))
    if front_hits:
        return max(front_hits, key=lambda hit: hit[0])[1:]
    if not back_hits:
        return None
    confidence, center, yaw = max(back_hits, key=lambda hit: hit[0])
    # Near-vertical lid poses show two parallel hinge edges. The lower
    # edge belongs to the cavity rim; projecting the upper edge on this
    # plane moves the target several centimetres past the true rim.
    lower = [hit for hit in back_hits if confidence - hit[0] <= .080
             and abs(center[0] - hit[1][0]) <= .12 and abs(center[1] - hit[1][1]) <= .075
             and abs(yaw - hit[2]) <= .10]
    return min(lower, key=lambda hit: hit[1][0])[1:]
