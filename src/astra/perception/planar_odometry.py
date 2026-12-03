"""Estimate planar base motion from ground features in consecutive head RGB frames."""

import cv2
import numpy as np

from .localization import _table_masks


class PlanarOdometry:
    def __init__(self, ground_z=-.032):
        self.ground_z = ground_z
        self.previous = None

    def update(self, rgb, camera):
        """Return the homogeneous transform from the current base into the previous base."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if self.previous is None:
            self.previous = gray, camera, self._features(rgb, gray)
            return np.eye(3)
        previous_gray, previous_camera, pixels = self.previous
        self.previous = gray, camera, self._features(rgb, gray)
        if pixels is None or len(pixels) < 12:
            return None
        lk = {"winSize": (31, 31), "maxLevel": 3}
        current, valid, _ = cv2.calcOpticalFlowPyrLK(previous_gray, gray, pixels, None, **lk)
        if current is None:
            return None
        back, reverse_valid, _ = cv2.calcOpticalFlowPyrLK(gray, previous_gray, current, None, **lk)
        if back is None:
            return None
        match = (valid[:, 0].astype(bool) & reverse_valid[:, 0].astype(bool)
                 & (np.linalg.norm(back[:, 0] - pixels[:, 0], axis=1) < 1.))
        before = previous_camera.pixels_on_plane(pixels[match], self.ground_z)[:, :2]
        after = camera.pixels_on_plane(current[match], self.ground_z)[:, :2]
        finite = (np.isfinite(before).all(axis=1) & np.isfinite(after).all(axis=1)
                  & (np.linalg.norm(before, axis=1) < 4.) & (np.linalg.norm(after, axis=1) < 4.))
        if finite.sum() < 12:
            return None
        affine, inlier_mask = cv2.estimateAffinePartial2D(after[finite], before[finite],
                                                        ransacReprojThreshold=.020)
        if affine is None or inlier_mask.mean() < .55:
            return None
        scale = np.linalg.norm(affine[:, 0])
        if not .96 <= scale <= 1.04 or np.linalg.norm(affine[:, 2]) > .15:
            return None
        rotation = affine[:, :2] / scale
        translation = np.median((before[finite] - after[finite] @ rotation.T)[inlier_mask[:, 0] == 1], axis=0)
        return np.r_[np.c_[rotation, translation], [[0., 0., 1.]]]

    @staticmethod
    def _features(rgb, gray):
        _, floor = _table_masks(rgb)
        mask = cv2.morphologyEx(floor.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
        return cv2.goodFeaturesToTrack(gray, 120, .012, 8., mask=mask)
