import cv2
import numpy as np
from astra.perception.galbot import JOINT_DEFAULT_POS

from astra.perception.galbot import GalbotCalibration
from astra.perception.planar_odometry import PlanarOdometry


def test_recovers_current_to_previous_base_transform():
    camera = GalbotCalibration().cameras(JOINT_DEFAULT_POS)["head"]
    rng = np.random.default_rng(5)
    landmarks = rng.uniform([.25, -1.8], [3.4, 1.8], (180, 2))
    angle = .035
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    translation = np.array([.035, -.023])

    def image(points):
        rgb = np.full((camera.height, camera.width, 3), [53, 75, 105], dtype=np.uint8)
        offset = np.array([[-.016, -.016], [-.016, .016], [.016, .016], [.016, -.016]])
        corners = (points[:, None] + offset).reshape(-1, 2)
        uv = camera.project(np.c_[corners, np.full(len(corners), -.032)]).reshape(-1, 4, 2)
        for poly in uv[np.isfinite(uv).all(axis=(1, 2))]:
            cv2.fillConvexPoly(rgb, np.rint(poly).astype(np.int32), (225, 217, 203), cv2.LINE_AA)
        return rgb

    odometry = PlanarOdometry()
    np.testing.assert_allclose(odometry.update(image(landmarks), camera), np.eye(3))
    transform = odometry.update(image((landmarks - translation) @ rotation), camera)
    assert transform is not None
    np.testing.assert_allclose(transform[:2, :2], rotation, atol=.005)
    np.testing.assert_allclose(transform[:2, 2], translation, atol=.008)
