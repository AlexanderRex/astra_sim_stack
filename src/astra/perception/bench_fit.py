"""Chamber and packing-box pose from one head image and the known outline of the workbench.

The workbench is described by a few straight edges of the table, the chamber and its lid in the
chamber frame: origin on the chamber axis, x away from the robot, y to the robot's left, z in base
height. The outline is projected with the calibrated camera and moved until it lies on image edges.
"""

from dataclasses import dataclass

import cv2
import numpy as np

TABLE_TOP_Z = .718
TABLE_EDGE_Z = .687      # lower edge of the tabletop slab
HINGE_X, HINGE_Z = .359, 1.090
LID_TOP_Z = 1.137
DISK_Z = .961            # height the stage scripts use for chamber centers
NOMINAL_STANCE = np.array([-.602, -.922, 0.])   # where an episode starts, up to some jitter
NOMINAL_BOX = np.array([-.174, -1.220])         # center of the packing box, up to some jitter
NOMINAL_TRAY = np.array([-.184, -.532])         # center of the box with the new part


def _segments(*rows):
    return np.asarray(rows, dtype=float).reshape(-1, 2, 3)


TABLE = _segments(
    [[-.352, -.36, TABLE_EDGE_Z], [-.352, -1.36, TABLE_EDGE_Z]],
    [[-.29, -1.4215, TABLE_TOP_Z], [.79, -1.4215, TABLE_TOP_Z]],
    [[.8475, -.36, TABLE_TOP_Z], [.8475, -1.36, TABLE_TOP_Z]],
)
BODY = _segments(
    [[-.355, -.350, .775], [-.355, -.350, 1.115]],
    [[.349, -.350, .775], [.349, -.350, 1.115]],
    [[-.355, .350, .775], [-.355, .350, 1.115]],
)
LID = _segments(
    [[-.349, .345, LID_TOP_Z], [-.349, -.345, LID_TOP_Z]],
    [[-.345, -.350, LID_TOP_Z], [.345, -.350, LID_TOP_Z]],
    [[.350, .345, LID_TOP_Z], [.350, -.345, LID_TOP_Z]],
    [[-.345, .350, LID_TOP_Z], [.345, .350, LID_TOP_Z]],
)
LID_FRONT = _segments([[-.355, .345, 1.118], [-.355, -.345, 1.118]])
RIM = _segments(
    [[-.365, .345, 1.119], [-.365, -.345, 1.119]],
    [[-.345, -.350, 1.119], [.345, -.350, 1.119]],
    [[-.345, .350, 1.119], [.345, .350, 1.119]],
    [[-.326, .324, 1.120], [-.326, -.324, 1.120]],
    [[-.326, -.324, 1.120], [.323, -.324, 1.120]],
    [[.323, .324, 1.120], [.323, -.324, 1.120]],
    [[-.326, .324, 1.120], [.323, .324, 1.120]],
)


def _square(half, z, corner=.035):
    a, b = half, half - corner
    return _segments([[a, -b, z], [a, b, z]], [[-a, -b, z], [-a, b, z]],
                     [[-b, a, z], [b, a, z]], [[-b, -a, z], [b, -a, z]])


BOX = np.concatenate([_square(.163, .773), _square(.175, .747)])    # rim and flange of the packing box


def bench_outline(lid_angle=0.):
    """Edges of the bench for a lid opening angle in radians; None leaves the lid and rim out."""
    if lid_angle is None:
        return np.concatenate([TABLE, BODY])
    if lid_angle <= 1e-3:
        return np.concatenate([TABLE, BODY, LID, LID_FRONT])
    c, s = np.cos(lid_angle), np.sin(lid_angle)
    lid = LID.copy()
    x, z = lid[..., 0] - HINGE_X, lid[..., 2] - HINGE_Z
    lid[..., 0] = HINGE_X + c * x + s * z
    lid[..., 2] = HINGE_Z - s * x + c * z
    return np.concatenate([TABLE, BODY, RIM, lid])


@dataclass(frozen=True)
class BenchFit:
    stance: np.ndarray       # robot pose (x, y, yaw) in the chamber frame
    score: float             # share of the visible outline that lies on an image edge
    rms_px: float
    samples: int

    @property
    def view(self):
        """Chamber center and heading in the base frame."""
        c, s = np.cos(self.stance[2]), np.sin(self.stance[2])
        x, y = self.stance[:2]
        return np.array([-c * x - s * y, s * x - c * y, DISK_Z]), -float(self.stance[2])


class _Edges:
    """Image gradients, and the distance to the nearest edge for a set of edge directions."""

    BINS = 8

    def __init__(self, rgb, contrast=1.):
        self.contrast = contrast
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        smooth = cv2.GaussianBlur(gray, (0, 0), 1.).astype(np.float32)
        self.gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) / 8.
        self.gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) / 8.
        self.shape = gray.shape
        edge = (np.hypot(self.gx, self.gy) > 2.2 * contrast) & (cv2.Canny(gray, 18 * contrast, 50 * contrast) > 0)
        angle = np.arctan2(self.gy, self.gx) % np.pi
        fields = []
        for index in range(self.BINS):
            center = (index + .5) * np.pi / self.BINS
            near = np.abs((angle - center + np.pi / 2) % np.pi - np.pi / 2) < np.pi / self.BINS
            chosen = (edge & near).astype(np.uint8)
            fields.append(cv2.distanceTransform(1 - chosen, cv2.DIST_L2, 3) if chosen.any()
                          else np.full(self.shape, 99., np.float32))
        self.fields = np.stack(fields)

    def distance(self, pixels, normals):
        turn = (np.arctan2(normals[..., 1], normals[..., 0]) % np.pi) / np.pi
        x = np.rint(pixels[..., 0]).astype(int).clip(0, self.shape[1] - 1)
        y = np.rint(pixels[..., 1]).astype(int).clip(0, self.shape[0] - 1)
        return self.fields[(turn * self.BINS).astype(int) % self.BINS, y, x]


def _samples(outline, spacing=.02):
    points, tangents = [], []
    for a, b in outline:
        length = np.linalg.norm(b - a)
        count = max(int(round(length / spacing)), 2)
        points.append(a + (np.arange(count)[:, None] + .5) / count * (b - a))
        tangents.append(np.repeat((b - a)[None] / length, count, axis=0))
    return np.concatenate(points), np.concatenate(tangents)


def _project(points, stance, camera):
    c, s = np.cos(stance[2]), np.sin(stance[2])
    delta = points[..., :2] - stance[:2]
    base = np.stack([c * delta[..., 0] + s * delta[..., 1], -s * delta[..., 0] + c * delta[..., 1], points[..., 2]], -1)
    optical = (base - camera.base_from_optical[:3, 3]) @ camera.base_from_optical[:3, :3]
    depth = np.where(optical[..., 2] > .08, optical[..., 2], np.nan)
    # The principal point is given from the image corner; pixel (0, 0) has its center half a pixel in.
    return np.stack([camera.intrinsic[0, 0] * optical[..., 0] / depth + camera.intrinsic[0, 2] - .5,
                     camera.intrinsic[1, 1] * optical[..., 1] / depth + camera.intrinsic[1, 2] - .5], axis=-1)


def _visible(points, tangents, stance, camera, shape):
    """Pixels and edge normals of the outline, and which of them are inside the image."""
    pixels = _project(points, stance, camera)
    along = _project(points + .01 * tangents, stance, camera) - pixels
    length = np.linalg.norm(along, axis=-1, keepdims=True)
    along = along / np.where(length > 1e-9, length, np.nan)
    normals = np.stack([-along[..., 1], along[..., 0]], axis=-1)
    with np.errstate(invalid="ignore"):
        inside = (np.isfinite(normals).all(axis=-1) & (pixels[..., 0] >= 4) & (pixels[..., 0] < shape[1] - 4)
                  & (pixels[..., 1] >= 4) & (pixels[..., 1] < shape[0] - 4))
    return pixels, normals, inside


def _coarse(edges, points, tangents, camera, center, spread, step=(.03, .03, np.deg2rad(2.))):
    scores = []
    grid = [np.arange(-s, s + 1e-9, d) for s, d in zip(spread, step)]
    for turn in grid[2]:
        for x in grid[0]:
            for y in grid[1]:
                stance = center + [x, y, turn]
                pixels, normals, inside = _visible(points, tangents, stance, camera, edges.shape)
                if inside.sum() >= 40:
                    distance = edges.distance(pixels[inside], normals[inside])
                    scores.append((float(np.mean(np.exp(-distance / 4.))), stance))
    return sorted(scores, key=lambda item: -item[0])


def _refine(edges, points, tangents, camera, stance, windows, free=3):
    """Move the first ``free`` coordinates of the stance until the outline lies on image edges."""
    stance = np.asarray(stance, dtype=float).copy()
    summary = None
    for window in windows:
        pixels, normals, inside = _visible(points, tangents, stance, camera, edges.shape)
        index = np.flatnonzero(inside)
        if len(index) < 30:
            return None
        p, n = pixels[index], normals[index]
        offsets = np.arange(-window, window + .01, .5)
        line = (p[:, None] + offsets[None, :, None] * n[:, None]).astype(np.float32)
        slope = (cv2.remap(edges.gx, line[..., 0], line[..., 1], cv2.INTER_LINEAR) * n[:, :1]
                 + cv2.remap(edges.gy, line[..., 0], line[..., 1], cv2.INTER_LINEAR) * n[:, 1:])
        strength = np.abs(slope.astype(float))
        peak = np.zeros_like(strength, dtype=bool)
        peak[:, 1:-1] = ((strength[:, 1:-1] >= strength[:, :-2]) & (strength[:, 1:-1] > strength[:, 2:])
                         & (strength[:, 1:-1] > 2. * edges.contrast))
        # Prefer strong edges close to the prediction.
        value = np.where(peak, np.minimum(strength, 14. * edges.contrast) * np.exp(-np.abs(offsets) / (.7 * window)), 0.)
        best = value.argmax(axis=1)
        row = np.flatnonzero(value[np.arange(len(best)), best] > 0)
        if len(row) < 25:
            return None
        left, middle, right = (strength[row, best[row] + d] for d in (-1, 0, 1))
        curvature = left - 2 * middle + right
        shift = np.where(np.abs(curvature) > 1e-9, .5 * (left - right) / curvature, 0.).clip(-1, 1) * .5
        residual = offsets[best[row]] + shift
        jacobian = np.empty((len(row), free))
        for axis in range(free):
            moved = stance.copy()
            moved[axis] += 1e-4
            jacobian[:, axis] = ((_project(points[index[row]], moved, camera) - p[row]) * n[row]).sum(axis=1) / 1e-4
        scale = max(1.4826 * np.median(np.abs(residual - np.median(residual))), .35)
        step = np.zeros(free)
        for _ in range(6):
            weight = 1. / (1. + ((residual - jacobian @ step) / (1.5 * scale)) ** 2) ** 2
            step = np.linalg.solve(jacobian.T @ (weight[:, None] * jacobian) + 1e-3 * np.eye(free),
                                   jacobian.T @ (weight * residual))
        stance[:free] += np.clip(step, -.12, .12)
        error = residual - jacobian @ step
        good = np.abs(error) < 1.5
        summary = (float(good.sum() / len(index)), float(np.sqrt(np.mean(error[good] ** 2))) if good.any() else 9.,
                   int(good.sum()))
    return BenchFit(stance, *summary)


def fit_bench(rgb, camera, *, guess=None, spread=None, lid_angle=0.):
    """Robot stance that puts the bench outline on the image edges, or None.

    Without a ``guess`` of the stance the region where an episode starts is searched.
    """
    edges = _Edges(rgb)
    points, tangents = _samples(bench_outline(lid_angle))
    if guess is None:
        center, spread = NOMINAL_STANCE, (.18, .18, np.deg2rad(12.)) if spread is None else spread
    else:
        center = np.asarray(guess, dtype=float)
    if spread is None:
        starts, windows = [center], (6., 4., 3., 3., 3.)
    else:
        starts = [stance for _, stance in _coarse(edges, points[::3], tangents[::3], camera, center, spread)[:12]]
        windows = (12., 8., 5., 4., 3., 3., 3.)
    fits = [_refine(edges, points, tangents, camera, start, windows) for start in starts]
    return max((fit for fit in fits if fit is not None), key=lambda fit: fit.score - .05 * fit.rms_px, default=None)


def fit_bench_position(rgb, camera, stance, *, lid_angle=0.):
    """Like ``fit_bench`` from ``stance``, but with the heading held at that of ``stance``: only x and y move."""
    points, tangents = _samples(bench_outline(lid_angle))
    return _refine(_Edges(rgb), points, tangents, camera, stance, (6., 4., 3., 3., 3.), free=2)


def fit_box(rgb, camera, stance, prediction=NOMINAL_BOX, spread=.07):
    """Center of the packing box in the chamber frame, from an image taken at a known stance, or None."""
    edges = _Edges(rgb, contrast=.35)
    points, tangents = _samples(BOX, .01)
    center = np.asarray(stance, dtype=float) - np.r_[prediction, 0.]
    starts = _coarse(edges, points[::2], tangents[::2], camera, center, (spread, spread, 0.), (.01, .01, 1.))[:8]
    fits = [_refine(edges, points, tangents, camera, start, (6., 4., 3., 3., 3.), free=2) for _, start in starts]
    best = max((fit for fit in fits if fit is not None), key=lambda fit: fit.score - .05 * fit.rms_px, default=None)
    return None if best is None else BenchFit(np.asarray(stance) - best.stance, best.score, best.rms_px, best.samples)
