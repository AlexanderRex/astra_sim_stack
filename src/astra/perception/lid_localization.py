"""Locate the lid roof and front panel from a calibrated RGB view."""

import cv2
import numpy as np

from .localization import _inside_image, _line_support, _mask_at, _roof_material_support


def closed_lid_anchor(rgb, camera, *, require_panel=True):
    """Fit the closed roof without requiring the whole tabletop in view."""
    roof_z = 1.127
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return None
    edge_distance = cv2.distanceTransform((cv2.Canny(gray, 20, 62) == 0).astype(np.uint8),
                                          cv2.DIST_L2, 3)
    neutral = np.ptp(rgb, axis=2) < 27
    # Scene lighting can render the same lid dark or clipped white.
    material = neutral & (gray >= 35)
    midtone = material & (gray > 140) & (gray < 240)
    panel = neutral & (gray > 10) & (gray < 130)
    width, height = np.meshgrid(np.linspace(-.239, .239, 7), np.linspace(.845, 1.040, 6))
    best = None
    for line in lines.reshape(-1, 2, 2):
        if np.linalg.norm(line[1] - line[0]) < 120:
            continue
        ends = camera.pixels_on_plane(line, roof_z)[:, :2]
        if not np.isfinite(ends).all():
            continue
        offset = ends[1] - ends[0]
        length = np.linalg.norm(offset)
        front_edge = ends.mean(axis=0)
        if not .48 < length < .80 or abs(offset[0]) > .52 * abs(offset[1]):
            continue
        if not .19 < front_edge[0] < 1.30 or abs(front_edge[1]) > .72:
            continue
        lateral = np.sign(offset[1]) * offset / length
        forward = np.array([lateral[1], -lateral[0]])
        for shift in (-.05, 0., .05):
            front = front_edge + shift * lateral
            back = front + .70 * forward
            corners = np.asarray([front - .35 * lateral, front + .35 * lateral,
                                  back + .35 * lateral, back - .35 * lateral])
            uv = camera.project(np.c_[corners, np.full(4, roof_z)])
            if not np.isfinite(uv).all() or _roof_material_support(material, uv) < .78:
                continue
            sample = front + width.ravel()[:, None] * lateral
            panel_score = float(_mask_at(panel, camera.project(np.c_[sample, height.ravel()]), camera).mean())
            if require_panel and panel_score < .49:
                continue
            roof_edges = _line_support(edge_distance, uv)
            if _roof_material_support(midtone, uv) < .78:
                # A cropped near-white tabletop can look like the lid. Require
                # the whole outline when relying on the wider exposure range.
                if not _inside_image(uv, camera, border=2).all() or roof_edges < .48:
                    continue
            score = roof_edges - .15 * abs(length - .70) + .18 * panel_score
            if best is None or score > best[0]:
                yaw = float(np.arctan2(forward[1], forward[0]))
                best = score, front + .339 * forward, yaw
    return None if best is None or best[0] < .40 else best[1:]
