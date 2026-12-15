"""Where the sponge and the packing box are, gathered from head images while the robot does other work."""

import numpy as np
from scipy.spatial.transform import Rotation

from astra.perception.bench_fit import NOMINAL_BOX, NOMINAL_TRAY, fit_bench, fit_box
from motion_curves import compose, invert
from stage4_wipe import TABLE_HEIGHT, find_table_sponge

NOMINAL_SPONGE = np.array([-.252, -.892])


def consensus(samples, radius):
    """Mean of the largest group of samples that agree, and the group's size."""
    if not samples:
        return None, 0
    samples = np.asarray(samples)
    near = np.linalg.norm(samples[:, None, :2] - samples[None, :, :2], axis=-1) <= radius
    group = samples[near[near.sum(axis=1).argmax()]]
    return group.mean(axis=0), len(group)


class BenchSurvey:
    """Positions are in the chamber frame. Every image is tied to the bench outline seen in the same image."""

    def __init__(self):
        self.boxes = []
        self.trays = []
        self.sponges = []

    def look(self, motion, *, lid_angle=0.):
        rgb, camera = motion.head()
        bench = fit_bench(rgb, camera, guess=motion.stance, spread=(.03, .03, .035), lid_angle=lid_angle)
        if bench is None or bench.score < .5 or np.linalg.norm(bench.stance[:2] - motion.stance[:2]) > .06:
            return
        stance = bench.stance
        for found, nominal in ((self.boxes, NOMINAL_BOX), (self.trays, NOMINAL_TRAY)):
            if len(found) < 20:
                box = fit_box(rgb, camera, stance, nominal)
                if box is not None and box.score >= .6 and box.samples >= 90:
                    found.append(box.stance[:2])
        prediction = compose(invert(stance), np.r_[NOMINAL_SPONGE, 0.])
        sponge = find_table_sponge(rgb, camera, prediction[:2], np.array([1., 0.]),
                                   surface_z=TABLE_HEIGHT, search_radius=.14)
        if sponge is not None:
            x, y, yaw = compose(stance, np.r_[sponge[0][:2], sponge[1]])
            self.sponges.append([x, y, np.cos(2 * yaw), np.sin(2 * yaw)])

    @property
    def complete(self):
        """Enough images that agree on both."""
        return min(consensus(self.boxes, .012)[1], consensus(self.sponges, .012)[1]) >= 12

    def box(self):
        """Center of the packing box, or None when the images do not agree on one."""
        center, count = consensus(self.boxes, .012)
        return center if count >= 3 else None

    def tray(self):
        """Center of the box that holds the new part, or None when the images do not agree on one."""
        center, count = consensus(self.trays, .012)
        return center if count >= 3 else None

    def sponge(self):
        """Center of the sponge on the table and the direction of its long side, or None."""
        mean, count = consensus(self.sponges, .012)
        return None if count < 2 else (mean[:2], .5 * float(np.arctan2(mean[3], mean[2])))


def table_position(survey):
    """Survey results for the report."""
    box, sponge = survey.box(), survey.sponge()
    return {"box": None if box is None else box.tolist(), "box_images": len(survey.boxes),
            "sponge": None if sponge is None else [*sponge[0].tolist(), sponge[1]], "sponge_images": len(survey.sponges)}
