"""Locate workcell landmarks using calibrated scene dimensions."""

import numpy as np

from .chamber_localization import DISK_Z
from .circle_localization import fit_circle

# Scene/scene04_1.usd in the task assets. /World/Table291 has a tabletop
# at world z=.750 m; .718 m is the calibrated plane in the robot base frame.
TABLE_HEIGHT = .718
# /World/Chamber001_01 is centered at world (-.522, -.258) m relative to
# the tabletop center, expressed here in the front-facing workcell frame.
TABLE_TO_CHAMBER = np.array([-.258, .522])


def front_heading(table_yaw):
    """Convert a front-side table view to an inward heading."""
    return (table_yaw + np.pi) % np.pi - np.pi / 2


def find_support(rgb, camera, prediction):
    """Measure the circular support inside the rim before the held part occludes it."""
    return fit_circle(rgb, camera, prediction, np.linspace(-.12, .12, 37),
                      (.106, .110, .114, .118), DISK_Z, .7, .54)
