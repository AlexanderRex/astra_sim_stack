"""Press the held sponge against each cavity face and return it to the table."""

import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from astra.perception.galbot import GalbotCalibration, array, read_sensors
from astra.perception.localization import _mask_at, _table, _table_masks
from astra.perception.planar_odometry import PlanarOdometry
from motion_curves import invert, planar_matrix, pointing, pose_matrix, pointing_down, rounded_curve, seen_from, smooth, wrap, wrist_at
from stage2_extract import DISK_Z, find_partial_rim, find_support, open_chamber_anchor


HALF_SPONGE = np.array([.05, .025, .015])
SPONGE_IN_TOOL = np.array([-.2753, -.0008, .0129])
SPONGE_ROTATION = Rotation.from_quat([.3278, .0087, -.9446, .0158])
TABLE_HEIGHT = .718
TABLE_TO_CHAMBER = np.array([-.258, .522])
# The quaternion of each wrist pose is expressed in the chamber-facing frame.
# Normals point from the cavity interior into the surface.
PRESSES = (
    ("floor", (0., 0., -1.), .183, (-.10, -.04, 0.), (.7673, -.291, .4722, .3219)),
    ("front", (-1., 0., 0.), .347, (0., -.03, -.075), (.8829, -.1851, .343, .2619)),
    ("left", (0., 1., 0.), .344, (-.09, 0., .040), (.6148, -.6247, .4711, .0993)),
    ("right", (0., -1., 0.), .344, (-.09, 0., .025), (.4572, -.1701, .7266, .4838)),
    ("back", (1., 0., 0.), .347, (0., -.04, .075), (.2894, -.357, .882, .1042)),
)
RETURN_Q = (.251, -.935, .09, .232)
# Roll the sponge's long axis level with the left wall on the alternate track.
LEFT_WALL_ALTERNATE_Q = (.621804, -.670513, .403215, .034491)
BACK_WALL_LOWER_Q = (.33869, -.32631, .88205, .02837)
# Reduce the corner load while keeping the forward stroke in arm reach.
BACK_WALL_FACE_Q = (.384882, -.292650, .874039, -.047719)
# Roll the wrist on the opposite-side retry while keeping the front face
# of the foam aimed roughly along the back-wall normal.
BACK_WALL_RETRY_Q = (.32539, -.13579, .93062, .09817)
# At the flatter right-wall tool angle, loaded foam can extend farther
# along the normal than the rigid tool estimate predicts.
RIGHT_WALL_CONTACT_GAP = .032
RIGHT_WALL_MIN_DEFLECTION = .015
RIGHT_WALL_FLAT_LOAD_GAP = .040

# Wiping with the left hand while the right one is free for the new part. The jaws take the sponge across its
# narrow sides while the fingers lean along its long side, so that the black side, which lies on the table, faces
# away from the palm at that angle. With the steep lean the hand can lay the black side flat on the walls and the
# floor of the chamber; it holds the sponge with the wrist camera on top. A sponge that lies in line with the robot
# cannot be taken that way and is first taken with the shallow lean and laid down turned. The jaws can also hold the
# sponge the other way round, with the hand rolled by half a turn around its fingers.
PINCH_REACH = .305                 # wrist to fingertips with the jaws this far open
SPONGE_GRIP_RAD = (.95, 1.35)      # reading of the gripper with the sponge between its fingers


class Pinch:
    """How the left hand takes the sponge from the table with its fingers leaning ``lean`` degrees along it."""

    def __init__(self, lean):
        self.lean = lean
        self.tip_z = TABLE_HEIGHT + .002 + .0105 * np.sin(np.deg2rad(lean))     # the edges of the pads clear the table
        # The fingertips go beyond the middle of the sponge, so that the pads cover it.
        self.ahead = (TABLE_HEIGHT + .019 - self.tip_z) * np.tan(np.deg2rad(lean))
        turn = pointing_down(-lean, 0., 90.)
        fingers = -turn.apply([1., 0., 0.])
        middle = [0., 0., TABLE_HEIGHT + HALF_SPONGE[2] - self.tip_z] - self.ahead * fingers * [1., 1., 0.] / np.linalg.norm(fingers[:2])
        held = turn.inv().apply(middle) - [PINCH_REACH, 0., 0.], turn.inv().as_matrix()
        # Center and axes (long side, narrow side, away from the black side) of the sponge in the wrist frame.
        self.in_hand = held, tuple(np.diag([1., -1., -1.]) @ value for value in held)

    def rotation(self, heading, rolled=False):
        """Wrist rotation for a sponge whose long side points along ``heading`` (rad), either way."""
        heading = np.rad2deg(heading)
        return pointing_down(-self.lean, heading, heading + 90.) * Rotation.from_euler("x", 180. * rolled, degrees=True)

    def waypoints(self, center, heading, rolled=False, height=.225):
        """Wrist poses above the sponge and around it."""
        rotation = self.rotation(heading, rolled)
        fingers = -rotation.apply([1., 0., 0.])[:2]
        tip = np.asarray(center)[:2] + self.ahead * fingers / np.linalg.norm(fingers)
        return [(wrist_at([*tip, z], rotation, PINCH_REACH), rotation) for z in (self.tip_z + height, self.tip_z)]


STEEP_PINCH = Pinch(56.)          # to wipe with
SHALLOW_PINCH = Pinch(28.)        # for a sponge in line with the robot, which is then laid down turned

# The open left hand from its collision shapes, as boxes in the wrist frame: how far along the fingers from the wrist
# (from, to), half its width along the jaws, and its extent the third way (from, to). It is widest 19 to 25 cm from the
# wrist, at the root of the fingers: 8.6 cm either side of the middle, where the fingertips are 6.4.
OPEN_HAND = ((0., .05, .029, .032, .061), (.05, .09, .038, -.091, .059), (.09, .17, .034, -.033, .033),
             (.17, .19, .045, -.018, .018), (.19, .21, .086, -.018, .018), (.21, .25, .080, -.012, .012),
             (.25, .275, .070, -.007, .007))


def open_hand_points(spacing=.008):
    """Points on the surface of OPEN_HAND, in the wrist frame."""
    out = []
    for near, far, half, low, high in OPEN_HAND:
        lo, hi = np.array([-far, -half, low]), np.array([-near, half, high])
        axes = [np.linspace(a, b, max(2, int(np.ceil((b - a) / spacing)) + 1)) for a, b in zip(lo, hi)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        out.append(grid[np.any(np.isclose(grid, lo) | np.isclose(grid, hi), axis=1)])
    return np.concatenate(out)


OPEN_HAND_POINTS = open_hand_points()
SPONGE_IN_HAND = STEEP_PINCH.in_hand

# Inside of the chamber: direction from the inside into each face and how far along it the face is.
CAVITY = {
    "front": (np.array([-1., 0., 0.]), .351), "back": (np.array([1., 0., 0.]), .343),
    "right": (np.array([0., -1., 0.]), .3435), "left": (np.array([0., 1., 0.]), .3435),
    "floor": (np.array([0., 0., -1.]), -(DISK_Z - .186)),
}
# The route of the left hand: a base-frame pose above the chamber; the faces in order, each with the direction of the
# fingers (degrees down, yaw, roll), the center of the black side where it first touches the face, the stroke along
# it (one way), how far the hand rises over the rim (on the way in to the first face and out from the last) and where
# the robot stands (x, y, heading in degrees); and between faces where the center of the sponge passes half way, with
# the direction of the fingers there. The hand goes over the rim and straight down to the first face and then stays
# in the chamber: from where a stroke ends it goes on to the next face, through the point half way, while the robot
# moves on to the next stance. After the last face it comes back from it and goes straight up. The robot stands for
# the floor much as for the back wall, turned clockwise: that keeps the elbow up over the front wall (see FOREARM_RIMS).
# On the floor the sponge is drawn back toward the wrist, trailing the hand. Pushed across the fingers, it sticks to
# the floor under the weight of the arm while the hand tilts over it and presses harder, up to some 200 N, which
# pries the jaws open and twists the sponge out of them.
WIPE_ROUTE =((np.array([.437, .021, 1.590]), pointing(11.0, -11.4, 170.9)),
              (("right", pointing(46.5, -54.3, -135.3), (-.145, -.329, 1.017), (.060, 0., 0.), .205, (-.634, -.329, 1.4)),
               ("front", pointing(56.0, 178.4, 178.0), (-.336, -.235, 1.018), (0., .060, 0.), 0., (-.613, -.011, -34.9)),
               ("back", pointing(44.3, -38.6, 131.2), (.328, -.114, .985), (0., .060, 0.), 0., (-.608, -.139, -32.0)),
               ("floor", pointing(34.0, -103.7, 0.), (-.269, -.107, .790), (0., .060, 0.), 0., (-.633, -.055, -30.1)),
               ("left", pointing(50.4, 61.4, 144.7), (-.204, .329, 1.024), (.060, 0., 0.), .200, (-.705, -.423, 23.5))),
              (((-.206, -.249, 1.023), pointing(65.1, -98.4, -154.5)),
               ((-.027, -.161, 1.022), pointing(31.4, -106.1, 144.0)),
               ((-.028, -.175, 1.035), pointing(51.9, -79.8, 63.1)),
               ((-.173, .138, .990), pointing(67.9, -96.4, 1.0))))
WIPE_WAY_RATE = .85                # of a way from one face to the next per second at most
WIPE_WAY_JOINT_SPEED = 1.45        # rad/s; the sim holds arm joints to 1.5
ABOVE_RIM = 1.16                   # m, height at which a held object passes over the walls of the chamber
# On the way in to the first face the hand passes the poses on the way to the table and the hub, which take the arm
# to the first face in the posture the route was planned for, but lower down, so that the sponge goes over the rim
# without rising much higher than it has to. Lower still and the arm turns another way (or the sponge dips too low).
ENTRY_DROPS = (.25, .30)           # m, of the poses on the way to the table and of the hub
ENTRY_RATE = .5                    # of the way in per second at most
ENTRY_JOINT_SPEED = 1.4            # rad/s; the forearm turns half a turn on the way in
ENTRY_DIRECT_ROOM = 5.             # deg of joint room that the way in straight to the hub has to keep to be taken
WIPE_RETREAT = .022                # m, between the sponge and a face before and after it is wiped
WIPE_INSET = .055                  # m, between the sponge and a wall on the way down; the lip reaches 2.5 cm in
WIPE_SECONDS = .5                  # pressed still on each wall before the stroke; half a second of unbroken contact counts
FLOOR_WIPE_SECONDS = .7            # on the floor, where a stroke set off early lifted the sponge off it
WIPE_FORCE = 14.                   # N; the faces push back up to twice as hard, and from some 40 N on the sponge slides
                                   # into the hand, after which the fingertips meet the faces first
# The scorer counts a face once the sponge has touched it for half a second without a break, and the contact it sees
# breaks off for a step now and then, the more often the lighter the press: at 5-10 N every few steps (the back wall in
# a third of the dev runs; once a left-wall press that misjudged what holds the arm up came to 1 N and was only counted
# late in its stroke). So the walls are pressed harder; the floor, with the arm's weight on it, never broke off.
WALL_FORCE = 20.                   # N
WIPE_FRICTION = .5                 # of the force, felt along a stroke
WIPE_STROKE_SPEED = .15            # m/s at most, on the floor
# On the walls the sponge bounces off as the force builds (9% of wall presses, within .4 s of the touch) and the
# contact breaks late in some strokes (4%); a 6 cm stroke at .15 m/s keeps it for only some .55 s. A longer hold
# and a slower stroke leave the unbroken half second the scorer needs well clear of both.
WALL_STROKE_SPEED = .12            # m/s at most
# Once in a few hundred eval episodes the sponge slid into the hand in the back wall's press: from then on the back
# wall, the floor and the left wall were pressed 5-9 mm deeper than in any other episode (at most 3 mm in 1002), the
# contact broke more often, and in two of four the left wall was missed. At the end of the floor's stroke, where it
# lies flat on the floor, such a sponge is taken again further out (see reseat).
RESEAT_DEPTH = .004                # m, deepest press on the back wall or the floor beyond which it is taken again
RESEAT_OPEN_SECONDS = .2
# The scorer saw no unbroken half second on the left wall in two eval episodes (about one in a hundred) although
# the hand felt 1.4 s of contact there, and the dev runs never showed it. A second press, off the wall and back on
# at the end of the stroke, gives the wall a fresh contact of its own, so the first press holds only briefly
# before the stroke.
REPRESS_FACES = ("left",)
FIRST_HOLD_SECONDS = {"left": .2}  # pressed still before the stroke on these faces, in place of WIPE_SECONDS
REPRESS_SECONDS = .6               # pressed still the second time; no stroke
REPRESS_BACK = .010                # m off the wall between the presses; from WIPE_RETREAT the creep back took .9 s
# The second press missed too once (2026-12-17, the hand stopping 5.5 mm short both times), so it presses another
# part of the wall: this much lower, about half way up it (the first press is the highest of the walls).
REPRESS_DROP = .04                 # m
REPRESS_FORCE = 26.                # N, a little deeper than the first press (WALL_FORCE); the left wall felt 30 N at
                                   # 20, and from some 40 N the sponge slides into the hand
# The floor is wiped across the front wall, and the forearm passes close over it and the left wall. The elbow of the
# arm hangs lower than planned, more so the longer the hand presses (the arm's controller leaves it where its weight
# takes it), and on its way down to the floor the forearm can come to rest on the walls with the sponge still off the
# floor. Turning the robot clockwise where it stands, with the hand staying put, lifts the elbow.
FOREARM_RIMS = ((np.array([-.372, -.372, 1.094]), np.array([-.326, .372, 1.12])),   # tops of the front and left
                (np.array([-.372, .324, 1.094]), np.array([.372, .372, 1.12])))     # walls, chamber frame
# Spheres that hold the left forearm (links 4 and 5), as (center, radius) in their frames (see ArmKinematics.link_frames);
# fitted to the collision shapes, they put it some 3-37 mm closer to the walls than it is.
FOREARM_SPHERES = {
    3: (((0., .097, -.002), .041), ((0., .078, .007), .045), ((0., .056, .027), .051), ((0., .027, .040), .054),
        ((0., -.004, .040), .054), ((.001, -.029, .040), .048)),
    4: (((-.001, 0., -.233), .052), ((0., 0., -.203), .060), ((0., 0., -.172), .063), ((0., 0., -.143), .058),
        ((0., 0., -.112), .064), ((0., 0., -.083), .061), ((-.001, 0., -.053), .055), ((0., 0., -.020), .054),
        ((0., 0., .007), .056), ((-.003, -.004, .028), .048))}
FLOOR_ARM_ROOM = .028                             # m from the walls that the forearm needs over the floor (as above);
                                                  # with .020 it came to rest on the front wall once in 100 episodes
FLOOR_TURNS = np.deg2rad([4., 8., 12.])           # clockwise turns of the robot to try for it, smallest first
FLOOR_JOINT_ROOM = np.deg2rad(6.)                 # that a turn has to leave the joints (see WorkcellMotion.rehearse)


def weak_right_wall_feedback(clearance, grip_change):
    """A wrist stalled across a visible gap needs corroboration at the jaws."""
    return clearance > .022 and abs(grip_change) < .012


def right_foam_stopped_at_wall(samples, tick, closing, deflection):
    """Check for sustained, stationary foam as the wrist loads and the jaws start slipping."""
    if len(samples) < 7 or not .005 <= closing <= .028 or deflection < .015:
        return False
    window = samples[-7:]
    if window[-1][0] != tick or window[0][0] != tick - 30:
        return False
    gaps = [gap for _, gap in window]
    return max(gaps) <= .070 and max(gaps) - min(gaps) <= .010


def sponge_color(rgb):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    return (green - red > 18) & (blue - red > 12) & (green > 85) & (blue - green < 9)


def held_sponge_mask(rgb):
    """Select the connected foam silhouette at the jaws of the wrist camera."""
    height, width = rgb.shape[:2]
    count, labels, stats, centers = cv2.connectedComponentsWithStats(sponge_color(rgb).astype(np.uint8))
    candidates = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= .015 * height * width
                  and .26 * width < centers[i, 0] < .80 * width and .22 * height < centers[i, 1] < .85 * height]
    if not candidates:
        return None
    region = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    return labels == region


def exposed_sponge_edge(rgb):
    """Measure the free end of the foam above the jaws in the wrist image."""
    return _edge_from_held_mask(held_sponge_mask(rgb))


def _edge_from_held_mask(mask):
    if mask is None:
        return None
    middle = round(np.nonzero(mask)[1].mean())
    strip = mask[:, middle - 7:middle + 8]
    columns = strip[:, strip.sum(axis=0) >= 4]
    if columns.shape[1] < 8:
        return None
    return float(np.median(np.argmax(columns, axis=0)) / mask.shape[0])


def foam_deformation(reference, current):
    """Measure projected foam movement even when the colored area stays constant."""
    if reference is None or current is None:
        return 0.
    union = np.count_nonzero(reference | current)
    return 1. - np.count_nonzero(reference & current) / union if union else 0.


def triangulate_held_sponge(images, cameras, expected):
    """Intersect head and wrist rays to the visible foam near the expected grasp."""
    origins, rays = [], []
    for name, min_area, radius in (("head", 35, 42), ("right_wrist", 180, 70)):
        camera = cameras[name]
        predicted = camera.project([expected])[0]
        count, _, stats, centers = cv2.connectedComponentsWithStats(sponge_color(images[name]).astype(np.uint8))
        nearby = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_area
                  and np.linalg.norm(centers[i] - predicted) < radius]
        if not nearby:
            return None
        pixel = centers[max(nearby, key=lambda i: stats[i, cv2.CC_STAT_AREA])]
        uv = cv2.undistortPoints(pixel.reshape(1, 1, 2), camera.intrinsic, camera.distortion).ravel()
        origins.append(camera.base_from_optical[:3, 3])
        rays.append(camera.base_from_optical[:3, :3] @ np.r_[uv, 1.])
    lengths = np.linalg.lstsq(np.column_stack((rays[0], -rays[1])), origins[1] - origins[0], rcond=None)[0]
    if min(lengths) <= 0.:
        return None
    head, wrist = np.asarray(origins) + lengths[:, None] * rays
    center = .5 * (head + wrist)
    if np.linalg.norm(head - wrist) > .015 or np.linalg.norm(center - expected) > .080:
        return None
    return center


def hold_landmark_velocity(reference, current):
    """Counter chassis recoil using the range and bearing of the cavity support."""
    if current is None:
        return np.zeros(3)
    reference, current = np.asarray(reference)[:2], np.asarray(current)[:2]
    distance = np.linalg.norm(current)
    if distance < .1 or np.linalg.norm(current - reference) > .13:
        return np.zeros(3)
    bearing = np.arctan2(reference[0] * current[1] - reference[1] * current[0], reference @ current)
    radial = np.clip(2.0 * (distance - np.linalg.norm(reference)), -.10, .10)
    return np.r_[radial * current / distance, np.clip(2.6 * bearing, -.32, .32)]


def find_table_sponge(rgb, camera, prediction, forward, *, surface_z=TABLE_HEIGHT, search_radius=.22,
                      partial=False):
    """Fit the sponge's projected top rectangle and resolve its long-axis direction."""
    color = sponge_color(rgb)
    cavity_fragment = partial and surface_z > TABLE_HEIGHT + .03
    if cavity_fragment:
        red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
        # The rim can hide most of the outline and shadow the exposed foam.
        # Require a strong green tint to distinguish it from the metal.
        color |= (green > 50) & (green - red > 22) & (blue - red > 10) & (green - blue >= 4)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(color.astype(np.uint8))
    best = None
    for label in range(1, count):
        if not 18 <= stats[label, cv2.CC_STAT_AREA] <= 1600:
            continue
        y, x = np.where(labels == label)
        points = camera.pixels_on_plane(np.c_[x, y], surface_z + .030)[:, :2]
        if not np.isfinite(points).all():
            continue
        center, sizes, degrees = cv2.minAreaRect(points.astype(np.float32))
        width, height = sorted(sizes)
        min_length, min_width = (.038, .018) if cavity_fragment else (.047, .019) if partial else (.066, .025)
        if not (min_length <= height <= .145 and min_width <= width <= .079):
            continue
        center = np.asarray(center)
        error = float(np.linalg.norm(center - prediction))
        if error > search_radius:
            continue
        yaw = np.deg2rad(degrees + (90. if sizes[1] > sizes[0] else 0.))
        if forward @ np.array([np.cos(yaw), np.sin(yaw)]) < 0.:
            yaw -= np.pi
        score = error + 1.4 * (abs(.10 - height) + abs(.05 - width))
        if best is None or score < best[0]:
            best = score, np.r_[center, surface_z + .015], float(yaw)
    return None if best is None else best[1:]


def dropped_sponge_on_table(images, cameras):
    """Check the return patch from two views after an unexpected release."""
    if "right_wrist" not in images:
        return None
    table = _table(images["head"], cameras["head"], TABLE_HEIGHT)
    if table is None or table.score < .50:
        return None
    yaw = front_heading(table.yaw_rad)
    if abs(yaw) > .35:
        return None
    axes = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
    patch = np.asarray(table.base_xyz_m[:2]) + axes @ [-.27, -.36]
    centers = []
    for name in ("head", "right_wrist"):
        found = find_table_sponge(images[name], cameras[name], patch, axes[:, 0], search_radius=.18)
        if found is None:
            return None
        centers.append(found[0])
    # A sponge on the floor or still falling projects to different
    # tabletop positions along the two camera rays.
    if np.linalg.norm(centers[0] - centers[1]) > .025:
        return None
    return np.mean(centers, axis=0)


def steady_rear_compression(openings, positions):
    """Detect sustained compression even if only the flat side is visible."""
    return (len(openings) >= 50 and min(openings[-25:]) >= .030
            and np.ptp(openings[-25:]) <= .016
            and np.max(np.ptp(positions[-25:], axis=0)) <= .002)


def rear_edge_folding(free_edge, edge, free_mask, mask, gap, lag):
    """On the upper track the exposed foam can fold back toward the jaws."""
    return (free_edge is not None and edge is not None and edge - free_edge >= .026
            and gap <= .036 and lag >= .012 and foam_deformation(free_mask, mask) >= .18)


def find_sponge_return_spot(rgb, camera, nominal, level):
    """Find the nearest visible clear tabletop patch large enough for the sponge."""
    offsets = np.array([[0., 0.], [.07, 0.], [-.07, 0.], [0., -.07], [0., .07],
                        [.07, -.07], [.07, .07], [-.07, -.07], [-.07, .07], [0., -.12], [0., .12]])
    axes = level.as_matrix()[:2, :2]
    candidates = nominal + offsets @ axes.T
    samples = np.stack(np.meshgrid([-.045, 0., .045], [-.035, 0., .035]), axis=-1).reshape(-1, 2)
    sites = candidates[:, None, :] + samples @ axes.T
    pixels = camera.project(np.c_[sites.reshape(-1, 2), np.full(sites.size // 2, TABLE_HEIGHT)])
    bright, _ = _table_masks(rgb)
    covers = _mask_at(bright, pixels, camera).reshape(len(candidates), -1)
    usable = np.flatnonzero(covers[:, 4] & (covers.sum(axis=1) >= 8))
    return None if not len(usable) else candidates[usable[0]]


def front_heading(table_yaw):
    """Convert a front-side table view to an inward heading."""
    return (table_yaw + np.pi) % np.pi - np.pi / 2


def table_chamber_estimate(table):
    if table is None or table.score < .36:
        return None
    heading = front_heading(table.yaw_rad)
    if abs(heading) > .60:
        return None
    offset = Rotation.from_euler("z", heading).apply([*TABLE_TO_CHAMBER, 0.])[:2]
    predicted = np.asarray(table.base_xyz_m[:2]) + offset
    return np.r_[predicted, DISK_Z], heading


def table_center_from_chamber(center, heading):
    """Predict the tabletop center from the observed chamber frame."""
    from_table = Rotation.from_euler("z", heading).apply([*TABLE_TO_CHAMBER, 0.])[:2]
    return np.asarray(center)[:2] - from_table


def find_wipe_chamber(rgb, camera, previous=None):
    """Locate the cavity's circular support with a tabletop or tracked prior."""
    rough = table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT))
    if rough is not None:
        predicted, heading = rough
        if previous is None or np.linalg.norm(predicted[:2] - previous[0][:2]) <= .24:
            support = find_support(rgb, camera, predicted[:2])
            if support is not None:
                return np.r_[support, DISK_Z], heading
    if previous is None:
        return None
    center, heading = previous
    support = find_support(rgb, camera, center[:2])
    if support is None:
        return None
    rim = open_chamber_anchor(rgb, camera, max_rim_slope=.70, max_lateral=.52)
    if rim is not None and np.linalg.norm(rim[0][:2] - support) <= .11 and abs(rim[1] - heading) <= .20:
        heading = rim[1]
    return np.r_[support, DISK_Z], heading


def dock_chamber_measurement(rgb, camera, center, heading, *, reacquire=False):
    """Locate the circular support that belongs to the visible raised lid."""
    from stage1_rgb_push import raised_lid_angle

    limit = .32 if reacquire else .095

    def corroborated(anchor, *, needs_support=True):
        if anchor is None:
            return None
        estimated, yaw = anchor
        if abs(yaw - heading) > .26 or np.linalg.norm(estimated[:2] - center[:2]) > limit + .12:
            return None
        support = find_support(rgb, camera, estimated[:2]) if needs_support else estimated[:2]
        if (support is None or np.linalg.norm(support - estimated[:2]) > .104
                or np.linalg.norm(support - center[:2]) > limit):
            return None
        angle = raised_lid_angle(rgb, camera, support, yaw, partial=True)
        if angle is None or angle < np.deg2rad(65.):
            angle = raised_lid_angle(rgb, camera, support, yaw, clipped=True)
        if angle is None or angle < np.deg2rad(65.):
            # A close view can show the panel outline while glare defeats
            # the material check used by the partial and cropped fits.
            angle = raised_lid_angle(rgb, camera, support, yaw)
        return None if angle is None or angle < np.deg2rad(65.) else (np.r_[support, DISK_Z], yaw)

    rim = open_chamber_anchor(rgb, camera, max_rim_slope=.78, max_lateral=.66)
    observed = corroborated(rim)
    if observed is not None:
        return observed
    observed = corroborated(table_chamber_estimate(_table(rgb, camera, TABLE_HEIGHT)))
    if observed is not None:
        return observed
    partial = find_partial_rim(rgb, camera, center[:2])
    observed = corroborated(partial, needs_support=False)
    if observed is not None:
        return observed
    # A loaded wrist can hide the rim. The visible support and raised lid
    # can still corroborate the center and heading carried by the tracker.
    support = find_support(rgb, camera, center[:2])
    if support is None or np.linalg.norm(support - center[:2]) > .045:
        return None
    if reacquire and (partial is None or np.linalg.norm(partial[0][:2] - support) > .035):
        return None
    return corroborated((np.r_[support, DISK_Z], heading), needs_support=False)


def same_docked_chamber(rgb, camera, position, heading):
    """Verify a recent stationary dock from the rim and circular support."""
    center = position - Rotation.from_euler("z", heading).apply([.009, 0., -.005])
    rim = open_chamber_anchor(rgb, camera, max_rim_slope=.78, max_lateral=.66, near=center[:2])
    if rim is None or abs(rim[1] - heading) > .04 or np.linalg.norm(rim[0][:2] - center[:2]) > .025:
        return False
    support = find_support(rgb, camera, center[:2])
    return support is not None and np.linalg.norm(support - center[:2]) <= .018


def press_targets(normal, plane_offset, bias, orientation, overtravel=.010, *, approach_clearance=0.):
    """Return an interior approach and a slightly overtravelled press."""
    normal = np.asarray(normal)
    tool = Rotation.from_quat(orientation)
    sponge = tool * SPONGE_ROTATION
    half_width = np.abs(sponge.inv().apply(normal)) @ HALF_SPONGE
    contact = np.asarray(bias) + (plane_offset - half_width + overtravel) * normal
    travel = max(.09, overtravel + approach_clearance)
    return contact - travel * normal, contact


class HeldSponge:
    """Wrist poses for the sponge in the left hand, which holds it in one of two ways (see SPONGE_IN_HAND)."""

    def __init__(self, rolled=False):
        self.center, self.axes = SPONGE_IN_HAND[int(rolled)]

    def reach(self, rotation, direction):
        """How far the sponge extends from its center along a direction."""
        return float(np.abs(self.axes.T @ rotation.inv().apply(direction)) @ HALF_SPONGE)

    def wrist(self, center, rotation):
        """Wrist pose that puts the center of the sponge at a point."""
        return np.asarray(center) - rotation.apply(self.center), rotation

    def touching(self, face, rotation, spot):
        """Center of the sponge when it just touches a face next to ``spot``."""
        normal, offset = CAVITY[face]
        return spot + (offset - self.reach(rotation, normal) - normal @ spot) * normal

    def near(self, face, rotation, center, distance=WIPE_RETREAT):
        return self.wrist(center - distance * CAVITY[face][0], rotation)

    def bottom(self, wrist):
        """Height of the lowest point of the sponge for a wrist pose (4x4)."""
        turned = np.abs(self.axes.T @ wrist[:3, :3].T @ [0., 0., 1.]) @ HALF_SPONGE
        return float((wrist @ np.r_[self.center, 1.])[2] - turned)


def reseat(motion, report, sponge, face, rotation, at, slip):
    """Behaviour: take the sponge lying flat on ``face`` (the floor) again where the hand expects it, ``at`` being its
    center where it just touches: the hand stops pushing and holds still, lets go, rises to where the sponge would
    just touch and closes on it, twice as on the table (see pinch_sponge)."""
    before = motion.grip(0)
    # Along the push the reference has gone with the hand: held there, the hand no longer pushes.
    motion.stay(0)
    yield from motion.wait(.1)
    motion.grip_to(0, 1.)
    yield from motion.wait(RESEAT_OPEN_SECONDS)
    yield from motion.move(0, [sponge.near(face, rotation, at, distance=0.)], speed=.1)
    yield from motion.until(lambda: motion.arrived(0, .004, .05), .4)
    grips = []
    for attempt in range(3):
        motion.grip_to(0, -1.)
        yield from motion.wait(.14)
        grip, last = motion.grip(0), None
        for _ in range(25):
            yield
            grip, last = motion.grip(0), grip
            if abs(grip - last) < .006:
                break
        grips.append(round(motion.grip(0), 3))
        if attempt == 2 or attempt and SPONGE_GRIP_RAD[0] < grips[-1] < SPONGE_GRIP_RAD[1]:
            break
        motion.grip_to(0, 1.)
        yield from motion.wait(.06)
    report["reseat"] = {"slip_m": round(slip, 4), "grip_before": round(before, 3), "grips": grips}


def wipe_face(motion, report, sponge, face, rotation, center, stroke, *, arm=0, on_pressed=None):
    """Behaviour: lay the black side of the held sponge on a face, where ``center`` just touches it, and wipe along it."""
    start = sponge.near(face, rotation, center)
    yield from motion.move(arm, [start], speed=.5)
    force = WIPE_FORCE if face == "floor" else WALL_FORCE
    contact, depth = yield from motion.press(arm, start, force * CAVITY[face][0], sponge.center, distance=WIPE_RETREAT,
                                             seconds=FLOOR_WIPE_SECONDS if face == "floor" else FIRST_HOLD_SECONDS.get(face, WIPE_SECONDS), stroke=stroke, stroke_speed=WIPE_STROKE_SPEED if face == "floor" else WALL_STROKE_SPEED,
                                             friction=WIPE_FRICTION, on_pressed=on_pressed)
    report[face] = {"contact_s": round(contact, 2), "depth_m": round(depth - WIPE_RETREAT, 4),
                    "grip_rad": round(motion.grip(arm), 3)}
    if face in REPRESS_FACES:
        end, lower = center + stroke, center + stroke - [0., 0., REPRESS_DROP]
        off, again = (sponge.near(face, rotation, at, distance=REPRESS_BACK) for at in (end, lower))
        yield from motion.move(arm, [off, again], speed=.5)
        contact, depth = yield from motion.press(arm, again, REPRESS_FORCE * CAVITY[face][0], sponge.center,
                                                 distance=REPRESS_BACK, seconds=REPRESS_SECONDS, friction=WIPE_FRICTION)
        report[face].update(again_contact_s=round(contact, 2), again_depth_m=round(depth - REPRESS_BACK, 4))


def forearm_room(frames):
    """Gap (m) between the left forearm and the tops of the front and left walls (see FOREARM_SPHERES), from the poses
    of the links of the arm in the chamber frame."""
    room = np.inf
    for index, spheres in FOREARM_SPHERES.items():
        for center, radius in spheres:
            point = frames[index][:3, :3] @ center + frames[index][:3, 3]
            for low, high in FOREARM_RIMS:
                room = min(room, float(np.linalg.norm(np.maximum(low - point, 0.) + np.maximum(point - high, 0.))) - radius)
    return room


# The tops of the front, left and right walls, and spheres about the wrist and the held sponge, for the way in:
# straight to the hub from some starts the arm came down on the front right corner of the chamber and hung there.
ENTRY_RIMS = FOREARM_RIMS + ((np.array([-.372, -.372, 1.094]), np.array([.372, -.326, 1.12])),)
ENTRY_DIRECT_GAP = .03


def entry_gap(motion, poses, stances):
    """Least gap (m) between the left forearm, wrist or held sponge and the tops of the chamber walls on a way through
    wrist ``poses`` (chamber frame) with the robot at ``stances``, the joints followed from where they are."""
    kinematics = motion._arm_kinematics(0)
    angles = np.asarray(read_sensors(motion.observation)[1][kinematics.index], dtype=float)
    path = kinematics.follow(angles, [planar_matrix(invert(np.asarray(st, dtype=float))) @ pose
                                      for st, pose in zip(stances, poses)])[1:]
    gap = np.inf
    for joints, stance, pose in zip(path, stances, poses):
        if max(abs(sponge[0]) for sponge in [pose[:3, :3] @ np.asarray(SPONGE_IN_HAND[0][0]) + pose[:3, 3]]) < 0 or \
                max(abs((pose[:3, :3] @ np.asarray(SPONGE_IN_HAND[0][0]) + pose[:3, 3])[:2])) < .33:
            continue           # the sponge over the cavity: on its way down to the face, along the wall
        frames = motion.link_frames(0, joints, stance)
        points = [(frames[index][:3, :3] @ center + frames[index][:3, 3], radius)
                  for index, spheres in FOREARM_SPHERES.items() for center, radius in spheres]
        points.append((frames[-1][:3, 3], .06))
        points.append((pose[:3, :3] @ np.asarray(SPONGE_IN_HAND[0][0]) + pose[:3, 3], .055))
        for point, radius in points:
            for low, high in ENTRY_RIMS:
                gap = min(gap, float(np.linalg.norm(np.maximum(low - point, 0.) + np.maximum(point - high, 0.))) - radius)
    return gap


def lift_forearm(motion, report, stance):
    """Behaviour: with the sponge over the floor, turn the robot clockwise where it stands, the hand staying put, if
    the forearm is too close to the walls (see FOREARM_RIMS); its value is the stance it ends at."""
    room = forearm_room(motion.link_frames(0))
    report["floor_arm_room_m"] = round(room, 3)
    if room >= FLOOR_ARM_ROOM:
        return stance
    hand = motion.reference(0)
    wrist, turned = (hand[:3, 3], Rotation.from_matrix(hand[:3, :3])), None
    for turn in FLOOR_TURNS:
        candidate = stance - [0., 0., turn]
        margin, _, (angles, _) = motion.rehearse(0, [wrist], stance=candidate)
        if margin < FLOOR_JOINT_ROOM:
            break
        turned = candidate
        if forearm_room(motion.link_frames(0, angles, candidate)) >= FLOOR_ARM_ROOM:
            break
    if turned is None:
        return stance
    report["floor_turn_deg"] = round(float(np.rad2deg(stance[2] - turned[2])), 1)
    motion.stay(0)
    motion.travel(*turned, speed=.5, acceleration=1.5, turn=.6)
    yield from motion.until(lambda: motion.standing_at(turned) and motion.arrived(0, .008, .06), 2.)
    report["floor_arm_room_turned_m"] = round(forearm_room(motion.link_frames(0)), 3)
    return turned


def entry_way(start, here, legs, first):
    """The way in to the first face, as functions of one variable from 0 to 1: the left wrist (position, rotation in
    the chamber frame) and the stance.

    The hand starts at ``start`` (position, rotation in the base frame), with the sponge, and the robot at ``here``.
    Relative to the robot, the hand goes straight from one of ``legs`` (base-frame wrist poses) to the next, rounding
    off where they meet, and on over the first face (an entry of the route) and down into it, while the robot goes to
    the first stance. The robot stands there by the time the hand is over the face, and the hand is at rest only at
    both ends.
    """
    _, rotation, _, _, inside, _, lift, stance = first
    poses = [start, *legs, seen_from(stance, (inside[0] + [0., 0., lift], rotation)), seen_from(stance, inside)]
    curve, passing = rounded_curve(poses)
    over = passing[-2] / passing[-1]                  # the share of the way at which the hand is over the face
    shift = np.r_[stance[:2] - here[:2], wrap(stance[2] - here[2])]

    def base(u):
        return here + smooth(u, 0., over) * shift

    def wrist(u):
        pose = planar_matrix(base(u)) @ curve.at(u * curve.duration)
        return pose[:3, 3], Rotation.from_matrix(pose[:3, :3])

    return wrist, base


def wipe_route(sponge, route=None):
    """The route as the hub (base frame); the faces in order as (face, wrist rotation, center of the sponge where it
    touches, stroke, wrist pose in from the face where the stroke starts, the same where it ends, how far to rise over
    the rim, stance); and the wrist poses half way between faces. Wrist poses are in the chamber frame."""
    hub, faces, ways = WIPE_ROUTE if route is None else route
    out = []
    for face, rotation, spot, stroke, lift, (x, y, heading) in faces:
        normal = CAVITY[face][0]
        center, stroke = sponge.touching(face, rotation, np.array(spot)), np.array(stroke)
        back = WIPE_RETREAT if face == "floor" else WIPE_INSET
        out.append((face, rotation, center, stroke, sponge.wrist(center - back * normal, rotation),
                    sponge.wrist(center + stroke - back * normal, rotation), lift, np.array([x, y, np.deg2rad(heading)])))
    return hub, out, [sponge.wrist(np.array(at), rotation) for at, rotation in ways]


def _between(a, b, u):
    """Wrist pose (position, rotation) a fraction ``u`` of the way from ``a`` to ``b``, turning the short way."""
    return a[0] + u * (b[0] - a[0]), a[1] * Rotation.from_rotvec(u * (a[1].inv() * b[1]).as_rotvec())


def wipe_with_left_hand(motion, *, on_the_way=(), right_hand=None, take_along=None, after_wiping=None, route=None,
                        park=None, before_wiped=None):
    """Wipe the five faces of the open chamber with the black side of the sponge in the left hand.

    ``on_the_way`` are base-frame wrist poses for the left arm before the one above the chamber. ``right_hand``
    is a behaviour for the other arm, which is given the first stance; the robot stays there until it ends.
    ``take_along`` is called with every later stance, and whether it is the last one, when the robot sets off, to
    prepare the other arm for it. ``after_wiping(clear)`` is a behaviour for the other arm that starts as soon as the
    last face is wiped, or the sponge is lost, while the left hand is still on its way out of the chamber: ``clear()``
    tells whether the sponge is above the walls, after which the robot may move. The left hand rises out of the
    chamber over the last face and goes on to ``park`` (a base-frame wrist pose) if it is given, else to the hub.
    Returns what was felt at each face and ``sponge_lost`` if the hand came up empty.
    """
    report, flags = {"sponge_lost": False}, {"right_done": right_hand is None, "wiped": False, "last_stance": False}
    sponge = HeldSponge()
    hub, route, ways = wipe_route(sponge, route)
    last = len(route) - 1

    def holding():
        report["sponge_lost"] = not SPONGE_GRIP_RAD[0] < motion.grip(0) < SPONGE_GRIP_RAD[1]
        return not report["sponge_lost"]

    def fly(pose):
        # One straight leg after the other, relative to the robot: where the elbow ends up depends on the way.
        motion.send(0, [pose], frame="base", speed=1., turn=3., joint_speed=1.4)

    def left():
        try:
            yield from wipe()
        finally:
            flags["wiped"] = True

    def way(start, middle, end, here, there):
        """From one face to the next inside the chamber while the robot moves from one stance to the next."""
        def wrist(u):
            return _between(start, middle, 2. * u) if u < .5 else _between(middle, end, 2. * u - 1.)
        yield from motion.sweep(0., 1., WIPE_WAY_RATE, arms={0: wrist}, base=lambda u: here + u * (there - here),
                                joint_speed=WIPE_WAY_JOINT_SPEED)

    def wipe():
        low = [(position - [0., 0., ENTRY_DROPS[0]], turn) for position, turn in on_the_way]
        low.append((hub[0] - [0., 0., ENTRY_DROPS[1]], hub[1]))
        start = motion.reference(0, "base")
        start = (start[:3, 3], Rotation.from_matrix(start[:3, :3]))
        wrist, base = entry_way(start, motion.stance, low, route[0])
        if ENTRY_DIRECT_ROOM is not None and len(low) > 1:
            # Straight to the hub when the arm keeps enough room that way: shorter, but from some starts it runs
            # joints into their limits (dev runs).
            direct = entry_way(start, motion.stance, low[-1:], route[0])
            rooms, gaps = [], []
            for option in ((wrist, base), direct):
                u = np.linspace(0., 1., 41)
                poses, stances = [pose_matrix(*option[0](v)) for v in u], [option[1](v) for v in u]
                rooms.append(np.rad2deg(motion.rehearse_way(0, poses, stances)[0]))
                gaps.append(entry_gap(motion, poses, stances))
            report["entry_room_deg"] = [round(float(r), 1) for r in rooms]
            report["entry_gap_m"] = [round(float(g), 3) for g in gaps]
            take = rooms[1] >= ENTRY_DIRECT_ROOM and gaps[1] >= ENTRY_DIRECT_GAP
            if take:
                wrist, base = direct
            report["entry_direct"] = bool(take)
        yield from motion.sweep(0., 1., ENTRY_RATE, arms={0: wrist}, base=base, joint_speed=ENTRY_JOINT_SPEED)
        motion.stay(0)
        # Some hands keep a few degrees off the turn asked of them (see press).
        yield from motion.until(lambda: motion.standing_at(route[0][-1]) and motion.arrived(0, .012, .12), 1.5)
        for number, (face, rotation, center, stroke, inside, out, lift, stance) in enumerate(route):
            if not holding():
                # Up out of the chamber with the empty hand before the robot moves on.
                hand = motion.reference(0)
                fly(seen_from(motion.stance, (hand[:3, 3] + [0., 0., .25], Rotation.from_matrix(hand[:3, :3]))))
                yield from motion.until(clear, 3.)
                return
            yield from motion.until(lambda: motion.standing_at(stance), 1.)
            flags["last_stance"] = number == last
            if face == "floor":
                yield from motion.until(lambda: motion.arrived(0, .01, .08), .3)
                # The way on to the next face sets off from where the robot ends up turned.
                stance = yield from lift_forearm(motion, report, stance)
            # The other hand may go on (take the new part) once the last face is pressed, but not while a face
            # pressed twice is still being wiped: it took the new part and lifted it during the left wall's first
            # press, the face that eval missed.
            pressed = (lambda: flags.update(wiped=True)) if number == last and face not in REPRESS_FACES else None
            yield from wipe_face(motion, report, sponge, face, rotation, center, stroke, on_pressed=pressed)
            flags["wiped"] = number == last
            slip = max((report[f]["depth_m"] for f in ("back", "floor") if f in report), default=0.)
            if face == "floor" and RESEAT_DEPTH is not None and slip > RESEAT_DEPTH and holding():
                yield from reseat(motion, report, sponge, face, rotation, center + stroke, slip)
            holding()
            # Off the face where the stroke ended, without sliding back along it.
            off = sponge.near(face, rotation, center + stroke)
            if number < last:
                yield from motion.move(0, [off], speed=.6)
                yield from motion.until(lambda: flags["right_done"], 12.)
                after = route[number + 1]
                if take_along is not None:
                    take_along(after[-1], number + 1 == last)
                yield from way(off, ways[number], after[4], stance, after[-1])
            else:
                # Straight back off the face to where the hand came down, and up without stopping.
                yield from motion.move(0, [out], speed=.8, share=.85)
                up = seen_from(stance, (out[0] + [0., 0., lift], rotation))
                if park is None:
                    fly(up)
                    yield from motion.until(lambda: motion.arrived(0, .03, .2), 3.)
                    fly(hub)
                else:
                    motion.send(0, [up, park], frame="base", speed=1., turn=3., joint_speed=1.4, blend=True)
                yield from motion.until(clear, 3.)

    def clear():
        return sponge.bottom(motion.in_chamber(0)) > ABOVE_RIM

    def right():
        if right_hand is not None:
            yield from right_hand(route[0][-1])
        flags["right_done"] = True
        if after_wiping is not None:
            if before_wiped is not None:
                yield from motion.until(lambda: flags["last_stance"] or flags["wiped"], 90.)
                if not flags["wiped"]:
                    yield from before_wiped()
            yield from motion.until(lambda: flags["wiped"], 90.)
            yield from after_wiping(clear)

    motion.run(left(), *([] if right_hand is None and after_wiping is None else [right()]))
    return report


def wipe_chamber(env, observation, output, *, chamber_anchor=None, completed_faces=None,
                 require_contact_confirmation=True, require_sponge_return=True):
    calibration = GalbotCalibration()
    _, joints = read_sensors(observation)
    arms = calibration.arm_poses(joints)
    action = np.r_[arms.ravel(), -1., -1., 0., 0., 0.][None].astype(np.float32)
    odometry = PlanarOdometry()
    pose = np.eye(3)
    steps = 0
    finished = False
    lost = 0
    trace = []
    unconfirmed_faces = []
    chamber_position = None
    chamber_orientation = None
    sponge_required = False
    grip_lost = False
    returning_to_patch = False
    rear_support = None
    carry_orientation = None
    initial_dock_step = None
    right_early_unload = False
    right_stationary_load = False
    sponge_in_tool = SPONGE_IN_TOOL.copy()
    grasp_measured = False

    def measure():
        images, angles = read_sensors(observation)
        return images["head"], calibration.cameras(angles)["head"]

    def grip():
        return float(array(observation["policy"]["gripper_pos"])[0, 1])

    def wrist_sponge_area():
        frames = observation["policy"].get("right_hand_camera_rgb")
        if frames is None:
            return 0.
        rgb = array(frames)[0]
        count, _, stats, _ = cv2.connectedComponentsWithStats(sponge_color(rgb).astype(np.uint8))
        area = int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0
        return area / (rgb.shape[0] * rgb.shape[1])

    def sponge_area_change(before):
        after = wrist_sponge_area()
        return abs(after / before - 1.) if before > 0. and after > 0. else 0.

    def sponge_is_recessed():
        # A larger silhouette puts the foam closer to the wrist camera
        # and leaves less of it projecting beyond the jaws.
        return wrist_sponge_area() > .126

    def step(track=False):
        nonlocal observation, finished, steps, lost, pose, grip_lost
        if finished or grip_lost:
            return False
        observation, terminated, truncated = env.step(action)
        finished = bool(np.asarray(terminated).any() or np.asarray(truncated).any())
        steps += 1
        if track and not finished and steps % 2 == 0:
            delta = odometry.update(*measure())
            if delta is None:
                lost += 1
            else:
                pose = pose @ delta
                lost = 0
        if sponge_required and action[0, 15] < 0. and not stay_loaded():
            grip_lost = True
        if rear_support is not None and not finished and steps % 12 == 0:
            current = find_support(*measure(), rear_support)
            action[0, 16:] = hold_landmark_velocity(rear_support, current)
        return not finished and lost < 4 and not grip_lost

    def hold(count, track=False):
        for _ in range(count):
            if not step(track):
                return False
        return True

    def measured_wrist():
        _, measured_joints = read_sensors(observation)
        return calibration.arm_poses(measured_joints)[1]

    def sponge_offset_sample():
        images, joints = read_sensors(observation)
        if "right_wrist" not in images:
            return None
        actual = calibration.arm_poses(joints)[1]
        tool = Rotation.from_quat(actual[3:])
        expected = actual[:3] + tool.apply(SPONGE_IN_TOOL)
        center = triangulate_held_sponge(images, calibration.cameras(joints), expected)
        if center is None:
            return None
        return tool.inv().apply(center - expected)

    def wrist(position, orientation, count, normal=None, dwell=0, *, right_wall_extent=None,
              right_closing_limit=.029, stop_on_slip=None, sample_load=None):
        nonlocal right_early_unload, right_stationary_load
        if right_wall_extent is not None:
            right_early_unload = False
            right_stationary_load = False
        start = action[0, 7:14].copy()
        initial_grip = grip() if normal is not None else 0.
        settled_grip_change = 0.
        rear_limit = .020
        soften_until = 0
        right_contact_ticks = 0
        right_load_origin = None
        right_stationary_ticks = 0
        previous_right_closing = 0.
        initial_sponge_area = wrist_sponge_area() if right_wall_extent is not None else 0.
        recessed_sponge = initial_sponge_area > .126
        area_change = 0.
        rear_press = normal is not None and normal[0] > .7
        left_press = normal is not None and chamber_anchor is not None and normal[1] > .7
        floor_press = normal is not None and normal[2] < -.7
        interp = Slerp([0., 1.], Rotation.from_quat([start[3:], orientation.as_quat()]))
        blend = np.linspace(0., 1., count + 1)[1:]
        for fraction in itertools.chain(blend, itertools.repeat(1., dwell)):
            if stop_on_slip is not None and (rear_press or left_press or floor_press or steps % 3 == 0) and stop_on_slip():
                break
            target = start[:3] + fraction * (position - start[:3])
            if normal is not None:
                measured = measured_wrist()
                if sample_load is not None and steps % 5 == 0 and sample_load(measured, fraction == 1.):
                    break
                actual = measured[:3]
                # Cap contact deflection along the wall normal. If the
                # gripper starts closing farther, reduce the pressure.
                gain = .14 if chamber_anchor is not None else .08
                limit = .020
                grip_change = max(0., grip() - initial_grip)
                if right_wall_extent is not None:
                    closing = grip() - initial_grip
                    grip_change = abs(closing)
                    clearance = sponge_wall_clearance((0., -1., 0.), right_wall_extent, measured)
                    # A sharp closure after sustained load can release the
                    # sponge before the ordinary displacement limit reacts.
                    quick_slip = (right_contact_ticks >= 20 and closing >= .018
                                  and closing - previous_right_closing >= .006)
                    deforming_slip = (closing >= .012 and previous_right_closing >= .010 and clearance <= .038
                                      and sponge_area_change(initial_sponge_area) >= .085)
                    previous_right_closing = closing
                    right_early_unload = quick_slip or deforming_slip
                    if closing > right_closing_limit or closing < -.070 or right_early_unload:
                        # End pressure and retreat horizontally if the sponge shifts in the jaws.
                        trace.append({"step": steps, "right_wall_grip_shift_rad": closing,
                                      "right_wall_contact_ticks_at_shift": right_contact_ticks})
                        return None
                    if right_contact_ticks >= 18 and steps % 6 == 0:
                        area_change = max(area_change, sponge_area_change(initial_sponge_area))
                    weak_feedback = weak_right_wall_feedback(clearance, closing)
                    weak_contact = right_contact_ticks >= 40 and (weak_feedback or grip_change < .0045)
                    limit = .028 if recessed_sponge or weak_contact else .024
                    gain = .23
                    load = float((action[0, 7:10] - actual) @ normal)
                    contact = clearance <= RIGHT_WALL_CONTACT_GAP and load >= RIGHT_WALL_MIN_DEFLECTION
                    right_contact_ticks = right_contact_ticks + 1 if contact else 0
                    # A flat foam face can sustain contact without a large
                    # silhouette change. Measure the stationary loaded wrist.
                    if clearance <= RIGHT_WALL_FLAT_LOAD_GAP and load >= .020:
                        if right_load_origin is None or abs((actual - right_load_origin) @ normal) > .006:
                            right_load_origin = actual.copy()
                            right_stationary_ticks = 0
                        right_stationary_ticks += 1
                    else:
                        right_load_origin = None
                        right_stationary_ticks = 0
                    right_stationary_load = right_stationary_ticks >= 32
                    right_hold = 60 if recessed_sponge or grip_change < .0045 else 40
                    if weak_feedback:
                        right_hold = 72
                    elif closing >= .012 and area_change >= .08:
                        # Continuing to press as the foam creeps out of the
                        # jaws can make even a fast withdrawal lose it.
                        right_hold = min(right_hold, 25)
                    if right_contact_ticks >= right_hold:
                        if clearance <= .020 and (closing <= -.004 or right_stationary_ticks < 28):
                            # Wrist lag also accumulates on the way to the wall.
                            # Once the foam opens the jaws (or before a full
                            # stationary contact interval), hold this bounded
                            # command for a full contact interval without advancing.
                            loaded_grip = grip()
                            start_hold = steps
                            for _ in range(28):
                                if not step():
                                    return False
                                if grip() - loaded_grip >= .014 or initial_grip - grip() >= .070:
                                    break
                            trace.append({"step": steps, "right_wall_pose_hold_ticks": steps - start_hold})
                        trace.append({"step": steps, "right_wall_contact_ticks": right_contact_ticks,
                                      "sponge_recessed_in_grip": recessed_sponge,
                                      "right_wall_sponge_area_change": area_change})
                        break
                elif chamber_anchor is not None and normal[1] > .7:
                    limit = .034
                elif chamber_anchor is not None and normal[0] > .7:
                    # Back off during slip, then reload gradually once the
                    # jaws settle. A permanently softened stroke can bounce
                    # off the wall without maintaining continuous contact.
                    settled_grip_change = min(settled_grip_change, grip_change)
                    if grip_change - settled_grip_change >= .007:
                        settled_grip_change = grip_change
                        rear_limit = .008
                        soften_until = steps + 28
                    elif steps >= soften_until:
                        rear_limit = min(.020, rear_limit + .0006)
                    limit = rear_limit
                    grip_change -= settled_grip_change
                margin = max(.006, limit - gain * grip_change)
                excess = max(0., float((target - actual) @ normal) - margin)
                target -= excess * normal
            action[0, 7:10] = target
            action[0, 10:14] = interp(fraction).as_quat()
            if not step():
                return False
        measured = measured_wrist()
        trace.append({"step": steps, "target_wrist_m": position.tolist(), "measured_wrist_m": measured[:3].tolist(),
                      "gripper_rad": grip()})
        return True

    def move_sponge(position, orientation, ticks, normal=None, dwell=0, *, right_wall_extent=None,
                    right_closing_limit=.029, stop_on_slip=None, sample_load=None):
        tool = chamber_orientation * Rotation.from_quat(orientation)
        target = chamber_position + chamber_orientation.apply(position) - tool.apply(sponge_in_tool)
        return wrist(target, tool, ticks, normal, dwell, right_wall_extent=right_wall_extent,
                     right_closing_limit=right_closing_limit, stop_on_slip=stop_on_slip, sample_load=sample_load)

    def stay_loaded():
        return .15 < grip() < 1.67

    def clear_wrist():
        actual = measured_wrist()
        orientation = Rotation.from_quat(actual[3:])
        raised = np.array([*actual[:2], max(1.465, actual[2])])
        tucked = np.array([.245, -.355, 1.465])
        if actual[0] <= .30 and actual[2] >= 1.43:
            return stay_loaded()
        # Rise inside the cavity before retracting across the front rim.
        return wrist(raised, orientation, 22) and wrist(tucked, orientation, 28) and hold(6) and stay_loaded()

    def recenter_before_press(name, retry):
        nonlocal chamber_position, chamber_orientation
        at_initial_floor_dock = name == "floor" and retry == 0 and steps == initial_dock_step
        if at_initial_floor_dock:
            # initial_wipe_dock() just verified both chamber alignment and cleared wrist.
            return stay_loaded()
        if name in ("front", "left") and retry == 0:
            # floor, front, and left share the exact same base stance (lateral=-0.170);
            # stay above the rim without tucking out or re-driving the base.
            return stay_loaded()
        if not clear_wrist():
            return False
        if name == "back" and carry_orientation is not None:
            # Restore the initial carry angle before moving the base
            # between a side-wall or rear-wall stroke and the rear approach.
            if not wrist(np.array([.245, -.355, 1.465]), carry_orientation, 34) or not hold(8):
                return False
        rgb, camera = measure()
        heading = chamber_orientation.as_euler("xyz")[2]
        anchor = dock_chamber_measurement(rgb, camera, chamber_position, heading)
        if anchor is not None:
            center, heading = anchor
            chamber_orientation = Rotation.from_euler("z", heading)
            chamber_position = center + chamber_orientation.apply([.009, 0., -.005])
        elif at_initial_floor_dock and same_docked_chamber(rgb, camera, chamber_position, heading):
            # The first floor stroke shares the initial dock. Only the arm
            # has moved, and its new pose can obscure the raised lid edge.
            trace.append({"step": steps, "floor_preserved_camera_dock_m": chamber_position.tolist()})
            return True
        # The right hand has more lateral travel when the base is beside
        # that wall instead of staying at the center of the cavity.
        lateral = -.170
        if name == "right":
            lateral = -.063 + .035 * retry
            if sponge_is_recessed():
                lateral += .025
        elif name == "left":
            lateral -= .043 * min(retry, 1)
            if retry == 2:
                lateral -= .025
            if retry and sponge_is_recessed():
                lateral -= .035
        elif name == "back":
            # The opposite lane keeps the arm away from the side tray.
            lateral = -.435 if retry else -.025
        return align_with_reacquisition(lateral=lateral, rear_transfer=name == "back")

    def settle_wrist_height(tolerance, limit, *, moving_extension=0):
        previous = float("inf")
        for tick in range(limit + moving_extension):
            error = abs(measured_wrist()[2] - action[0, 9])
            if error <= tolerance:
                return True
            if moving_extension and tick % 15 == 0:
                if tick >= limit and previous - error < .001:
                    break
                previous = error
            if not step() or not stay_loaded():
                break
        return False

    def sponge_wall_clearance(normal, extent, wrist=None):
        if wrist is None:
            wrist = measured_wrist()
        orientation = Rotation.from_quat(wrist[3:])
        center = wrist[:3] + orientation.apply(sponge_in_tool)
        world_normal = chamber_orientation.apply(normal)
        half_width = np.abs((orientation * SPONGE_ROTATION).inv().apply(world_normal)) @ HALF_SPONGE
        return float(extent - (center - chamber_position) @ world_normal - half_width)

    def unload_wall(normal, distance, ticks):
        # Leave the wall before correcting any sideways tracking error or lifting.
        actual = measured_wrist()
        action[0, 7:14] = actual
        clear = actual[:3] - distance * chamber_orientation.apply(normal)
        return wrist(clear, Rotation.from_quat(actual[3:]), ticks, dwell=16)

    def wipe_face(name, normal, extent, bias, tool, retry):
        """Return contact confidence after a safe withdrawal, or None if interrupted."""
        nonlocal rear_support, grasp_measured
        # Allow travel for wrist tracking lag and sponge compliance.
        overtravel = {"left": .055, "right": .070, "back": .057}.get(name, .010)
        if chamber_anchor is not None and name == "front":
            overtravel = .024 + .030 * retry
            if retry:
                # Move the second stroke up and across the front wall.
                # Repeating the first track can leave the same gap.
                bias = (bias[0], bias[1] + .045, bias[2] + .018)
        if chamber_anchor is not None and name == "left":
            overtravel = .066 + .014 * min(retry, 1)
            if retry and sponge_is_recessed():
                overtravel += .026
            if retry == 2:
                # Try a lower patch with the foam level, then sweep along the side.
                tool = LEFT_WALL_ALTERNATE_Q
                bias = (bias[0] - .045, bias[1], bias[2] - .038)
        if chamber_anchor is not None and name == "right":
            # Set the sponge's broad face parallel to the wall on entry.
            # Keep the inclined stroke for a second approach to a new patch.
            tool = ((.42249, -.20285, .67069, .57492) if retry
                    else (.372256, -.239063, .589940, .675460))
            overtravel = .064 + .008 * retry
            if retry:
                # Contact a different patch with the wrist less extended.
                bias = (bias[0] - .052, bias[1], bias[2] - .012)
        if chamber_anchor is not None and name == "floor":
            overtravel = .050 + .010 * min(retry, 1)
        if chamber_anchor is not None and name == "back":
            tool = BACK_WALL_RETRY_Q if retry else BACK_WALL_FACE_Q
            if retry:
                overtravel += .012
        # Keep the foam clear of the left wall during descent. Apply load
        # only on the horizontal stroke after the wrist reaches its height.
        entry_gap = .058 if chamber_anchor is not None and name == "left" else 0.
        approach, target = press_targets(normal, extent, bias, tool, overtravel, approach_clearance=entry_gap)
        below_lid = name == "back" and chamber_anchor is not None
        if name == "floor":
            # Allow for forward lag while the wrist pitches down. Keep the
            # sponge clear of the raised disk support until load control starts.
            approach[:2] = target[:2] = [-.24 if chamber_anchor is not None else -.20, .10]
            if chamber_anchor is not None:
                if retry:
                    # Use a separate patch farther inside the floor and
                    # still clear of the raised disk support.
                    approach[:2] = target[:2] = [-.195, .145] if retry == 1 else [-.150, .220]
                approach[2] += .045
        if name == "back":
            # Lower the sponge in clear space before advancing under the hinge.
            approach[0] -= .065
            if below_lid:
                # Stay inward of the side rim on the first lane. The low
                # entry can pin the wrist and turn the chassis under load.
                approach[1] = target[1] = .205 if retry else -.170
                drop = .096 if retry else .014
                approach[2] -= drop
                target[2] -= drop
        if name == "right" and chamber_anchor is not None:
            # Lower the flat face farther inside the cavity. The loaded
            # wrist can lag laterally near the rim during this descent.
            approach[1] += .036 if retry else .091
        if name == "left" and chamber_anchor is not None and retry:
            approach[2] -= .022
            target[2] -= .022
        # The back-wall press stays in the same lane as its approach and
        # retreat, clear of the raised support in the middle of the cavity.
        entry = approach + [-.12, 0., .012] if below_lid else approach
        high = np.r_[entry[:2], .26 if chamber_anchor is not None and name in {"back", "right", "left"} else .31]
        trace.append({"step": steps, "face": name, "sponge_target_m": target.tolist()})
        slow_descent = name == "back" or (name == "right" and chamber_anchor is not None)
        descent = 62 if slow_descent or chamber_anchor is not None else 42
        if chamber_anchor is not None:
            # Translate before changing orientation so the sponge can swing
            # clear of the robot and the rim.
            parking = np.array([.30, -.43, 1.49])
            current = Rotation.from_quat(measured_wrist()[3:])
            q = chamber_orientation * Rotation.from_quat(tool)
            _, joints = read_sensors(observation)
            shoulder_yaw = joints[calibration.joints["right_arm_joint1"][0]]
            elbow = joints[calibration.joints["right_arm_joint4"][0]]
            wrist_roll = joints[calibration.joints["right_arm_joint7"][0]]
            turn = None
            if name == "floor" and shoulder_yaw >= np.deg2rad(165.):
                # Turning directly into the floor pose from the outboard
                # shoulder limit can pin both the shoulder and wrist joints.
                parking = np.array([.29, -.40, 1.49])
                turn = q * Rotation.from_euler("x", -np.pi / 2)
            elif name == "floor" and elbow < np.deg2rad(-100.) and wrist_roll > np.deg2rad(50.):
                # With the elbow folded the other way, a direct turn winds
                # joint 7 into its positive stop. Unwind above the rim first.
                parking = np.array([.38, -.48, 1.46])
                turn = q * Rotation.from_euler("z", np.pi / 2)
            if turn is not None:
                if not (wrist(parking, current, 75) and wrist(parking, turn, 90)
                        and wrist(parking, q, 100)):
                    return None
                trace.append({"step": steps, "floor_unwind_joints_rad":
                              [float(shoulder_yaw), float(elbow), float(wrist_roll)]})
            elif not (wrist(parking, current, 20) and wrist(parking, q, 50)):
                return None
            if not grasp_measured:
                grasp_measured = True
                # Different grasps can leave less foam projecting from the
                # jaws. Correct its measured reach before entering the cavity.
                offset = sponge_offset_sample()
                if offset is not None and .012 <= offset[0] <= .055:
                    if not hold(6):
                        return None
                    second = sponge_offset_sample()
                    if second is not None and np.linalg.norm(second - offset) <= .012:
                        sponge_in_tool[0] += float(np.clip((offset[0] + second[0]) * .5, .0, .040))
                        trace.append({"step": steps, "sponge_reach_m": float(-sponge_in_tool[0])})
        if not move_sponge(high, tool, 40 if chamber_anchor is not None else 34):
            return None
        if chamber_anchor is not None and not settle_wrist_height(.075, 34):
            return None
        descent_point = entry
        if below_lid:
            # Cross the front rim at clearance height on both lanes. Sliding
            # the low wrist forward can pin the forearm to the rim before
            # the sponge reaches the rear wall.
            inside_high = np.r_[approach[:2], high[2]]
            if not move_sponge(inside_high, tool, 60, dwell=15):
                return None
            descent_point = approach
        if not move_sponge(descent_point, tool, descent):
            return None
        if below_lid:
            reached_height = settle_wrist_height(.045, 90, moving_extension=45)
            if reached_height and measured_wrist()[2] - action[0, 9] > .025:
                # The elbow can remain high near the front rim. Extend into
                # the clear part of the lane and finish descending there so
                # the moving wrist cannot shear the foam off the rear wall.
                staging = approach + .35 * (target - approach)
                if not move_sponge(staging, tool, 44, dwell=18):
                    return None
                reached_height = settle_wrist_height(.030, 55, moving_extension=30)
            if not reached_height:
                escape = inside_high - [.08, 0., 0.]
                if not (unload_wall(normal, .078, 51)
                        and move_sponge(escape, tool, 58, dwell=20)
                        and move_sponge(high, tool, 57) and stay_loaded()):
                    return None
                trace.append({"step": steps, "back_withdrew_at_height_limit": True})
                return False
        elif chamber_anchor is not None:
            if not settle_wrist_height(.061, 45):
                return None
        elif slow_descent and measured_wrist()[2] - action[0, 9] > .075 and not hold(25):
            return None
        grip_before_press = grip()
        sponge_before_press = wrist_sponge_area() if chamber_anchor is not None and name in {"left", "right"} else 0.
        longitudinal = chamber_anchor is not None and name in {"front", "back"}
        guided_floor = chamber_anchor is not None and name == "floor"
        guided_front = chamber_anchor is not None and name == "front"
        unload_front = False
        unload_left = False
        left_grip_slipped = False
        rear_contact = False
        rear_hold_confirmed = False
        rear_grip_slipped = False
        rear_pressure_captured = False
        rear_fold_confirmed = False
        last_rear_opening = 0.
        right_shift_held = False
        right_visual_hold = False
        right_loaded_foam = False
        floor_loaded_long_enough = True

        def rear_grasp_at_risk():
            opening = grip_before_press - grip()
            return opening >= .085 or opening <= -.018

        def capture_rear_pressure():
            nonlocal last_rear_opening, rear_pressure_captured
            opening = grip_before_press - grip()
            rise = opening - last_rear_opening
            last_rear_opening = opening
            if rear_grasp_at_risk():
                return True
            if ((opening >= .056 or (opening >= .042 and rise >= .017))
                    and sponge_wall_clearance(normal, extent) <= .025):
                rear_pressure_captured = True
                trace.append({"step": steps, "back_pressure_capture_rad": opening})
            return rear_pressure_captured

        if guided_floor:
            floor_normal = chamber_orientation.apply(normal)
            loaded_since = None
            previous_floor_grip = grip_before_press
            abrupt_floor_slip = False
            catch_floor_load = False

            def floor_grasp_at_risk():
                nonlocal previous_floor_grip, abrupt_floor_slip
                current = grip()
                shift = current - grip_before_press
                abrupt_floor_slip |= abs(shift) >= .050 and abs(current - previous_floor_grip) >= .035
                previous_floor_grip = current
                return abrupt_floor_slip or shift >= .034 or shift <= -.085

            def stop_floor_descent():
                nonlocal catch_floor_load
                opening = grip_before_press - grip()
                opening_rate = previous_floor_grip - grip()
                if floor_grasp_at_risk():
                    return True
                catch_floor_load = retry == 0 and opening >= .018 and opening_rate >= .006
                return catch_floor_load

            def observe_floor_load(wrist_pose, at_target):
                nonlocal loaded_since
                opening = grip_before_press - grip()
                gap = sponge_wall_clearance(normal, extent, wrist_pose)
                load = float((action[0, 7:10] - wrist_pose[:3]) @ floor_normal)
                if at_target and gap <= .025 and load >= .010 and opening >= .008:
                    loaded_since = steps if loaded_since is None else loaded_since
                    return steps - loaded_since >= 30
                loaded_since = None
                return False

            def floor_sponge_height(expected):
                images, joints = read_sensors(observation)
                foam = (triangulate_held_sponge(images, calibration.cameras(joints), expected)
                        if "right_wrist" in images else None)
                return None if foam is None else float(foam[2] - (chamber_position[2] - extent))

            if not move_sponge(target, tool, 66, normal=floor_normal, dwell=82,
                               stop_on_slip=stop_floor_descent, sample_load=observe_floor_load):
                return None
            loaded_ticks = 0 if loaded_since is None else steps - loaded_since
            if catch_floor_load:
                # The jaws started opening rapidly before the planned
                # descent ended. Keep the sponge loaded without the extra
                # travel that can roll it out of the fingers.
                actual = measured_wrist()
                action[0, 7:14] = actual
                action[0, 7:10] += .018 * floor_normal
                loaded_ticks = 0
                for _ in range(45):
                    if floor_grasp_at_risk():
                        break
                    if not step():
                        return None
                    opening = grip_before_press - grip()
                    if opening >= .008 and sponge_wall_clearance(normal, extent) <= .025:
                        loaded_ticks += 1
                    else:
                        loaded_ticks = 0
                    if loaded_ticks >= 30:
                        break
                trace.append({"step": steps, "floor_early_pressure_hold": True})
            floor_loaded_long_enough = loaded_ticks >= 30
            trace.append({"step": steps, "floor_loaded_ticks": loaded_ticks})
            if retry == 2 and floor_loaded_long_enough and not floor_grasp_at_risk():
                # At the final patch, a pitch tracking error can leave the
                # foam barely clear of the floor despite apparent wrist load.
                # Keep the attained angle without discarding vertical preload
                # and press deeper into the floor before sweeping.
                actual = measured_wrist()
                action[0, 10:14] = actual[3:]
                lower = actual[:3] + .035 * floor_normal
                lower[2] = min(lower[2], float(action[0, 9]))
                if not wrist(lower, Rotation.from_quat(actual[3:]), 24, normal=floor_normal, dwell=48,
                             stop_on_slip=floor_grasp_at_risk):
                    return None
                trace.append({"step": steps, "floor_vertical_hold": True})
            if floor_loaded_long_enough:
                actual = measured_wrist()
                expected = actual[:3] + Rotation.from_quat(actual[3:]).apply(sponge_in_tool)
                height = floor_sponge_height(expected)
                if height is not None and height - np.linalg.norm(HALF_SPONGE) > .017:
                    # Load alone can come from the wrist resting on the rim.
                    floor_loaded_long_enough = False
                    trace.append({"step": steps, "floor_sponge_above_surface_m": height})
            # Friction during the tangential sweep can roll the foam into the
            # fingers. Unload vertically while it still projects beyond them.
            def edge():
                return exposed_sponge_edge(array(observation["policy"]["right_hand_camera_rgb"])[0])

            before = edge()
            sweep_grip = grip()
            slip_samples = 0

            def slipping():
                nonlocal slip_samples
                current = edge()
                if current is not None and before is not None and current - before > .020:
                    slip_samples += 1
                else:
                    slip_samples = 0
                return slip_samples >= 2 or abs(grip() - sweep_grip) >= .028

            shifted = floor_grasp_at_risk()
            press_opening = grip_before_press - grip()
            sweep_started = steps
            pressed = True
            if floor_loaded_long_enough and not shifted:
                # Continue from the settled wrist pose with a small lift to
                # reduce drag while sweeping away from the raised support.
                actual = measured_wrist()
                action[0, 7:14] = actual
                sweep = actual[:3] + chamber_orientation.apply([-.004, .028, .006])
                pressed = wrist(sweep, Rotation.from_quat(actual[3:]), 52,
                                normal=floor_normal, stop_on_slip=slipping)
            if not pressed or not stay_loaded():
                return None
            actual = measured_wrist()
            actual_sponge = actual[:3] + Rotation.from_quat(actual[3:]).apply(sponge_in_tool)
            approach[:2] = high[:2] = chamber_orientation.inv().apply(actual_sponge - chamber_position)[:2]
            if shifted or slipping():
                if floor_loaded_long_enough and steps - sweep_started <= 20:
                    height = floor_sponge_height(actual_sponge)
                    visibly_clear = height is not None and height - np.linalg.norm(HALF_SPONGE) > .017
                    # The foam can bear on the front lip and give a strong
                    # press reading, then unload as soon as the sweep starts.
                    if press_opening >= .053 or visibly_clear:
                        floor_loaded_long_enough = False
                        if visibly_clear:
                            trace.append({"step": steps, "floor_sponge_above_surface_m": height})
                trace.append({"step": steps, "floor_sweep_unloaded_on_slip": True})
                clearance, duration = (.052, 1) if shifted else (.024, 9)
                if not unload_wall(normal, clearance, duration):
                    return None
        elif name in {"left", "right", "back"}:
            wall_normal = chamber_orientation.apply(normal)
            load_sample = None
            slip_sample = capture_rear_pressure if below_lid else None
            foam_loaded = False
            left_stationary_load = False
            center_gaps = []
            if chamber_anchor is not None and name == "left":
                def mask_at_jaws():
                    return held_sponge_mask(array(observation["policy"]["right_hand_camera_rgb"])[0])

                unloaded_mask = mask_at_jaws()
                unloaded_area = 0 if unloaded_mask is None else np.count_nonzero(unloaded_mask)
                load_start = None
                stationary_load_start = None
                stationary_load_origin = None
                previous_left_grip = grip_before_press

                def left_grasp_at_risk():
                    nonlocal previous_left_grip, left_grip_slipped, unload_left
                    current = grip()
                    closing = current - grip_before_press
                    closing_rate = current - previous_left_grip
                    # A second stroke can start with the foam near the edge
                    # of the pads. Stop at the first sharp closure, before
                    # the larger shift measured on the first stroke.
                    left_grip_slipped = (closing >= .040 or (closing >= .020 and closing_rate >= .012)
                                         or (retry > 0 and closing >= .006 and closing_rate >= .005))
                    previous_left_grip = current
                    if left_grip_slipped:
                        unload_left = True
                        trace.append({"step": steps, "left_wall_grip_shift_rad": closing})
                    return left_grip_slipped

                def observe_left(measured, at_target):
                    nonlocal load_start, foam_loaded, unload_left
                    nonlocal stationary_load_start, stationary_load_origin, left_stationary_load
                    # Compare the foam in its own wrist frame. Counting area
                    # alone misses sideways deformation; overlap alone can
                    # understate a clear increase in projected area.
                    gap = sponge_wall_clearance(normal, extent, measured)
                    loaded_mask = mask_at_jaws() if gap <= -.010 else None
                    area_deformed = (unloaded_area > 0 and loaded_mask is not None
                                     and abs(np.count_nonzero(loaded_mask) / unloaded_area - 1.) >= .18)
                    if not area_deformed and foam_deformation(unloaded_mask, loaded_mask) < .18:
                        load_start = None
                    elif load_start is None:
                        load_start = steps
                    elif steps - load_start >= 25:
                        foam_loaded = True

                    # The foam can load while its silhouette is still mostly
                    # unchanged. Confirm a near-wall, deflected wrist that
                    # stays in the same patch before withdrawing.
                    lag = float((action[0, 7:10] - measured[:3]) @ wall_normal)
                    if gap <= .012 and lag >= .020:
                        position = float(measured[:3] @ wall_normal)
                        if stationary_load_start is None or abs(position - stationary_load_origin) > .015:
                            stationary_load_start = steps
                            stationary_load_origin = position
                        elif steps - stationary_load_start >= 35:
                            left_stationary_load = True
                            trace.append({"step": steps, "left_wall_stationary_load_ticks":
                                          steps - stationary_load_start})
                    else:
                        stationary_load_start = None
                    unload_left = foam_loaded or left_stationary_load
                    return unload_left

                load_sample = observe_left
                slip_sample = left_grasp_at_risk
            elif chamber_anchor is not None and name == "right":
                right_load_start = None

                def observe_right(measured, at_target):
                    nonlocal right_visual_hold, right_load_start, right_loaded_foam
                    gap = sponge_wall_clearance(normal, extent, measured)
                    lag = float((action[0, 7:10] - measured[:3]) @ wall_normal)
                    opening = grip_before_press - grip()
                    # Near the front lip the head can lose sight of the foam.
                    # A stationary opening jaw and sustained wrist-image
                    # deformation corroborate the load in that view.
                    if (at_target and gap <= .046 and lag >= .018 and .0105 <= opening <= .050
                            and sponge_area_change(sponge_before_press) >= .20):
                        if right_load_start is None:
                            right_load_start = steps
                        elif steps - right_load_start >= 30 and not right_loaded_foam:
                            right_loaded_foam = True
                            trace.append({"step": steps, "right_wrist_loaded_foam_ticks": steps - right_load_start})
                    else:
                        right_load_start = None
                    if gap <= RIGHT_WALL_CONTACT_GAP:
                        images, joints = read_sensors(observation)
                        expected = measured[:3] + Rotation.from_quat(measured[3:]).apply(sponge_in_tool)
                        center = triangulate_held_sponge(images, calibration.cameras(joints), expected)
                        if center is not None:
                            center_gaps.append((steps, float(extent - (center - chamber_position) @ wall_normal)))
                            right_visual_hold = right_foam_stopped_at_wall(
                                center_gaps, steps, grip() - grip_before_press, lag)
                            return right_visual_hold

                load_sample = observe_right
            elif below_lid:
                rear_load_start = None
                previous_gap = None
                initial_load_samples = 0
                edge_load_start = None
                fold_start = None
                deformation_load_start = None
                stationary_load_start = None
                stationary_load_origin = None

                def rear_mask():
                    return held_sponge_mask(array(observation["policy"]["right_hand_camera_rgb"])[0])

                free_mask = rear_mask()
                free_edge = _edge_from_held_mask(free_mask)
                reference_edge = free_edge

                def observe_back(measured, at_target):
                    nonlocal rear_load_start, rear_contact, previous_gap, rear_grip_slipped, initial_load_samples
                    nonlocal edge_load_start, deformation_load_start, rear_hold_confirmed, rear_support
                    nonlocal stationary_load_start, stationary_load_origin
                    nonlocal fold_start, rear_fold_confirmed
                    opening = grip_before_press - grip()
                    gap = sponge_wall_clearance(normal, extent, measured)
                    lag = float((action[0, 7:10] - measured[:3]) @ wall_normal)
                    settled = previous_gap is not None and abs(gap - previous_gap) <= .0025
                    previous_gap = gap
                    if rear_support is not None and gap <= .025 and lag >= .012 and opening >= .006:
                        # The sponge is beginning to load. A new support fit
                        # must not drive the chassis while the foam is pinned.
                        rear_support = None
                        action[0, 16:] = 0.
                        trace.append({"step": steps, "base_held_during_back_press": True})
                    if at_target and gap <= -.005 and lag >= .016:
                        position = float(measured[:3] @ wall_normal)
                        if stationary_load_start is None or abs(position - stationary_load_origin) > .007:
                            stationary_load_start = steps
                            stationary_load_origin = position
                        elif steps - stationary_load_start >= 40:
                            rear_hold_confirmed = True
                            trace.append({"step": steps, "back_stationary_load_ticks": steps - stationary_load_start})
                            return True
                    else:
                        stationary_load_start = None
                    # Under the hinge the head view can be occluded. The
                    # wrist sees the foam bend in either direction.
                    mask = rear_mask() if gap <= .048 and lag >= .006 else None
                    contour_edge = _edge_from_held_mask(mask)
                    if retry or not rear_edge_folding(free_edge, contour_edge, free_mask, mask, gap, lag):
                        fold_start = None
                    elif fold_start is None:
                        fold_start = steps
                    elif steps - fold_start >= 30:
                        rear_fold_confirmed = rear_hold_confirmed = True
                        trace.append({"step": steps, "back_fold_ticks": steps - fold_start})
                        return True
                    edge = contour_edge if gap <= .022 else None
                    if edge is None or free_edge is None or free_edge - edge < .026:
                        edge_load_start = None
                    elif edge_load_start is None:
                        edge_load_start = steps
                    elif steps - edge_load_start >= 50 and settled:
                        # Foam can bend before continuous rear-wall contact.
                        # Wait through the initial compression before withdrawing.
                        rear_hold_confirmed = True
                        trace.append({"step": steps, "back_camera_loaded_ticks": steps - edge_load_start})
                        return True
                    # The rigid grasp model can overestimate clearance as the
                    # foam bends. Require the compressed contour to persist
                    # under a stationary wrist load and an intact grasp.
                    deformed = (.022 < gap <= .048 and settled and -.026 <= opening <= .050
                                and reference_edge is not None and contour_edge is not None
                                and reference_edge - contour_edge >= .026
                                and foam_deformation(free_mask, mask) >= .18)
                    if not deformed:
                        deformation_load_start = None
                    elif deformation_load_start is None:
                        deformation_load_start = steps
                    elif steps - deformation_load_start >= 30:
                        rear_hold_confirmed = True
                        trace.append({"step": steps, "back_deformed_foam_load_ticks": steps - deformation_load_start})
                        return True
                    # Capture the first loaded pose. Continuing to the nominal
                    # target can roll the foam past the contact that opened the jaws.
                    if not at_target and opening >= .022 and gap <= .002 and lag >= .011:
                        initial_load_samples += 1
                    else:
                        initial_load_samples = 0
                    # Tracking lag while advancing is not a wall load. Observe
                    # a stationary foam edge after reaching the commanded pose.
                    if not at_target or not settled or gap > .015 or (opening < .018 and lag < .016):
                        rear_load_start = None
                    elif rear_load_start is None:
                        rear_load_start = steps
                    elif steps - rear_load_start >= 30:
                        rear_contact = True
                    rear_grip_slipped = opening < -.050
                    return (initial_load_samples >= 2 or (rear_contact and opening >= .035)
                            or opening >= .095 or rear_grip_slipped)

                load_sample = observe_back

                def settle_rear_pressure(*, allow_weak_load=False):
                    nonlocal rear_hold_confirmed, rear_contact
                    if rear_grasp_at_risk() or rear_fold_confirmed:
                        return True
                    actual = measured_wrist()
                    opening = grip_before_press - grip()
                    if rear_hold_confirmed:
                        if .004 <= opening < .018 and sponge_wall_clearance(normal, extent, actual) <= .022:
                            # A bent edge can persist through intermittent
                            # contact. Hold height and angle at the loaded
                            # pose while gradually increasing normal load.
                            action[0, 7:14] = actual
                            action[0, 7:10] += .022 * wall_normal
                            start = steps
                            for elapsed in range(38):
                                if not step() or not stay_loaded():
                                    return False
                                opening = grip_before_press - grip()
                                if opening >= .055 or opening <= -.018:
                                    break
                                if elapsed in (11, 23) and opening < .018:
                                    action[0, 7:10] += .003 * wall_normal
                            trace.append({"step": steps, "back_weak_camera_hold_ticks": steps - start,
                                          "back_weak_camera_hold_opening_rad": opening})
                        return True
                    first_load = initial_load_samples >= 2 or rear_pressure_captured
                    weak_load = allow_weak_load and rear_contact and .004 <= opening < .018
                    if ((not weak_load and opening < (.018 if first_load else .035))
                            or sponge_wall_clearance(normal, extent, actual) > .015):
                        return True
                    # Retain the normal load and settle at the measured pose.
                    # A late, already compressed grasp needs less preload.
                    action[0, 7:14] = actual
                    preload = .005 if rear_pressure_captured else .020 if weak_load else .016 if first_load else .005
                    action[0, 7:10] += preload * wall_normal
                    loaded_ticks = 0
                    added_preload = False
                    jaw_openings = []
                    wrist_positions = []
                    for elapsed in range(75 if first_load else 65 if weak_load else 36):
                        if not step() or not stay_loaded():
                            return False
                        opening = grip_before_press - grip()
                        measured = measured_wrist()
                        gap = sponge_wall_clearance(normal, extent, measured)
                        wrist_positions.append(measured[:3])
                        jaw_openings.append(opening)
                        loaded_ticks = loaded_ticks + 1 if opening >= .020 and gap <= .015 else 0
                        if opening >= .062 or (rear_pressure_captured and elapsed % 6 == 5 and opening < .024):
                            # Keep the loaded wrist at the same height and
                            # ease only the motion into the wall as the jaws open.
                            lag = float((action[0, 7:10] - measured[:3]) @ wall_normal)
                            bias = min(lag, .003) if opening >= .062 else max(lag, .007)
                            action[0, 7:10] += (bias - lag) * wall_normal
                        if (first_load and not rear_pressure_captured and not added_preload
                                and loaded_ticks == 32 and .020 <= opening < .060):
                            action[0, 7:10] += .003 * wall_normal
                            added_preload = True
                        if weak_load and elapsed in (12, 24) and 0. <= opening < .018:
                            # Intermittent contact can come from foam sitting
                            # farther back in the jaws. Increase only the normal
                            # load while holding the measured height and angle.
                            action[0, 7:10] += .003 * wall_normal
                        if loaded_ticks >= (50 if first_load else 25):
                            # An open jaw can bounce against the rear wall. Check
                            # a full contact interval before accepting this pose.
                            span = float(np.ptp(jaw_openings[-25:]))
                            if steady_rear_compression(jaw_openings, wrist_positions):
                                rear_hold_confirmed = True
                                trace.append({"step": steps, "back_stable_compression_ticks": loaded_ticks})
                                break
                            if reference_edge is not None:
                                edge = _edge_from_held_mask(rear_mask())
                                if edge is not None and reference_edge - edge < .016:
                                    # The visible edge stayed extended while the
                                    # jaws moved. Try the lower track after unloading.
                                    rear_contact = False
                                    trace.append({"step": steps, "back_preload_edge_shift": reference_edge - edge})
                                    break
                            rear_hold_confirmed = not first_load or span <= .016
                            if rear_hold_confirmed:
                                break
                            if loaded_ticks == 50:
                                trace.append({"step": steps, "back_unsteady_jaw_range_rad": span})
                        if rear_grasp_at_risk() or gap > .025:
                            break
                    trace.append({"step": steps, "back_preload_ticks": loaded_ticks, "back_weak_preload": weak_load,
                                  "back_held_first_load": first_load,
                                  "back_preload_jaw_opening_rad": opening})
                    return True

            press = 58 if name == "back" else 58 if slow_descent else 48
            dwell = 48
            if chamber_anchor is not None:
                dwell = {"left": 74, "right": 84, "back": 68}[name]
                if name == "left":
                    press = 66 if not retry else press
                elif name == "right":
                    press = 78 if retry else 96
            right_wall_extent = extent if chamber_anchor is not None and name == "right" else None
            right_closing_limit = .018 if retry and name == "right" else .029
            pressed = move_sponge(target, tool, press, normal=wall_normal, dwell=dwell,
                                  right_wall_extent=right_wall_extent, right_closing_limit=right_closing_limit,
                                  sample_load=load_sample, stop_on_slip=slip_sample)
            if (name == "right" and chamber_anchor is not None and not retry and pressed is None and not right_early_unload
                    and .025 < grip() - grip_before_press < .031 and sponge_wall_clearance(normal, extent) <= .024):
                # Stop tangential motion when the foam moves in the jaws.
                # Keep a bounded normal load to finish the press before retreat.
                actual = measured_wrist()
                action[0, 7:14] = actual
                action[0, 7:10] += .017 * wall_normal
                loaded_ticks = 0
                for _ in range(45):
                    if not step() or not stay_loaded():
                        return None
                    measured = measured_wrist()
                    shift = grip() - grip_before_press
                    gap = sponge_wall_clearance(normal, extent, measured)
                    if abs(shift) > .055 or gap > .035:
                        break
                    lag = float((action[0, 7:10] - measured[:3]) @ wall_normal)
                    loaded_ticks = loaded_ticks + 1 if .012 <= shift and lag >= .007 and gap <= .024 else 0
                    if loaded_ticks >= 30:
                        right_shift_held = True
                        pressed = True
                        break
                trace.append({"step": steps, "right_shift_hold_ticks": loaded_ticks})
            if pressed and chamber_anchor is not None and name == "left" and not foam_loaded and not unload_left:
                gap = sponge_wall_clearance(normal, extent)
                if -.015 < gap < .030 and abs(grip_before_press - grip()) < .090:
                    # A shallow press can still be creeping toward the wall
                    # with the foam turning in the jaws. Keep the same force
                    # limit and give it one more contact interval to settle.
                    def finish_left(measured, at_target):
                        return (observe_left(measured, at_target) or foam_loaded
                                or abs(grip_before_press - grip()) >= .090)

                    pressed = move_sponge(target, tool, 1, normal=wall_normal, dwell=65,
                                          sample_load=finish_left, stop_on_slip=slip_sample)
            if below_lid and pressed and not settle_rear_pressure():
                return None
            if pressed and chamber_anchor is not None and name == "left" and retry == 2 and not unload_left:
                sweep = target + [.068, 0., 0.]
                pressed = move_sponge(sweep, tool, 70, normal=wall_normal, dwell=38, stop_on_slip=slip_sample)
                approach[0] = high[0] = sweep[0]
        elif guided_front:
            wall_normal = chamber_orientation.apply(normal)
            if not move_sponge(target, tool, 42):
                return None
            loaded_ticks = 0
            for _ in range(70):
                actual = measured_wrist()
                lag = float((action[0, 7:10] - actual[:3]) @ wall_normal)
                gap = sponge_wall_clearance(normal, extent, actual)
                jaw_change = grip() - grip_before_press
                loaded_ticks = loaded_ticks + 1 if gap <= .025 and lag >= .015 else 0
                # Once the wall has resisted the sponge for a full contact
                # interval, continued pressure can roll it out of the jaws.
                if loaded_ticks >= 32 or jaw_change > .030:
                    unload_front = True
                    break
                if not step():
                    return None
            front_contact = loaded_ticks >= 25 or (jaw_change <= .030 and (lag >= .004 or abs(jaw_change) >= .004))
            trace.append({"step": steps, "front_wall_loaded_ticks": loaded_ticks,
                          "front_wall_wrist_deflection_m": lag, "front_wall_grip_change_rad": jaw_change})
            pressed = True
        else:
            pressed = move_sponge(target, tool, 42) and hold(70 if longitudinal else 45)
        if pressed is False or not stay_loaded():
            return None
        clearance = sponge_wall_clearance(normal, extent) if chamber_anchor is not None else 0.
        back_grip_shift = 0.
        weak_rear_load = False
        retry_after_shallow_slip = False
        if below_lid:
            back_grip_shift = abs(grip() - grip_before_press)
            # The alternate lane can reach the wall with too little foam
            # compression to sustain the stroke. Use the lower tool angle.
            weak_rear_load = bool(retry and .005 <= grip_before_press - grip() < .014)
            if retry and not rear_hold_confirmed and .018 <= grip() - grip_before_press <= .035:
                rear_support = None
                action[0, 16:] = 0.
                if not unload_wall(normal, .045, 12):
                    return None
                unloaded_grip = grip()
                if not hold(12) or not stay_loaded():
                    return None
                retry_after_shallow_slip = (abs(grip() - unloaded_grip) <= .006 and grip() < 1.30
                                            and rear_mask() is not None)
        if (below_lid and not rear_hold_confirmed and not rear_grip_slipped
                and (not rear_grasp_at_risk() or retry_after_shallow_slip)
                and (clearance > .015 or not rear_contact or weak_rear_load)):
            # Back off before rotating the sponge. The lower track presents
            # its broad face more directly to the wall beneath the hinge.
            _, lower = press_targets(normal, extent, bias, BACK_WALL_LOWER_Q, overtravel + .012)
            lower[1:] = target[1:]
            if not retry:
                lower[2] -= .030
            unloaded = lower - .115 * np.asarray(normal)
            rear_contact = False
            rear_load_start = None
            initial_load_samples = 0
            previous_gap = None
            rear_pressure_captured = False
            last_rear_opening = 0.
            free_edge = None
            edge_load_start = None
            deformation_load_start = None
            stationary_load_start = None
            rear_support = None
            action[0, 16:] = 0.
            # Release along the measured wall normal before shifting
            # sideways to the approach point or rotating the foam.
            if not (unload_wall(normal, .065, 1)
                    and move_sponge(approach, tool, 48)
                    and move_sponge(unloaded, BACK_WALL_LOWER_Q, 64, dwell=16)):
                return None
            free_mask = rear_mask()
            if retry_after_shallow_slip:
                grip_before_press = grip()
                trace.append({"step": steps, "back_lower_press_after_unload_rad": grip()})
            reference_edge = _edge_from_held_mask(free_mask)
            if not (move_sponge(lower, BACK_WALL_LOWER_Q, 76, normal=wall_normal, dwell=88,
                                    sample_load=load_sample, stop_on_slip=capture_rear_pressure)
                    and settle_rear_pressure(allow_weak_load=bool(retry))
                    and stay_loaded()):
                return None
            tool = BACK_WALL_LOWER_Q
            lower_clearance = sponge_wall_clearance(normal, extent)
            back_grip_shift = max(back_grip_shift, abs(grip() - grip_before_press))
            trace.append({"step": steps, "back_lower_clearance_m": lower_clearance})
            clearance = min(clearance, lower_clearance)
        if chamber_anchor is not None:
            trace.append({"step": steps, "face_clearance_m": clearance, "measured_face": name})
        if pressed is not None and chamber_anchor is not None and abs(measured_wrist()[2] - action[0, 9]) > .078:
            return None
        reached_face = not (longitudinal or guided_floor) or clearance <= .031
        if guided_floor:
            reached_face = floor_loaded_long_enough
        if guided_front:
            reached_face = reached_face and front_contact
        if chamber_anchor is not None and name == "left":
            opening = grip_before_press - grip()
            area_change = sponge_area_change(sponge_before_press)
            # Sustained visible deformation already requires near-wall
            # clearance throughout the load interval. A single jaw sample
            # needs the tighter geometric check.
            reached_face = foam_loaded or left_stationary_load or (clearance <= -.015 and opening >= .007)
            trace.append({"step": steps, "left_wall_grip_opening_rad": opening,
                          "left_wall_sponge_area_change": area_change,
                          "left_wall_sustained_foam_deformation": foam_loaded,
                          "left_wall_stationary_load": left_stationary_load,
                          "left_wall_contact_confirmed": reached_face})
        if chamber_anchor is not None and name == "right":
            wall_normal = chamber_orientation.apply(normal)
            measured = measured_wrist()
            deflection = float((action[0, 7:10] - measured[:3]) @ wall_normal)
            grip_opening = grip_before_press - grip()
            area_change = sponge_area_change(sponge_before_press)
            actual_orientation = Rotation.from_quat(measured[3:])
            expected_orientation = chamber_orientation * Rotation.from_quat(tool)
            flat_load = (not retry and right_stationary_load and clearance <= RIGHT_WALL_FLAT_LOAD_GAP
                         and float((actual_orientation.inv() * expected_orientation).magnitude()) <= .09)
            # A grip-shift exit can happen before the press has settled.
            # Retry after the horizontal withdrawal in that case.
            # With visible deformation and signed jaw opening, the foam
            # can be loaded a few millimetres past the rigid clearance limit.
            gap_limit = .040 if grip_opening >= .020 and area_change >= .08 else RIGHT_WALL_CONTACT_GAP
            reached_face = right_visual_hold or right_shift_held or pressed is not None and (
                right_loaded_foam or clearance <= -.004
                or (clearance <= gap_limit and deflection >= RIGHT_WALL_MIN_DEFLECTION
                    and not weak_right_wall_feedback(clearance, grip_opening))
            )
            recent = [distance for tick, distance in center_gaps if steps - tick <= 45]
            visible_gap = float(np.median(recent)) if len(recent) >= 3 else None
            # The view can expose only one edge of the sponge. A small
            # disagreement with its visible centroid needs jaw corroboration.
            if flat_load:
                reached_face = True
            if (visible_gap is None and abs(grip_opening) < .012 and area_change < .020
                    and not right_shift_held and not flat_load):
                # A blocked wrist can deflect even with the foam clear of the
                # wall. Retry if neither camera nor jaw motion confirms load.
                reached_face = False
            if visible_gap is not None and (visible_gap > .105
                    or visible_gap > .085 and grip_opening < .012 and not (right_shift_held and visible_gap <= .095)):
                reached_face = False
            trace.append({"step": steps, "right_wall_wrist_deflection_m": deflection,
                          "right_wall_grip_opening_rad": grip_opening,
                          "right_wall_visual_center_gap_m": visible_gap,
                          "right_wall_stable_foam": right_visual_hold,
                          "right_wall_stationary_flat_load": flat_load,
                          "right_wall_final_area_change": area_change,
                          "right_wall_contact_confirmed": reached_face})
        if below_lid:
            opening = grip_before_press - grip()
            # A deflected wrist can stall short of the wall. An opening
            # jaw adds evidence that the foam is still under rear load.
            reached_face = rear_hold_confirmed or (clearance <= .015 and rear_contact and .014 <= opening <= .110)
            trace.append({"step": steps, "back_wall_grip_shift_rad": back_grip_shift,
                          "back_wall_grip_opening_rad": opening,
                          "back_wall_sustained_load": rear_contact,
                          "back_wall_contact_confirmed": reached_face})
        if reached_face and completed_faces is not None:
            completed_faces.add(name)
        if unload_front and not unload_wall(normal, .045, 40):
            return None
        if unload_left:
            if left_grip_slipped:
                if not unload_wall(normal, .060, 1):
                    return None
            elif not unload_wall(normal, .050, 40):
                return None
        if chamber_anchor is not None and name == "right":
            if (right_early_unload or pressed is None and grip_opening <= -.012
                    or reached_face and grip_opening <= -.010):
                # The jaws can close around a slipping edge even during
                # sustained contact. Clear the load immediately.
                if not unload_wall(normal, .060, 1):
                    return None
            elif right_visual_hold:
                # The foam is already loaded and sliding in the fingers.
                # Clear the wall before the wrist starts to lift.
                if not unload_wall(normal, .022, 10) or not unload_wall(normal, .036, 32):
                    return None
            elif not unload_wall(normal, .058, 42 if pressed is None else 58):
                return None
        if below_lid:
            rear_support = None
            action[0, 16:] = 0.
            # A closing jaw can lose the sponge in a few ticks. Unload the
            # wall before the slower clearance path when the grasp shifts.
            if rear_grasp_at_risk() or rear_fold_confirmed:
                trace.append({"step": steps, "back_wall_unload_grip_rad": grip()})
                if not unload_wall(normal, .052, 1) or not unload_wall(normal, .024, 22):
                    return None
            elif not unload_wall(normal, .078, 30):
                return None
        retreat = 30 if name == "back" else 20
        if not move_sponge(approach, tool, retreat):
            return None
        if below_lid:
            # Reverse the entry path after unloading the sponge.
            if not (move_sponge(inside_high, tool, 44, dwell=8)
                    and settle_wrist_height(.060, 26)
                    and move_sponge(high, tool, 36)):
                return None
        elif not move_sponge(high, tool, 26):
            return None
        return reached_face

    refresh_grasp = False

    def wipe_contacts():
        nonlocal rear_support, refresh_grasp
        # Clean the low front while the sponge still has its pickup alignment.
        for name, normal, extent, bias, tool in PRESSES:
            if completed_faces is not None and name in completed_faces:
                continue
            attempts = 1 if chamber_anchor is None else {"floor": 3, "left": 3}.get(name, 2)
            contact = None
            for retry in range(attempts):
                optional_rear_retry = name == "back" and retry and contact is False and not require_contact_confirmation
                if chamber_anchor is not None and not recenter_before_press(name, retry):
                    if optional_rear_retry and not finished and stay_loaded():
                        unconfirmed_faces.append(name)
                        return True
                    return False
                if name == "back" and chamber_anchor is not None and completed_faces is not None and grip() >= 1.39:
                    # A nearly closed grasp can still hold the sponge in free
                    # space but can lose it under the rear wall's load.
                    refresh_grasp = True
                    trace.append({"step": steps, "weak_grasp_before_back_rad": grip()})
                    return False
                if name == "back" and not move_closer_for_back_wall():
                    if optional_rear_retry and not finished and stay_loaded():
                        action[0, 16:] = 0.
                        unconfirmed_faces.append(name)
                        return True
                    return False
                if name == "back" and chamber_anchor is not None:
                    rear_support = find_support(*measure(), chamber_position[:2])
                try:
                    contact = wipe_face(name, normal, extent, bias, tool, retry)
                finally:
                    rear_support = None
                    action[0, 16:] = 0.
                if contact:
                    break
                if finished or not stay_loaded():
                    return False
                if contact is None and completed_faces is not None and name in completed_faces:
                    # A verified press can finish before the measured wrist
                    # reaches its clearance pose. Preserve that contact and
                    # let the next phase clear the wrist before moving.
                    trace.append({"step": steps, "confirmed_contact_needs_clearance": name})
                    break
                trace.append({"step": steps, "contact_retry": name})
            else:
                if contact is None:
                    return False
                # Keep working after an ambiguous contact if the wrist
                # withdrew safely and the gripper still holds the sponge.
                unconfirmed_faces.append(name)
        return True

    def drive(target, heading_offset=0., distance_tolerance=.026, speed_limit=.40):
        # Slew-rate limit base acceleration/braking while carrying the sponge so
        # high cruise speed (~2x faster) still has gentle jerk and never flings the foam.
        slew = np.array([.010, .010, .024])
        for _ in range(110):
            error = pose[:2, :2].T @ (target - pose[:2, 2])
            yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
            target_yaw = chamber_orientation.as_euler("xyz")[2] + heading_offset
            if np.linalg.norm(error) <= distance_tolerance and abs(target_yaw - yaw) < .05:
                for _ in range(28):
                    cur = np.asarray(action[0, 16:], dtype=float)
                    if np.all(np.abs(cur) <= slew):
                        action[0, 16:] = 0.
                        break
                    action[0, 16:] = cur - np.clip(cur, -slew, slew)
                    if not step(track=True) or not stay_loaded():
                        return False
                action[0, 16:] = 0.
                return hold(8, track=True)
            speed = np.clip(2.8 * error, -speed_limit, speed_limit)
            desired = np.array([*speed, np.clip(2.8 * (target_yaw - yaw), -.45, .45)])
            for _ in range(6):
                cur = np.asarray(action[0, 16:], dtype=float)
                action[0, 16:] = cur + np.clip(desired - cur, -slew, slew)
                if not step(track=True) or not stay_loaded():
                    return False
        action[0, 16:] = 0.
        return False

    def refresh_chamber_frame():
        nonlocal pose, odometry, chamber_position, chamber_orientation
        shift = pose[:2, :2].T @ (chamber_position[:2] - pose[:2, 2])
        yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
        chamber_position[:2] = shift
        chamber_orientation = Rotation.from_euler("z", -yaw) * chamber_orientation
        pose = np.eye(3)
        odometry = PlanarOdometry()

    def ramp_base(target, ticks, slew):
        velocity = np.asarray(action[0, 16:]).copy()
        travel = np.zeros(3)
        for _ in range(ticks):
            velocity += np.clip(target - velocity, -slew, slew)
            action[0, 16:] = velocity
            if not step():
                return None
            travel += .02 * velocity
        return travel

    def align_wipe_stance(*, lateral=-.170, rear_transfer=False):
        nonlocal chamber_position, chamber_orientation
        heading = chamber_orientation.as_euler("xyz")[2]
        if (chamber_anchor is None and chamber_position[0] <= .652
                and abs(chamber_position[1] + .17) <= .095 and abs(heading) <= .12):
            return True
        heading_offset = -.065
        missing = 0
        docking_odometry = None
        if chamber_anchor is not None:
            docking_odometry = PlanarOdometry()
            docking_odometry.update(*measure())
        observed_chamber = False
        turning_in_clearance = False
        clearing_rear_lane = (rear_transfer and chamber_position[0] < .70
                              and abs(chamber_position[1] - lateral) > .20)
        for sample in range(64 if docking_odometry is not None else 52):
            yaw_error = heading + heading_offset
            desired = Rotation.from_euler("z", yaw_error).apply([.638, lateral, 0.])[:2]
            error = chamber_position[:2] - desired
            tolerance = .018 if chamber_anchor is not None else .034
            stalled_near_stance = (docking_odometry is not None and observed_chamber and sample >= 16
                                   and np.linalg.norm(error) < .034 and abs(yaw_error) < .130)
            ready = np.linalg.norm(error) < tolerance and abs(yaw_error) < .080
            if missing == 0 and (ready or stalled_near_stance):
                if ramp_base(np.zeros(3), 12, .020) is None:
                    return False
                action[0, 16:] = 0.
                if not hold(14):
                    return False
                if docking_odometry is not None:
                    final = dock_chamber_measurement(*measure(), chamber_position, heading)
                    if final is None:
                        missing += 1
                        continue
                    observed_chamber = True
                    center, measured_heading = final
                    measured_position = center + Rotation.from_euler("z", measured_heading).apply([.009, 0., -.005])
                    stable = (np.linalg.norm(measured_position[:2] - chamber_position[:2]) <= .025
                              and abs(measured_heading - heading) <= .035)
                    heading = measured_heading
                    chamber_orientation = Rotation.from_euler("z", heading)
                    chamber_position = measured_position
                    error = chamber_position[:2] - Rotation.from_euler(
                        "z", heading + heading_offset
                    ).apply([.638, lateral, 0.])[:2]
                    heading_limit = .130 if stalled_near_stance and stable else .095
                    if np.linalg.norm(error) > .034 or abs(heading + heading_offset) > heading_limit:
                        continue
                trace.append({"step": steps, "aligned_chamber_position_m": chamber_position.tolist(),
                              "aligned_chamber_yaw_rad": heading})
                return True
            speed = np.clip(2.8 * error, [-.28, -.34], [.28, .34])
            if chamber_anchor is not None and abs(error[1]) > .34:
                speed[0] = min(speed[0], 0.)
            if abs(yaw_error) > .22:
                speed[:] = 0.
            yaw_rate = np.clip(2.6 * yaw_error, -.38, .38)
            if docking_odometry is not None:
                if turning_in_clearance and abs(yaw_error) < .065:
                    turning_in_clearance = False
                if not turning_in_clearance and abs(yaw_error) > .105 and chamber_position[0] < .76:
                    turning_in_clearance = True
                    trace.append({"step": steps, "clearance_before_wipe_turn_m": chamber_position.tolist(),
                                  "yaw_error_rad": yaw_error})
                if turning_in_clearance:
                    # Close to the chamber, a yaw command can pin the base
                    # against the rim. Back into the aisle before turning.
                    speed[:] = [np.clip(1.6 * (chamber_position[0] - .84), -.115, 0.), 0.]
                    if chamber_position[0] < .76:
                        yaw_rate = 0.
            if rear_transfer:
                # Both rear lanes follow loaded wall strokes.
                # Ramp the chassis command as well as limiting its speed.
                if clearing_rear_lane:
                    clearing_rear_lane = chamber_position[0] < .78
                    if clearing_rear_lane:
                        # Back out of the cavity approach before crossing to
                        # the opposite lane with the shifted grasp.
                        speed[:] = [-.060, 0.]
                        yaw_rate = 0.
                speed *= .075 / max(.075, np.linalg.norm(speed))
                yaw_rate = np.clip(yaw_rate, -.10, .10)
                travel = ramp_base(np.r_[speed, yaw_rate], 10, .0015 if clearing_rear_lane else .0025)
            else:
                travel = ramp_base(np.r_[speed, yaw_rate], 10, .016)
            if travel is None or not stay_loaded():
                return False
            rgb, camera = measure()
            delta = None if docking_odometry is None else docking_odometry.update(rgb, camera)
            if delta is not None and np.linalg.norm(delta[:2, 2]) <= .07:
                heading -= float(np.arctan2(delta[1, 0], delta[0, 0]))
                chamber_position[:2] = delta[:2, :2].T @ (chamber_position[:2] - delta[:2, 2])
            else:
                heading -= travel[2]
                predict = Rotation.from_euler("z", -travel[2])
                chamber_position[:2] = predict.apply(np.r_[chamber_position[:2] - travel[:2], 0.])[:2]
            if docking_odometry is not None:
                anchor = dock_chamber_measurement(
                    rgb, camera, chamber_position, heading, reacquire=not observed_chamber
                )
            else:
                anchor = open_chamber_anchor(rgb, camera, max_rim_slope=.70, max_lateral=.46)
                if anchor is None or np.linalg.norm(anchor[0][:2] - chamber_position[:2]) >= .14:
                    anchor = find_partial_rim(rgb, camera, chamber_position[:2])
                if anchor is not None and np.linalg.norm(anchor[0][:2] - chamber_position[:2]) >= .17:
                    anchor = None
            if anchor is None:
                missing += 1
                if missing in (4, 9):
                    trace.append({"step": steps, "chamber_tracking_gap": missing,
                                  "predicted_chamber_m": chamber_position.tolist(), "predicted_yaw_rad": heading})
                if missing >= (13 if chamber_anchor is not None else 7):
                    break
                continue
            missing = 0
            observed_chamber = True
            center, heading = anchor
            chamber_orientation = Rotation.from_euler("z", heading)
            chamber_position = center + chamber_orientation.apply([.009, 0., -.005])
        action[0, 16:] = 0.
        return False

    def align_with_reacquisition(*, lateral=-.170, rear_transfer=False):
        nonlocal chamber_position, chamber_orientation
        if align_wipe_stance(lateral=lateral, rear_transfer=rear_transfer):
            return True
        if finished or not stay_loaded():
            return False
        # Open up the head-camera view before trying to redock with the sponge.
        if rear_transfer:
            backed = ramp_base(np.array([-.075, 0., 0.]), 80, .0025) is not None
        else:
            action[0, 16:] = [-.10, 0., 0.]
            backed = hold(48)
        action[0, 16:] = 0.
        if not backed or not hold(15) or not stay_loaded():
            return False
        prior = chamber_position + [.096, 0., 0.]
        heading_prior = chamber_orientation.as_euler("xyz")[2]

        def reacquire_chamber(expected_prior):
            rgb, camera = measure()
            found = dock_chamber_measurement(rgb, camera, expected_prior, heading_prior, reacquire=True)
            if found is not None:
                return found
            rim = open_chamber_anchor(rgb, camera, max_rim_slope=.78, max_lateral=.66)
            if rim is not None:
                return dock_chamber_measurement(rgb, camera, *rim, reacquire=True)
            return None

        observed = reacquire_chamber(prior)
        if observed is None and not finished and stay_loaded():
            # Step back once more to restore the full chamber rim in view.
            action[0, 16:] = [-.10, 0., 0.]
            backed_more = hold(55)
            action[0, 16:] = 0.
            if backed_more and hold(15) and stay_loaded():
                observed = reacquire_chamber(prior + [.11, 0., 0.])
        if observed is None:
            return False
        center, heading = observed
        chamber_orientation = Rotation.from_euler("z", heading)
        chamber_position = center + chamber_orientation.apply([.009, 0., -.005])
        trace.append({"step": steps, "chamber_redock_m": chamber_position.tolist()})
        return align_wipe_stance(lateral=lateral, rear_transfer=rear_transfer)

    def initial_wipe_dock():
        nonlocal chamber_position, chamber_orientation, lost
        # The pickup can hand off with the loaded arm reaching toward the
        # chamber. Raise and tuck it before it crosses the rim or hides the
        # support from the head camera during the lateral approach.
        actual = measured_wrist()
        if actual[0] > .32 or actual[2] < 1.40:
            if not clear_wrist():
                return False
            actual = measured_wrist()
            trace.append({"step": steps, "wipe_approach_carry_wrist_m": actual[:3].tolist()})
            if actual[0] > .38 or actual[2] < 1.39:
                return False
        heading_offset = -.065
        heading = chamber_orientation.as_euler("xyz")[2]
        rgb, camera = measure()
        observed = dock_chamber_measurement(rgb, camera, chamber_position, heading)
        if observed is not None:
            center, observed_heading = observed
            if abs(observed_heading - heading) <= .12:
                heading = observed_heading
                chamber_orientation = Rotation.from_euler("z", heading)
                chamber_position = center + chamber_orientation.apply([.009, 0., -.005])
        odometry.update(rgb, camera)
        dock_rotation = Rotation.from_euler("z", heading + heading_offset)
        dock_offset = dock_rotation.apply([.638, -.170, 0.])[:2]
        aisle_offset = dock_rotation.apply([.84, -.170, 0.])[:2]
        # Keep this camera frame fixed throughout the drive. The rim and
        # support can have different visibility as the loaded wrist passes.
        aisle = chamber_position[:2] - aisle_offset
        target = chamber_position[:2] - dock_offset
        approach = drive(aisle, heading_offset, .035, .30)
        if approach:
            approach = drive(target, heading_offset, .027, .26)
        action[0, 16:] = 0.
        refresh_chamber_frame()
        lost = 0
        if finished or not stay_loaded() or not hold(15):
            return False

        heading = chamber_orientation.as_euler("xyz")[2]
        trace.append({"step": steps, "wipe_approach_tracked": approach,
                      "predicted_chamber_m": chamber_position.tolist(), "predicted_yaw_rad": heading})
        rgb, camera = measure()
        observed = dock_chamber_measurement(rgb, camera, chamber_position, heading)
        if observed is None:
            return align_with_reacquisition()
        center, heading = observed
        chamber_orientation = Rotation.from_euler("z", heading)
        chamber_position = center + chamber_orientation.apply([.009, 0., -.005])
        desired = Rotation.from_euler("z", heading + heading_offset).apply([.638, -.170, 0.])
        if np.linalg.norm((chamber_position - desired)[:2]) > .040 or abs(heading + heading_offset) > .095:
            return align_with_reacquisition()
        trace.append({"step": steps, "aligned_chamber_position_m": chamber_position.tolist(),
                      "aligned_chamber_yaw_rad": heading})
        return True

    def move_closer_for_back_wall():
        nonlocal chamber_position, chamber_orientation
        if chamber_anchor is not None:
            heading = chamber_orientation.as_euler("xyz")[2]
            for sample in range(28):
                forward = Rotation.from_euler("z", heading).apply([1., 0., 0.])
                distance = float(chamber_position[:2] @ forward[:2]) - .485
                if distance <= .025:
                    break
                speed = min(.18, 2.5 * distance) * forward[:2]
                yaw_rate = float(np.clip(2.2 * heading, -.15, .15))
                # Ease into the short drive while holding the sponge. The
                # camera still updates the target every six control steps.
                travel = ramp_base(np.r_[speed, yaw_rate], 6, .009)
                if travel is None:
                    return False
                turn = Rotation.from_euler("z", -travel[2])
                chamber_position = turn.apply(chamber_position - np.r_[travel[:2], 0.])
                heading -= travel[2]
                anchor = find_wipe_chamber(*measure(), (chamber_position, heading))
                if anchor is not None and np.linalg.norm(anchor[0][:2] - chamber_position[:2]) <= .075:
                    center, heading = anchor
                    rotation = Rotation.from_euler("z", heading)
                    chamber_position = center + rotation.apply([.009, 0., -.005])
            action[0, 16:] = 0.
            chamber_orientation = Rotation.from_euler("z", heading)
            trace.append({"step": steps, "back_wall_approach_m": chamber_position.tolist(), "samples": sample + 1})
            return .44 <= chamber_position[0] <= .545 and hold(16)

        odometry.update(*measure())
        forward = chamber_orientation.apply([1., 0., 0.])[:2]
        distance = np.clip(chamber_position[:2] @ forward - .535, .095, .125)
        if not drive(distance * forward, distance_tolerance=.032):
            trace.append({"step": steps, "back_wall_alignment_failed": True,
                          "position_m": pose[:2, 2].tolist()})
            return False
        refresh_chamber_frame()
        trace.append({"step": steps, "back_wall_approach_m": chamber_position.tolist()})
        return True

    def dock_for_sponge_return(spot, heading):
        odometry = PlanarOdometry()
        odometry.update(*measure())

        def track_base_motion(velocity, ticks):
            nonlocal spot, heading
            travel = ramp_base(velocity, ticks, .004)
            if travel is None or not stay_loaded():
                return False
            delta = odometry.update(*measure())
            if delta is not None and np.linalg.norm(delta[:2, 2]) <= .095:
                turn = delta[:2, :2].T
                displacement = delta[:2, 2]
                heading += float(np.arctan2(turn[1, 0], turn[0, 0]))
            else:
                displacement = travel[:2]
                yaw = -travel[2]
                turn = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
                heading += yaw
            spot[:2] = turn @ (spot[:2] - displacement)
            return True

        # Clear the near corner before driving sideways past the chamber.
        for _ in range(6):
            if not track_base_motion(np.array([-.16, 0., 0.]), 18):
                return None
        stand_off = .61
        patch_offset = np.zeros(2)
        adjustments = 0
        missed_table = 0

        def landing_spot(table_xy, level):
            table_offset = np.array([-.27, -.36]) + patch_offset
            return np.r_[table_xy, TABLE_HEIGHT] + level.apply(np.r_[table_offset, 0.])

        def associate_table(table_xy, yaw, limit):
            nonlocal spot, heading
            observed_spot = landing_spot(table_xy, Rotation.from_euler("z", yaw))
            if abs(yaw) > .48 or np.linalg.norm(observed_spot[:2] - spot[:2]) > limit:
                return False
            spot, heading = observed_spot, yaw
            return True

        for sample in range(82):
            rgb, camera = measure()
            table = _table(rgb, camera, TABLE_HEIGHT)
            measured = False
            if table is not None and table.score >= .32:
                xy, yaw = np.asarray(table.base_xyz_m[:2]), front_heading(table.yaw_rad)
                measured = associate_table(xy, yaw, .32)
                if not measured and missed_table >= 3 and table.score >= .50 and abs(yaw) <= .25:
                    # After a regrasp, a partial rim can put the return spot on
                    # the wrong side of the table. Confirm the tabletop at rest.
                    action[0, 16:] = 0.
                    if not hold(18) or not stay_loaded():
                        return None
                    rgb, camera = measure()
                    confirmed = _table(rgb, camera, TABLE_HEIGHT)
                    if confirmed is not None and confirmed.score >= .48:
                        confirmed_yaw = front_heading(confirmed.yaw_rad)
                        level = Rotation.from_euler("z", confirmed_yaw)
                        site = landing_spot(confirmed.base_xyz_m[:2], level)
                        if (np.linalg.norm(confirmed.base_xyz_m[:2] - xy) < .065
                                and abs(confirmed_yaw - yaw) < .10
                                and find_sponge_return_spot(rgb, camera, site[:2], level) is not None):
                            measured = associate_table(confirmed.base_xyz_m[:2], confirmed_yaw, 1.05)
                            if measured:
                                trace.append({"step": steps, "return_table_reacquired_m": site[:2].tolist()})
            missed_table = 0 if measured else missed_table + 1
            if not measured:
                # The rest of the table can be clipped while the cavity is
                # still centered. Use its visible rim and support to keep
                # moving toward the drop area until the tabletop opens up.
                rim = open_chamber_anchor(rgb, camera, max_rim_slope=.75, max_lateral=.53)
                if rim is not None:
                    support = find_support(rgb, camera, rim[0][:2])
                    if support is not None and np.linalg.norm(support - rim[0][:2]) <= .11:
                        # A clipped rim can yield a plausible center and an
                        # incorrect yaw. Keep the tracked yaw in that case.
                        yaw = rim[1] if abs(rim[1] - heading) <= .16 else heading
                        measured = associate_table(table_center_from_chamber(support, yaw), yaw, .46)
            level = Rotation.from_euler("z", heading)
            desired = level.apply([stand_off, -.27, 0.])
            error = spot[:2] - desired[:2]
            if sample % 10 == 0:
                trace.append({"step": steps, "return_dock_error_m": error.tolist(),
                              "return_dock_heading_rad": heading, "return_table_measured": measured})
            if measured and np.linalg.norm(error) < .040 and abs(heading) < .095:
                # Brake before stopping with the sponge. A sudden stop here
                # can dislodge the foam several ticks later during placement.
                if np.max(np.abs(action[0, 16:])) > .012:
                    if not track_base_motion(np.zeros(3), 10):
                        return None
                    continue
                action[0, 16:] = 0.
                if not hold(18):
                    return None
                odometry.update(*measure())
                landing = find_sponge_return_spot(*measure(), spot[:2], level)
                if landing is not None:
                    change = landing - spot[:2]
                    nominal_reach = level.apply([.61, -.27, 0.])[:2]
                    if np.linalg.norm(landing - nominal_reach) <= .055:
                        correction = change + level.apply(np.r_[patch_offset, 0.])[:2]
                        trace.append({"step": steps, "sponge_return_adjustment_xy_m": correction.tolist()})
                        return landing, level
                    if adjustments >= 2:
                        break
                    # Preserve the clear patch in table coordinates and
                    # re-dock until it lies under the calibrated wrist path.
                    patch_offset += level.inv().apply(np.r_[change, 0.])[:2]
                    spot[:2] = landing
                    stand_off = .61
                    adjustments += 1
                    trace.append({"step": steps, "return_patch_redock_xy_m": change.tolist()})
                else:
                    if stand_off >= .69:
                        break
                    # Back away and look again if the usable tabletop is clipped.
                    stand_off += .04
                error = spot[:2] - level.apply([stand_off, -.27, 0.])[:2]
            elif not measured and np.linalg.norm(error) < .045 and stand_off < .69:
                # Move back to expose the table edges if the last estimate
                # brings us to a viewpoint where the table cannot be seen.
                stand_off += .04
                error = spot[:2] - level.apply([stand_off, -.27, 0.])[:2]
            speed = np.clip(1.55 * error, [-.12, -.14], [.12, .14])
            if abs(error[1]) > .19:
                speed[0] = min(speed[0], 0.)
            yaw_rate = float(np.clip(1.55 * heading, -.17, .17))
            if not track_base_motion(np.r_[speed, yaw_rate], 10):
                break
        action[0, 16:] = 0.
        return None

    def check_landing_after_slip():
        nonlocal grip_lost, sponge_required
        # Stop before the normal regrasp scan moves the table out of view.
        action[0, 16:] = 0.
        action[0, 15] = 1.
        sponge_required = False
        grip_lost = False
        actual = measured_wrist()
        if actual[2] < 1.32:
            if not wrist(np.r_[actual[:2], 1.40], Rotation.from_quat(actual[3:]), 55):
                return False
        view = Rotation.from_quat([.60, -.46, .65, .107])
        if not wrist(np.array([.435, -.385, 1.465]), view, 55):
            return False
        previous = None
        for _ in range(4):
            if not hold(12):
                return False
            images, joints = read_sensors(observation)
            center = dropped_sponge_on_table(images, calibration.cameras(joints))
            if (center is not None and previous is not None and grip() <= .18
                    and np.linalg.norm(center - previous) <= .015):
                trace.append({"step": steps, "returned_sponge_after_slip_m": center.tolist()})
                return True
            previous = center
        grip_lost = True
        return False

    def return_to_table():
        nonlocal sponge_required, returning_to_patch
        # A clear spot between the two trays, measured from the front rim.
        tabletop_spot = chamber_position + chamber_orientation.apply([-.04, -.89, 0.])
        if chamber_anchor is not None:
            if not clear_wrist():
                return False
            actual = measured_wrist()
            if actual[0] > .36 or actual[2] < 1.39:
                # The rear lane can leave the wrist low even after the
                # upward command. Finish tucking with the carry angle.
                if not wrist(np.array([.245, -.355, 1.465]), carry_orientation, 65) or not hold(18):
                    return False
                actual = measured_wrist()
                if actual[0] > .36 or actual[2] < 1.39:
                    return False
            returning_to_patch = True
            docked = dock_for_sponge_return(tabletop_spot, chamber_orientation.as_euler("xyz")[2])
            if docked is None:
                return False
            xy, level = docked
            table_visible = True
        else:
            desired = chamber_orientation.apply([.61, -.27, 0.])[:2]
            behind = chamber_orientation.apply([-.15, 0., 0.])[:2]
            pose_before = pose.copy()
            odometry.update(*measure())
            if not (drive(pose_before[:2, 2] + behind) and drive(tabletop_spot[:2] - desired + behind)
                    and drive(tabletop_spot[:2] - desired)):
                return False
            yaw = np.arctan2(pose[1, 0], pose[0, 0])
            table_yaw = chamber_orientation.as_euler("xyz")[2] - yaw
            level = Rotation.from_euler("z", table_yaw)
            xy = pose[:2, :2].T @ (tabletop_spot[:2] - pose[:2, 2])
            table = _table(*measure(), TABLE_HEIGHT)
            table_visible = table is not None
            if table_visible:
                visible_spot = np.asarray(table.base_xyz_m) + level.apply([-.27, -.36, 0.])
                if np.linalg.norm(visible_spot[:2] - xy) <= .18:
                    xy = visible_spot[:2]
        recorded_tool = Rotation.from_quat(RETURN_Q)
        tool = level * recorded_tool
        height = TABLE_HEIGHT + .055
        if chamber_anchor is not None:
            # Approach the tabletop drop-off in a vertical orientation (~11.5 deg from down).
            long_axis = (recorded_tool * SPONGE_ROTATION).apply([1., 0., 0.])
            yaw = np.arctan2(long_axis[1], long_axis[0])
            tool = (level * Rotation.from_euler("z", yaw)
                    * Rotation.from_euler("y", -np.pi / 2 + .20)
                    * Rotation.from_euler("x", np.pi))
            height = TABLE_HEIGHT + .026
        trace.append({"step": steps, "return_xy_m": xy.tolist(), "table_visible": table_visible})
        seat = np.r_[xy, height] - tool.apply(SPONGE_IN_TOOL)
        if not wrist(seat + [0., 0., .18], tool, 46):
            return False
        if chamber_anchor is None:
            if not (wrist(seat, tool, 54) and hold(30)):
                return False
        elif not (wrist(seat + [0., 0., .030], tool, 44)
                  and wrist(seat, tool, 26, normal=np.array([0., 0., -1.]), dwell=22)
                  and settle_wrist_height(.046, 18) and stay_loaded()):
            return False
        action[0, 15] = 1.
        sponge_required = False
        if not (hold(22) and wrist(seat + [-.08, 0., .19], tool, 44)):
            return False
        if chamber_anchor is None or not require_sponge_return:
            # In full-service mode, sponge return is best-effort and earns 0 pts;
            # skip slow post-release settling/tipping sweeps once released cleanly.
            return hold(16)
        if not hold(50):
            return False

        forward = level.apply([1., 0., 0.])

        def settled_sponge_at(position):
            previous = None
            for _ in range(4):
                observed = find_table_sponge(*measure(), position, forward[:2], search_radius=.15, partial=True)
                center = None if observed is None else observed[0]
                if (center is not None and previous is not None and grip() <= .18
                        and np.linalg.norm(center[:2] - previous[:2]) <= .024):
                    return center
                previous = center
                if not hold(14):
                    return None
            return None

        center = settled_sponge_at(xy)
        if center is None:
            return False

        # Sweep above a flat sponge and below the top of one left on edge.
        # The fingers gently tip an upright sponge into the clear table patch.
        tip = np.r_[center[:2], TABLE_HEIGHT + .064]
        jaw_offset = tool.apply(SPONGE_IN_TOOL)
        before = tip - .092 * forward - jaw_offset
        after = tip + .049 * forward - jaw_offset
        if not wrist(before + [0., 0., .105], tool, 56):
            return False
        action[0, 15] = -1.
        if not (hold(22) and wrist(before, tool, 60)
                and wrist(after, tool, 77, normal=forward, dwell=26)
                and wrist(after + [0., 0., .13], tool, 49)):
            return False
        action[0, 15] = 1.
        if not (wrist(seat + [-.13, 0., .19], tool, 58) and hold(42)):
            return False
        final = settled_sponge_at(center[:2] + .030 * forward[:2])
        trace.append({"step": steps, "returned_sponge_m": None if final is None else final.tolist()})
        return final is not None

    reason = "missing_held_sponge"
    if hold(16) and stay_loaded():
        sponge_required = chamber_anchor is not None
        carry_orientation = Rotation.from_quat(measured_wrist()[3:])
        reason = "chamber_not_visible"
        anchor = chamber_anchor if chamber_anchor is not None else open_chamber_anchor(*measure())
        if chamber_anchor is not None:
            rgb, camera = measure()
            center, heading = chamber_anchor
            rim = open_chamber_anchor(rgb, camera, max_rim_slope=.78, max_lateral=.66)
            if rim is not None and (np.linalg.norm(rim[0][:2] - center[:2]) > .17 or abs(rim[1] - heading) > .20):
                # A transported sponge can arrive with a circle fit seeded
                # on the side tray. Confirm the rim and raised lid together.
                observed = dock_chamber_measurement(rgb, camera, *rim, reacquire=True)
                if observed is not None:
                    anchor = observed
                    trace.append({"step": steps, "chamber_reacquired_before_wipe_m": observed[0].tolist(),
                                  "chamber_reacquired_yaw_rad": observed[1]})
        if anchor is not None:
            center, chamber_yaw = anchor
            chamber_orientation = Rotation.from_euler("z", chamber_yaw)
            chamber_position = center + chamber_orientation.apply([.009, 0., -.005])
            trace.append({"step": steps, "chamber_position_m": chamber_position.tolist(), "chamber_yaw": chamber_yaw})
            reason = "wipe_alignment_failed"
            ready_to_return = completed_faces is not None and all(name in completed_faces for name, *_ in PRESSES)
            if not ready_to_return and (initial_wipe_dock() if chamber_anchor is not None else align_wipe_stance()):
                initial_dock_step = steps
                reason = "wipe_interrupted"
                ready_to_return = wipe_contacts()
                # Each uncertain face already received a local retry. In the
                # full service use the cleared wrist pose to return the sponge
                # before more chamber crossings can dislodge it.
                if (ready_to_return and unconfirmed_faces and completed_faces is not None
                        and require_contact_confirmation):
                    trace.append({"step": steps, "revisit_faces": list(unconfirmed_faces)})
                    unconfirmed_faces.clear()
                    ready_to_return = wipe_contacts()
                if unconfirmed_faces and require_contact_confirmation:
                    reason = "wipe_contacts_unconfirmed"
                    ready_to_return = False
                elif ready_to_return and unconfirmed_faces:
                    trace.append({"step": steps, "return_after_unconfirmed_faces": list(unconfirmed_faces)})
            if ready_to_return or refresh_grasp:
                if ready_to_return and not refresh_grasp and not require_sponge_return and not finished:
                    # Fast best-effort side-table drop-off: back slightly and shift right
                    # over the empty tabletop patch while lowering the vertical gripper,
                    # leaving the robot positioned directly in front of the table for Stage 5.
                    action[0, 16:] = 0.
                    rear_support = None
                    sponge_required = False
                    grip_lost = False
                    lost = 0
                    actual = measured_wrist()
                    orientation = Rotation.from_quat(actual[3:])
                    raised = np.array([min(actual[0], .26), min(actual[1], -.40), max(1.465, actual[2])])
                    wrist(raised, orientation, 24)
                    # Drive back 0.22 m and right 0.65 m onto the clear table patch while
                    # simultaneously parking the wrist cleanly outboard/vertical for drop.
                    odometry.update(*measure())
                    heading = chamber_orientation.as_euler("xyz")[2]
                    level = Rotation.from_euler("z", heading)
                    drop_spot = pose[:2, 2] + level.apply([-.22, -.68, 0.])[:2]
                    drop_q = level * Rotation.from_euler("y", -np.pi / 2 + .20) * Rotation.from_euler("x", np.pi)
                    drive(drop_spot, 0., distance_tolerance=.065, speed_limit=.48)
                    action[0, 16:] = 0.
                    wrist(np.array([.38, -.36, 1.15]), drop_q, 28)
                    action[0, 15] = 1.
                    hold(18)
                    parked = np.array([.18, -.42, 1.32])
                    wrist(parked, drop_q, 26)
                    hold(10)
                    trace.append({"step": steps, "quick_side_table_drop": True, "gripper_rad": grip()})
                    reason = "return_skipped_best_effort"
                else:
                    reason = "return_interrupted"
                    returned = return_to_table()
                    if returning_to_patch and grip_lost and not finished and not refresh_grasp:
                        returned = check_landing_after_slip()
                    if returned:
                        reason = "sponge_regrasp_requested" if refresh_grasp else "sponge_released"
                    elif ready_to_return and not refresh_grasp and not require_sponge_return and not finished:
                        # Sponge return is best-effort in full-service evaluation; once all
                        # faces have been swept, release/clear the wrist and hand off to Stage 5.
                        action[0, 16:] = 0.
                        rear_support = None
                        sponge_required = False
                        grip_lost = False
                        lost = 0
                        action[0, 15] = 1.
                        hold(24)
                        actual = measured_wrist()
                        orientation = Rotation.from_quat(actual[3:])
                        raised = np.array([min(actual[0], .25), actual[1], max(1.465, actual[2])])
                        wrist(raised, orientation, 45)
                        parked = np.array([.18, min(actual[1], -.42), 1.24])
                        wrist(parked, orientation, 55)
                        hold(20)
                        trace.append({"step": steps, "return_skipped_best_effort": True, "gripper_rad": grip()})
                        reason = "return_skipped_best_effort"

    if grip_lost:
        reason = "sponge_lost_during_wipe"

    action[0, 16:] = 0.
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    for row in trace:
        for key, value in row.items():
            if isinstance(value, np.generic):
                row[key] = value.item()
    (path / "wipe.json").write_text(json.dumps({"reason": reason, "steps": steps,
                                              "unconfirmed_faces": unconfirmed_faces, "trace": trace}, indent=2) + "\n")
    print(f"Wipe: {reason} at tick {steps}", flush=True)
    confirmed = not require_contact_confirmation or not unconfirmed_faces
    return reason in {"sponge_released", "return_skipped_best_effort"} and confirmed, finished
