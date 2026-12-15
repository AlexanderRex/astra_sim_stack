import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motion_curves import CIRCLE_DOWN, FINGER, ArmCurve, circling, rounded_curve


def test_an_arm_curve_can_set_off_at_the_speed_of_the_move_it_takes_over_from():
    positions = [np.zeros(3), np.array([.1, 0., .2]), np.array([.3, .1, .2])]
    rotations = [Rotation.identity()] * 3
    velocity = np.array([0., 0., .4])
    curve = ArmCurve(positions, rotations, [0., .5, 1.2], velocity)
    np.testing.assert_allclose(curve.position(0., 1), velocity, atol=1e-12)
    np.testing.assert_allclose(curve.position(1.2, 1), np.zeros(3), atol=1e-12)
    for time, position in zip((0., .5, 1.2), positions):
        np.testing.assert_allclose(curve.at(time)[:3, 3], position, atol=1e-12)
    slower = curve.stretched(2.)
    np.testing.assert_allclose(slower.position(0., 1), velocity, atol=1e-12)
    np.testing.assert_allclose(slower.at(2.4)[:3, 3], positions[-1], atol=1e-12)
    # Without a velocity it starts at rest, as before.
    np.testing.assert_allclose(ArmCurve(positions, rotations, [0., .5, 1.2]).position(0., 1), np.zeros(3), atol=1e-12)


def test_a_rounded_curve_can_slow_down_along_its_whole_last_leg_and_end_on_its_way():
    still = Rotation.identity()
    poses = [(np.zeros(3), still), (np.array([.4, 0., 0.]), still), (np.array([.4, .2, 0.]), still)]
    curve, passing = rounded_curve(poses, (.25, .5, .75), end_velocity=(0., 0., -.3), brake=True)
    np.testing.assert_allclose(curve.at(curve.duration)[:3, 3], poses[-1][0], atol=1e-12)
    np.testing.assert_allclose(curve.position(curve.duration, 1), [0., 0., -.3], atol=1e-12)
    # Braking evenly from unit speed takes twice as long as the 0.2 long leg; the first one keeps its time.
    assert passing[1] == pytest.approx(.4) and passing[-1] == pytest.approx(.4 + .4)
    across = [curve.position(.4 + share * .4, 1)[1] for share in (.2, .4, .6, .8)]
    assert all(a > b > 0. for a, b in zip(across, across[1:]))
    np.testing.assert_allclose(np.diff(across), -.2, atol=.08)
    # Without, it ends at rest after the leg at unit speed, as before.
    plain, passing = rounded_curve(poses, (.25, .5, .75))
    assert passing[-1] == pytest.approx(.6)
    np.testing.assert_allclose(plain.position(plain.duration, 1), np.zeros(3), atol=1e-12)


def test_a_sweep_slows_down_where_the_robot_would_turn_faster_than_it_can():
    from motion_curves import smooth
    from workcell_motion import WorkcellMotion

    class Standing:
        stance = np.zeros(3)

    def base(u):
        return np.array([0., 0., .5 * smooth(u, .2, .35)])      # half a radian between 20 and 35 % of the way

    free = WorkcellMotion.sweep_pace(Standing(), 0., 1., .6, arms={}, base=base, final=.6)[2]
    points, _, limit = WorkcellMotion.sweep_pace(Standing(), 0., 1., .6, arms={}, base=base, final=.6,
                                                 base_turn=.9, base_spin=2.5)
    fine = np.linspace(0., 1., 2001)
    pace = np.interp(fine, points, limit)
    heading = np.array([base(u)[2] for u in fine])
    turn = np.gradient(heading, fine) * pace
    assert np.abs(turn).max() < .9 * 1.05
    # Slower only around the turn.
    assert limit[np.argmin(np.abs(points - .28))] < .5 * free[np.argmin(np.abs(points - .28))]
    np.testing.assert_allclose(limit[points > .6], free[points > .6])


def test_circling_takes_the_fingertips_once_round_a_small_circle_and_back_from_rest_to_rest():
    rotation = Rotation.from_euler("y", 100., degrees=True)
    tip = np.array([.1, -.2, .8])
    wrist = circling(tip, rotation, .008, drop=.006)
    us = np.linspace(0., 1., 4001)
    tips = np.array([wrist(u)[0] - FINGER * rotation.as_matrix()[:, 0] for u in us])
    assert all(wrist(u)[1] is rotation for u in (0., .5, 1.))
    np.testing.assert_allclose(tips[0], tip, atol=1e-12)
    np.testing.assert_allclose(tips[-1], tip - [0., 0., .006], atol=1e-12)
    away = tips[:, :2] - tip[:2]
    reach = np.linalg.norm(away, axis=1)
    assert reach.max() <= .008 + 1e-12
    # All the way round at the full radius, whatever the side the post or the rim is on.
    full = reach > .008 - 1e-9
    angles = np.sort(np.arctan2(away[full, 1], away[full, 0]))
    gaps = np.diff(np.r_[angles, angles[0] + 2. * np.pi])
    assert gaps.max() < np.deg2rad(1.)
    # Down on the way out, then level: down by CIRCLE_DOWN of the way.
    assert tips[full, 2].max() - tips[full, 2].min() < 1e-12 and abs(tips[full, 2][0] - (tip[2] - .006)) < 1e-12
    down = tips[us >= CIRCLE_DOWN]
    np.testing.assert_allclose(down[:, 2], tip[2] - .006, atol=1e-12)
    assert tips[us < CIRCLE_DOWN - .01, 2].min() > tip[2] - .006 + 1e-6
    # From rest and to rest.
    speed = np.linalg.norm(np.diff(tips, axis=0), axis=1) / np.diff(us)[0]
    assert speed[0] < .01 * speed.max() and speed[-1] < .01 * speed.max()
