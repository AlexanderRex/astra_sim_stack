import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motion_curves import ArmCurve, rounded_curve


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
