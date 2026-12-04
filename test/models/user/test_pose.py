"""Tests of the pose methods of User."""

import math

import numpy as np
import pytest

import opensim_frameworks as osf


@pytest.fixture(scope="module")
def user():
    return osf.User(height_cm=175, gender="M")


def test_set_both_sides(user):
    user = user.copy()
    user.set_both_sides("hip_flexionextension", 40.0)
    assert user.right_hip_flexionextension == pytest.approx(40.0)
    assert user.left_hip_flexionextension == pytest.approx(40.0)
    with pytest.raises(ValueError, match="outside the joint range"):
        user.set_both_sides("hip_flexionextension", 400.0)
    # the shoulder range is widened up to the given limit
    user.set_both_sides("shoulder_flexion", 150.0, range_max=180.0)
    assert user.left_shoulder_flexion == pytest.approx(150.0)


def test_hold_body_pose_keeps_the_legs_still(user):
    user = user.copy()
    yaw, position = user.body_pose_2d("femur_r")
    user.set_both_sides("hip_flexionextension", 60.0)
    assert abs(user.body_pose_2d("femur_r")[0] - yaw) > 0.1  # legs moved
    user.hold_body_pose("femur_r", yaw, position)
    yaw2, position2 = user.body_pose_2d("femur_r")
    assert math.remainder(yaw2 - yaw, 2 * math.pi) == pytest.approx(0.0, abs=1e-6)
    assert np.abs(position2 - position).max() < 1e-6


def test_marker_midpoint_and_mesh_extreme_point(user):
    palm = user.marker_midpoint("PALM")
    right = osf.vec3_to_numpy(user.markers["RPALM"].getLocationInGround(user.state))
    left = osf.vec3_to_numpy(user.markers["LPALM"].getLocationInGround(user.state))
    assert palm == pytest.approx((right + left) / 2)
    lowest = user.mesh_extreme_point("toes_r", axis=1)
    highest = user.mesh_extreme_point("toes_r", axis=1, maximum=True)
    assert lowest[1] < highest[1]
