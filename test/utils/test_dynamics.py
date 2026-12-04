"""Tests of the dynamics helpers."""

import numpy as np
import pytest

import opensim_frameworks as osf
from opensim_frameworks.utils.opensim import import_opensim

opensim = import_opensim()


def pendulum():
    """Point-mass pendulum (length 1 m, mass 2 kg) hinged at the origin about z."""
    model = opensim.Model()
    body = opensim.Body(
        "bob", 2.0, opensim.Vec3(0, -1, 0), opensim.Inertia(0, 0, 0)
    )
    model.addBody(body)
    joint = opensim.PinJoint(
        "hinge",
        model.getGround(),
        opensim.Vec3(0),
        opensim.Vec3(0),
        body,
        opensim.Vec3(0),
        opensim.Vec3(0),
    )
    joint.updCoordinate().setName("angle")
    model.addJoint(joint)
    model.state = model.initSystem()
    return model


def test_vector_conversion_round_trip():
    values = np.array([1.0, -2.5, 3.0])
    assert np.array_equal(osf.vector_to_numpy(osf.numpy_to_vector(values)), values)
    with pytest.raises(ValueError):
        osf.numpy_to_vector(np.zeros((2, 2)))
    with pytest.raises(TypeError):
        osf.vector_to_numpy([1.0])


def test_inverse_dynamics_of_a_pendulum():
    model = pendulum()
    state = model.state
    model.getCoordinateSet().get("angle").setValue(state, np.pi / 2)
    model.realizeVelocity(state)
    # horizontal pendulum: torque = m g L + m L^2 * acceleration
    torque = osf.inverse_dynamics(model, state, {"angle": 3.0})["angle"]
    assert torque == pytest.approx(2.0 * 9.80665 * 1.0 + 2.0 * 3.0, rel=1e-6)


def test_bodies_moment_of_a_pendulum():
    model = pendulum()
    coordinate = model.getCoordinateSet().get("angle")
    state = model.state
    times = np.linspace(0.0, 1.0, 21)
    names = model.getStateVariableNames()
    index = {names.get(i): i for i in range(names.getSize())}
    angle = 0.5 * np.sin(2 * np.pi * times)
    rate = np.gradient(angle, times)
    states = np.zeros((len(times), len(index)))
    states[:, index["/jointset/hinge/angle/value"]] = angle
    states[:, index["/jointset/hinge/angle/speed"]] = rate
    moment = osf.bodies_moment(
        model,
        [model.getBodySet().get("bob")],
        states,
        times,
        lambda s: np.zeros(3),
    )[:, 2]
    expected = 2.0 * 9.80665 * np.sin(angle) + 2.0 * np.gradient(rate, times)
    assert coordinate is not None
    assert np.allclose(moment[2:-2], expected[2:-2], rtol=0.05, atol=0.5)


def test_speed_columns_and_interpolate_states():
    model = pendulum()
    value_columns, speed_columns = osf.speed_columns(model)
    names = model.getStateVariableNames()
    assert names.get(int(value_columns[0])).endswith("/angle/value")
    assert names.get(int(speed_columns[0])).endswith("/angle/speed")

    grid = np.array([0.0, 10.0, 20.0])  # parameter (e.g. degrees)
    table = np.zeros((3, 2))
    table[:, value_columns[0]] = [0.0, 1.0, 3.0]  # value of the coordinate
    row = osf.interpolate_states(
        table, (value_columns, speed_columns), grid, 15.0, rate=4.0
    )
    assert row[value_columns[0]] == pytest.approx(2.0)
    # slope on the second segment is 0.2 per unit of parameter
    assert row[speed_columns[0]] == pytest.approx(0.2 * 4.0)
    # extrapolation uses the last segment
    row = osf.interpolate_states(
        table, (value_columns, speed_columns), grid, 25.0, rate=0.0
    )
    assert row[value_columns[0]] == pytest.approx(4.0)
