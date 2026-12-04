"""Tests of the parametric part of Equipment."""

import inspect
import math

import pytest

import opensim_frameworks as osf
from opensim_frameworks.models.equipment.parameters import (
    Coord,
    Param,
    interval,
    non_negative,
    optional,
    positive,
)
from opensim_frameworks.utils.opensim import import_opensim

opensim = import_opensim()


class Arm(osf.Equipment):
    """A rod of adjustable length hinged at the origin."""

    parameters = (
        Param("length_mm", 500.0, positive, "Rod length, in mm."),
        Param("initial_angle_deg", 0.0, float, "Initial angle, in degrees."),
        Param("angle_range_deg", (-90.0, 90.0), interval(), "Angle limits."),
        Param("load_kg", 0.0, non_negative, "Load, in kg.", rebuild=False),
        Param("stop_mm", None, optional(positive), "Optional stop, in mm."),
    )
    coordinates = (
        Coord("angle", "deg", math.pi / 180.0, "initial_angle_deg", "angle_range_deg"),
    )
    builds = 0

    def _build(self):
        type(self).builds += 1
        if getattr(self, "_built", False):
            self.clearConnections()
            self.upd_JointSet().clearAndDestroy()
            self.upd_BodySet().clearAndDestroy()
        else:
            opensim.Model.__init__(self)
        length = self.length_mm / 1000.0
        body = opensim.Body(
            "rod", 1.0, opensim.Vec3(length / 2, 0, 0), opensim.Inertia(0.1, 0.1, 0.1)
        )
        self.addBody(body)
        joint = opensim.PinJoint(
            "hinge",
            self.getGround(),
            opensim.Vec3(0),
            opensim.Vec3(0),
            body,
            opensim.Vec3(0),
            opensim.Vec3(0),
        )
        joint.updCoordinate().setName("angle")
        self.addJoint(joint)
        self.finalizeConnections()
        self._apply_coordinate_seed("angle")
        self.reset_state()
        self._built = True

    def fit_user(self, *args, **kwargs):
        raise NotImplementedError


def test_signature_defaults_and_positional_arguments():
    names = list(inspect.signature(Arm).parameters)
    assert names == ["length_mm", "initial_angle_deg", "angle_range_deg", "load_kg", "stop_mm"]
    arm = Arm(300.0, load_kg=5.0)
    assert (arm.length_mm, arm.load_kg, arm.stop_mm) == (300.0, 5.0, None)
    with pytest.raises(TypeError):
        Arm(unknown=1)
    with pytest.raises(TypeError):
        Arm(300.0, length_mm=200.0)
    with pytest.raises(ValueError, match="length_mm"):
        Arm(-1.0)


def test_generated_setters_validate_and_rebuild():
    arm = Arm()
    builds = Arm.builds
    arm.set_length(400.0)
    assert arm.length_mm == 400.0 and Arm.builds == builds + 1
    arm.set_load(7.0)  # stored only
    assert arm.load_kg == 7.0 and Arm.builds == builds + 1
    with pytest.raises(ValueError):
        arm.set_length(0.0)
    assert arm.length_mm == 400.0 and Arm.builds == builds + 1


def test_coordinate_properties_and_setter():
    arm = Arm()
    arm.set_angle(30.0, range_min=-45.0, range_max=60.0)
    assert arm.angle_deg == pytest.approx(30.0)
    assert arm.angle_range_deg == pytest.approx((-45.0, 60.0))
    assert arm.initial_angle_deg == 30.0  # seed follows
    with pytest.raises(ValueError):
        arm.set_angle(80.0)
    arm.set_length(450.0)  # a rebuild keeps value and limits
    assert arm.angle_deg == pytest.approx(30.0)
    assert arm.angle_range_deg == pytest.approx((-45.0, 60.0))


def test_failed_validation_rolls_back():
    arm = Arm(initial_angle_deg=80.0)
    builds = Arm.builds
    with pytest.raises(ValueError):
        arm.set_initial_angle(120.0)  # outside the limits of the coordinate
    assert arm.initial_angle_deg == 80.0 and Arm.builds == builds


def test_config_round_trip():
    arm = Arm(250.0, 10.0, (-30.0, 30.0), 3.0, 100.0)
    config = arm.get_config()
    other = Arm.__new__(Arm)
    opensim.Model.__init__(other)
    other.set_config({k: list(v) if isinstance(v, tuple) else v for k, v in config.items()})
    assert other.get_config() == config
    other.set_config({})  # an empty configuration leaves everything as it is
    assert other.get_config() == config
