"""Pulley tool with a rotating body and cable-wrapping geometry."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ..bodies import Disk, make_body
from ..utils.constants import IRON_DENSITY_KG_M3
from ..utils.opensim import import_opensim
from .tool import Tool

__all__ = ["Pulley"]

opensim = import_opensim()
_ZERO = (0.0, 0.0, 0.0)


def _positive(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite value")
    return value


def _angle(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value % 360.0


def _vec3(name: str, value: Sequence[float]) -> tuple[float, float, float]:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain three finite values")
    return tuple(float(item) for item in vector)


def _preferred_quadrant(cable_in_deg: float, cable_out_deg: float) -> str:
    sweep = (cable_out_deg - cable_in_deg + 180.0) % 360.0 - 180.0
    midpoint = math.radians((cable_in_deg + sweep / 2.0) % 360.0)
    x, y = math.cos(midpoint), math.sin(midpoint)
    if abs(x) >= abs(y):
        return "+x" if x >= 0.0 else "-x"
    return "+y" if y >= 0.0 else "-y"


class Pulley(Tool):
    """A pulley body with a cylindrical wrap surface.

    The pulley axis is its local z axis. Its body-fixed XYZ orientation is
    specified in radians; cable contact angles are measured in the local XY
    plane from +x, in degrees. The contact angles select the preferred wrap
    quadrant for OpenSim's path solver; actual contact locations follow the
    current path geometry.

    Dimensions, location, and density use metres, kilograms, and kilograms per
    cubic metre. The pulley rotates about its local z axis when added to a
    model. Every constructor setting has a property setter and a matching
    ``set_*`` method. :meth:`clone` and :meth:`copy` return detached tools.
    """

    def __init__(
        self,
        radius_m: float,
        width_m: float,
        cable_in_deg: float = 0.0,
        cable_out_deg: float = 90.0,
        density_kg_m3: float = IRON_DENSITY_KG_M3,
        location_m: Sequence[float] = _ZERO,
        orientation_rad: Sequence[float] = _ZERO,
        name: str = "pulley",
    ) -> None:
        super().__init__(name)
        self._radius_m = _positive("radius_m", radius_m)
        self._width_m = _positive("width_m", width_m)
        self._cable_in_deg = _angle("cable_in_deg", cable_in_deg)
        self._cable_out_deg = _angle("cable_out_deg", cable_out_deg)
        self._density_kg_m3 = _positive("density_kg_m3", density_kg_m3)
        self._location_m = _vec3("location_m", location_m)
        self._orientation_rad = _vec3("orientation_rad", orientation_rad)
        self._cable = None
        self._state = None
        self._build_body()

    def _ensure_unattached(self) -> None:
        if self._model is not None:
            raise RuntimeError("pulley dimensions cannot change after model attachment")

    def _build_body(self) -> None:
        body, _ = make_body(
            self.name,
            [Disk(radius=self._radius_m, thickness=self._width_m, axis="z")],
            self._density_kg_m3,
        )
        wrap = opensim.WrapCylinder()
        wrap.setName(f"{self.name}_cable_wrap")
        wrap.set_radius(self._radius_m)
        wrap.set_length(self._width_m)
        wrap.set_quadrant(_preferred_quadrant(self._cable_in_deg, self._cable_out_deg))
        body.addWrapObject(wrap)
        self._body = body
        self._wrap_object = wrap

    @property
    def radius_m(self) -> float:
        """Radius of the pulley in metres."""
        return self._radius_m

    @radius_m.setter
    def radius_m(self, value: float) -> None:
        self._ensure_unattached()
        self._radius_m = _positive("radius_m", value)
        self._build_body()

    @property
    def width_m(self) -> float:
        """Axial width of the pulley in metres."""
        return self._width_m

    @width_m.setter
    def width_m(self, value: float) -> None:
        self._ensure_unattached()
        self._width_m = _positive("width_m", value)
        self._build_body()

    @property
    def cable_in_deg(self) -> float:
        """Preferred cable entry angle in local XY degrees from +x."""
        return self._cable_in_deg

    @cable_in_deg.setter
    def cable_in_deg(self, value: float) -> None:
        self._cable_in_deg = _angle("cable_in_deg", value)
        self._wrap_object.set_quadrant(
            _preferred_quadrant(self._cable_in_deg, self._cable_out_deg)
        )

    @property
    def cable_out_deg(self) -> float:
        """Preferred cable exit angle in local XY degrees from +x."""
        return self._cable_out_deg

    @cable_out_deg.setter
    def cable_out_deg(self, value: float) -> None:
        self._cable_out_deg = _angle("cable_out_deg", value)
        self._wrap_object.set_quadrant(
            _preferred_quadrant(self._cable_in_deg, self._cable_out_deg)
        )

    @property
    def density_kg_m3(self) -> float:
        """Material density used to calculate pulley mass."""
        return self._density_kg_m3

    @density_kg_m3.setter
    def density_kg_m3(self, value: float) -> None:
        self._ensure_unattached()
        self._density_kg_m3 = _positive("density_kg_m3", value)
        self._build_body()

    @property
    def location_m(self) -> tuple[float, float, float]:
        """Pulley joint location in the parent frame, in metres."""
        return self._location_m

    @location_m.setter
    def location_m(self, value: Sequence[float]) -> None:
        self._ensure_unattached()
        self._location_m = _vec3("location_m", value)

    @property
    def orientation_rad(self) -> tuple[float, float, float]:
        """Body-fixed XYZ pulley orientation in radians."""
        return self._orientation_rad

    @orientation_rad.setter
    def orientation_rad(self, value: Sequence[float]) -> None:
        self._ensure_unattached()
        self._orientation_rad = _vec3("orientation_rad", value)

    def set_name(self, value: str) -> None:
        """Set the pulley name."""
        self.name = value

    def set_radius_m(self, value: float) -> None:
        """Set the pulley radius in metres."""
        self.radius_m = value

    def set_width_m(self, value: float) -> None:
        """Set the pulley width in metres."""
        self.width_m = value

    def set_cable_in_deg(self, value: float) -> None:
        """Set the cable entry angle in degrees."""
        self.cable_in_deg = value

    def set_cable_out_deg(self, value: float) -> None:
        """Set the cable exit angle in degrees."""
        self.cable_out_deg = value

    def set_density_kg_m3(self, value: float) -> None:
        """Set the pulley material density in kilograms per cubic metre."""
        self.density_kg_m3 = value

    def set_location_m(self, value: Sequence[float]) -> None:
        """Set the pulley location in metres."""
        self.location_m = value

    def set_orientation_rad(self, value: Sequence[float]) -> None:
        """Set the pulley orientation in radians."""
        self.orientation_rad = value

    def clone(self) -> Pulley:
        """Return a detached pulley with the same configuration."""
        return type(self)(
            radius_m=self._radius_m,
            width_m=self._width_m,
            cable_in_deg=self._cable_in_deg,
            cable_out_deg=self._cable_out_deg,
            density_kg_m3=self._density_kg_m3,
            location_m=self._location_m,
            orientation_rad=self._orientation_rad,
            name=self.name,
        )

    def copy(self) -> Pulley:
        """Return a detached copy of this pulley."""
        return self.clone()

    @property
    def wrap_object(self):
        """OpenSim cylinder used to route cable paths over the pulley."""
        return self._wrap_object

    @property
    def cable_in_point(self) -> tuple[float, float, float] | None:
        """Current cable entry point in ground coordinates, if routed."""
        if self._cable is None or self._state is None:
            return None
        return self._cable.get_pulley_contact_points(self, self._state)[0]

    @property
    def cable_out_point(self) -> tuple[float, float, float] | None:
        """Current cable exit point in ground coordinates, if routed."""
        if self._cable is None or self._state is None:
            return None
        return self._cable.get_pulley_contact_points(self, self._state)[1]

    def add_to_model(self, model, parent_frame=None):
        """Add the pulley body and its pin joint to ``model``.

        The joint rotates about the pulley body's local z axis. The model
        should contain this pulley before a :class:`Cable` routes over it.

        Args:
            model: OpenSim model that will own the pulley.
            parent_frame: Frame to which the pulley joint is attached;
                defaults to the model's Ground frame.

        Returns:
            The pulley body.
        """
        if self._model is not None:
            if self._model is model:
                return self._body
            raise RuntimeError("pulley is already attached to another model")
        parent = parent_frame if parent_frame is not None else model.getGround()
        model.addBody(self._body)
        joint = opensim.PinJoint(
            f"{self.name}_joint",
            parent,
            opensim.Vec3(*self._location_m),
            opensim.Vec3(*self._orientation_rad),
            self._body,
            opensim.Vec3(0),
            opensim.Vec3(0),
        )
        joint.updCoordinate().setName(f"{self.name}_rotation")
        model.addJoint(joint)
        self._joint = joint
        self._model = model
        return self._body

    def _clone_for_model(self, model) -> Pulley:
        """Bind a Python tool wrapper to this pulley in a copied model."""
        if self._model is None:
            raise RuntimeError("pulley must be attached before it can be cloned")
        clone = type(self).__new__(type(self))
        Tool.__init__(clone, self.name)
        clone._radius_m = self._radius_m
        clone._width_m = self._width_m
        clone._cable_in_deg = self._cable_in_deg
        clone._cable_out_deg = self._cable_out_deg
        clone._density_kg_m3 = self._density_kg_m3
        clone._location_m = self._location_m
        clone._orientation_rad = self._orientation_rad
        clone._body = model.getBodySet().get(self._body.getName())
        clone._wrap_object = clone._body.getWrapObjectSet().get(
            self._wrap_object.getName()
        )
        clone._joint = (
            model.getJointSet().get(self._joint.getName())
            if self._joint is not None
            else None
        )
        clone._model = model
        clone._cable = None
        clone._state = None
        return clone

    def _set_cable_state(self, cable, state) -> None:
        self._cable = cable
        self._state = state
