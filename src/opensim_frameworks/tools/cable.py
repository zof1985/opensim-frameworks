"""Extensible, frictionless cable routed over pulley tools."""

from __future__ import annotations

import math
from collections.abc import Sequence

from ..utils.opensim import import_opensim

__all__ = ["Cable", "DEFAULT_CABLE_STIFFNESS_N_M"]

opensim = import_opensim()
DEFAULT_CABLE_STIFFNESS_N_M = 10_000_000.0
_ZERO = (0.0, 0.0, 0.0)


def _positive(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite value")
    return value


def _nonnegative(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a non-negative finite value")
    return value


def _point(name: str, value: Sequence[float]) -> tuple[float, float, float]:
    if len(value) != 3:
        raise ValueError(f"{name} must contain three finite values")
    result = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in result):
        raise ValueError(f"{name} must contain three finite values")
    return result


class Cable:
    """A massless elastic cable represented by an OpenSim ``PathSpring``.

    The path connects two points fixed to OpenSim physical frames and may wrap
    over an ordered sequence of :class:`Pulley` tools. OpenSim recomputes the
    path as the model moves. The cable slides frictionlessly over the pulleys;
    it does not impose a no-slip relation with pulley rotation.

    If ``resting_length_m`` is omitted, the resting length is measured from the
    initial model configuration when :meth:`add_to_model` is called.

    Endpoint points are expressed in the corresponding frame's coordinates.
    Lengths and point coordinates use metres, stiffness uses N/m, and the
    cable has no mass. Every constructor setting has a property setter and a
    matching ``set_*`` method. :meth:`clone` and :meth:`copy` return detached
    path configurations that reuse the same frames and pulley tools.

    Args:
        name: Name assigned to the OpenSim path spring.
        start_frame: Physical frame to which the cable start point is fixed.
        start_point_m: Start point in ``start_frame`` coordinates.
        end_frame: Physical frame to which the cable end point is fixed.
        end_point_m: End point in ``end_frame`` coordinates.
        pulleys: Pulleys traversed in path order; each must already be in the
            same model before the cable is added.
        stiffness_n_m: Elastic stiffness in newtons per metre.
        resting_length_m: Unstretched length in metres. If omitted, it is
            measured from the initial routed path.
        diameter_m: Optional cable diameter in metres.
        mass_kg: Must be omitted or zero; cables are massless.
    """

    def __init__(
        self,
        name: str,
        start_frame,
        start_point_m: Sequence[float],
        end_frame,
        end_point_m: Sequence[float],
        pulleys: Sequence,
        stiffness_n_m: float = DEFAULT_CABLE_STIFFNESS_N_M,
        resting_length_m: float | None = None,
        diameter_m: float | None = None,
        mass_kg: float | None = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")
        if not isinstance(start_frame, opensim.PhysicalFrame):
            raise TypeError("start_frame must be an OpenSim PhysicalFrame")
        if not isinstance(end_frame, opensim.PhysicalFrame):
            raise TypeError("end_frame must be an OpenSim PhysicalFrame")
        if mass_kg is not None and _nonnegative("mass_kg", mass_kg) > 0.0:
            raise ValueError("Cable is massless; mass_kg must be None or zero")
        if diameter_m is not None:
            diameter_m = _positive("diameter_m", diameter_m)
        if resting_length_m is not None:
            resting_length_m = _nonnegative("resting_length_m", resting_length_m)
        self._name = name.strip()
        self._start_frame = start_frame
        self._start_point_m = _point("start_point_m", start_point_m)
        self._end_frame = end_frame
        self._end_point_m = _point("end_point_m", end_point_m)
        self._pulleys = tuple(pulleys)
        if any(not hasattr(pulley, "wrap_object") for pulley in self._pulleys):
            raise TypeError("pulleys must contain Pulley tools")
        self._stiffness_n_m = _positive("stiffness_n_m", stiffness_n_m)
        self._resting_length_m = resting_length_m
        self._diameter_m = diameter_m
        self._mass_kg = 0.0 if mass_kg is not None else None
        self._model = None
        self._spring = None
        self._initial_state = None

    @property
    def name(self) -> str:
        """Name of the OpenSim path spring."""
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("name must be a non-empty string")
        self._name = value.strip()
        if self._spring is not None:
            self._spring.setName(self._name)

    @property
    def start_frame(self):
        """Physical frame containing the cable start point."""
        return self._start_frame

    @start_frame.setter
    def start_frame(self, value) -> None:
        self._ensure_unattached()
        if not isinstance(value, opensim.PhysicalFrame):
            raise TypeError("start_frame must be an OpenSim PhysicalFrame")
        self._start_frame = value

    @property
    def start_point_m(self) -> tuple[float, float, float]:
        """Cable start point in ``start_frame`` coordinates, in metres."""
        return self._start_point_m

    @start_point_m.setter
    def start_point_m(self, value: Sequence[float]) -> None:
        self._ensure_unattached()
        self._start_point_m = _point("start_point_m", value)

    @property
    def end_frame(self):
        """Physical frame containing the cable end point."""
        return self._end_frame

    @end_frame.setter
    def end_frame(self, value) -> None:
        self._ensure_unattached()
        if not isinstance(value, opensim.PhysicalFrame):
            raise TypeError("end_frame must be an OpenSim PhysicalFrame")
        self._end_frame = value

    @property
    def end_point_m(self) -> tuple[float, float, float]:
        """Cable end point in ``end_frame`` coordinates, in metres."""
        return self._end_point_m

    @end_point_m.setter
    def end_point_m(self, value: Sequence[float]) -> None:
        self._ensure_unattached()
        self._end_point_m = _point("end_point_m", value)

    @property
    def stiffness_n_m(self) -> float:
        """Cable elastic stiffness in newtons per metre."""
        return self._stiffness_n_m

    @stiffness_n_m.setter
    def stiffness_n_m(self, value: float) -> None:
        self._stiffness_n_m = _positive("stiffness_n_m", value)
        if self._spring is not None:
            self._spring.setStiffness(self._stiffness_n_m)

    @property
    def resting_length_m(self) -> float | None:
        """Unstretched cable length in metres, or ``None`` before initialization."""
        if self._spring is not None:
            return self._spring.getRestingLength()
        return self._resting_length_m

    @resting_length_m.setter
    def resting_length_m(self, value: float | None) -> None:
        if value is None:
            self._ensure_unattached()
            self._resting_length_m = None
            return
        self._resting_length_m = _nonnegative("resting_length_m", value)
        if self._spring is not None:
            self._spring.setRestingLength(self._resting_length_m)

    @property
    def diameter_m(self) -> float | None:
        """Optional cable diameter in metres."""
        return self._diameter_m

    @diameter_m.setter
    def diameter_m(self, value: float | None) -> None:
        self._diameter_m = None if value is None else _positive("diameter_m", value)

    @property
    def mass_kg(self) -> float | None:
        """Cable mass; only ``None`` or zero is accepted."""
        return self._mass_kg

    @mass_kg.setter
    def mass_kg(self, value: float | None) -> None:
        if value is not None and _nonnegative("mass_kg", value) > 0.0:
            raise ValueError("Cable is massless; mass_kg must be None or zero")
        self._mass_kg = 0.0 if value is not None else None

    @property
    def pulleys(self) -> tuple:
        """Pulleys traversed by the cable, in path order."""
        return self._pulleys

    @pulleys.setter
    def pulleys(self, value: Sequence) -> None:
        self._ensure_unattached()
        pulleys = tuple(value)
        if any(not hasattr(pulley, "wrap_object") for pulley in pulleys):
            raise TypeError("pulleys must contain Pulley tools")
        self._pulleys = pulleys

    @property
    def model(self):
        """OpenSim model containing this cable, or ``None`` if unattached."""
        return self._model

    @property
    def path_spring(self):
        """The underlying OpenSim ``PathSpring``, once attached."""
        if self._spring is None:
            raise RuntimeError("cable has not been added to a model")
        return self._spring

    def set_name(self, value: str) -> None:
        """Set the cable name."""
        self.name = value

    def set_start_frame(self, value) -> None:
        """Set the cable's starting frame."""
        self.start_frame = value

    def set_start_point_m(self, value: Sequence[float]) -> None:
        """Set the cable's starting point in its frame, in metres."""
        self.start_point_m = value

    def set_end_frame(self, value) -> None:
        """Set the cable's ending frame."""
        self.end_frame = value

    def set_end_point_m(self, value: Sequence[float]) -> None:
        """Set the cable's ending point in its frame, in metres."""
        self.end_point_m = value

    def set_pulleys(self, value: Sequence) -> None:
        """Set the ordered pulley tools along the cable path."""
        self.pulleys = value

    def set_stiffness_n_m(self, value: float) -> None:
        """Set the cable stiffness in newtons per metre."""
        self.stiffness_n_m = value

    def set_resting_length_m(self, value: float | None) -> None:
        """Set the cable's resting length, or clear it before attachment."""
        self.resting_length_m = value

    def set_diameter_m(self, value: float | None) -> None:
        """Set the optional cable diameter in metres."""
        self.diameter_m = value

    def set_mass_kg(self, value: float | None) -> None:
        """Set the cable mass; only zero or ``None`` is supported."""
        self.mass_kg = value

    def clone(self) -> Cable:
        """Return a detached copy of this cable's path configuration.

        The copy reuses the same endpoint frames and pulley tools, but does
        not add a force to a model. Rename it before attaching it to a model
        that already contains this cable.
        """
        return type(self)(
            self._name,
            self._start_frame,
            self._start_point_m,
            self._end_frame,
            self._end_point_m,
            self._pulleys,
            stiffness_n_m=self._stiffness_n_m,
            resting_length_m=self.resting_length_m,
            diameter_m=self._diameter_m,
            mass_kg=self._mass_kg,
        )

    def copy(self) -> Cable:
        """Return a detached copy of this cable's path configuration."""
        return self.clone()

    def add_to_model(self, model):
        """Add the path spring to ``model`` and set its initial resting length.

        When no resting length is supplied, this initializes the model to
        measure the routed path in its default configuration, then resets the
        system with that measured length to avoid initial preload.

        All pulleys in the path must already be attached to ``model``.

        Args:
            model: OpenSim model that will own the path spring.

        Returns:
            The created OpenSim ``PathSpring``.
        """
        if self._model is not None:
            if self._model is model:
                return self._spring
            raise RuntimeError("cable is already attached to another model")
        for pulley in self._pulleys:
            if pulley.model is not model:
                raise ValueError("all pulleys must be attached to the same model first")
        spring = opensim.PathSpring(
            self._name,
            self._resting_length_m if self._resting_length_m is not None else 0.0,
            self._stiffness_n_m,
            0.0,
        )
        path = spring.updGeometryPath()
        path.appendNewPathPoint("cable_origin", self._start_frame, opensim.Vec3(*self._start_point_m))
        path.appendNewPathPoint("cable_termination", self._end_frame, opensim.Vec3(*self._end_point_m))
        for index, pulley in enumerate(self._pulleys):
            path.addPathWrap(pulley.wrap_object)
            path.getWrapSet().get(index).setName(f"{self._name}_wrap_{index}")
        model.addForce(spring)
        self._model = model
        self._spring = spring
        state = model.initSystem()
        model.realizePosition(state)
        if self._resting_length_m is None:
            self._resting_length_m = spring.getLength(state)
            spring.setRestingLength(self._resting_length_m)
            state = model.initSystem()
            model.realizePosition(state)
        self._initial_state = state
        for pulley in self._pulleys:
            pulley._set_cable_state(self, state)
        return spring

    def get_length(self, state=None) -> float:
        """Return the current routed cable length in metres.

        Args:
            state: Model state to evaluate, or ``None`` to use the cable's
                initial state.
        """
        state = self._resolve_state(state)
        self._model.realizePosition(state)
        return float(self.path_spring.getLength(state))

    def get_tension(self, state=None) -> float:
        """Return the current cable tension in newtons.

        Args:
            state: Model state to evaluate, or ``None`` to use the cable's
                initial state.
        """
        state = self._resolve_state(state)
        self._model.realizeDynamics(state)
        return float(self.path_spring.getTension(state))

    def get_pulley_contact_points(
        self, pulley, state=None
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Return entry and exit contact points in ground coordinates.

        The result follows the direction from ``start_frame`` to
        ``end_frame`` and each point is expressed in metres.

        Args:
            pulley: Pulley on this cable's path.
            state: Model state to evaluate, or ``None`` to use the cable's
                initial state.

        Returns:
            A pair ``(entry_point, exit_point)`` in Ground coordinates.
        """
        try:
            pulley_index = self._pulleys.index(pulley)
        except ValueError as exc:
            raise ValueError("pulley is not part of this cable path") from exc
        state = self._resolve_state(state)
        self._model.realizePosition(state)
        current_path = self.path_spring.getGeometryPath().getCurrentPath(state)
        wrap_name = pulley.wrap_object.getName()
        points = []
        for index in range(current_path.getSize()):
            path_point = current_path.get(index)
            wrap_object = path_point.getWrapObject()
            if wrap_object is not None and wrap_object.getName() == wrap_name:
                location = path_point.getLocationInGround(state)
                points.append(tuple(float(location[i]) for i in range(3)))
        if len(points) != 2:
            raise RuntimeError(
                f"cable path does not currently wrap over pulley {pulley.name!r}"
            )
        return (
            points[0],
            points[1],
        )

    def _resolve_state(self, state):
        if self._model is None:
            raise RuntimeError("cable has not been added to a model")
        if state is not None:
            if not isinstance(state, opensim.State):
                raise TypeError("state must be an opensim.State or None")
            for pulley in self._pulleys:
                pulley._set_cable_state(self, state)
            return state
        return self._initial_state

    def _ensure_unattached(self) -> None:
        if self._model is not None:
            raise RuntimeError("cable path cannot change after model attachment")

    def _set_model_state(self, state) -> None:
        self._initial_state = state
        for pulley in self._pulleys:
            pulley._set_cable_state(self, state)

    def _remove_from_model(self, model) -> None:
        if self._model is not model:
            raise ValueError("cable is not attached to this model")
        force_set = model.updForceSet()
        force_index = next(
            (
                index
                for index in range(force_set.getSize())
                if force_set.get(index).getName() == self._name
            ),
            None,
        )
        if force_index is None:
            raise RuntimeError(f"could not find cable force {self._name!r}")
        if not force_set.remove(force_index):
            raise RuntimeError(f"could not remove cable force {self._name!r}")
        for pulley in self._pulleys:
            if pulley._cable is self:
                pulley._set_cable_state(None, None)
        self._model = None
        self._spring = None
        self._initial_state = None

    def _clone_for_model(self, model, state) -> Cable:
        if self._model is None:
            raise RuntimeError("cable must be attached before it can be cloned")
        start_frame = model.getComponent(
            self._start_frame.getAbsolutePathString()
        )
        end_frame = model.getComponent(self._end_frame.getAbsolutePathString())
        pulleys = tuple(pulley._clone_for_model(model) for pulley in self._pulleys)
        clone = type(self)(
            self._name,
            start_frame,
            self._start_point_m,
            end_frame,
            self._end_point_m,
            pulleys,
            stiffness_n_m=self._stiffness_n_m,
            resting_length_m=self._resting_length_m,
            diameter_m=self._diameter_m,
            mass_kg=self._mass_kg,
        )
        spring = opensim.PathSpring.safeDownCast(
            model.getForceSet().get(self._name)
        )
        if spring is None:
            raise RuntimeError(f"could not find cable force {self._name!r} in clone")
        clone._model = model
        clone._spring = spring
        clone._set_model_state(state)
        return clone
