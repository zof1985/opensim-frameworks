"""Equipment models and screen geometry."""

from __future__ import annotations

import copy
import inspect
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, ClassVar, Self

import numpy as np

from ...utils.opensim import import_opensim
from ..model import Model
from ...tools.cable import Cable
from .parameters import (
    Coord,
    Param,
    _coordinate_getter,
    _coordinate_setter,
    _parameter_setter,
    _range_getter,
    _stored_property,
)
from .screen import Screen

opensim = import_opensim()

__all__ = ["Equipment"]


class Equipment(Model, ABC):
    """Base class for user-facing OpenSim equipment.

    Concrete equipment provides its own user-fitting procedure. If it has a
    screen, :attr:`screen` returns its OpenSim body;
    otherwise it returns ``None``. The default initializer loads a serialized
    ``.osim`` model from the subclass's ``_model_path`` asset directory,
    calling ``_build`` first when that file is missing. Cable paths can be
    managed with :meth:`add_cables`, :meth:`remove_cable`, and :attr:`cables`;
    pulleys used by those cables must already be attached to the equipment.

    Equipment whose model is generated in memory from parameters declares
    them instead of providing its own initializer: ``parameters`` (a tuple of
    :class:`Param`) and, for its single-DOF coordinates, ``coordinates`` (a
    tuple of :class:`Coord`); it then implements ``_build`` and ``fit_user``.
    For such a subclass the base class provides

    * a constructor taking the parameters by position (table order) or
      keyword, with their defaults and validation (``__signature__`` is set
      from the table);
    * the property and the setter of every parameter, and the value, range
      and setter of every coordinate (a method or property defined by the
      subclass takes precedence);
    * ``get_config`` / ``set_config`` for ``.osf`` archives, from the table;
    * rollback of a setter whose new value fails validation.

    Setters validate, store, run ``_on_change`` and ``_validate`` and rebuild
    the model (unless the parameter has ``rebuild=False``). Hooks for the
    subclass:

    ``_init_derived()``
        Compute the derived attributes (listed in ``derived``) after the
        parameters are stored (constructor, ``set_config``).
    ``_on_change(name, old)``
        Update derived attributes after parameter ``name`` changed; ``old`` is
        the snapshot before the change. May raise ``ValueError``.
    ``_validate()``
        Cross-parameter checks (call ``super()._validate()`` to keep the check
        of the initial coordinate values).
    ``_check_coordinate(name, low, high)``
        Extra check of the limits requested for a coordinate.
    """

    _model_path: ClassVar[Path | None] = None
    _model_filename: ClassVar[str] = "model.osim"
    _rebuild_model_on_init: ClassVar[bool] = False
    #: constructor parameters of equipment generated from them (see the class docstring)
    parameters: ClassVar[tuple[Param, ...]] = ()
    #: single-DOF coordinates tied to parameters (initial value and limits)
    coordinates: ClassVar[tuple[Coord, ...]] = ()
    #: names of derived attributes (``_<name>``) restored when a setter fails
    derived: ClassVar[tuple[str, ...]] = ()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if self.parameters:
            self._init_from_parameters(args, kwargs)
            return
        if args or kwargs:
            raise TypeError(f"{type(self).__name__} takes no parameters")
        self.opensim = opensim
        model_directory = self.model_path
        mesh_directory = self.mesh_path
        model_file = self.model_file
        if model_directory is None:
            raise NotImplementedError(
                f"{type(self).__name__} must define its _model_path"
            )
        if not isinstance(model_directory, Path):
            raise TypeError("model_path must be a pathlib.Path")
        if not isinstance(mesh_directory, Path):
            raise TypeError("mesh_path must be a pathlib.Path")
        if not isinstance(model_file, Path):
            raise TypeError("model_file must be a pathlib.Path")

        self._model_path = model_directory
        self._mesh_path = mesh_directory
        self._model_file = model_file
        if not self.model_file.is_file() or self._rebuild_model_on_init:
            model_directory.mkdir(parents=True, exist_ok=True)
            mesh_directory.mkdir(parents=True, exist_ok=True)
            self._build()
        model_file = self.model_file
        if model_file is None or not model_file.is_file():
            raise FileNotFoundError(
                f"{type(self).__name__}._build did not create {self.model_file}"
            )
        opensim.Model.__init__(self, str(model_file))
        self.finalizeConnections()
        self.state = self.initSystem()
        self.realizePosition(self.state)

    def get_config(self) -> dict[str, Any]:
        """Python configuration saved with the framework (``.osf``).

        Equipment with declared ``parameters`` returns their values; any other
        equipment has no configuration.
        """
        if self.parameters:
            return {p.name: getattr(self, "_" + p.name) for p in self.parameters}
        return super().get_config()

    def set_config(self, config: Mapping[str, Any]) -> None:
        """Restore equipment-specific Python attributes after .osf loading.

        With declared ``parameters`` they are restored (missing ones take their
        default); an empty ``config`` (archives saved before the configuration
        was stored) leaves them unset.

        Parameters
        ----------
        config : dict[str, Any]
            Equipment configuration returned by :meth:`get_config`.
        """
        if self.parameters:
            if not isinstance(config, Mapping):
                raise TypeError("config must be a mapping")
            if not config:
                return
            self.opensim = opensim
            self._store(
                {p.name: config.get(p.name, p.default) for p in self.parameters}
            )
            self._init_derived()
            self._built = True
            return
        super().set_config(config)
        model_file = self._osf_model_file
        model_directory = model_file.parent
        self.opensim = opensim
        self._model_path = model_directory
        self._mesh_path = model_directory / "Geometry"
        self._model_file = model_file
        self.geometry_directories = (self._mesh_path,)

    @property
    def cables(self) -> tuple[Cable, ...]:
        """Cables attached to this equipment."""
        return tuple(getattr(self, "_cables", ()))

    def add_cables(self, cables: Cable | Iterable[Cable]) -> None:
        """Attach one or more cable paths to this equipment.

        All pulleys referenced by each cable must already belong to this
        equipment. The cable paths are added to the OpenSim model and exposed
        through :attr:`cables`.

        Parameters
        ----------
        cables : Cable or iterable of Cable
            Cable paths to attach.

        Raises
        ------
        TypeError
            If an item is not a :class:`Cable`.
        ValueError
            If a cable is already attached, its pulley belongs to another
            model, or a cable name is duplicated.
        """
        additions = (cables,) if isinstance(cables, Cable) else tuple(cables)
        if any(not isinstance(cable, Cable) for cable in additions):
            raise TypeError("cables must contain Cable instances")
        if not additions:
            return

        existing = self.cables
        names = {cable.name for cable in existing}
        force_names = {
            self.getForceSet().get(index).getName()
            for index in range(self.getForceSet().getSize())
        }
        for cable in additions:
            if cable.model is not None:
                raise ValueError(f"cable {cable.name!r} is already attached")
            if cable.name in names or cable.name in force_names:
                raise ValueError(f"cable name {cable.name!r} is already in use")
            if any(pulley.model is not self for pulley in cable.pulleys):
                raise ValueError(
                    f"all pulleys for cable {cable.name!r} must belong to this equipment"
                )
            names.add(cable.name)

        for cable in additions:
            cable.add_to_model(self)
            self._cables = [*self.cables, cable]
            self._refresh_cable_states()

    def remove_cable(self, cable: Cable | str) -> None:
        """Remove an attached cable by object or name.

        Raises
        ------
        KeyError
            If a cable name is not registered on this equipment.
        TypeError
            If ``cable`` is neither a :class:`Cable` nor its name.
        ValueError
            If a Cable object is not registered on this equipment.
        """
        if isinstance(cable, str):
            try:
                cable = next(item for item in self.cables if item.name == cable)
            except StopIteration as error:
                raise KeyError(f"cable {cable!r} is not attached") from error
        elif not isinstance(cable, Cable):
            raise TypeError("cable must be a Cable instance or its name")
        if not any(item is cable for item in self.cables):
            raise ValueError(f"cable {cable.name!r} is not attached to this equipment")

        cable._remove_from_model(self)
        self._cables = [item for item in self.cables if item is not cable]
        self.clear_states()
        self.state = self.initSystem()
        self.realizePosition(self.state)
        self._refresh_cable_states()

    def _refresh_cable_states(self) -> None:
        state = self.state
        self.realizePosition(state)
        for cable in self.cables:
            cable._set_model_state(state)

    # ------------------------------------------------------------------
    # Parameters and coordinates of equipment generated from a table
    # ------------------------------------------------------------------

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._param_by_name = {p.name: p for p in cls.parameters}
        if "parameters" not in cls.__dict__ and "coordinates" not in cls.__dict__:
            return
        reserved = set()
        for coord in cls.coordinates:
            reserved.update((coord.value_property, coord.range_property))
            if coord.value_property not in cls.__dict__:
                setattr(
                    cls,
                    coord.value_property,
                    property(
                        _coordinate_getter(coord),
                        doc=f"Current {coord.name}, in {coord.unit}.",
                    ),
                )
            if coord.range_property not in cls.__dict__:
                setattr(
                    cls,
                    coord.range_property,
                    property(
                        _range_getter(coord),
                        doc=f"Current (minimum, maximum) of {coord.name}, in {coord.unit}.",
                    ),
                )
            setter = f"set_{coord.name}"
            if setter not in cls.__dict__:
                setattr(cls, setter, _coordinate_setter(coord))
        for param in cls.parameters:
            if param.name in reserved:
                continue  # public name taken by a coordinate
            if param.name not in cls.__dict__:
                setattr(cls, param.name, _stored_property(param.name, param.doc))
            if param.setter_name not in cls.__dict__:
                setattr(cls, param.setter_name, _parameter_setter(param))
        if cls.parameters:
            cls.__signature__ = inspect.Signature(
                [
                    inspect.Parameter(
                        p.name,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        default=p.default,
                    )
                    for p in cls.parameters
                ]
            )

    # ------------------------------------------------------------------
    # construction and configuration
    # ------------------------------------------------------------------

    def _init_from_parameters(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        names = [p.name for p in self.parameters]
        if len(args) > len(names):
            raise TypeError(
                f"{type(self).__name__} takes at most {len(names)} positional arguments"
            )
        values = {p.name: p.default for p in self.parameters}
        for name, value in zip(names, args):
            values[name] = value
        for name, value in kwargs.items():
            if name not in values:
                raise TypeError(f"unexpected parameter {name!r}")
            if name in names[: len(args)]:
                raise TypeError(f"parameter {name!r} given twice")
            values[name] = value
        self.opensim = opensim
        self._store(values)
        self._init_derived()
        self._validate()
        self._build()

    def _store(self, values: Mapping[str, Any]) -> None:
        for param in self.parameters:
            setattr(
                self, "_" + param.name, self._convert(param, values[param.name])
            )

    @staticmethod
    def _convert(param: Param, value: Any) -> Any:
        try:
            return param.convert(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{param.name}: {error}") from error

    # ------------------------------------------------------------------
    # hooks
    # ------------------------------------------------------------------

    def _init_derived(self) -> None:
        """Compute the derived attributes from the stored parameters."""

    def _on_change(self, name: str, old: Mapping[str, Any]) -> None:
        """Update derived attributes after parameter ``name`` changed."""

    def _validate(self) -> None:
        """Check that every initial coordinate value lies in its range."""
        for coord in self.coordinates:
            value = getattr(self, "_" + coord.value)
            low, high = getattr(self, "_" + coord.range)
            if not low <= value <= high:
                raise ValueError(
                    f"{coord.value} must lie within {coord.range} {(low, high)}"
                )

    def _check_coordinate(self, name: str, low: float, high: float) -> None:
        """Extra check of the limits requested for coordinate ``name``."""

    # ------------------------------------------------------------------
    # parameters
    # ------------------------------------------------------------------

    def _snapshot(self) -> dict[str, Any]:
        names = [p.name for p in self.parameters] + list(self.derived)
        return {n: getattr(self, "_" + n) for n in names}

    def _update(self, name: str, value: Any) -> None:
        """Validate and store a new parameter value, then rebuild the model."""
        param = self._param_by_name[name]
        old = self._snapshot()
        setattr(self, "_" + name, self._convert(param, value))
        try:
            self._on_change(name, old)
            self._validate()
        except ValueError:
            for key, previous in old.items():
                setattr(self, "_" + key, previous)
            raise
        if param.rebuild:
            self._build()

    # ------------------------------------------------------------------
    # coordinates
    # ------------------------------------------------------------------

    def _coordinate(self, name: str) -> Coord:
        for coord in self.coordinates:
            if coord.name == name:
                return coord
        raise KeyError(name)

    def _apply_coordinate_seed(self, name: str) -> None:
        """Apply the stored initial value and range to a freshly built coordinate."""
        coord = self._coordinate(name)
        low, high = getattr(self, "_" + coord.range)
        coordinate = self.updCoordinateSet().get(name)
        coordinate.set_range(0, low * coord.factor)
        coordinate.set_range(1, high * coord.factor)
        coordinate.set_clamped(True)
        coordinate.setDefaultValue(getattr(self, "_" + coord.value) * coord.factor)

    def _coordinate_value(self, name: str) -> float:
        factor = self._coordinate(name).factor
        return self.getCoordinateSet().get(name).getValue(self.state) / factor

    def _coordinate_range(self, name: str) -> tuple[float, float]:
        factor = self._coordinate(name).factor
        coordinate = self.getCoordinateSet().get(name)
        return (coordinate.getRangeMin() / factor, coordinate.getRangeMax() / factor)

    def _set_coordinate(
        self,
        name: str,
        value: float,
        range_min: float | None = None,
        range_max: float | None = None,
    ) -> None:
        """Write a coordinate value (and optionally its range), public units.

        Supplied limits replace the current ones; omitted limits are kept.
        The new value must lie within the resulting range. The stored seeds
        are updated too, so that later rebuilds keep the new value/range.
        """
        coord = self._coordinate(name)
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name}: value must be finite")
        low, high = self._coordinate_range(name)
        low = low if range_min is None else float(range_min)
        high = high if range_max is None else float(range_max)
        if not low < high:
            raise ValueError(f"{name}: range_min must be lower than range_max")
        self._check_coordinate(name, low, high)
        if not low <= value <= high:
            raise ValueError(f"{name}: {value} outside the range {(low, high)}")
        coordinate = self.updCoordinateSet().get(name)
        coordinate.set_range(0, low * coord.factor)
        coordinate.set_range(1, high * coord.factor)
        coordinate.setDefaultValue(value * coord.factor)
        coordinate.setValue(self.state, value * coord.factor)
        self.realizePosition(self.state)
        setattr(self, "_" + coord.value, value)
        setattr(self, "_" + coord.range, (low, high))

    def reset_state(self) -> None:
        """Re-initialize the system at the default coordinate values.

        The stored states (see :meth:`Model.clear_states`) are dropped: they
        belong to the previous structure of the model.
        """
        self.clear_states()
        self.state = self.initSystem()
        self.realizePosition(self.state)

    @property
    def model_path(self) -> Path | None:
        """Path to the assets directory."""
        return getattr(self, "_model_path", None)

    @property
    def mesh_path(self) -> Path | None:
        """Path to the mesh directory."""
        mesh_path = getattr(self, "_mesh_path", None)
        if mesh_path is not None:
            return mesh_path
        model_path = self.model_path
        return None if model_path is None else model_path / "meshes"

    @property
    def meshes(self) -> list[Path]:
        """List of all mesh files in the mesh directory."""
        mesh_path = self.mesh_path
        if mesh_path is None:
            return []
        return sorted(mesh_path.glob("*.vtp"))

    @property
    def model_file(self) -> Path | None:
        """Path to the model file."""
        model_file = getattr(self, "_model_file", None)
        if model_file is not None:
            return model_file
        model_path = self.model_path
        return None if model_path is None else model_path / self._model_filename

    @property
    def screen(self) -> Screen | None:
        """Return this equipment's screen body, if present.

        Returns
        -------
        Screen or None
            Screen body and mesh, or ``None`` when this equipment has no screen.
        """
        return None

    def has_screen(self) -> bool:
        """Report whether this equipment provides a screen.

        Returns
        -------
        bool
            ``True`` when :attr:`screen` contains a screen body.
        """
        return self.screen is not None

    def screen_panel_corners(
        self,
        position: tuple[float, float, float] | None = None,
    ) -> np.ndarray:
        """Return the screen's four panel corners in Ground.

        Parameters
        ----------
        position : tuple of float or None, optional
            Candidate equipment-specific screen pose. ``None`` uses the
            currently attached screen.

        Returns
        -------
        numpy.ndarray, shape (4, 3)
            Screen panel corners in metres.

        Raises
        ------
        NotImplementedError
            If a candidate pose is supplied but the equipment does not
            implement candidate screen placement.
        ValueError
            If the equipment has no screen.
        """
        screen = self.screen
        if screen is None:
            raise ValueError(f"{type(self).__name__} does not provide a screen")
        if position is not None:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement candidate screen poses"
            )
        return screen.surface_corners

    def screen_panel_samples(
        self,
        grid_size: int,
        position: tuple[float, float, float] | None = None,
    ) -> np.ndarray:
        """Sample the screen panel in Ground coordinates.

        Parameters
        ----------
        grid_size : int
            Number of evenly spaced cell centres along each panel dimension.
        position : tuple of float or None, optional
            Candidate equipment-specific screen pose. ``None`` uses the
            currently attached screen.

        Returns
        -------
        numpy.ndarray, shape (grid_size**2, 3)
            Screen panel sample points in metres.

        Raises
        ------
        NotImplementedError
            If a candidate pose is supplied but the equipment does not
            implement candidate screen placement.
        ValueError
            If the equipment has no screen or ``grid_size`` is invalid.
        """
        screen = self.screen
        if screen is None:
            raise ValueError(f"{type(self).__name__} does not provide a screen")
        if position is not None:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement candidate screen poses"
            )
        return screen.samples(grid_size)

    @property
    def screen_offset_minima(self) -> tuple[float | None, float | None]:
        """Return equipment-specific lower bounds for screen offsets.

        Returns
        -------
        tuple of float or None
            Minimum horizontal and vertical offsets in millimetres. ``None``
            means that the equipment does not impose a separate lower bound.
        """
        return None, None

    @property
    def screen_position(self) -> tuple[float, float, float]:
        """Return the equipment-specific current screen pose.

        Returns
        -------
        tuple of float
            Current ``(horizontal_offset_mm, vertical_offset_mm,
            inclination_deg)``.

        Raises
        ------
        NotImplementedError
            If the equipment does not expose a configurable screen pose.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not expose a configurable screen pose"
        )

    def set_screen_position(
        self,
        horizontal_offset_mm: float,
        vertical_offset_mm: float,
        inclination_deg: float,
    ) -> None:
        """Apply a candidate pose to the equipment screen.

        Screen-bearing equipment must override this method so optimizers can
        apply the selected screen pose to its native model.

        Parameters
        ----------
        horizontal_offset_mm, vertical_offset_mm : float
            Screen mounting offsets from its equipment-specific reference, in
            millimetres.
        inclination_deg : float
            Directed panel inclination in degrees.

        Raises
        ------
        NotImplementedError
            If the equipment has a screen but does not support repositioning.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement screen repositioning"
        )

    def expand_screen_offset_limits(
        self,
        horizontal_min_mm: float | None = None,
        vertical_min_mm: float | None = None,
    ) -> None:
        """Expand equipment-specific lower bounds for screen offsets.

        Screen-bearing equipment with configurable offset limits should
        override this method. The default is suitable for equipment whose
        screen offsets do not have separate lower limits.

        Parameters
        ----------
        horizontal_min_mm : float or None, optional
            Requested minimum horizontal screen offset in millimetres.
        vertical_min_mm : float or None, optional
            Requested minimum vertical screen offset in millimetres.

        Raises
        ------
        NotImplementedError
            If the equipment has a screen with separate offset limits but
            does not support expanding them.
        """
        horizontal_limit, vertical_limit = self.screen_offset_minima
        if self.screen is not None and (
            (
                horizontal_min_mm is not None
                and horizontal_limit is not None
                and horizontal_min_mm < horizontal_limit
            )
            or (
                vertical_min_mm is not None
                and vertical_limit is not None
                and vertical_min_mm < vertical_limit
            )
        ):
            raise NotImplementedError(
                f"{type(self).__name__} does not support expanding screen offset limits"
            )

    def screen_position_constraints(
        self, position: tuple[float, float, float]
    ) -> np.ndarray:
        """Return feasibility margins for a candidate screen pose.

        Positive values indicate satisfied constraints. Equipment without
        special placement constraints inherits an always-feasible margin.

        Parameters
        ----------
        position : tuple of float
            Candidate ``(horizontal_offset_mm, vertical_offset_mm,
            inclination_deg)``.

        Returns
        -------
        numpy.ndarray
            Non-negative feasibility margins, or negative values for violated
            constraints.
        """
        return np.ones(1)

    def clone(self) -> Self:
        """Create an independent native and Python-level copy of this equipment.

        Concrete subclasses with non-copyable Python state may override this
        method. The copied OpenSim model is reinitialized so its working state
        belongs to the clone. Registered cables are rebound to the copied
        model's frames, pulleys, and path springs.

        Returns
        -------
        Equipment
            Independent copy of this equipment instance.
        """
        result = type(self).__new__(type(self))
        opensim.Model.__init__(result, self)
        result.state = result.initSystem()
        memo = {id(self): result}
        self._copy_python_attributes(result, memo)
        result.realizePosition(result.state)
        return result

    def _copy_python_attributes(self, result: Self, memo: dict[int, Any]) -> None:
        for name, value in vars(self).items():
            if name in {
                "this",
                "state",
                "_osf_state",
                "_osf_trajectory",
                "_cables",
            }:
                continue
            if name == "opensim":
                object.__setattr__(result, name, value)
            elif name == "_visualizer":
                object.__setattr__(result, name, None)
            else:
                object.__setattr__(result, name, copy.deepcopy(value, memo))
        if self.cables:
            object.__setattr__(
                result,
                "_cables",
                [
                    cable._clone_for_model(result, result.state)
                    for cable in self.cables
                ],
            )

    def show_motion(self, duration: float = 5.0, fps: float = 30.0) -> None:
        """Display a repeating excursion of the equipment's movable joints.

        Each independent coordinate moves from its minimum to its maximum
        and back, in radians or metres. Dependent coordinates follow the
        model's kinematic constraints. Coordinate locks and prescribed
        motions are disabled on a copy for the sweep, leaving the equipment's
        state and properties unchanged.

        Parameters
        ----------
        duration : float, default=5.0
            Duration of one complete cycle in seconds.
        fps : float, default=30.0
            Number of motion samples per second.

        Raises
        ------
        ValueError
            If the timing is invalid, an independent coordinate has no
            finite range or the model has no independently movable coordinates.
        """
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError("duration must be positive and finite")
        if not math.isfinite(fps) or fps <= 0.0:
            raise ValueError("fps must be positive and finite")

        from ...viewer import FrameworkViewer

        model = opensim.Model(self)
        model.geometry_directories = (
            *getattr(self, "geometry_directories", ()),
            *((self.mesh_path,) if self.mesh_path is not None else ()),
        )
        model.state = model.initSystem()
        model.realizePosition(model.state)
        coordinates = model.getCoordinateSet()
        for index in range(coordinates.getSize()):
            coordinate = coordinates.get(index)
            coordinate.set_prescribed(False)
            coordinate.setIsPrescribed(model.state, False)
            coordinate.set_locked(False)
            coordinate.setLocked(model.state, False)
        model.realizePosition(model.state)

        independent = []
        dependent = []
        for index in range(coordinates.getSize()):
            coordinate = coordinates.get(index)
            if coordinate.isDependent(model.state):
                dependent.append(coordinate)
                continue
            low, high = coordinate.getRangeMin(), coordinate.getRangeMax()
            if not math.isfinite(low) or not math.isfinite(high):
                raise ValueError(
                    f"Coordinate {coordinate.getName()!r} must have a finite range"
                )
            if low < high:
                independent.append(coordinate)
        if not independent:
            raise ValueError("equipment has no independently movable coordinates")

        intervals = max(2, 2 * math.ceil(duration * fps / 2))
        times = np.linspace(0.0, duration, intervals + 1)
        motion = opensim.TimeSeriesTable()
        animated = [*independent, *dependent]
        motion.setColumnLabels([coordinate.getName() for coordinate in animated])
        motion.addTableMetaDataString("inDegrees", "no")
        for time in times:
            progress = 1.0 - abs(2.0 * float(time) / duration - 1.0)
            for coordinate in independent:
                low, high = coordinate.getRangeMin(), coordinate.getRangeMax()
                coordinate.setValue(model.state, low + progress * (high - low), False)
            if dependent:
                model.assemble(model.state)
            model.realizePosition(model.state)
            motion.appendRow(
                float(time),
                opensim.RowVector(
                    [float(coordinate.getValue(model.state)) for coordinate in animated]
                ),
            )

        window = FrameworkViewer(model, sampling_frequency_hz=fps).show(
            motion=motion, loop=True
        )
        window.wait_closed()

    @abstractmethod
    def _build(self) -> None:
        """Construct this equipment's OpenSim model.

        Subclasses using the default initializer must also save the model and
        any display meshes under ``_model_path``.

        Raises
        ------
        NotImplementedError
            If the concrete equipment does not implement this method.
        """
        raise NotImplementedError

    @abstractmethod
    def fit_user(self, *args: Any, **kwargs: Any) -> Any:
        """Fit a user to this equipment using a subclass-specific procedure.

        Raises
        ------
        NotImplementedError
            If the concrete equipment does not implement a fitting procedure.
        """
        raise NotImplementedError

    def simulate_kinematics(self, user: Any, **kwargs: Any) -> Any:
        """Simulate a user performing this equipment's exercise gesture.

        Equipment that models a repeatable exercise gesture must override
        this method so callers can generate an animated, biomechanically
        fitted repetition starting from :meth:`fit_user`'s pose. This is a
        concrete method, not an :func:`abc.abstractmethod`, so that existing
        subclasses without a simulated gesture (e.g. ``Bike``) keep working
        unchanged, matching :meth:`set_screen_position`'s pattern.

        Parameters
        ----------
        user : Any
            User to simulate, in whatever type the concrete equipment's
            ``fit_user`` expects.
        **kwargs : Any
            Equipment-specific simulation parameters.

        Raises
        ------
        NotImplementedError
            If the equipment does not implement gesture simulation.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement user motion simulation"
        )

    @staticmethod
    def simulate_dynamics(framework: Any, **kwargs: Any) -> Any:
        """Compute the loads of a simulated exercise gesture.

        Equipment that models a repeatable exercise gesture must override
        this static method. It takes a framework like the one returned by
        :meth:`simulate_kinematics` (a user, the equipment and their recorded
        trajectories) and returns the force and torque profiles along the
        trajectory. It is a static method because everything it needs is held
        by the framework.

        Parameters
        ----------
        framework : Framework
            Framework with the recorded kinematics of user and equipment.
        **kwargs : Any
            Equipment-specific parameters.

        Raises
        ------
        NotImplementedError
            If the equipment does not implement the dynamic simulation.
        """
        raise NotImplementedError("this equipment does not implement dynamics simulation")
