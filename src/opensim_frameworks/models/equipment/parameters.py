"""Declarative parameters and coordinates of an equipment (see ``Equipment``)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

# The converters (``finite``, ``positive``, ``non_negative``, ``point``,
# ``positive_tuple``, ``interval``, ``optional``) are imported from this module.
# ``Param`` and ``Coord`` describe the parameters and coordinates of an equipment;
# the converters validate a value and are used as ``osf.positive``, ``osf.point``...
__all__ = [
    "Param",
    "Coord",
    "finite",
    "positive",
    "non_negative",
    "point",
    "positive_tuple",
    "interval",
    "optional",
]

_UNIT_SUFFIXES = ("_kg_m3", "_mm", "_deg", "_kg")


# ----------------------------------------------------------------------
# Converters: validate a value and return it in canonical form
# ----------------------------------------------------------------------


def finite(value: Any) -> float:
    """Finite number."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("must be finite")
    return value


def positive(value: Any) -> float:
    """Number > 0."""
    value = float(value)
    if not value > 0.0:
        raise ValueError("must be positive")
    return value


def non_negative(value: Any) -> float:
    """Finite number >= 0."""
    value = float(value)
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError("must be finite and >= 0")
    return value


def point(value: Any) -> tuple[float, float]:
    """Planar point ``(x, y)``; a third coordinate (z) is accepted and dropped."""
    value = tuple(float(v) for v in value)
    if len(value) not in (2, 3):
        raise ValueError("must be 2 or 3 values (x, y[, z])")
    return value[:2]


def positive_tuple(size: int) -> Callable[[Any], tuple[float, ...]]:
    """Converter of ``size`` positive numbers."""

    def convert(value: Any) -> tuple[float, ...]:
        value = tuple(float(v) for v in value)
        if len(value) != size or not all(v > 0.0 for v in value):
            raise ValueError(f"must be {size} positive values")
        return value

    return convert


def interval(
    low_min: float | None = None, high_max: float | None = None
) -> Callable[[Any], tuple[float, float]]:
    """Converter of a ``(low, high)`` pair with ``low < high`` and optional bounds."""

    def convert(value: Any) -> tuple[float, float]:
        value = tuple(float(v) for v in value)
        if len(value) != 2 or not value[0] < value[1]:
            raise ValueError("must be (low, high) with low < high")
        if low_min is not None and value[0] < low_min:
            raise ValueError(f"low must be >= {low_min:g}")
        if high_max is not None and value[1] > high_max:
            raise ValueError(f"high must be <= {high_max:g}")
        return value

    return convert


def optional(converter: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """Converter that also accepts ``None``."""

    def convert(value: Any) -> Any:
        return None if value is None else converter(value)

    return convert


# ----------------------------------------------------------------------
# Table entries
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Param:
    """A constructor parameter of a parametric equipment.

    Parameters
    ----------
    name : str
        Parameter name; the value is stored in ``_<name>`` and exposed as the
        read-only property ``<name>`` and the setter ``set_<name>`` without
        its unit suffix (``_mm``, ``_deg``, ``_kg``, ``_kg_m3``).
    default : Any
        Default value (converted like any other).
    convert : callable, default=float
        Validates a value and returns it in canonical form; it raises
        ``ValueError`` (or ``TypeError``) for an invalid one.
    doc : str, optional
        One-line description used as the docstring of property and setter.
    rebuild : bool, default=True
        Whether the setter rebuilds the OpenSim model. Parameters that are
        only stored (not part of the model) set it to ``False``.
    """

    name: str
    default: Any
    convert: Callable[[Any], Any] = float
    doc: str = ""
    rebuild: bool = True

    @property
    def setter_name(self) -> str:
        """Name of the generated setter."""
        stem = self.name
        for suffix in _UNIT_SUFFIXES:
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        return f"set_{stem}"


@dataclass(frozen=True)
class Coord:
    """A single-DOF coordinate of a parametric equipment.

    The equipment gets the properties ``<name>_<unit>`` (current value, from
    the model state) and ``<name>_range_<unit>`` and the setter
    ``set_<name>(value, range_min=None, range_max=None)``.

    Parameters
    ----------
    name : str
        Coordinate name in the model.
    unit : str
        ``"deg"`` or ``"mm"``: unit of the public values.
    factor : float
        Factor from the public unit to radians or metres.
    value : str
        Name of the stored parameter holding the initial value, in the public
        unit (rebuilds restart from it; the setter keeps it updated).
    range : str
        Name of the stored attribute (``_<range>``) holding the ``(low, high)``
        limits in the public unit.
    """

    name: str
    unit: str
    factor: float
    value: str
    range: str

    @property
    def value_property(self) -> str:
        """Name of the property returning the current value."""
        return f"{self.name}_{self.unit}"

    @property
    def range_property(self) -> str:
        """Name of the property returning the current limits."""
        return f"{self.name}_range_{self.unit}"


def _stored_property(name: str, doc: str) -> property:
    def getter(self: Any) -> Any:
        return getattr(self, "_" + name)

    return property(getter, doc=doc)


def _coordinate_getter(coord: Coord) -> Callable[[Any], float]:
    return lambda self: self._coordinate_value(coord.name)


def _range_getter(coord: Coord) -> Callable[[Any], tuple[float, float]]:
    return lambda self: self._coordinate_range(coord.name)


def _coordinate_setter(coord: Coord) -> Callable[..., None]:
    def setter(
        self: Any,
        value: float,
        range_min: float | None = None,
        range_max: float | None = None,
    ) -> None:
        self._set_coordinate(coord.name, value, range_min, range_max)

    setter.__name__ = f"set_{coord.name}"
    setter.__doc__ = (
        f"Set {coord.name}, in {coord.unit}.\n\n"
        "``range_min`` / ``range_max`` replace the coordinate limits when given; "
        "omitted limits are kept. The value must lie within the resulting range. "
        "The new value and range also become the ones used when the model is "
        "rebuilt.\n\nRaises\n------\nValueError\n    If the value is not finite or "
        "outside the resulting range, or the limits are not allowed."
    )
    return setter


def _parameter_setter(param: Param) -> Callable[[Any, Any], None]:
    def setter(self: Any, value: Any) -> None:
        self._update(param.name, value)

    setter.__name__ = param.setter_name
    effect = (
        "The value is validated and the model is rebuilt."
        if param.rebuild
        else "The value is validated and stored; the model is not rebuilt."
    )
    setter.__doc__ = f"Set: {param.doc[:1].lower() + param.doc[1:]}\n\n{effect}"
    return setter

