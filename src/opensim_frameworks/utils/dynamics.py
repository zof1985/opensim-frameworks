"""Inverse dynamics and muscle optimization helpers for recorded trajectories.

Equipment-agnostic building blocks of the ``simulate_dynamics`` methods:
smoothing and differentiation of recorded states, OpenSim inverse dynamics by
coordinate name, Newton-Euler moments of a group of bodies and static
optimization of muscle activations.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import lsq_linear

from .filters import filter_array
from .opensim import (
    body_mass_center_array,
    import_opensim,
    numpy_to_vector,
    rotation_to_numpy,
    vec3_to_numpy,
    vector_to_numpy,
)

opensim = import_opensim()

__all__ = [
    "state_variable_array",
    "speed_columns",
    "interpolate_states",
    "smooth_states",
    "mobility_map",
    "inverse_dynamics",
    "body_inertia_array",
    "bodies_moment",
    "muscle_passive_forces",
    "muscle_static_optimization",
]

# weight of the torque equalities against the activation cost
_EQUALITY_WEIGHT = 1e6


def state_variable_array(model: Any, states: Sequence[Any]) -> np.ndarray:
    """State variable values of recorded states.

    Parameters
    ----------
    model : opensim.Model
        Model the states belong to.
    states : sequence of opensim.State
        E.g. an ``opensim.StatesTrajectory`` (anything with ``len`` is not
        required: a ``getSize``/``get`` trajectory is also accepted).

    Returns
    -------
    numpy.ndarray, shape (n_states, n_variables)
        Values in the order of ``model.getStateVariableNames()``.
    """
    if hasattr(states, "getSize"):
        states = [states.get(i) for i in range(states.getSize())]
    return np.array(
        [vector_to_numpy(model.getStateVariableValues(state)) for state in states]
    )


def _coordinate_columns(model: Any) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Names of the coordinates and columns of their values and speeds."""
    names = model.getStateVariableNames()
    index = {names.get(i): i for i in range(names.getSize())}
    found = []
    for name, column in index.items():
        base = name.rsplit("/", 1)[0]
        if name.endswith("/speed") and base + "/value" in index:
            found.append((base.rsplit("/", 1)[1], index[base + "/value"], column))
    return (
        [item[0] for item in found],
        np.array([item[1] for item in found], int),
        np.array([item[2] for item in found], int),
    )


def speed_columns(model: Any) -> tuple[np.ndarray, np.ndarray]:
    """Columns of the coordinate values and of their speeds in a state vector.

    Parameters
    ----------
    model : opensim.Model
        Initialized model.

    Returns
    -------
    tuple of numpy.ndarray
        ``(value_columns, speed_columns)``: ``speed_columns[k]`` is the column
        of the speed of the coordinate whose value is in ``value_columns[k]``,
        in the order of ``model.getStateVariableNames()``.
    """
    _, value_columns, speed_columns_ = _coordinate_columns(model)
    return value_columns, speed_columns_


def interpolate_states(
    table: np.ndarray,
    columns: tuple[np.ndarray, np.ndarray],
    grid: np.ndarray,
    parameter: float,
    rate: float,
) -> np.ndarray:
    """State vector at a value of the parameter driving a table of states.

    The rows of ``table`` are states computed at the increasing values
    ``grid`` of one scalar parameter (e.g. an angle). Between two rows all
    variables are linear in the parameter; outside the grid the first or last
    segment is extrapolated. The speed of every coordinate follows from its
    slope: ``d(value)/d(parameter) * rate``, ``rate`` being the derivative of
    the parameter with respect to time.

    The interpolation is written as ``row + w * (next - row)`` so that
    constant variables (e.g. locked coordinates) stay bit-identical, unlike
    ``(1 - w) * row + w * next``, whose rounding makes OpenSim warn about
    changes to locked coordinates.

    Parameters
    ----------
    table : numpy.ndarray, shape (n_grid, n_variables)
        State vectors at ``grid``.
    columns : tuple of numpy.ndarray
        Result of :func:`speed_columns`.
    grid : numpy.ndarray, shape (n_grid,)
        Strictly increasing parameter values of the rows (``n_grid >= 2``).
    parameter : float
        Value of the parameter.
    rate : float
        Time derivative of the parameter, in the units of ``grid`` per second
        (the speeds come out in the units of the coordinates per second).

    Returns
    -------
    numpy.ndarray, shape (n_variables,)
        Interpolated state vector.
    """
    grid = np.asarray(grid, dtype=float)
    i = int(np.clip(np.searchsorted(grid, parameter, side="right") - 1, 0, len(grid) - 2))
    step = grid[i + 1] - grid[i]
    weight = (parameter - grid[i]) / step
    result = table[i] + weight * (table[i + 1] - table[i])
    slope = (table[i + 1] - table[i]) / step
    result[columns[1]] = slope[columns[0]] * rate
    return result


def smooth_states(
    model: Any,
    states: np.ndarray,
    times: np.ndarray,
    cutoff_hz: float,
    order: int = 2,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Low-pass filter the coordinates of recorded states and differentiate them.

    Coordinates are filtered forward-backward (no phase shift); constant
    coordinates are left untouched so that locked coordinates stay
    bit-identical. Speeds and accelerations are the first and second
    derivatives of the filtered values.

    Parameters
    ----------
    model : opensim.Model
        Model the states belong to.
    states : numpy.ndarray, shape (n_states, n_variables)
        Rows of state variable values (see :func:`state_variable_array`).
    times : numpy.ndarray, shape (n_states,)
        Increasing, nearly uniform sample times in seconds.
    cutoff_hz : float
        Cut-off frequency; it must be below half the sampling frequency.
    order : int, default=2
        Order of the Butterworth filter (applied twice).

    Returns
    -------
    tuple
        The states with filtered coordinate values and speeds (the other
        state variables are unchanged) and the accelerations by coordinate
        name (rad/s^2 or m/s^2).

    Raises
    ------
    ValueError
        If the cut-off is not below half the sampling frequency or the shapes
        do not match.
    """
    states = np.asarray(states, dtype=float)
    times = np.asarray(times, dtype=float)
    if states.ndim != 2 or len(times) != len(states) or len(times) < 3:
        raise ValueError("states must be (n, variables) with n >= 3 matching times")
    coordinate_names, value_columns, speed_columns_ = _coordinate_columns(model)

    sampling_hz = 1.0 / float(np.median(np.diff(times)))
    if not 0.0 < cutoff_hz < sampling_hz / 2.0:
        raise ValueError(
            "cutoff_hz must be in (0, half the sampling frequency = "
            f"{sampling_hz / 2:g} Hz)"
        )
    values = states[:, value_columns]
    moving = np.ptp(values, axis=0) > 1e-9
    filtered = values.copy()
    if moving.any():
        filtered[:, moving] = filter_array(
            values[:, moving], cutoff_hz, order, "lowpass", True, sampling_hz
        )
    speeds = np.gradient(filtered, times, axis=0)
    accelerations = np.gradient(speeds, times, axis=0)

    result = states.copy()
    result[:, value_columns] = filtered
    result[:, speed_columns_] = speeds
    return result, {
        name: accelerations[:, k] for k, name in enumerate(coordinate_names)
    }


def mobility_map(model: Any, state: Any | None = None) -> dict[str, int]:
    """Index of the mobility (entry of the generalized speeds) of every coordinate.

    Parameters
    ----------
    model : opensim.Model
        Initialized model.
    state : opensim.State, optional
        State to copy; defaults to ``model.state``.

    Returns
    -------
    dict
        Coordinate name -> index in the vectors of generalized speeds,
        accelerations and forces of the multibody system.
    """
    work = opensim.State(model.state if state is None else state)
    coordinates = model.getCoordinateSet()
    count = coordinates.getSize()
    for k in range(count):
        coordinates.get(k).setSpeedValue(work, k + 1.0)
    model.realizeVelocity(work)
    speeds = vector_to_numpy(work.getU())
    return {
        coordinates.get(k).getName(): int(np.argmin(np.abs(speeds - (k + 1.0))))
        for k in range(count)
    }


def inverse_dynamics(
    model: Any,
    state: Any,
    accelerations: Mapping[str, float],
    mobilities: Mapping[str, int] | None = None,
    solver: Any | None = None,
) -> dict[str, float]:
    """Generalized forces producing given coordinate accelerations.

    Uses OpenSim's ``InverseDynamicsSolver`` with the forces of the model
    (gravity and any other enabled force) at the position and speeds of
    ``state``.

    Parameters
    ----------
    model : opensim.Model
        Initialized model.
    state : opensim.State
        State with the positions and speeds.
    accelerations : mapping
        Coordinate name -> acceleration; omitted coordinates have zero.
    mobilities : mapping, optional
        Result of :func:`mobility_map` (computed when omitted).
    solver : opensim.InverseDynamicsSolver, optional
        Solver to reuse.

    Returns
    -------
    dict
        Coordinate name -> generalized force to apply (N·m or N) for every
        coordinate of the model.
    """
    mobilities = mobility_map(model, state) if mobilities is None else mobilities
    solver = opensim.InverseDynamicsSolver(model) if solver is None else solver
    udot = opensim.Vector(len(mobilities), 0.0)
    for name, value in accelerations.items():
        udot.set(mobilities[name], float(value))
    forces = vector_to_numpy(solver.solve(state, udot))
    return {name: float(forces[index]) for name, index in mobilities.items()}


def body_inertia_array(body: Any) -> np.ndarray:
    """Inertia tensor of a body about its mass centre, in the body frame.

    Parameters
    ----------
    body : opensim.Body

    Returns
    -------
    numpy.ndarray, shape (3, 3)
        Symmetric tensor in kg·m² (off-diagonal terms are minus the products
        of inertia).
    """
    inertia = body.getInertia()
    xx, yy, zz = vec3_to_numpy(inertia.getMoments())
    xy, xz, yz = vec3_to_numpy(inertia.getProducts())
    return np.array([[xx, -xy, -xz], [-xy, yy, -yz], [-xz, -yz, zz]])


def bodies_moment(
    model: Any,
    bodies: Sequence[Any],
    states: np.ndarray,
    times: np.ndarray,
    point: Callable[[Any], np.ndarray],
    gravity: Sequence[float] = (0.0, -9.80665, 0.0),
) -> np.ndarray:
    """Moment about a point of the forces (other than gravity) acting on bodies.

    Newton-Euler equations summed over ``bodies``::

        sum(I a + w x (I w) + (c - p) x m (acc_c - g))

    i.e. the moment about ``p`` that all the external actions except gravity
    (joint reactions, contacts, loads) must exert on the group to produce the
    recorded motion. ``p`` may move. Velocities come from the speeds of the
    states and accelerations from their numerical derivative, so the states
    should be smooth (see :func:`smooth_states`).

    Parameters
    ----------
    model : opensim.Model
        Model with a working ``state``.
    bodies : sequence of opensim.Body
        Bodies of the group.
    states : numpy.ndarray, shape (n_states, n_variables)
        State variable values of the samples.
    times : numpy.ndarray, shape (n_states,)
        Sample times in seconds.
    point : callable
        ``point(state)`` -> point in Ground (3,) at which the moment is taken,
        evaluated after ``state`` has been realized to velocity.
    gravity : sequence of 3 floats
        Gravity vector in Ground.

    Returns
    -------
    numpy.ndarray, shape (n_states, 3)
        Moment in Ground (N·m).
    """
    state = model.state
    times = np.asarray(times, dtype=float)
    gravity = np.asarray(gravity, dtype=float)
    masses = np.array([body.get_mass() for body in bodies])
    centres = [body_mass_center_array(body) for body in bodies]
    local_inertia = np.array([body_inertia_array(body) for body in bodies])

    count = len(times)
    position = np.zeros((count, len(bodies), 3))
    velocity = np.zeros_like(position)
    omega = np.zeros_like(position)
    rotation = np.zeros((count, len(bodies), 3, 3))
    origin = np.zeros((count, 3))
    for i in range(count):
        model.setStateVariableValues(state, numpy_to_vector(states[i]))
        model.realizeVelocity(state)
        for b, (body, centre) in enumerate(zip(bodies, centres)):
            station = opensim.Vec3(*centre)
            position[i, b] = vec3_to_numpy(body.findStationLocationInGround(state, station))
            velocity[i, b] = vec3_to_numpy(body.findStationVelocityInGround(state, station))
            omega[i, b] = vec3_to_numpy(body.getAngularVelocityInGround(state))
            rotation[i, b] = rotation_to_numpy(body.getTransformInGround(state).R())
        origin[i] = np.asarray(point(state), dtype=float)

    acceleration = np.gradient(velocity, times, axis=0)
    angular_acceleration = np.gradient(omega, times, axis=0)
    inertia = np.einsum("ibjk,bkl,ibml->ibjm", rotation, local_inertia, rotation)
    rotational = np.einsum("ibjk,ibk->ibj", inertia, angular_acceleration) + np.cross(
        omega, np.einsum("ibjk,ibk->ibj", inertia, omega)
    )
    translational = np.cross(
        position - origin[:, None, :],
        masses[None, :, None] * (acceleration - gravity[None, None, :]),
    )
    return (rotational + translational).sum(axis=1)


def muscle_passive_forces(model: Any, state: Any, muscles: Sequence[Any]) -> np.ndarray:
    """Tendon force of muscles at zero activation (passive fibre force only).

    Parameters
    ----------
    model : opensim.Model
        Model with muscles.
    state : opensim.State
        State (positions, speeds) of ``model``; its muscle states are
        modified.
    muscles : sequence of opensim.Muscle

    Returns
    -------
    numpy.ndarray
        Passive force along the tendon (N) of every muscle.
    """
    for muscle in muscles:
        muscle.setActivation(state, 0.0)
    model.realizeVelocity(state)
    for muscle in muscles:
        muscle.computeEquilibrium(state)
    model.realizeDynamics(state)
    return np.array([m.getPassiveFiberForceAlongTendon(state) for m in muscles])


def muscle_static_optimization(
    model: Any,
    state: Any,
    muscles: Sequence[Any],
    coordinates: Sequence[Any],
    torques: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Muscle activations producing given torques with minimum squared activation.

    At the position and speeds of ``state`` every muscle is brought to its
    equilibrium at full activation to get its active and passive force along
    the tendon (force-length-velocity curves); a muscle then produces
    ``a * active + passive`` with ``0 <= a <= 1``. The activations minimize
    ``sum(a^2)`` such that the moments about ``coordinates`` equal ``torques``.
    Torques the muscles cannot produce are taken by reserve actuators with
    unit optimal force (cost ``reserve^2``). Coordinates that are not
    constrained are simply left out of ``coordinates``.

    Parameters
    ----------
    model : opensim.Model
        Model with muscles.
    state : opensim.State
        State (positions, speeds) of ``model``; its muscle states are
        modified.
    muscles : sequence of opensim.Muscle
        Muscles taking part in the optimization.
    coordinates : sequence of opensim.Coordinate
        Coordinates whose generalized forces are constrained.
    torques : sequence of float
        Generalized forces to produce about ``coordinates``.

    Returns
    -------
    tuple of numpy.ndarray
        Activations and tendon forces (N) of ``muscles`` and the reserve
        torque of every coordinate.
    """
    count = len(muscles)
    for muscle in muscles:
        muscle.setActivation(state, 1.0)
    model.realizeVelocity(state)
    for muscle in muscles:
        muscle.computeEquilibrium(state)
    model.realizeDynamics(state)
    active = np.array([m.getActiveFiberForceAlongTendon(state) for m in muscles])
    passive = np.array([m.getPassiveFiberForceAlongTendon(state) for m in muscles])
    arms = np.array([[m.computeMomentArm(state, c) for m in muscles] for c in coordinates])

    rhs = np.asarray(torques, dtype=float) - arms @ passive
    size = len(coordinates)
    equality = np.hstack([arms * active, np.eye(size)])
    root = math.sqrt(_EQUALITY_WEIGHT)
    matrix = np.vstack([np.eye(count + size), root * equality])
    vector = np.concatenate([np.zeros(count + size), root * rhs])
    lower = np.concatenate([np.zeros(count), np.full(size, -np.inf)])
    upper = np.concatenate([np.ones(count), np.full(size, np.inf)])
    solution = lsq_linear(matrix, vector, bounds=(lower, upper), method="bvls").x
    activation = solution[:count]
    return activation, activation * active + passive, solution[count:]
