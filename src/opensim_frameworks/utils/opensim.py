"""OpenSim binding, frame, and geometry utilities."""

from __future__ import annotations

import hashlib
import math
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np

__all__ = [
    "import_opensim",
    "register_geometry_search_path",
    "resolve_geometry_file",
    "vec3_to_numpy",
    "numpy_to_vec3",
    "vector_to_numpy",
    "numpy_to_vector",
    "rotation_to_numpy",
    "numpy_to_rotation",
    "local_to_global",
    "global_to_local",
    "translate_model",
    "rotate_model",
    "extend_coordinate_range",
    "weld_bodies",
    "read_vtp_vertices",
    "body_mass_center_array",
    "body_transform_array",
    "get_referenced_meshes",
]


def _ensure_visualizer_dll_path() -> None:
    if not sys.platform.startswith("win"):
        return
    library_bin = Path(sys.prefix) / "Library" / "bin"
    if not library_bin.is_dir():
        return
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    if str(library_bin) not in path_entries:
        os.environ["PATH"] = str(library_bin) + os.pathsep + os.environ.get("PATH", "")


def register_geometry_search_path(opensim: Any, directory: str | Path) -> None:
    """Register a directory with OpenSim's native mesh search paths.

    Parameters
    ----------
    opensim : module
        Imported OpenSim Python bindings exposing ``ModelVisualizer``.
    directory : str or pathlib.Path
        Directory containing geometry files. User-home markers are expanded
        and the path is resolved before registration.
    """
    opensim.ModelVisualizer.addDirToGeometrySearchPaths(
        str(Path(directory).expanduser().resolve())
    )


def resolve_geometry_file(
    opensim: Any, model: Any, filename: str, directories: Any = ()
) -> Path | None:
    """Resolve a mesh file against local and OpenSim geometry search paths.

    Parameters
    ----------
    opensim : module
        Imported OpenSim Python bindings.
    model : opensim.Model
        Model used by OpenSim's native geometry resolver.
    filename : str
        Mesh filename or path stored in a model geometry component.
    directories : iterable of str or pathlib.Path, optional
        Directories searched in order before consulting OpenSim's registered
        geometry paths.

    Returns
    -------
    pathlib.Path or None
        First matching local path, or the native resolved path. Returns
        ``None`` if the file cannot be resolved.
    """
    direct_path = Path(filename).expanduser()
    if direct_path.is_file():
        return direct_path
    for directory in directories:
        candidate = Path(directory) / filename
        if candidate.is_file():
            return candidate
    try:
        resolved = opensim.ModelVisualizer.findGeometryFile(
            model, filename, False, opensim.ArrayStr()
        )
    except (RuntimeError, TypeError):
        return None
    return Path(str(resolved)) if resolved else None


def import_opensim() -> Any:
    """Import and return the OpenSim Python bindings.

    On Windows, makes the active environment's native libraries available
    before importing OpenSim. Routine OpenSim informational logs are
    suppressed while warnings and errors remain visible.

    Returns
    -------
    module
        The imported ``opensim`` module.

    Raises
    ------
    RuntimeError
        If the OpenSim Python bindings are unavailable.
    """
    _ensure_visualizer_dll_path()
    try:
        import opensim
    except ImportError as error:
        raise RuntimeError(
            "OpenSim Python bindings are required. "
            "Install a compatible OpenSim/Conda environment first."
        ) from error
    opensim.Logger.removeFileSink()
    opensim.Logger.setLevelString("Warn")
    return opensim


def _as_vec3(point: Any, opensim: Any) -> Any:
    is_vec3 = isinstance(point, opensim.Vec3)
    coordinates = np.asarray(
        [point.get(index) for index in range(3)] if is_vec3 else point,
        dtype=float,
    )
    if coordinates.shape != (3,) or not np.all(np.isfinite(coordinates)):
        raise ValueError("point must contain three finite coordinates")
    return point if is_vec3 else opensim.Vec3(*map(float, coordinates))


@lru_cache(maxsize=1)
def _conversion_opensim() -> Any:
    return import_opensim()


def vec3_to_numpy(value: Any) -> np.ndarray:
    """Convert an OpenSim Vec3 to an independent NumPy array.

    Parameters
    ----------
    value : opensim.Vec3
        Vector containing three finite coordinates.

    Returns
    -------
    numpy.ndarray, shape (3,)
        Copy of the vector's coordinates, with dtype float.

    Raises
    ------
    TypeError
        If ``value`` is not an OpenSim Vec3.
    ValueError
        If a coordinate is not finite.

    Notes
    -----
    No units or reference frame are changed.
    """
    opensim = _conversion_opensim()
    if not isinstance(value, opensim.Vec3):
        raise TypeError("value must be an OpenSim Vec3")
    coordinates = np.array([value.get(index) for index in range(3)], dtype=float)
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("value must contain three finite coordinates")
    return coordinates


def numpy_to_vec3(value: Any) -> Any:
    """Convert three numeric coordinates to an OpenSim Vec3.

    Parameters
    ----------
    value : array-like, shape (3,) or opensim.Vec3
        Finite coordinates. An existing Vec3 is returned unchanged.

    Returns
    -------
    opensim.Vec3
        Vector containing the given coordinates.

    Raises
    ------
    ValueError
        If the input does not have shape ``(3,)`` or contains nonfinite values.

    Notes
    -----
    No units or reference frame are changed.
    """
    return _as_vec3(value, _conversion_opensim())


def vector_to_numpy(value: Any) -> np.ndarray:
    """Convert an OpenSim ``Vector`` (e.g. state variable values) to a NumPy array.

    Parameters
    ----------
    value : opensim.Vector
        Vector of any size.

    Returns
    -------
    numpy.ndarray, shape (n,)
        Copy of the vector's entries, with dtype float.

    Raises
    ------
    TypeError
        If ``value`` is not an OpenSim Vector.
    """
    opensim = _conversion_opensim()
    if not isinstance(value, opensim.Vector):
        raise TypeError("value must be an OpenSim Vector")
    return np.array([value.get(index) for index in range(value.size())], dtype=float)


def numpy_to_vector(value: Any) -> Any:
    """Convert a one-dimensional array to an OpenSim ``Vector``.

    Parameters
    ----------
    value : array-like, shape (n,)
        Numeric entries.

    Returns
    -------
    opensim.Vector
        Vector of size ``n`` with the given entries.

    Raises
    ------
    ValueError
        If the input is not one-dimensional.
    """
    opensim = _conversion_opensim()
    array = np.asarray(value, dtype=float)
    if array.ndim != 1:
        raise ValueError("value must be one-dimensional")
    vector = opensim.Vector(len(array), 0.0)
    for index, entry in enumerate(array):
        vector.set(index, float(entry))
    return vector


def _validate_rotation_matrix(matrix: np.ndarray) -> None:
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("rotation must be a finite 3x3 matrix")
    if not (
        np.max(np.abs(matrix.T @ matrix - np.eye(3))) <= 1e-6
        and abs(np.linalg.det(matrix) - 1.0) <= 1e-6
    ):
        raise ValueError("rotation must be orthonormal with determinant +1")


def rotation_to_numpy(value: Any) -> np.ndarray:
    """Convert an OpenSim Rotation to an independent NumPy matrix.

    Parameters
    ----------
    value : opensim.Rotation
        OpenSim rotation.

    Returns
    -------
    numpy.ndarray, shape (3, 3)
        Copy of the rotation matrix, with dtype float.

    Raises
    ------
    TypeError
        If ``value`` is not an OpenSim Rotation.
    ValueError
        If its matrix is not a finite proper rotation within an absolute
        tolerance of 1e-6.

    Notes
    -----
    Rows and columns are preserved; no transposition or reference-frame
    transformation is performed.
    """
    opensim = _conversion_opensim()
    if not isinstance(value, opensim.Rotation):
        raise TypeError("value must be an OpenSim Rotation")
    matrix = np.array(
        [[value.get(row, column) for column in range(3)] for row in range(3)],
        dtype=float,
    )
    _validate_rotation_matrix(matrix)
    return matrix


def numpy_to_rotation(value: Any) -> Any:
    """Convert a proper rotation matrix to an OpenSim Rotation.

    Parameters
    ----------
    value : array-like, shape (3, 3) or opensim.Rotation
        Finite matrix with orthonormal columns and determinant +1, within
        an absolute tolerance of 1e-6. An existing Rotation is validated and
        returned unchanged.

    Returns
    -------
    opensim.Rotation
        Rotation containing the given matrix entries.

    Raises
    ------
    ValueError
        If the input is not a finite 3x3 proper rotation matrix.

    Notes
    -----
    Entries are preserved without orthogonalization or transposition; no
    reference-frame transformation is performed.
    """
    opensim = _conversion_opensim()
    if isinstance(value, opensim.Rotation):
        rotation_to_numpy(value)
        return value
    matrix = np.asarray(value, dtype=float)
    _validate_rotation_matrix(matrix)
    mat33 = opensim.Mat33(*(float(entry) for entry in matrix.flat))
    # Use Simbody's trusted-matrix overload; the single-argument overload projects it.
    return opensim.Rotation(mat33, True)


def local_to_global(frame: Any, state: Any, point: Any) -> Any:
    """Express a point from a frame's local coordinates in OpenSim Ground.

    Parameters
    ----------
    frame
        OpenSim physical frame in which ``point`` is expressed.
    state
        State belonging to the frame's model, realized to the required pose.
    point
        Local point as an OpenSim ``Vec3`` or a sequence of three coordinates,
        in metres.

    Returns
    -------
    opensim.Vec3
        Point coordinates expressed in Ground, in metres.
    """
    opensim = import_opensim()
    return frame.findStationLocationInGround(state, _as_vec3(point, opensim))


def global_to_local(frame: Any, state: Any, point: Any) -> Any:
    """Express a point from OpenSim Ground in a frame's local coordinates.

    Parameters
    ----------
    frame
        OpenSim physical frame in which to express the result.
    state
        State belonging to the frame's model, realized to the required pose.
    point
        Ground point as an OpenSim ``Vec3`` or a sequence of three
        coordinates, in metres.

    Returns
    -------
    opensim.Vec3
        Point coordinates expressed in ``frame``, in metres.
    """
    opensim = import_opensim()
    ground_point = _as_vec3(point, opensim)
    return frame.getTransformInGround(state).shiftBaseStationToFrame(ground_point)


def extend_coordinate_range(
    model: Any,
    name: str,
    minimum: float | None = None,
    maximum: float | None = None,
    units: str = "degrees",
) -> bool:
    """Widen the range of a coordinate so that it contains given values.

    The range is only ever widened, never narrowed; the value, the default
    value and the ``clamped`` flag of the coordinate are left as they are.
    OpenSim does not clamp the state when a value is set outside the range
    (``Coordinate.setValue`` with ``enforceConstraints=False``), but it
    refuses to initialise a system whose default value is outside it
    (``Default coordinate value is greater than range maximum``), which is
    what happens when a model driven without joint limits is merged into a
    framework or shown by the viewer. The function neither reads nor needs a
    state: re-initialise the model afterwards (``model.initSystem()``, or the
    ``reinitialize`` of the owner of the model, which also copies the current
    values to the defaults) so that the new range takes effect.

    Parameters
    ----------
    model
        OpenSim model owning the coordinate.
    name : str
        Name of the coordinate.
    minimum, maximum : float or None, optional
        Values that the range must contain; None leaves that end as it is.
    units : {"degrees", "radians", "native"}, default="degrees"
        Unit of `minimum` and `maximum`. For a rotational coordinate
        "degrees" converts to radians, the unit of OpenSim; "radians" and
        "native" (and any unit for a translational coordinate, always in
        metres) use the values as they are.

    Returns
    -------
    bool
        True if the range was widened.

    Raises
    ------
    ValueError
        If `units` is not valid or a limit is not finite.
    """
    if units not in ("degrees", "radians", "native"):
        raise ValueError("units must be 'degrees', 'radians' or 'native'")
    opensim = import_opensim()
    coordinate = model.getCoordinateSet().get(name)
    rotational = coordinate.getMotionType() == opensim.Coordinate.Rotational
    scale = math.pi / 180.0 if (rotational and units == "degrees") else 1.0
    widened = False
    for value, current, setter, better in (
        (minimum, coordinate.getRangeMin(), coordinate.setRangeMin, min),
        (maximum, coordinate.getRangeMax(), coordinate.setRangeMax, max),
    ):
        if value is None:
            continue
        if not math.isfinite(value):
            raise ValueError("range limit must be finite")
        target = better(current, value * scale)
        if target != current:
            setter(target)
            widened = True
    return widened


def translate_model(
    model: Any,
    state: Any,
    vector: Iterable[float],
    inplace: bool = False,
) -> Any:
    """Translate a model rigidly along the Ground axes.

    Parameters
    ----------
    model : opensim.Model
        OpenSim model to copy or modify.
    state : opensim.State
        State belonging to ``model`` whose coordinates and speeds are copied.
    vector : array-like, shape (3,) or opensim.Vec3
        Requested displacement in Ground, in metres.
    inplace : bool, default=False
        If true, modify and return ``model``. Otherwise return an independent
        Framework Model copy.

    Returns
    -------
    opensim_frameworks.Model or opensim.Model
        Translated model. A copy is returned unless ``inplace`` is true.

    Raises
    ------
    TypeError
        If ``model``, ``state``, or ``inplace`` has an invalid type.
    ValueError
        If ``vector`` does not contain three finite coordinates.
    """
    opensim = import_opensim()
    displacement = np.asarray(
        [vector.get(index) for index in range(3)]
        if isinstance(vector, opensim.Vec3)
        else vector,
        dtype=float,
    )
    if displacement.shape != (3,) or not np.all(np.isfinite(displacement)):
        raise ValueError("vector must contain three finite coordinates")
    return _transform_model(
        model,
        state,
        displacement,
        np.eye(3),
        inplace,
    )


def _body_fixed_xyz_matrix(angles: np.ndarray) -> np.ndarray:
    x, y, z = angles
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)
    return np.array(
        [
            [cy * cz, -cy * sz, sy],
            [cx * sz + sx * sy * cz, cx * cz - sx * sy * sz, -sx * cy],
            [sx * sz - cx * sy * cz, sx * cz + cx * sy * sz, cx * cy],
        ]
    )


def _body_fixed_xyz_angles(matrix: np.ndarray) -> tuple[float, float, float]:
    y = math.asin(max(-1.0, min(1.0, matrix[0, 2])))
    if abs(matrix[0, 2]) < 1.0 - 1e-12:
        x = math.atan2(-matrix[1, 2], matrix[2, 2])
        z = math.atan2(-matrix[0, 1], matrix[0, 0])
    else:
        x = math.atan2(matrix[2, 1], matrix[1, 1])
        z = 0.0
    return x, y, z


def _transform_model(
    model: Any,
    state: Any,
    translation: np.ndarray,
    rotation: np.ndarray,
    inplace: bool,
) -> Any:
    opensim = import_opensim()
    from ..models.model import Model

    if not isinstance(model, opensim.Model):
        raise TypeError("model must be an opensim.Model")
    if not isinstance(state, opensim.State):
        raise TypeError("state must be an opensim.State")
    if not isinstance(inplace, bool):
        raise TypeError("inplace must be a bool")

    variable_names = model.getStateVariableNames()
    variable_values = model.getStateVariableValues(state)
    time = state.getTime()
    result = model if inplace else Model.from_model(model)
    components = result.getComponentsList()
    used_names = {component.getName() for component in components}
    anchor_name = "opensim_frameworks_ground_offset"
    suffix = 2
    while anchor_name in used_names:
        anchor_name = f"opensim_frameworks_ground_offset_{suffix}"
        suffix += 1

    anchor = opensim.PhysicalOffsetFrame(
        anchor_name, result.getGround(), opensim.Transform()
    )
    anchor.set_translation(opensim.Vec3(*map(float, translation)))
    anchor.set_orientation(opensim.Vec3(*_body_fixed_xyz_angles(rotation)))
    result.addComponent(anchor)
    anchor.thisown = False
    result.finalizeFromProperties()

    anchor_path = f"/{anchor_name}"
    for component in components:
        if component.getAbsolutePathString() == anchor_path:
            continue
        for socket_name in component.getSocketNames():
            socket = component.updSocket(socket_name)
            if socket.isListSocket():
                paths = [
                    socket.getConnecteePath(index)
                    for index in range(socket.getNumConnectees())
                ]
                if any(path in ("ground", "/ground") for path in paths):
                    connectees = [
                        socket.getConnecteeAsObject(index)
                        for index in range(socket.getNumConnectees())
                    ]
                    socket.disconnect()
                    for path, connectee in zip(paths, connectees):
                        socket.connect(
                            anchor
                            if path in ("ground", "/ground")
                            else connectee
                        )
            elif socket.getConnecteePath() in ("ground", "/ground"):
                socket.connect(anchor)

    result.finalizeConnections()
    result_state = result.initSystem()
    for index in range(variable_names.getSize()):
        result.setStateVariableValue(
            result_state,
            variable_names.get(index),
            variable_values.get(index),
        )
    result_state.setTime(time)
    result.realizePosition(result_state)
    if isinstance(result, Model):
        result.state = result_state
    return result


def rotate_model(
    model: Any,
    state: Any,
    origin: Iterable[float],
    angles: Iterable[float],
    degrees: bool = True,
    inplace: bool = False,
) -> Any:
    """Rotate a model rigidly around a point in Ground.

    Rotations are applied successively about the mobile X, Y, and Z axes,
    initially aligned with Ground. Every model socket attached directly to
    Ground is redirected through a new offset frame, preserving its local
    transform while rotating the model as a whole.

    Parameters
    ----------
    model : opensim.Model
        OpenSim model to copy and rotate. Framework ``Model`` subclasses
        retain their Python-side configuration.
    state : opensim.State
        State belonging to ``model`` whose coordinates and speeds are copied.
    origin : array-like, shape (3,) or opensim.Vec3
        Rotation centre in Ground, in metres.
    angles : array-like, shape (3,) or opensim.Vec3
        Successive X, Y, and Z rotation angles.
    degrees : bool, default=True
        Whether ``angles`` are in degrees. If false, they are in radians.
    inplace : bool, default=False
        If true, modify and return ``model``. Otherwise return an independent
        Framework Model copy.

    Returns
    -------
    opensim_frameworks.Model or opensim.Model
        Rotated model. A copy is returned unless ``inplace`` is true.

    Raises
    ------
    TypeError
        If ``model`` is not an ``opensim.Model``, ``state`` is not an
        ``opensim.State``, or ``degrees`` or ``inplace`` is not a bool.
    ValueError
        If ``origin`` or ``angles`` do not contain three finite coordinates.
    """
    if not isinstance(degrees, bool):
        raise TypeError("degrees must be a bool")
    if not isinstance(inplace, bool):
        raise TypeError("inplace must be a bool")

    opensim = import_opensim()
    centre = np.asarray(
        [origin.get(index) for index in range(3)]
        if isinstance(origin, opensim.Vec3)
        else origin,
        dtype=float,
    )
    rotation_angles = np.asarray(
        [angles.get(index) for index in range(3)]
        if isinstance(angles, opensim.Vec3)
        else angles,
        dtype=float,
    )
    if centre.shape != (3,) or not np.all(np.isfinite(centre)):
        raise ValueError("origin must contain three finite coordinates")
    if rotation_angles.shape != (3,) or not np.all(np.isfinite(rotation_angles)):
        raise ValueError("angles must contain three finite coordinates")
    if degrees:
        rotation_angles = np.radians(rotation_angles)

    rotation = _body_fixed_xyz_matrix(rotation_angles)
    return _transform_model(
        model,
        state,
        centre - rotation @ centre,
        rotation,
        inplace,
    )


def _step_name(value: str, used: set[str]) -> str:
    base = re.sub(r"\W", "_", value).strip("_") or "body"
    name, index = base, 1
    while name in used:
        index += 1
        name = f"{base}_{index}"
    used.add(name)
    return name


def weld_bodies(
    bodies: list[Any],
    meshes: list[str | Path | list[str | Path] | tuple[str | Path, ...]] | None = None,
    fuse_meshes: bool = True,
) -> Any:
    """Combine bodies and optionally fuse their corresponding mesh files.

    All bodies and mesh coordinates must use the same reference frame. When
    ``meshes`` is omitted, attached OpenSim mesh geometry is copied. When
    supplied, each entry contains the mesh path(s) corresponding to the body
    at the same index. Compatible meshes are fused by visual style unless
    ``fuse_meshes`` is ``False``, in which case each mesh is attached separately
    and the original resolved paths are returned as a tuple.

    Parameters
    ----------
    bodies
        OpenSim bodies to combine.
    meshes
        Optional list with one entry per body. An entry can be a single path
        or a list/tuple of paths.
    fuse_meshes
        Whether to fuse explicitly supplied meshes. This option has no effect
        when ``meshes`` is omitted.

    Returns
    -------
    opensim.Body or tuple[opensim.Body, Path | list[Path] | tuple[Path, ...]]
        The combined body alone when ``meshes`` is ``None``; otherwise a pair
        containing the body and either fused mesh path(s) or, when
        ``fuse_meshes`` is ``False``, the tuple of original mesh paths.

    Raises
    ------
    ValueError
        If no bodies are provided, mesh counts differ from the body count, or
        the combined mass is not positive.
    TypeError
        If bodies or mesh paths have unsupported types, or body geometry is
        not mesh geometry when ``meshes`` is omitted.
    FileNotFoundError
        If a source mesh cannot be found.
    RuntimeError
        If VTK fails to read or write a fused mesh.
    """
    opensim = import_opensim()
    if not isinstance(fuse_meshes, bool):
        raise TypeError("fuse_meshes must be a bool")
    if not isinstance(bodies, list):
        raise TypeError("bodies must be a list of opensim.Body instances")
    if not bodies:
        raise ValueError("at least one body is required")
    if any(not isinstance(body, opensim.Body) for body in bodies):
        raise TypeError("all bodies must be opensim.Body instances")

    mesh_paths_by_body: list[tuple[Path, ...]] | None = None
    if meshes is not None:
        if not isinstance(meshes, list):
            raise TypeError("meshes must be a list or None")
        if len(meshes) != len(bodies):
            raise ValueError("meshes must have the same length as bodies")
        mesh_paths_by_body = []
        for body_meshes in meshes:
            if isinstance(body_meshes, (str, Path)):
                paths = (body_meshes,)
            elif isinstance(body_meshes, (list, tuple)):
                paths = body_meshes
            else:
                raise TypeError(
                    "each meshes entry must be a path or a list/tuple of paths"
                )
            if any(not isinstance(path, (str, Path)) for path in paths):
                raise TypeError("mesh paths must be strings or pathlib.Path")
            mesh_paths_by_body.append(
                tuple(Path(path).expanduser().resolve() for path in paths)
            )

    masses = np.array([body.getMass() for body in bodies], dtype=float)
    centers = np.array(
        [[body.getMassCenter().get(index) for index in range(3)] for body in bodies],
        dtype=float,
    )
    total_mass = float(masses.sum())
    if (
        not math.isfinite(total_mass)
        or total_mass <= 0
        or not np.all(np.isfinite(masses))
        or not np.all(np.isfinite(centers))
    ):
        raise ValueError("body mass properties must be finite with positive mass")

    center = np.average(centers, axis=0, weights=masses)
    inertia = np.zeros((3, 3), dtype=float)
    for mass, body, body_center in zip(masses, bodies, centers):
        source_inertia = body.getInertia()
        moments = source_inertia.getMoments()
        products = source_inertia.getProducts()
        tensor = np.array(
            [
                [moments.get(0), products.get(0), products.get(1)],
                [products.get(0), moments.get(1), products.get(2)],
                [products.get(1), products.get(2), moments.get(2)],
            ],
            dtype=float,
        )
        offset = body_center - center
        inertia += tensor + mass * (
            np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset)
        )

    name = _step_name("welded_" + "_".join(body.getName() for body in bodies), set())
    result = opensim.Body(
        name,
        total_mass,
        opensim.Vec3(*map(float, center)),
        opensim.Inertia(
            float(inertia[0, 0]),
            float(inertia[1, 1]),
            float(inertia[2, 2]),
            float(inertia[0, 1]),
            float(inertia[0, 2]),
            float(inertia[1, 2]),
        ),
    )
    used_geometry_names: set[str] = set()

    def copy_mesh(source: Any) -> Any:
        mesh = opensim.Mesh(source.get_mesh_file())
        mesh.setName(
            _step_name(
                f"{source.getName()}_{source.get_mesh_file()}", used_geometry_names
            )
        )
        mesh.set_scale_factors(source.get_scale_factors())
        mesh.setColor(source.getColor())
        mesh.setOpacity(source.getOpacity())
        mesh.setRepresentation(source.getRepresentation())
        return mesh

    def mesh_style(source: Any) -> tuple[tuple[float, ...], float, int]:
        color = source.getColor()
        return (
            tuple(float(color.get(index)) for index in range(3)),
            float(source.getOpacity()),
            int(source.getRepresentation()),
        )

    def source_mesh_for_path(body: Any, mesh_path: Path) -> Any:
        candidates = []
        geometry_property = body.getPropertyByName("attached_geometry")
        for index in range(geometry_property.size()):
            candidates.append(body.get_attached_geometry(index))
        for component in body.getComponentsList():
            frame = opensim.PhysicalOffsetFrame.safeDownCast(component)
            if frame is None:
                continue
            geometry = frame.getPropertyByName("attached_geometry")
            candidates.extend(
                frame.get_attached_geometry(index) for index in range(geometry.size())
            )
        for candidate in candidates:
            source = opensim.Mesh.safeDownCast(candidate)
            if source is None:
                continue
            if Path(source.get_mesh_file()).expanduser().resolve() == mesh_path:
                return source
        return opensim.Mesh(mesh_path.as_posix())

    def fuse_mesh_sources(
        sources: list[tuple[Path, Any]],
    ) -> tuple[Any, Path]:
        import vtk

        reader_types = {
            ".obj": vtk.vtkOBJReader,
            ".ply": vtk.vtkPLYReader,
            ".stl": vtk.vtkSTLReader,
            ".vtp": vtk.vtkXMLPolyDataReader,
        }
        source_paths = [path for path, _ in sources]
        append = vtk.vtkAppendPolyData()
        filters = []
        for source_path, source in sources:
            if not source_path.is_file():
                raise FileNotFoundError(f"Mesh file was not found: {source_path}")
            reader_type = reader_types.get(source_path.suffix.lower())
            if reader_type is None:
                raise ValueError(
                    f"Unsupported mesh format for fusion: {source_path.suffix}"
                )
            reader = reader_type()
            reader.SetFileName(str(source_path))
            reader.Update()
            if reader.GetErrorCode() or reader.GetOutput().GetNumberOfPoints() == 0:
                raise RuntimeError(f"Unable to read mesh: {source_path}")

            scale = source.get_scale_factors()
            transform = vtk.vtkTransform()
            transform.Scale(*(float(scale.get(index)) for index in range(3)))
            transform_filter = vtk.vtkTransformFilter()
            transform_filter.SetTransform(transform)
            transform_filter.SetInputConnection(reader.GetOutputPort())
            transform_filter.Update()
            append.AddInputData(transform_filter.GetOutput())
            filters.append((reader, transform_filter))

        append.Update()
        style = mesh_style(sources[0][1])
        signature = tuple(
            (
                source_path.as_posix(),
                tuple(float(source.get_scale_factors().get(axis)) for axis in range(3)),
            )
            for source_path, source in sources
        )
        digest = hashlib.sha256(repr((signature, style)).encode("utf-8")).hexdigest()[
            :12
        ]
        output_path = source_paths[0].parent / f"welded_mesh_{digest}.vtp"

        writer = vtk.vtkXMLPolyDataWriter()
        writer.SetFileName(str(output_path))
        writer.SetInputConnection(append.GetOutputPort())
        writer.SetDataModeToAscii()
        if not writer.Write():
            raise RuntimeError(f"Unable to write fused VTP mesh: {output_path}")

        mesh = opensim.Mesh(output_path.as_posix())
        mesh.setName(_step_name(f"{name}_mesh_{digest}", used_geometry_names))
        mesh.set_scale_factors(opensim.Vec3(1.0, 1.0, 1.0))
        mesh.setColor(sources[0][1].getColor())
        mesh.setOpacity(sources[0][1].getOpacity())
        mesh.setRepresentation(sources[0][1].getRepresentation())
        return mesh, output_path

    previous_log_level = opensim.Logger.getLevelString()
    opensim.Logger.setLevelString("Off")
    output_mesh_paths: list[Path] = []
    try:
        if mesh_paths_by_body is None:
            for body in bodies:
                geometry_property = body.getPropertyByName("attached_geometry")
                for index in range(geometry_property.size()):
                    source = body.get_attached_geometry(index)
                    mesh = opensim.Mesh.safeDownCast(source)
                    if mesh is None:
                        raise TypeError(
                            "weld_bodies only supports mesh geometry; "
                            f"{source.getName()!r} is {source.getConcreteClassName()}"
                        )
                    result.attachGeometry(copy_mesh(mesh))

                for component in body.getComponentsList():
                    source_frame = opensim.PhysicalOffsetFrame.safeDownCast(component)
                    if source_frame is None:
                        continue
                    frame_geometry = source_frame.getPropertyByName("attached_geometry")
                    if not frame_geometry.size():
                        continue
                    parent = source_frame.getParentFrame()
                    if parent.getName() != body.getName():
                        raise ValueError(
                            "weld_bodies cannot merge geometry attached to "
                            "nested offset frames"
                        )
                    frame = opensim.PhysicalOffsetFrame()
                    frame.setName(
                        _step_name(
                            f"{body.getName()}_{source_frame.getName()}",
                            used_geometry_names,
                        )
                    )
                    frame.setParentFrame(result)
                    frame.set_translation(source_frame.get_translation())
                    frame.set_orientation(source_frame.get_orientation())
                    for index in range(frame_geometry.size()):
                        source = source_frame.get_attached_geometry(index)
                        mesh = opensim.Mesh.safeDownCast(source)
                        if mesh is None:
                            raise TypeError(
                                "weld_bodies only supports mesh geometry; "
                                f"{source.getName()!r} is "
                                f"{source.getConcreteClassName()}"
                            )
                        frame.attachGeometry(copy_mesh(mesh))
                    result.addComponent(frame)
        else:
            styled_meshes: dict[
                tuple[tuple[float, ...], float, int], list[tuple[Path, Any]]
            ] = {}
            for body, body_paths in zip(bodies, mesh_paths_by_body):
                for mesh_path in body_paths:
                    if not mesh_path.is_file():
                        raise FileNotFoundError(f"Mesh file was not found: {mesh_path}")
                    source = source_mesh_for_path(body, mesh_path)
                    if fuse_meshes:
                        styled_meshes.setdefault(mesh_style(source), []).append(
                            (mesh_path, source)
                        )
                    else:
                        result.attachGeometry(copy_mesh(source))
                        output_mesh_paths.append(mesh_path)
            for sources in styled_meshes.values():
                fused_mesh, output_path = fuse_mesh_sources(sources)
                result.attachGeometry(fused_mesh)
                output_mesh_paths.append(output_path)
    finally:
        opensim.Logger.setLevelString(previous_log_level)

    if mesh_paths_by_body is None:
        return result
    if not fuse_meshes:
        return result, tuple(output_mesh_paths)
    if len(output_mesh_paths) == 1:
        return result, output_mesh_paths[0]
    return result, output_mesh_paths


def read_vtp_vertices(paths: str | Path | Iterable[str | Path]) -> np.ndarray:
    """Read and stack the vertices from one or more VTP files.

    Parameters
    ----------
    paths
        A VTP path or an iterable of VTP paths.

    Returns
    -------
    numpy.ndarray
        Vertex coordinates with shape ``(n, 3)``.

    Raises
    ------
    FileNotFoundError
        If any supplied path does not exist.
    RuntimeError
        If VTK cannot read a VTP file.
    ValueError
        If no vertices are present in the supplied files.
    TypeError
        If a path is not a string or ``pathlib.Path``.
    """
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkIOXML import vtkXMLPolyDataReader

    if isinstance(paths, (str, Path)):
        mesh_paths = (Path(paths).expanduser(),)
    else:
        try:
            path_values = tuple(paths)
        except TypeError as error:
            raise TypeError(
                "paths must be a VTP path or an iterable of paths"
            ) from error
        if any(not isinstance(path, (str, Path)) for path in path_values):
            raise TypeError("all VTP paths must be strings or pathlib.Path instances")
        mesh_paths = tuple(Path(path).expanduser() for path in path_values)
    if not mesh_paths:
        raise ValueError("at least one VTP path is required")

    vertex_arrays = []
    for path in mesh_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        reader = vtkXMLPolyDataReader()
        reader.SetFileName(str(path))
        reader.Update()
        if reader.GetErrorCode():
            raise RuntimeError(f"Unable to read VTP mesh: {path}")
        points = reader.GetOutput().GetPoints()
        if points is not None and points.GetNumberOfPoints():
            vertex_arrays.append(vtk_to_numpy(points.GetData()))
    if not vertex_arrays:
        raise ValueError(f"No vertices found in VTP meshes: {mesh_paths}")
    return np.vstack(vertex_arrays)


def body_mass_center_array(body: Any) -> np.ndarray:
    """Return an OpenSim body's mass-centre coordinates as a NumPy array.

    Parameters
    ----------
    body : opensim.Body
        Body whose mass centre is queried.

    Returns
    -------
    numpy.ndarray, shape (3,)
        Mass-centre coordinates in metres.
    """
    return vec3_to_numpy(body.getMassCenter())


def body_transform_array(body: Any, state: Any) -> np.ndarray:
    """Return an OpenSim body's transformation matrix in Ground as a NumPy array.

    Parameters
    ----------
    body : opensim.Body or opensim.Frame
        Body or frame whose transformation is queried.
    state : opensim.State
        System state at which the transformation is evaluated.

    Returns
    -------
    numpy.ndarray, shape (4, 4)
        Homogeneous transformation matrix (rotation + translation) from body
        to Ground frame.
    """
    transform = body.getTransformInGround(state)
    rotation = rotation_to_numpy(transform.R())
    position = vec3_to_numpy(transform.p())
    matrix = np.eye(4)
    matrix[0:3, 0:3] = rotation
    matrix[0:3, 3] = position
    return matrix


def get_referenced_meshes(model: Any) -> list[tuple[Any, str]]:
    """Return attached OpenSim meshes and their referenced file names.

    Parameters
    ----------
    model : opensim.Model
        Model whose components are searched for attached meshes.

    Returns
    -------
    list of tuple
        ``(mesh, file_name)`` pairs for every attached ``opensim.Mesh``.
    """
    opensim = import_opensim()
    meshes: list[tuple[Any, str]] = []
    for component in model.getComponentsList():
        frame = opensim.PhysicalFrame.safeDownCast(component)
        if frame is None:
            continue
        geometry_property = frame.getPropertyByName("attached_geometry")
        for geometry_index in range(geometry_property.size()):
            mesh = opensim.Mesh.safeDownCast(
                frame.get_attached_geometry(geometry_index)
            )
            if mesh is not None:
                meshes.append((mesh, mesh.get_mesh_file()))
    return meshes
