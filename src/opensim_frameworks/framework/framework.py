"""Dictionary-like container for independent native OpenSim models."""

from __future__ import annotations

import copy
import keyword
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from math import isclose, isfinite
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, Self, TypeGuard, runtime_checkable

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from ..bodies.shapes import MESHES_DIR
from ..utils.opensim import (
    get_referenced_meshes,
    import_opensim,
    resolve_geometry_file,
)
from .couplings import ComponentRef, Coupling, normalize_reference
from ..models.model import Model, _registered_model_class

if TYPE_CHECKING:
    import opensim
else:
    opensim = import_opensim()

__all__ = ["Framework", "state_to_row", "row_to_state"]

_MODEL_SETS = (
    ("bodyset", "updBodySet"),
    ("jointset", "updJointSet"),
    ("forceset", "updForceSet"),
    ("markerset", "updMarkerSet"),
    ("constraintset", "updConstraintSet"),
    ("controllerset", "updControllerSet"),
    ("contactgeometryset", "updContactGeometrySet"),
    ("probeset", "updProbeSet"),
)

_COMPONENT_SETS = {
    "force": ("forceset", "addForce"),
    "constraint": ("constraintset", "addConstraint"),
    "controller": ("controllerset", "addController"),
}


def _osf_path(root: Path, relative_path: str) -> Path:
    if (
        not isinstance(relative_path, str)
        or not relative_path
        or "\\" in relative_path
        or ":" in relative_path
    ):
        raise ValueError(f"invalid OSF archive path {relative_path!r}")
    path = PurePosixPath(relative_path)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"invalid OSF archive path {relative_path!r}")
    destination = (root / Path(*path.parts)).resolve()
    if not destination.is_relative_to(root.resolve()):
        raise ValueError(f"invalid OSF archive path {relative_path!r}")
    return destination


def _extract_osf_archive(archive: zipfile.ZipFile, root: Path) -> None:
    extracted_names: set[str] = set()
    for member in archive.infolist():
        if member.filename in extracted_names:
            raise ValueError(f"duplicate OSF archive path {member.filename!r}")
        extracted_names.add(member.filename)
        destination = _osf_path(root, member.filename.rstrip("/"))
        if member.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, destination.open("xb") as target:
            shutil.copyfileobj(source, target)


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_value(value.tolist())
    raise TypeError(f"Value of type {type(value).__name__} is not JSON serializable")


@runtime_checkable
class _RowVectorLike(Protocol):
    """Minimal interface required to read an OpenSim table row."""

    def size(self) -> int: ...

    def __getitem__(self, index: int) -> float: ...


def _set_items(component_set: Any) -> list[Any]:
    return [component_set.get(index) for index in range(component_set.getSize())]


def _unique_name(prefix: str, name: str, existing: set[str]) -> str:
    candidate = f"{prefix}_{name}"
    suffix = 2
    while candidate in existing:
        candidate = f"{prefix}_{name}_{suffix}"
        suffix += 1
    return candidate


def _read_osf_trajectory(
    model: opensim.Model, path: str | Path
) -> opensim.StatesTrajectory:
    """Read a trajectory without losing states for locked coordinates.

    Parameters
    ----------
    model : opensim.Model
        Model used to interpret the states document.
    path : str or pathlib.Path
        Path to the serialized states document.

    Returns
    -------
    opensim.StatesTrajectory
        Imported states, with the model's original coordinate locks restored.
    """
    coordinates = model.getCoordinateSet()
    lock_states = []
    for index in range(coordinates.getSize()):
        coordinate = coordinates.get(index)
        lock_states.append((coordinate, coordinate.get_locked()))
    try:
        for coordinate, locked in lock_states:
            if locked:
                coordinate.set_locked(False)
        return opensim.StatesTrajectory.createFromStatesDocument(model, str(path))
    finally:
        for coordinate, locked in lock_states:
            if locked:
                coordinate.set_locked(True)


def _patch_socket_paths(root: Any, renamed_paths: dict[str, str]) -> None:
    for component in (root, *root.getComponentsList()):
        for socket_name in component.getSocketNames():
            socket = component.updSocket(socket_name)
            path = socket.getConnecteePath()
            for old_path, new_path in renamed_paths.items():
                if path == old_path or path.startswith(old_path + "/"):
                    socket.setConnecteePath(new_path + path[len(old_path) :])
                    break


def _current_coordinate_values(
    model: opensim.Model,
) -> dict[str, tuple[float, float]]:
    state = getattr(model, "state", None)
    if state is None:
        try:
            state = model.getWorkingState()
        except RuntimeError:
            return {}
    coordinates = model.getCoordinateSet()
    return {
        coordinates.get(index).getName(): (
            coordinates.get(index).getValue(state),
            coordinates.get(index).getSpeedValue(state),
        )
        for index in range(coordinates.getSize())
    }


def _apply_coordinate_defaults(
    model: opensim.Model, values: dict[str, tuple[float, float]]
) -> None:
    coordinates = model.getCoordinateSet()
    for name, (value, speed) in values.items():
        coordinate = coordinates.get(name)
        coordinate.setDefaultValue(value)
        coordinate.setDefaultSpeedValue(speed)

    # The coordinate set is a cache rebuilt from the joints on initSystem,
    # so the defaults must also be stored on the joint-owned coordinates.
    joints = model.getJointSet()
    for joint_index in range(joints.getSize()):
        joint = joints.get(joint_index)
        for index in range(joint.numCoordinates()):
            owned = joint.upd_coordinates(index)
            if owned.getName() in values:
                value, speed = values[owned.getName()]
                owned.setDefaultValue(value)
                owned.setDefaultSpeedValue(speed)

    constraints = model.getConstraintSet()
    for index in range(constraints.getSize()):
        coupler = opensim.CoordinateCouplerConstraint.safeDownCast(
            constraints.get(index)
        )
        if coupler is None:
            continue
        independent_names = coupler.getIndependentCoordinateNames()
        independent_values = opensim.Vector(independent_names.getSize(), 0.0)
        for coordinate_index in range(independent_names.getSize()):
            independent = coordinates.get(independent_names.get(coordinate_index))
            independent_values.set(
                coordinate_index, independent.getDefaultValue()
            )
        dependent = coordinates.get(coupler.getDependentCoordinateName())
        dependent.setDefaultValue(coupler.getFunction().calcValue(independent_values))


def _component_path(component: Any) -> str:
    return component.getAbsolutePathString()


def _remap_component_path(path: str, renamed_paths: Mapping[str, str]) -> str:
    for old_path, new_path in renamed_paths.items():
        if path == old_path or path.startswith(old_path + "/"):
            return new_path + path[len(old_path) :]
    return path


class _FrameworkState(opensim.State):
    """OpenSim state that keeps its originating composite model alive.

    Parameters
    ----------
    state : opensim.State
        State to copy.
    model : opensim.Model
        Model whose system owns ``state``.
    """

    def __init__(self, state: opensim.State, model: opensim.Model) -> None:
        super().__init__(state)
        self._model_owner = model

    @property
    def model(self) -> opensim.Model:
        """Return the model that owns this state.

        Returns
        -------
        opensim.Model
            Originating composite model.
        """
        return self._model_owner


# Result tables stored by the framework (one row per recorded state) and saved
# in the OSF archive next to the trajectories.
_RESULT_TABLES = ("forces", "muscle_activations")


class Framework(dict[str, Model]):
    """Store named OpenSim models while keeping each model independent.

    Parameters
    ----------
    models : Mapping[str, Model] or Iterable[tuple[str, Model]], optional
        Initial models. Keys must be valid, non-reserved Python identifiers;
        values must be distinct ``opensim.Model`` instances.
    **named_models : Model
        Additional models keyed by their keyword names.

    Raises
    ------
    TypeError
        If a key is not a string or a value is not a ``Model``.
    ValueError
        If a name is invalid, reserved, or the same model instance is stored
        under more than one name.

    Notes
    -----
    Model names can be accessed using either dictionary syntax
    (``framework["user"]``) or attribute syntax (``framework.user``). Names
    that conflict with dictionary or framework attributes are reserved.

    Besides the trajectories, the framework keeps the results of the
    simulations run on them as ``pandas.DataFrame`` properties with one row
    per recorded state: :attr:`forces` (systems of forces) and
    :attr:`muscle_activations` (muscle activations and forces). They are
    written to and read from the OSF archive with the trajectories, and are
    discarded whenever the recorded states change.
    """

    _active_composite: opensim.Model | None
    _active_state: opensim.State | None
    _active_path_map: dict[tuple[str, str], str]
    _couplings: dict[str, Coupling]
    _states_trajectories: dict[str, opensim.StatesTrajectory]
    _composite_states_trajectory: opensim.StatesTrajectory
    _state_times: list[float]
    _result_tables: dict[str, pd.DataFrame]

    def __init__(
        self,
        models: Mapping[str, Model]
        | Iterable[tuple[str, Model]] = (),
        /,
        **named_models: Model,
    ) -> None:
        dict.__init__(self)
        object.__setattr__(self, "_active_composite", None)
        object.__setattr__(self, "_active_state", None)
        object.__setattr__(self, "_active_path_map", {})
        object.__setattr__(self, "_couplings", {})
        object.__setattr__(self, "_states_trajectories", {})
        object.__setattr__(
            self, "_composite_states_trajectory", opensim.StatesTrajectory()
        )
        object.__setattr__(self, "_state_times", [])
        object.__setattr__(self, "_result_tables", {})
        self.update(models, **named_models)

    def to_osf(self, file: str | Path, *, overwrite: bool = True) -> Path:
        """Save this framework, its couplings, and trajectories to an OSF archive.

        Parameters
        ----------
        file : str or pathlib.Path
            Destination ``.osf`` archive.
        overwrite : bool, default=True
            Whether an existing archive at the destination may be replaced.

        Returns
        -------
        pathlib.Path
            Path to the saved archive.
        """
        if not isinstance(file, (str, Path)):
            raise TypeError("file must be a str or pathlib.Path")
        destination = Path(file).expanduser()
        if destination.suffix.lower() != ".osf":
            raise ValueError("file must have an .osf extension")
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a bool")
        if destination.exists() and not overwrite:
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="opensim-framework-") as temp_dir:
            root = Path(temp_dir)
            members: list[dict[str, Any]] = []
            used_names: dict[str, Path] = {}
            for name, model in self.items():
                model_path = self._package_model(
                    model,
                    root / "models" / name,
                    model,
                    used_names,
                    root,
                )
                member: dict[str, Any] = {
                    "name": name,
                    "class": f"{type(model).__module__}:{type(model).__qualname__}",
                    "model": model_path,
                    "config": _json_value(model.get_config()),
                }
                trajectory = self.states_trajectories[name]
                if trajectory.getSize():
                    trajectory_path = root / "trajectories" / f"{name}.ostates"
                    trajectory_path.parent.mkdir(parents=True, exist_ok=True)
                    trajectory.exportToStatesDocument(model).serialize(
                        str(trajectory_path)
                    )
                    member["trajectory"] = (
                        trajectory_path.relative_to(root).as_posix()
                    )
                members.append(member)

            composite = self.merge_to_model()
            geometry_directories = tuple(
                directory
                for model in self.values()
                for directory in getattr(model, "geometry_directories", ())
            )
            composite_path = self._package_model(
                composite,
                root / "composite",
                composite,
                used_names,
                root,
                geometry_directories,
            )
            composite_trajectory = self.states_trajectory
            composite_trajectory_path = None
            if composite_trajectory.getSize():
                trajectory_path = root / "trajectories" / "composite.ostates"
                trajectory_path.parent.mkdir(parents=True, exist_ok=True)
                composite_trajectory.exportToStatesDocument(composite).serialize(
                    str(trajectory_path)
                )
                composite_trajectory_path = (
                    trajectory_path.relative_to(root).as_posix()
                )

            result_paths: dict[str, str] = {}
            for table_name, table in self._result_tables.items():
                table_path = root / "results" / f"{table_name}.csv"
                table_path.parent.mkdir(parents=True, exist_ok=True)
                table.to_csv(table_path, index=False)
                result_paths[table_name] = table_path.relative_to(root).as_posix()

            manifest = {
                "format": "opensim-framework",
                "version": 2,
                "members": members,
                "couplings": self._coupling_manifest(root),
                "composite_model": composite_path,
                "composite_trajectory": composite_trajectory_path,
                "state_times": list(self.state_times),
                "results": result_paths,
            }
            (root / "manifest.json").write_text(
                json.dumps(manifest, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            temporary_archive = destination.with_name(
                f".{destination.name}.{os.getpid()}.tmp"
            )
            try:
                with zipfile.ZipFile(
                    temporary_archive, "w", compression=zipfile.ZIP_DEFLATED
                ) as archive:
                    for source in root.rglob("*"):
                        if source.is_file():
                            archive.write(source, source.relative_to(root).as_posix())
                if destination.exists() and not overwrite:
                    raise FileExistsError(destination)
                os.replace(temporary_archive, destination)
            finally:
                if temporary_archive.exists():
                    temporary_archive.unlink()
        return destination

    def _package_model(
        self,
        model: Any,
        directory: Path,
        resolver_model: Any,
        used_names: dict[str, Path],
        archive_root: Path,
        geometry_directories: Sequence[str | Path] = (),
    ) -> str:
        directory.mkdir(parents=True, exist_ok=True)
        clone = opensim.Model(model)
        clone.finalizeFromProperties()
        clone.finalizeConnections()
        geometry_dir = directory / "Geometry"
        geometry_dir.mkdir()
        search_directories = (
            *getattr(model, "geometry_directories", ()),
            *geometry_directories,
            MESHES_DIR,
        )
        for mesh, filename in get_referenced_meshes(clone):
            source = resolve_geometry_file(
                opensim,
                resolver_model,
                filename,
                search_directories,
            )
            if source is None or not source.is_file():
                raise FileNotFoundError(f"Unable to resolve mesh file {filename!r}")
            target_name = Path(filename).name
            previous = used_names.get(target_name)
            if previous is not None and previous != source:
                digest = hashlib.sha256(source.read_bytes()).hexdigest()[:10]
                target_name = (
                    f"{Path(target_name).stem}_{digest}{Path(target_name).suffix}"
                )
            used_names[target_name] = source
            shutil.copy2(source, geometry_dir / target_name)
            mesh.set_mesh_file(target_name)
        model_path = directory / "model.osim"
        clone.printToXML(str(model_path))
        return model_path.relative_to(archive_root).as_posix()

    def _coupling_manifest(self, root: Path) -> list[dict[str, Any]]:
        couplings = []
        for index, coupling in enumerate(self.couplings.values()):
            options: dict[str, Any] = {}
            for name, value in coupling.options:
                if name == "component":
                    relative_path = (
                        Path("couplings") / f"coupling_{index:04d}_component.xml"
                    )
                    component_path = root / relative_path
                    component_path.parent.mkdir(parents=True, exist_ok=True)
                    value.printToXML(str(component_path))
                    options[name] = {
                        "class": value.getConcreteClassName(),
                        "name": value.getName(),
                        "file": relative_path.as_posix(),
                    }
                elif name == "function":
                    if value is None:
                        options[name] = None
                    else:
                        relative_path = (
                            Path("couplings") / f"coupling_{index:04d}_function.xml"
                        )
                        function_path = root / relative_path
                        function_path.parent.mkdir(parents=True, exist_ok=True)
                        value.printToXML(str(function_path))
                        options[name] = {
                            "class": value.getConcreteClassName(),
                            "name": value.getName(),
                            "file": relative_path.as_posix(),
                        }
                elif name == "sockets":
                    options[name] = {
                        socket_name: [
                            list(coupling.references[reference_index])
                            for reference_index in indices
                        ]
                        for socket_name, indices in value
                    }
                else:
                    options[name] = _json_value(value)
            couplings.append(
                {
                    "name": coupling.name,
                    "kind": coupling.kind,
                    "references": [list(reference) for reference in coupling.references],
                    "options": options,
                }
            )
        return couplings

    @classmethod
    def from_osf(cls, file: str | Path) -> Self:
        """Load a framework archive written by :meth:`Framework.to_osf`.

        Parameters
        ----------
        file : str or pathlib.Path
            Path to an ``.osf`` archive. Subclasses of :class:`Model` stored
            in the archive must have been imported before calling this method.

        Returns
        -------
        Framework
            Framework with its member models, couplings, and trajectories
            restored.

        Raises
        ------
        FileNotFoundError
            If the archive does not exist.
        TypeError
            If ``file`` is not a path.
        ValueError
            If the archive is invalid, unsupported, or references a model
            class that has not been registered.

        Notes
        -----
        Extracted model and geometry assets are kept available for as long
        as the returned framework or one of its member models is alive.
        """
        if not isinstance(file, (str, Path)):
            raise TypeError("file must be a str or pathlib.Path")
        archive_path = Path(file).expanduser()
        if archive_path.suffix.lower() != ".osf":
            raise ValueError("file must have an .osf extension")
        if not archive_path.is_file():
            raise FileNotFoundError(archive_path)

        extracted = tempfile.TemporaryDirectory(prefix="opensim-framework-osf-")
        root = Path(extracted.name)
        succeeded = False
        try:
            with zipfile.ZipFile(archive_path) as archive:
                _extract_osf_archive(archive, root)
            manifest_path = root / "manifest.json"
            if not manifest_path.is_file():
                raise ValueError("OSF archive is missing manifest.json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("OSF manifest must contain a JSON object")
            if manifest.get("format") != "opensim-framework":
                raise ValueError("unsupported OSF archive format")
            version = manifest.get("version")
            if (
                isinstance(version, bool)
                or not isinstance(version, int)
                or version not in {1, 2}
            ):
                raise ValueError(f"unsupported OSF archive version {version!r}")

            member_data = manifest.get("members")
            if not isinstance(member_data, list) or not member_data:
                raise ValueError("OSF manifest must contain at least one member")
            models: dict[str, Model] = {}
            for item in member_data:
                if not isinstance(item, dict):
                    raise ValueError("each OSF member must be a JSON object")
                name = item.get("name")
                if not isinstance(name, str) or not name:
                    raise ValueError("OSF member names must be non-empty strings")
                if name in models:
                    raise ValueError(f"duplicate OSF member name {name!r}")
                class_identifier = item.get("class")
                model_class = (
                    _registered_model_class(class_identifier)
                    if isinstance(class_identifier, str)
                    else None
                )
                if model_class is None:
                    raise ValueError(
                        f"OSF model class {class_identifier!r} is not registered; "
                        "import its Model subclass before loading the archive"
                    )
                model_file = _osf_path(root, item.get("model"))
                if not model_file.is_file():
                    raise ValueError(f"OSF model file is missing: {item.get('model')!r}")
                config = item.get("config", {})
                if not isinstance(config, Mapping):
                    raise ValueError(f"configuration for model {name!r} must be an object")
                model = model_class.from_osf_model(model_file, config)
                model.initSystem()
                object.__setattr__(model, "_osf_extraction", extracted)
                models[name] = model

            framework = cls(models)
            framework._restore_osf_couplings(manifest, root, version)
            framework.initSystem()
            state_times = framework._osf_state_times(manifest.get("state_times"))
            member_trajectories: dict[str, opensim.StatesTrajectory] = {}
            for item in member_data:
                name = item["name"]
                trajectory_path = item.get("trajectory")
                if trajectory_path is None:
                    trajectory = opensim.StatesTrajectory()
                else:
                    path = _osf_path(root, trajectory_path)
                    if not path.is_file():
                        raise ValueError(
                            f"OSF trajectory file is missing: {trajectory_path!r}"
                        )
                    trajectory = _read_osf_trajectory(framework[name], path)
                framework._validate_osf_trajectory(
                    trajectory, state_times, f"member {name!r}"
                )
                member_trajectories[name] = trajectory

            composite_path = manifest.get("composite_trajectory")
            if composite_path is None:
                composite_trajectory = opensim.StatesTrajectory()
            else:
                path = _osf_path(root, composite_path)
                if not path.is_file():
                    raise ValueError(
                        f"OSF composite trajectory is missing: {composite_path!r}"
                    )
                composite_trajectory = _read_osf_trajectory(
                    framework.composite, path
                )
            framework._validate_osf_trajectory(
                composite_trajectory, state_times, "composite"
            )

            object.__setattr__(framework, "_states_trajectories", member_trajectories)
            object.__setattr__(
                framework, "_composite_states_trajectory", composite_trajectory
            )
            object.__setattr__(framework, "_state_times", state_times)
            result_paths = manifest.get("results", {})
            if not isinstance(result_paths, dict):
                raise ValueError("OSF results must be a JSON object")
            for table_name, table_file in result_paths.items():
                if table_name not in _RESULT_TABLES:
                    continue  # written by a newer version
                path = _osf_path(root, table_file)
                if not path.is_file():
                    raise ValueError(f"OSF results file is missing: {table_file!r}")
                try:
                    framework._set_result_table(table_name, pd.read_csv(path))
                except ValueError as error:
                    raise ValueError(f"OSF {table_name} table: {error}") from error
            if state_times:
                for name, trajectory in member_trajectories.items():
                    framework[name].state = opensim.State(
                        trajectory.get(trajectory.getSize() - 1)
                    )
                object.__setattr__(
                    framework,
                    "_active_state",
                    _FrameworkState(
                        composite_trajectory.get(composite_trajectory.getSize() - 1),
                        framework.composite,
                    ),
                )
            object.__setattr__(framework, "_osf_extraction", extracted)
            succeeded = True
            return framework
        finally:
            if not succeeded:
                extracted.cleanup()

    @staticmethod
    def _osf_state_times(raw_times: Any) -> list[float]:
        if not isinstance(raw_times, list):
            raise ValueError("OSF state_times must be a list")
        times: list[float] = []
        for value in raw_times:
            if isinstance(value, bool):
                raise ValueError("OSF state times must be finite numbers")
            try:
                time = float(value)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("OSF state times must be finite numbers") from error
            if not isfinite(time):
                raise ValueError("OSF state times must be finite numbers")
            times.append(time)
        if any(current < previous for previous, current in zip(times, times[1:])):
            raise ValueError("OSF state times must be non-decreasing")
        return times

    @staticmethod
    def _validate_osf_trajectory(
        trajectory: Any,
        state_times: list[float],
        label: str,
    ) -> None:
        if trajectory.getSize() != len(state_times):
            raise ValueError(
                f"OSF {label} trajectory has {trajectory.getSize()} states; "
                f"expected {len(state_times)}"
            )
        for index, expected_time in enumerate(state_times):
            actual_time = float(trajectory.get(index).getTime())
            if not isclose(actual_time, expected_time, rel_tol=0.0, abs_tol=1e-10):
                raise ValueError(
                    f"OSF {label} trajectory time {actual_time} at index {index} "
                    f"does not match manifest time {expected_time}"
                )

    def _restore_osf_couplings(
        self,
        manifest: Mapping[str, Any],
        root: Path,
        version: int,
    ) -> None:
        couplings = manifest.get("couplings", [])
        if not isinstance(couplings, list):
            raise ValueError("OSF couplings must be a list")
        for item in couplings:
            if not isinstance(item, dict):
                raise ValueError("each OSF coupling must be a JSON object")
            name = item.get("name")
            kind = item.get("kind")
            references = item.get("references")
            options = item.get("options", {})
            if not isinstance(name, str) or not name:
                raise ValueError("OSF coupling names must be non-empty strings")
            if not isinstance(kind, str):
                raise ValueError(f"OSF coupling {name!r} has an invalid kind")
            if not isinstance(options, Mapping):
                raise ValueError(f"options for coupling {name!r} must be an object")
            if not isinstance(references, list):
                raise ValueError(f"references for coupling {name!r} must be a list")
            if any(
                not isinstance(reference, (list, tuple))
                or len(reference) != 2
                or not all(isinstance(part, str) and part for part in reference)
                for reference in references
            ):
                raise ValueError(
                    f"references for coupling {name!r} must be member/path pairs"
                )
            refs = [tuple(reference) for reference in references]
            required_reference_count = {
                "weld": 2,
                "point": 2,
                "coordinate": 2,
                "joint": 2,
            }.get(kind)
            if (
                required_reference_count is not None
                and len(refs) < required_reference_count
            ) or (kind in _COMPONENT_SETS and not refs):
                raise ValueError(f"coupling {name!r} has too few references")
            if kind == "weld":
                if len(refs) != 2:
                    raise ValueError(f"weld coupling {name!r} needs two references")
                self.couple_weld(refs[0], refs[1], name=name)
            elif kind == "point":
                if len(refs) != 2:
                    raise ValueError(f"point coupling {name!r} needs two references")
                self.couple_point(
                    refs[0],
                    refs[1],
                    first_location=options.get("first_location", (0.0, 0.0, 0.0)),
                    second_location=options.get("second_location", (0.0, 0.0, 0.0)),
                    name=name,
                )
            elif kind == "coordinate":
                function_info = options.get("function")
                function = None
                if function_info is not None:
                    if not isinstance(function_info, Mapping) or "file" not in function_info:
                        raise ValueError(
                            f"OSF coupling {name!r} lacks its serialized function; "
                            "resave it with the current framework version"
                        )
                    function_path = _osf_path(root, function_info["file"])
                    function_object = opensim.OpenSimObject.makeObjectFromFile(
                        str(function_path)
                    )
                    function = opensim.Function.safeDownCast(function_object)
                    if function is None:
                        raise ValueError(
                            f"serialized function for coupling {name!r} is not "
                            "an OpenSim Function"
                        )
                self.couple_coordinate(refs[:-1], refs[-1], function=function, name=name)
            elif kind == "joint":
                if len(refs) != 2:
                    raise ValueError(f"joint coupling {name!r} needs two references")
                self.couple_joint(refs[0], refs[1], name=name)
            elif kind in _COMPONENT_SETS:
                component_info = options.get("component")
                sockets_info = options.get("sockets")
                if (
                    not isinstance(component_info, Mapping)
                    or "file" not in component_info
                    or not isinstance(sockets_info, Mapping)
                ):
                    raise ValueError(
                        f"OSF coupling {name!r} lacks serialized component or socket "
                        "data; resave it with the current framework version"
                    )
                component_path = _osf_path(root, component_info["file"])
                component = opensim.OpenSimObject.makeObjectFromFile(
                    str(component_path)
                )
                expected_type = {
                    "force": opensim.Force,
                    "constraint": opensim.Constraint,
                    "controller": opensim.Controller,
                }[kind]
                component = expected_type.safeDownCast(component)
                if component is None:
                    raise ValueError(
                        f"serialized component for coupling {name!r} has the wrong type"
                    )
                sockets: dict[str, list[tuple[str, str]]] = {}
                for socket_name, socket_references in sockets_info.items():
                    if not isinstance(socket_references, list):
                        raise ValueError(
                            f"socket {socket_name!r} for coupling {name!r} "
                            "must contain a list of references"
                        )
                    sockets[socket_name] = [
                        tuple(reference) for reference in socket_references
                    ]
                add_component = {
                    "force": self.add_force,
                    "constraint": self.add_constraint,
                    "controller": self.add_controller,
                }[kind]
                add_component(component, sockets, name=name)
            else:
                raise ValueError(
                    f"unsupported OSF coupling kind {kind!r} in version {version}"
                )

    @property
    def models(self) -> Mapping[str, Model]:
        """Return a read-only mapping of framework member models."""
        return MappingProxyType(dict(self))

    @models.setter
    def models(
        self,
        value: Mapping[str, Model]
        | Iterable[tuple[str, Model]],
    ) -> None:
        self.set_models(value)

    def set_models(
        self,
        value: Mapping[str, Model]
        | Iterable[tuple[str, Model]],
    ) -> None:
        """Replace all framework member models and clear dependent couplings."""
        pairs = list(value.items()) if isinstance(value, Mapping) else list(value)
        staged: dict[str, Model] = {}
        for pair in pairs:
            try:
                key, model = pair
            except (TypeError, ValueError) as error:
                raise TypeError("models must contain (name, model) pairs") from error
            name, validated_model = self._validate_pair(staged, key, model)
            staged[name] = validated_model
        dict.clear(self)
        dict.update(self, staged)
        self._couplings.clear()
        self.clear_states()

    @staticmethod
    def _reserved_names() -> set[str]:
        return set(dir(dict)) | set(dir(Framework))

    @classmethod
    def _validate_key(cls, key: object) -> str:
        if not isinstance(key, str):
            raise TypeError(f"model name must be str, got {type(key).__name__}")
        if not key.isidentifier() or keyword.iskeyword(key):
            raise ValueError(
                f"model name must be a valid Python identifier, got {key!r}"
            )
        if key.startswith("_") or key in cls._reserved_names():
            raise ValueError(f"model name is reserved, got {key!r}")
        return key

    @staticmethod
    def _is_framework_model(model: object) -> TypeGuard[Model]:
        return isinstance(model, Model)

    @staticmethod
    def _validate_model(model: object) -> Model:
        if not Framework._is_framework_model(model):
            raise TypeError(
                "Framework values must derive from opensim_frameworks.Model; "
                f"got {type(model).__name__}"
            )
        return model

    @classmethod
    def _validate_pair(
        cls,
        target: dict[str, Model],
        key: object,
        value: object,
    ) -> tuple[str, Model]:
        name = cls._validate_key(key)
        model = cls._validate_model(value)
        if any(other_name != name and other is model for other_name, other in target.items()):
            raise ValueError("the same model instance cannot be stored under multiple names")
        return name, model

    def clear_states(self) -> None:
        """Discard the recorded states and everything computed from them.

        Empties the state trajectories of every member and of the composite, the
        recorded times and the result tables (:attr:`forces`,
        :attr:`muscle_activations`), and drops the cached composite model and
        active state, which are rebuilt on demand. The models themselves, their
        current states and the couplings are kept.

        The framework calls it whenever its models change (adding, replacing or
        removing a model, couplings, gravity, ...), since the recorded states
        would no longer match them; call it after modifying a member model
        yourself (for example when its structure is rebuilt) before recording
        the states again.
        """
        object.__setattr__(self, "_active_composite", None)
        object.__setattr__(self, "_active_state", None)
        object.__setattr__(self, "_active_path_map", {})
        object.__setattr__(
            self,
            "_states_trajectories",
            {name: opensim.StatesTrajectory() for name in dict.keys(self)},
        )
        object.__setattr__(
            self, "_composite_states_trajectory", opensim.StatesTrajectory()
        )
        object.__setattr__(self, "_state_times", [])
        object.__setattr__(self, "_result_tables", {})

    def __setitem__(self, key: str, value: Model) -> None:
        name, model = self._validate_pair(dict(self), key, value)
        dict.__setitem__(self, name, model)
        self.clear_states()

    def update(
        self,
        models: Any = (),
        /,
        **named_models: Model,
    ) -> None:
        """Validate and insert models from a mapping or iterable of pairs.

        Parameters
        ----------
        models : Mapping or iterable of pairs, optional
            Models to add or replace.
        **named_models : opensim.Model
            Additional models to add by keyword.

        Raises
        ------
        TypeError
            If any key or value has an unsupported type.
        ValueError
            If any name is invalid/reserved or a model instance would be
            stored under multiple names.
        """
        if isinstance(models, Mapping):
            pairs = list(models.items())
        else:
            pairs = list(models)
        pairs.extend(named_models.items())

        staged = dict(self)
        for pair in pairs:
            try:
                key, value = pair
            except (TypeError, ValueError) as error:
                raise TypeError(
                    "update() expects an iterable of (name, model) pairs"
                ) from error
            name, model = self._validate_pair(staged, key, value)
            staged[name] = model

        dict.clear(self)
        dict.update(self, staged)
        self.clear_states()

    def setdefault(
        self, key: str, default: Model | None = None
    ) -> Model:
        """Return a model by name, inserting ``default`` when absent.

        Parameters
        ----------
        key : str
            Model name.
        default : Model
            Model to insert if ``key`` is absent.

        Returns
        -------
        Model
            Existing or newly inserted model.

        Raises
        ------
        TypeError
            If the default is not an ``opensim.Model``.
        ValueError
            If the name is invalid or reserved.
        """
        name = self._validate_key(key)
        if dict.__contains__(self, name):
            return dict.__getitem__(self, name)
        model = self._validate_model(default)
        self[name] = model
        return model

    def __ior__(self, other: Any) -> Self:
        self.update(other)
        return self

    @classmethod
    def fromkeys(
        cls,
        keys: Iterable[Any],
        value: Any = None,
    ) -> Self:
        """Create a framework with each key assigned to ``value``.

        As in normal framework insertion, one mutable model instance cannot
        be stored under more than one key.

        Parameters
        ----------
        keys : iterable of str
            Framework names to initialize.
        value : Model
            Model assigned to each name. Since a model cannot be stored under
            multiple names, ``keys`` may contain at most one distinct item.

        Returns
        -------
        Framework
            New mapping containing the requested model-name pair.
        """
        result = cls()
        for key in keys:
            result[key] = cls._validate_model(value)
        return result

    def add(self, model: opensim.Model, name: str) -> opensim.Model:
        """Add one native model and return it.

        Parameters
        ----------
        model : opensim.Model
            Model instance to store.
        name : str
            Unique identifier used as the framework key.

        Returns
        -------
        opensim.Model
            The inserted model.
        """
        self[name] = model
        return model

    def __getattr__(self, name: str) -> opensim.Model:
        try:
            return dict.__getitem__(self, name)
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(getattr(type(self), name, None), property):
            object.__setattr__(self, name, value)  # forces, muscle_activations, ...
        else:
            self[name] = value

    def __delattr__(self, name: str) -> None:
        try:
            del self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | set(dict.keys(self)))

    def pop(self, key: str, *default: Any) -> Any:
        """Remove and return a named model.

        Parameters
        ----------
        key : str
            Name of the model to remove.
        *default : object, optional
            At most one fallback value. It is returned when ``key`` is absent;
            without it, a missing key raises ``KeyError``.

        Returns
        -------
        opensim.Model or object
            Removed model, or the supplied fallback if the key was absent.

        Raises
        ------
        KeyError
            If ``key`` is absent and no fallback was supplied.
        TypeError
            If more than one fallback is supplied.
        ValueError
            If ``key`` is invalid or reserved.
        """
        name = self._validate_key(key)
        if len(default) > 1:
            raise TypeError(f"pop expected at most 2 arguments, got {len(default) + 1}")
        try:
            result = dict.pop(self, name)
            self.clear_states()
            return result
        except KeyError:
            if default:
                return default[0]
            raise

    def popitem(self) -> tuple[str, opensim.Model]:
        """Remove and return the most recently inserted model.

        Returns
        -------
        tuple[str, opensim.Model]
            Removed ``(name, model)`` pair.

        Raises
        ------
        KeyError
            If the framework is empty.
        """
        result = dict.popitem(self)
        self.clear_states()
        return result

    def __delitem__(self, key: str) -> None:
        name = self._validate_key(key)
        dict.__delitem__(self, name)
        self.clear_states()

    def clear(self) -> None:
        """Remove every model from the framework."""
        dict.clear(self)
        self.clear_states()

    def copy(self) -> Self:
        """Create an independent copy of the framework and its models.

        Returns
        -------
        Framework
            Copy retaining the current states, couplings and trajectories.
        """
        result = type(self)()
        self._copy_into(result)
        return result

    def _copy_into(self, result: Framework) -> None:
        for name, model in dict.items(self):
            result[name] = model.copy()
        couplings = {}
        for name, coupling in self._couplings.items():
            options = tuple(
                (
                    key,
                    value.clone()
                    if isinstance(value, opensim.OpenSimObject)
                    else copy.deepcopy(value),
                )
                for key, value in coupling.options
            )
            couplings[name] = Coupling(
                coupling.name, coupling.kind, coupling.references, options
            )
        object.__setattr__(result, "_couplings", couplings)
        copied_trajectories = {}
        for name, trajectory in self._states_trajectories.items():
            copied = opensim.StatesTrajectory()
            for index in range(trajectory.getSize()):
                copied.append(opensim.State(trajectory.get(index)))
            copied_trajectories[name] = copied
        object.__setattr__(result, "_states_trajectories", copied_trajectories)
        composite_trajectory = opensim.StatesTrajectory()
        for index in range(self._composite_states_trajectory.getSize()):
            composite_trajectory.append(
                opensim.State(self._composite_states_trajectory.get(index))
            )
        object.__setattr__(result, "_composite_states_trajectory", composite_trajectory)
        object.__setattr__(result, "_state_times", list(self._state_times))
        object.__setattr__(
            result,
            "_result_tables",
            {name: table.copy() for name, table in self._result_tables.items()},
        )
        if self._active_composite is not None and self._active_state is not None:
            composite = opensim.Model(self._active_composite)
            composite.geometry_directories = tuple(
                getattr(self._active_composite, "geometry_directories", ())
            )
            composite.initSystem()
            object.__setattr__(result, "_active_composite", composite)
            object.__setattr__(
                result, "_active_state", _FrameworkState(self._active_state, composite)
            )
            object.__setattr__(
                result, "_active_path_map", dict(self._active_path_map)
            )

    def __copy__(self) -> Self:
        result = type(self)(self)
        object.__setattr__(result, "_couplings", dict(self._couplings))
        copied_trajectories = {
            name: opensim.StatesTrajectory() for name in dict.keys(self)
        }
        for name, trajectory in self._states_trajectories.items():
            for index in range(trajectory.getSize()):
                copied_trajectories[name].append(
                    opensim.State(trajectory.get(index))
                )
        object.__setattr__(result, "_states_trajectories", copied_trajectories)
        composite_trajectory = opensim.StatesTrajectory()
        for index in range(self._composite_states_trajectory.getSize()):
            composite_trajectory.append(
                opensim.State(self._composite_states_trajectory.get(index))
            )
        object.__setattr__(result, "_composite_states_trajectory", composite_trajectory)
        object.__setattr__(result, "_state_times", list(self._state_times))
        object.__setattr__(
            result,
            "_result_tables",
            {name: table.copy() for name, table in self._result_tables.items()},
        )
        return result

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        """Clone every model into an independent framework.

        Native model data and each subclass's ``get_config``/``set_config``
        pair are both copied.

        Parameters
        ----------
        memo : dict
            Deep-copy memo dictionary used to preserve object identity.

        Returns
        -------
        Framework
            Independent framework containing copies of the model instances.
        """
        existing = memo.get(id(self))
        if existing is not None:
            return existing
        result = self.copy()
        memo[id(self)] = result
        return result

    @property
    def composite(self) -> opensim.Model:
        """Return the current native snapshot, building it if necessary.

        Call :meth:`initSystem` to explicitly rebuild after modifying a member
        model directly; OpenSim does not provide mutation notifications.

        Returns
        -------
        opensim.Model
            Composite model assembled from the framework's members and
            coupling definitions.
        """
        composite = self._active_composite
        if composite is None:
            self.initSystem()
            composite = self._active_composite
        if composite is None:
            raise RuntimeError("failed to initialize the composite model")
        return composite

    @property
    def path_map(self) -> Mapping[tuple[str, str], str]:
        """Map ``(member_name, member_component_path)`` to composite paths.

        The mapping describes the current composite snapshot.

        Returns
        -------
        collections.abc.Mapping
            Read-only mapping from each source member/path pair to its path in
            the active composite.
        """
        if self._active_composite is None:
            self.initSystem()
        return MappingProxyType(self._active_path_map.copy())

    @property
    def reverse_path_map(self) -> Mapping[str, tuple[str, str]]:
        """Map composite component paths back to their source components.

        Returns
        -------
        collections.abc.Mapping
            Read-only mapping from composite paths to ``(member_name,
            member_component_path)`` pairs.
        """
        return MappingProxyType(
            {
                composite_path: source
                for source, composite_path in self.path_map.items()
            }
        )

    @property
    def state(self) -> opensim.State:
        """Return the state associated with the active composite snapshot.

        The returned OpenSim-compatible state retains its originating
        composite model through its ``model`` property, including if this
        framework later invalidates the active snapshot. After recording a
        synchronized sample, it reflects the last shared trajectory time.

        Returns
        -------
        opensim.State
            State of the combined model, initializing the composite system if
            it has not yet been created.
        """
        if self._active_state is None:
            state = self.initSystem()
            if self._state_times:
                self._sync_composite_state_from_members(self._state_times[-1])
            return state
        return self._active_state

    @property
    def states_trajectories(self) -> Mapping[str, opensim.StatesTrajectory]:
        """Return each member model's complete state trajectory.

        Returns
        -------
        collections.abc.Mapping
            Read-only mapping from framework member names to trajectories.
            Each trajectory uses the same time values.
        """
        return MappingProxyType(self._states_trajectories.copy())

    @property
    def states_trajectory(self) -> opensim.StatesTrajectory:
        """Return the composite model's complete state trajectory.

        Returns
        -------
        opensim.StatesTrajectory
            Trajectory containing synchronized states for the whole framework.
        """
        return self._composite_states_trajectory

    def _motion_source_table(self) -> opensim.TimeSeriesTable:
        if self.states_trajectory.getSize() == 0:
            return opensim.TimeSeriesTable()
        source_table = self.states_trajectory.exportToTable(self.composite)
        if source_table.getNumRows() < 2:
            raise ValueError("at least two recorded states are required to interpolate")
        if source_table.getNumColumns() == 0:
            raise ValueError("the trajectory has no continuous states to interpolate")
        times = np.asarray(
            [
                source_table.getIndependentColumn()[index]
                for index in range(source_table.getNumRows())
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
            raise ValueError("recorded state times must be finite and strictly increasing")
        return source_table

    def _interpolate_motion_table(
        self,
        source_table: opensim.TimeSeriesTable,
        sample_times: Sequence[float],
    ) -> opensim.TimeSeriesTable:
        """Interpolate a validated source trajectory at explicit times."""
        row_count = source_table.getNumRows()
        times = np.asarray(
            [source_table.getIndependentColumn()[index] for index in range(row_count)],
            dtype=float,
        )
        requested_times = np.asarray(sample_times, dtype=float)
        if (
            requested_times.ndim != 1
            or requested_times.size == 0
            or not np.all(np.isfinite(requested_times))
            or np.any(requested_times < times[0])
            or np.any(requested_times > times[-1])
        ):
            raise ValueError("sample times must be finite and within the trajectory")
        source_values = np.asarray(
            [
                [
                    source_table.getRowAtIndex(row)[column]
                    for column in range(source_table.getNumColumns())
                ]
                for row in range(row_count)
            ],
            dtype=float,
        )
        interpolated_values = CubicSpline(times, source_values, axis=0)(
            requested_times
        )
        result = opensim.TimeSeriesTable()
        result.setColumnLabels(list(source_table.getColumnLabels()))
        for time, values in zip(requested_times, interpolated_values, strict=True):
            result.appendRow(
                float(time),
                opensim.RowVector([float(value) for value in values]),
            )
        return result

    def get_motion_table(
        self,
        sampling_frequency_hz: float,
    ) -> opensim.TimeSeriesTable:
        """Interpolate the composite trajectory at a fixed sampling frequency.

        Continuous state values are interpolated independently with a cubic
        spline. The output starts at the first recorded time and includes only
        samples at the requested frequency that do not exceed the final time.

        Parameters
        ----------
        sampling_frequency_hz : float
            Positive finite sampling frequency in hertz.

        Returns
        -------
        opensim.TimeSeriesTable
            Time-indexed table suitable for motion playback. Discrete and
            modeling-option states remain available in :attr:`states_trajectory`.

        Raises
        ------
        ValueError
            If the sampling frequency is invalid, recorded times are not
            strictly increasing, or fewer than two samples are available for
            interpolation.
        """
        if isinstance(sampling_frequency_hz, bool):
            raise ValueError("sampling_frequency_hz must be finite and positive")
        try:
            sampling_frequency_hz = float(sampling_frequency_hz)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                "sampling_frequency_hz must be finite and positive"
            ) from error
        if not isfinite(sampling_frequency_hz) or sampling_frequency_hz <= 0.0:
            raise ValueError("sampling_frequency_hz must be finite and positive")

        if self.states_trajectory.getSize() == 0:
            return opensim.TimeSeriesTable()
        source_table = self._motion_source_table()
        times_column = source_table.getIndependentColumn()
        times = np.asarray(
            [times_column[index] for index in range(source_table.getNumRows())],
            dtype=float,
        )

        scaled_duration = float((times[-1] - times[0]) * sampling_frequency_hz)
        nearest_interval_count = round(scaled_duration)
        interval_count = (
            int(nearest_interval_count)
            if isclose(
                scaled_duration,
                nearest_interval_count,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            else int(scaled_duration)
        )
        sample_times = times[0] + np.arange(interval_count + 1) / sampling_frequency_hz
        return self._interpolate_motion_table(source_table, sample_times)

    def _result_table(self, name: str) -> pd.DataFrame | None:
        table = self._result_tables.get(name)
        return None if table is None else table.copy()

    def _set_result_table(self, name: str, table: pd.DataFrame | None) -> None:
        if table is None:
            self._result_tables.pop(name, None)
            return
        if not isinstance(table, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas.DataFrame or None")
        if len(table) != len(self._state_times):
            raise ValueError(
                f"{name} must have one row per recorded state "
                f"({len(self._state_times)}), got {len(table)}"
            )
        self._result_tables[name] = table.reset_index(drop=True).copy()

    @property
    def forces(self) -> pd.DataFrame | None:
        """Systems of forces along the recorded states.

        ``pandas.DataFrame`` with one row per recorded state (loads at the
        handles, torques, ...), or ``None`` if not computed. The columns are
        defined by the simulation that fills it (for instance
        ``Hyperextension.simulate_dynamics``). A copy is returned; assign
        a DataFrame (or ``None``) to replace it. It is saved in and loaded
        from the OSF archive.

        Raises
        ------
        ValueError
            On assignment, if the number of rows differs from the number of
            recorded states.
        """
        return self._result_table("forces")

    @forces.setter
    def forces(self, table: pd.DataFrame | None) -> None:
        self._set_result_table("forces", table)

    @property
    def muscle_activations(self) -> pd.DataFrame | None:
        """Muscle activations (and forces) along the recorded states.

        ``pandas.DataFrame`` with one row per recorded state, or ``None`` if
        not computed (for instance filled by
        ``Hyperextension.simulate_muscular_activations``). A copy is
        returned; assign a DataFrame (or ``None``) to replace it. It is saved
        in and loaded from the OSF archive.

        Raises
        ------
        ValueError
            On assignment, if the number of rows differs from the number of
            recorded states.
        """
        return self._result_table("muscle_activations")

    @muscle_activations.setter
    def muscle_activations(self, table: pd.DataFrame | None) -> None:
        self._set_result_table("muscle_activations", table)

    @property
    def state_times(self) -> tuple[float, ...]:
        """Return the shared time axis for all member trajectories.

        Returns
        -------
        tuple[float, ...]
            Recorded time values in seconds, in trajectory order.
        """
        return tuple(self._state_times)

    def record_state(
        self,
        time: float | None = None,
        *,
        source: str = "members",
    ) -> opensim.State:
        """Record one synchronized state snapshot for every member model.

        Parameters
        ----------
        time : float or None, default=None
            Shared time in seconds. When omitted, the current composite state's
            time is used.
        source : {"members", "composite"}, default="members"
            State source. ``"members"`` records each member's current state;
            ``"composite"`` first synchronizes coordinates and speeds from
            :attr:`state` to the member models.

        Returns
        -------
        opensim.State
            Composite state at the newly recorded time.

        Raises
        ------
        ValueError
            If the time is invalid or earlier than the previous sample, or if
            ``source`` is unsupported.
        RuntimeError
            If the member trajectories are not synchronized.
        """
        if source not in {"members", "composite"}:
            raise ValueError("source must be 'members' or 'composite'")
        if not self:
            raise ValueError("cannot record a state for an empty Framework")
        composite = self.composite
        if source == "composite":
            self.update_state()
        if time is None:
            time_value = float(self.state.getTime())
        else:
            if isinstance(time, bool):
                raise ValueError("time must be finite")
            try:
                time_value = float(time)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("time must be finite") from error
        if not isfinite(time_value):
            raise ValueError("time must be finite")
        if self._state_times and time_value < self._state_times[-1]:
            raise ValueError("time must not precede the previous state")

        trajectories = self._states_trajectories
        if set(trajectories) != set(dict.keys(self)):
            raise RuntimeError("member trajectories do not match Framework models")
        if any(
            trajectory.getSize() != len(self._state_times)
            for trajectory in trajectories.values()
        ) or self._composite_states_trajectory.getSize() != len(self._state_times):
            raise RuntimeError("member trajectories do not share the same time axis")

        snapshots: dict[str, opensim.State] = {}
        for name, model in dict.items(self):
            snapshot = opensim.State(model.state)
            snapshot.setTime(time_value)
            snapshots[name] = snapshot

        for name, snapshot in snapshots.items():
            trajectories[name].append(snapshot)
            dict.__getitem__(self, name).state = opensim.State(snapshot)
        self._state_times.append(time_value)
        self._sync_composite_state_from_members(time_value)
        composite_snapshot = opensim.State(self._active_state)
        composite_snapshot.setTime(time_value)
        self._composite_states_trajectory.append(composite_snapshot)
        object.__setattr__(
            self,
            "_active_state",
            _FrameworkState(composite_snapshot, composite),
        )
        return self.state

    def _sync_composite_state_from_members(self, time: float) -> None:
        """Copy member continuous state variables into the active composite."""
        composite = self._active_composite
        if composite is None:
            self.initSystem()
            composite = self._active_composite
        if composite is None or self._active_state is None:
            raise RuntimeError("failed to initialize the composite state")

        state = self._active_state
        state.setTime(time)
        coordinates = composite.getCoordinateSet()
        lock_states = [
            (
                coordinates.get(index),
                coordinates.get(index).get_locked(),
                coordinates.get(index).getLocked(state),
            )
            for index in range(coordinates.getSize())
        ]
        for coordinate, _, _ in lock_states:
            coordinate.set_locked(False)
            coordinate.setLocked(state, False)
        try:
            self._copy_member_state_variables_to_composite(composite, state)
        finally:
            for coordinate, default_locked, state_locked in lock_states:
                coordinate.set_locked(default_locked)
                coordinate.setLocked(state, state_locked)
        composite.realizePosition(state)

    def _copy_member_state_variables_to_composite(
        self, composite: opensim.Model, state: opensim.State
    ) -> None:
        composite_names = composite.getStateVariableNames()
        composite_name_set = {
            composite_names.get(index) for index in range(composite_names.getSize())
        }
        for member_name, model in dict.items(self):
            member_state = model.state
            names = model.getStateVariableNames()
            values = model.getStateVariableValues(member_state)
            member_paths = {
                source_path: composite_path
                for (path_member, source_path), composite_path
                in self._active_path_map.items()
                if path_member == member_name
            }
            for index in range(names.getSize()):
                source_name = names.get(index)
                source_path = max(
                    (
                        path
                        for path in member_paths
                        if source_name.startswith(path + "/")
                    ),
                    key=len,
                    default=None,
                )
                if source_path is None:
                    continue
                target_name = (
                    member_paths[source_path] + source_name[len(source_path) :]
                )
                if target_name in composite_name_set:
                    composite.setStateVariableValue(
                        state, target_name, values.get(index)
                    )

    @property
    def gravity(self) -> tuple[float, float, float]:
        """Return the gravity vector of the active composite model.

        Returns
        -------
        tuple[float, float, float]
            World-frame ``(x, y, z)`` acceleration in metres per second
            squared.
        """
        vector = self.composite.getGravity()
        return (
            float(vector.get(0)),
            float(vector.get(1)),
            float(vector.get(2)),
        )

    def set_gravity(self, gravity: Any) -> None:
        """Set a common finite gravity vector on every member model.

        Parameters
        ----------
        gravity : opensim.Vec3 or iterable of float
            Three-dimensional gravity vector in metres per second squared.

        Raises
        ------
        ValueError
            If the vector does not contain exactly three finite values or the
            framework has no member models.
        """
        if isinstance(gravity, opensim.Vec3):
            values = tuple(float(gravity.get(index)) for index in range(3))
        else:
            if isinstance(gravity, (str, bytes)):
                raise ValueError("gravity must contain three finite values")
            try:
                values = tuple(float(value) for value in gravity)
            except (TypeError, ValueError) as error:
                raise ValueError("gravity must contain three finite values") from error
        if (
            len(values) != 3
            or any(not isfinite(value) for value in values)
            or not self
        ):
            raise ValueError(
                "gravity must contain three finite values and the framework "
                "must contain at least one model"
            )
        vector = opensim.Vec3(values[0], values[1], values[2])
        for model in self.values():
            model.setGravity(vector)
        self.clear_states()

    def initSystem(self) -> opensim.State:
        """Build and initialize a composite snapshot from the current members.

        Returns
        -------
        opensim.State
            The initialized state of the newly built composite model.
        """
        composite, path_map = self._build_merge(
            None, list(dict.keys(self)), list(self._couplings.values())
        )
        state = _FrameworkState(composite.initSystem(), composite)
        self._push_member_speeds(composite, state, path_map)
        object.__setattr__(self, "_active_composite", composite)
        object.__setattr__(self, "_active_state", state)
        object.__setattr__(self, "_active_path_map", path_map)
        return state

    def update_state(self) -> opensim.State:
        """Copy the active composite's coordinates and speeds back to members.

        This performs the reverse synchronization after changing or simulating
        the active composite. Call :meth:`initSystem` first if member models
        were changed directly since the active snapshot was built.

        Returns
        -------
        opensim.State
            The synchronized composite state.
        """
        composite = self._active_composite
        state = self._active_state
        if composite is None or state is None:
            state = self.initSystem()
            composite = self._active_composite
        if composite is None:
            raise RuntimeError("failed to initialize the composite model")

        paths_by_member: dict[str, list[tuple[str, str]]] = {}
        for (member_name, source_path), composite_path in self._active_path_map.items():
            paths_by_member.setdefault(member_name, []).append(
                (source_path, composite_path)
            )

        for member_name, paths in paths_by_member.items():
            member = dict.__getitem__(self, member_name)
            coordinates = []
            for source_path, composite_path in paths:
                source_component = member.getComponent(source_path)
                composite_component = composite.getComponent(composite_path)
                source_coordinate = opensim.Coordinate.safeDownCast(source_component)
                composite_coordinate = opensim.Coordinate.safeDownCast(
                    composite_component
                )
                if source_coordinate is None and composite_coordinate is None:
                    continue
                if source_coordinate is None or composite_coordinate is None:
                    raise RuntimeError(
                        "Coordinate path mapping no longer resolves: "
                        f"{member_name!r} {source_path!r} -> {composite_path!r}"
                    )
                coordinates.append((source_coordinate, composite_coordinate))
            if not coordinates:
                continue

            member_state = getattr(member, "state", None)
            if member_state is None:
                try:
                    member_state = member.updWorkingState()
                except RuntimeError:
                    member_state = member.initSystem()
            for source_coordinate, composite_coordinate in coordinates:
                source_coordinate.setValue(
                    member_state, composite_coordinate.getValue(state), False
                )
                source_coordinate.setSpeedValue(
                    member_state, composite_coordinate.getSpeedValue(state)
                )
            member.realizePosition(member_state)
            member.realizeVelocity(member_state)
            if hasattr(member, "state"):
                member.state = member_state

        return state

    def _push_member_speeds(
        self,
        composite: opensim.Model,
        state: Any,
        path_map: Mapping[tuple[str, str], str],
    ) -> None:
        # OpenSim ignores a coordinate's default speed in initSystem().
        for (member_name, source_path), composite_path in path_map.items():
            member = dict.__getitem__(self, member_name)
            member_state = getattr(member, "state", None)
            if member_state is None:
                try:
                    member_state = member.getWorkingState()
                except RuntimeError:
                    continue
            source = opensim.Coordinate.safeDownCast(member.getComponent(source_path))
            target = opensim.Coordinate.safeDownCast(
                composite.getComponent(composite_path)
            )
            if source is not None and target is not None:
                target.setSpeedValue(state, source.getSpeedValue(member_state))

    def realize(self, stage: Any = None) -> opensim.State:
        """Realize the active composite through ``stage`` (Position by default).

        Parameters
        ----------
        stage : opensim.Stage constant or None, default=None
            One of ``opensim.Stage.Time``, ``Position``, ``Velocity``,
            ``Dynamics``, ``Acceleration`` or ``Report``.

        Returns
        -------
        opensim.State
            The realized composite state.

        Raises
        ------
        ValueError
            If ``stage`` is not one of the supported stages.
        """
        composite = self._active_composite
        if composite is None:
            self.initSystem()
            composite = self._active_composite
        if composite is None:
            raise RuntimeError("failed to initialize the composite model")
        if stage is None:
            stage = opensim.Stage.Position
        methods = {
            opensim.Stage.Time: "realizeTime",
            opensim.Stage.Position: "realizePosition",
            opensim.Stage.Velocity: "realizeVelocity",
            opensim.Stage.Dynamics: "realizeDynamics",
            opensim.Stage.Acceleration: "realizeAcceleration",
            opensim.Stage.Report: "realizeReport",
        }
        if stage not in methods:
            raise ValueError("unsupported realization stage")
        getattr(composite, methods[stage])(self.state)
        return self.state

    def forward(self, final_time: float) -> opensim.State:
        """Integrate the composite to ``final_time`` and synchronize members.

        Parameters
        ----------
        final_time : float
            Absolute simulation time, in seconds. Must be later than the
            current composite state time.

        Returns
        -------
        opensim.State
            The integrated composite state.
        """
        if (
            isinstance(final_time, bool)
            or not isinstance(final_time, (int, float))
            or not isfinite(final_time)
        ):
            raise ValueError("final_time must be a finite number")
        composite = self._active_composite
        if composite is None:
            self.initSystem()
            composite = self._active_composite
        if composite is None:
            raise RuntimeError("failed to initialize the composite model")
        state = self.state
        if final_time <= state.getTime():
            raise ValueError("final_time must be later than the current state time")

        self._check_integrable_joints(composite)
        manager = opensim.Manager(composite)
        manager.initialize(state)
        state = _FrameworkState(manager.integrate(float(final_time)), composite)
        object.__setattr__(self, "_active_state", state)
        self.update_state()
        return state

    def simulate(self, final_time: float) -> opensim.State:
        """Advance the composite model to an absolute simulation time.

        Parameters
        ----------
        final_time : float
            Target time in seconds, later than the active state's current
            time.

        Returns
        -------
        opensim.State
            Integrated state at ``final_time``.
        """
        return self.forward(final_time)

    @staticmethod
    def _check_integrable_joints(model: opensim.Model) -> None:
        for index in range(model.getJointSet().getSize()):
            joint = model.getJointSet().get(index)
            if opensim.FreeJoint.safeDownCast(joint) is not None:
                raise RuntimeError(
                    "OpenSim Manager integration is unsafe for "
                    f"opensim.FreeJoint {joint.getName()!r}; replace it with "
                    "a BallJoint+SliderJoint pair or a CustomJoint."
                )

    def settle_under_gravity(
        self,
        duration_s: float,
        *,
        accuracy: float = 1e-4,
        max_step_size_s: float = 0.01,
    ) -> opensim.State:
        """Integrate the active composite forward for ``duration_s`` seconds.

        The integration includes gravity and every force present in the
        composite; it does not test whether the system has reached equilibrium.
        OpenSim Manager may fail natively on some muscle-driven models, so test
        with a short duration on the target model first.

        Parameters
        ----------
        duration_s : float
            Positive integration interval in seconds, added to the current
            state time.
        accuracy : float, default=1e-4
            Positive error tolerance passed to the OpenSim integrator.
        max_step_size_s : float, default=0.01
            Positive maximum integration step in seconds.

        Returns
        -------
        opensim.State
            State reached at the end of the integration interval.

        Raises
        ------
        ValueError
            If any duration or integrator setting is not positive and finite.
        RuntimeError
            If the model contains a free joint unsupported by this integration
            path.
        """
        values = (duration_s, accuracy, max_step_size_s)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value <= 0
            for value in values
        ):
            raise ValueError(
                "duration_s, accuracy, and max_step_size_s must be "
                "positive finite numbers"
            )
        composite = self._active_composite
        if composite is None:
            self.initSystem()
            composite = self._active_composite
        if composite is None:
            raise RuntimeError("failed to initialize the composite model")
        self._check_integrable_joints(composite)
        state = self.state
        manager = opensim.Manager(composite)
        manager.setIntegratorAccuracy(float(accuracy))
        manager.setIntegratorMaximumStepSize(float(max_step_size_s))
        manager.initialize(state)
        state = _FrameworkState(
            manager.integrate(state.getTime() + float(duration_s)),
            composite,
        )
        object.__setattr__(self, "_active_state", state)
        self.update_state()
        return state

    def merge_to_model(
        self,
        name: str | None = None,
        only: Iterable[str] | None = None,
        exclude: Iterable[str] | None = None,
        include_couplings: bool = True,
        return_mapping: bool = False,
    ) -> opensim.Model | tuple[opensim.Model, dict[tuple[str, str], str]]:
        """Create an independent native model containing framework models.

        Components are cloned into a new ``opensim.Model``. The source
        models and their states are not modified; current coordinate values
        and speeds become defaults in the merged snapshot. Name collisions
        are resolved by prefixing the colliding component with its framework
        key, and joints attached to a member model's ground remain attached
        to the merged model's shared ground. The result is independent of the
        framework: later changes to either side do not affect the other.

        Parameters
        ----------
        name : str or None, default=None
            Name of the merged model; ``"framework"`` when omitted.
        only : iterable of str or None, default=None
            Member names to include. All members when omitted.
        exclude : iterable of str or None, default=None
            Member names to leave out, applied after ``only``.
        include_couplings : bool, default=True
            Whether to recreate the framework's couplings. A coupling that
            references a member left out of the selection is skipped.
        return_mapping : bool, default=False
            Also return the ``(member, source_path) -> merged_path`` mapping.

        Returns
        -------
        opensim.Model or tuple[opensim.Model, dict[tuple[str, str], str]]
            A new, initialized model, optionally with the path mapping.

        Raises
        ------
        KeyError
            If ``only`` or ``exclude`` names a model that does not exist.
        ValueError
            If gravities differ, no model is selected, or a coupling no longer
            resolves.
        """
        if name is not None and (not isinstance(name, str) or not name):
            raise ValueError("name must be a non-empty string")
        members = list(dict.keys(self))
        for label, names in (("only", only), ("exclude", exclude)):
            if names is None:
                continue
            if isinstance(names, str):
                names = [names]
            names = list(names)
            missing = [item for item in names if item not in self]
            if missing:
                raise KeyError(f"{label} names unknown models: {missing}")
            if label == "only":
                members = [item for item in members if item in names]
            else:
                members = [item for item in members if item not in names]
        if not members:
            raise ValueError("no framework models selected for the merge")
        selected = set(members)
        couplings = (
            [item for item in self._couplings.values() if item.members <= selected]
            if include_couplings
            else []
        )
        merged, paths = self._build_merge(name, members, couplings)
        if return_mapping:
            return merged, paths
        return merged

    def _build_merge(
        self,
        name: str | None,
        members: list[str],
        couplings: list[Coupling],
    ) -> tuple[opensim.Model, dict[tuple[str, str], str]]:
        merged = opensim.Model()
        merged.setName(name or "framework")
        existing_names: dict[str, set[str]] = {
            set_name: set() for set_name, _ in _MODEL_SETS
        }
        component_paths: dict[tuple[str, str], str] = {}
        gravity: tuple[float, float, float] | None = None

        for model_name in members:
            model = dict.__getitem__(self, model_name)
            model_gravity = (
                float(model.getGravity().get(0)),
                float(model.getGravity().get(1)),
                float(model.getGravity().get(2)),
            )
            if gravity is None:
                gravity = model_gravity
            elif any(
                not isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)
                for left, right in zip(gravity, model_gravity)
            ):
                raise ValueError(
                    "All framework models must use the same gravity to compose"
                )
            coordinate_values = _current_coordinate_values(model)
            source = opensim.Model(model)
            _apply_coordinate_defaults(source, coordinate_values)
            source.initSystem()

            ground_parent_joints: set[str] = set()
            ground_child_joints: set[str] = set()
            for joint in _set_items(source.getJointSet()):
                if opensim.Ground.safeDownCast(joint.getParentFrame()) is not None:
                    ground_parent_joints.add(joint.getName())
                if opensim.Ground.safeDownCast(joint.getChildFrame()) is not None:
                    ground_child_joints.add(joint.getName())

            clones: dict[str, list[Any]] = {
                set_name: [] for set_name, _ in _MODEL_SETS
            }
            clones["frames"] = []
            renamed_paths: dict[str, str] = {}
            joints_by_original_name: dict[str, Any] = {}
            for set_name, getter_name in _MODEL_SETS:
                source_set = getattr(source, getter_name.replace("upd", "get"))()
                for component in _set_items(source_set):
                    clone = component.clone()
                    original_name = clone.getName()
                    if original_name in existing_names[set_name]:
                        final_name = _unique_name(
                            model_name, original_name, existing_names[set_name]
                        )
                        renamed_paths[f"/{set_name}/{original_name}"] = (
                            f"/{set_name}/{final_name}"
                        )
                        clone.setName(final_name)
                    else:
                        final_name = original_name
                    existing_names[set_name].add(final_name)
                    if final_name != original_name:
                        renamed_paths[f"/{set_name}/{original_name}"] = (
                            f"/{set_name}/{final_name}"
                        )
                    clones[set_name].append(clone)
                    if set_name == "jointset":
                        joints_by_original_name[original_name] = clone

            frame_names = existing_names.setdefault("frames", set())
            for component in source.getComponentsList():
                source_path = _component_path(component)
                if source_path.count("/") != 1:
                    continue
                frame = opensim.PhysicalOffsetFrame.safeDownCast(component)
                if frame is None:
                    continue
                clone = frame.clone()
                original_name = clone.getName()
                final_name = (
                    _unique_name(model_name, original_name, frame_names)
                    if original_name in frame_names
                    else original_name
                )
                frame_names.add(final_name)
                if final_name != original_name:
                    renamed_paths[f"/{original_name}"] = f"/{final_name}"
                    clone.setName(final_name)
                clones["frames"].append(clone)

            for set_name, getter_name in _MODEL_SETS:
                target_set = getattr(merged, getter_name)()
                for clone in clones[set_name]:
                    target_set.adoptAndAppend(clone)
                    clone.thisown = False
            for clone in clones["frames"]:
                merged.addComponent(clone)
                clone.thisown = False

            merged.finalizeFromProperties()
            for components in clones.values():
                for clone in components:
                    _patch_socket_paths(clone, renamed_paths)

            for component in source.getComponentsList():
                source_path = _component_path(component)
                component_paths[(model_name, source_path)] = (
                    _remap_component_path(source_path, renamed_paths)
                )

            if ground_parent_joints or ground_child_joints:
                anchor_name = _unique_name(
                    model_name, "ground_anchor", existing_names.setdefault("frames", set())
                )
                existing_names["frames"].add(anchor_name)
                anchor = opensim.PhysicalOffsetFrame(
                    anchor_name, merged.getGround(), opensim.Transform()
                )
                merged.addComponent(anchor)
                anchor.thisown = False
                anchor_path = f"/{anchor_name}"
                for original_name in ground_parent_joints:
                    joints_by_original_name[original_name].updSocket(
                        "parent_frame"
                    ).setConnecteePath(anchor_path)
                for original_name in ground_child_joints:
                    joints_by_original_name[original_name].updSocket(
                        "child_frame"
                    ).setConnecteePath(anchor_path)

        if gravity is not None:
            merged.setGravity(opensim.Vec3(*gravity))
        if couplings:
            self._apply_couplings(merged, component_paths, couplings, existing_names)
        merged.finalizeConnections()
        merged.initSystem()
        # Keep member mesh directories available on every composite model.
        merged.geometry_directories = tuple(
            dict.fromkeys(
                [
                    *(
                        Path(directory)
                        for member in members
                        for directory in getattr(
                            dict.__getitem__(self, member), "geometry_directories", ()
                        )
                    ),
                    MESHES_DIR,
                ]
            )
        )
        return merged, component_paths

    @staticmethod
    def _merged_path(
        component_paths: Mapping[tuple[str, str], str],
        coupling: Coupling,
        reference: ComponentRef,
    ) -> str:
        try:
            return component_paths[reference]
        except KeyError:
            raise ValueError(
                f"coupling {coupling.name!r} no longer resolves "
                f"{reference[1]!r} in model {reference[0]!r}; remove it with "
                "uncouple()"
            ) from None

    def _apply_couplings(
        self,
        merged: opensim.Model,
        component_paths: Mapping[tuple[str, str], str],
        couplings: list[Coupling],
        existing_names: dict[str, set[str]],
    ) -> None:
        def final_name(coupling: Coupling, set_name: str = "constraintset") -> str:
            used = existing_names[set_name]
            result = coupling.name
            if result in used:
                result = _unique_name("coupling", coupling.name, used)
            used.add(result)
            return result

        for coupling in couplings:
            paths = [
                self._merged_path(component_paths, coupling, reference)
                for reference in coupling.references
            ]
            if coupling.kind == "weld":
                constraint = opensim.WeldConstraint()
                constraint.setName(final_name(coupling))
                constraint.updSocket("frame1").setConnecteePath(paths[0])
                constraint.updSocket("frame2").setConnecteePath(paths[1])
            elif coupling.kind == "point":
                constraint = opensim.PointConstraint()
                constraint.setName(final_name(coupling))
                constraint.updSocket("body_1").setConnecteePath(paths[0])
                constraint.updSocket("body_2").setConnecteePath(paths[1])
                constraint.set_location_body_1(
                    opensim.Vec3(*coupling.option("first_location"))
                )
                constraint.set_location_body_2(
                    opensim.Vec3(*coupling.option("second_location"))
                )
            elif coupling.kind == "coordinate":
                names = [path.rsplit("/", 1)[-1] for path in paths]
                coordinates = merged.getCoordinateSet()
                all_names = [
                    coordinates.get(index).getName()
                    for index in range(coordinates.getSize())
                ]
                ambiguous = sorted({item for item in names if all_names.count(item) > 1})
                if ambiguous:
                    raise ValueError(
                        f"coupling {coupling.name!r} references coordinate names "
                        f"that are not unique in the composite: {ambiguous}"
                    )
                constraint = opensim.CoordinateCouplerConstraint()
                constraint.setName(final_name(coupling))
                independent = opensim.ArrayStr()
                for item in names[:-1]:
                    independent.append(item)
                constraint.setIndependentCoordinateNames(independent)
                constraint.setDependentCoordinateName(names[-1])
                function = coupling.option("function")
                constraint.setFunction(
                    function.clone() if function is not None else opensim.LinearFunction(1.0, 0.0)
                )
            elif coupling.kind == "joint":
                joint = opensim.Joint.safeDownCast(merged.getComponent(paths[1]))
                if joint is None:
                    raise ValueError(f"coupling {coupling.name!r} no longer resolves a joint")
                # Connections are not finalized yet, so resolve the parent
                # frame from its socket path.
                frame_path = joint.getSocket("parent_frame").getConnecteePath()
                if not frame_path.startswith("/"):
                    frame_path = f"{paths[1]}/{frame_path}"
                offset = opensim.PhysicalOffsetFrame.safeDownCast(
                    merged.getComponent(frame_path)
                )
                if offset is not None:
                    offset.updSocket("parent").setConnecteePath(paths[0])
                else:
                    joint.updSocket("parent_frame").setConnecteePath(paths[0])
                continue
            else:
                template = coupling.option("component")
                component = template.clone()
                set_name, add_method = _COMPONENT_SETS[coupling.kind]
                component.setName(final_name(coupling, set_name))
                for socket_name, indices in coupling.option("sockets"):
                    socket = component.updSocket(socket_name)
                    if socket.isListSocket():
                        socket.setConnecteePath("")
                        for index in indices:
                            socket.appendConnecteePath(paths[index])
                    else:
                        socket.setConnecteePath(paths[indices[0]])
                getattr(merged, add_method)(component)
                component.thisown = False
                continue
            merged.addConstraint(constraint)
            constraint.thisown = False

    def _add_coupling(self, coupling: Coupling) -> Coupling:
        self._couplings[coupling.name] = coupling
        self.clear_states()
        return coupling

    def _coupling_name(self, kind: str, name: str | None) -> str:
        if name is None:
            index = 1
            while f"{kind}_{index}" in self._couplings:
                index += 1
            return f"{kind}_{index}"
        if not isinstance(name, str) or not name:
            raise ValueError("coupling name must be a non-empty string")
        if name in self._couplings:
            raise ValueError(f"coupling {name!r} already exists")
        return name

    def _reference(self, reference: Any, expected: Any, label: str) -> ComponentRef:
        member_name, path = normalize_reference(reference)
        if member_name not in self:
            raise KeyError(f"unknown framework model {member_name!r}")
        member = dict.__getitem__(self, member_name)
        try:
            component = member.getComponent(path)
        except RuntimeError as error:
            raise ValueError(
                f"{path!r} does not exist in model {member_name!r}"
            ) from error
        if expected.safeDownCast(component) is None:
            raise TypeError(
                f"{label} {member_name!r}:{path!r} must be a {expected.__name__}"
            )
        return (member_name, path)

    @staticmethod
    def _location(value: Any, label: str) -> tuple[float, float, float]:
        try:
            result = tuple(float(item) for item in value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{label} must contain three finite values") from error
        if len(result) != 3 or any(not isfinite(item) for item in result):
            raise ValueError(f"{label} must contain three finite values")
        return (result[0], result[1], result[2])

    @staticmethod
    def _require_distinct(first: ComponentRef, second: ComponentRef) -> None:
        if first[0] == second[0]:
            raise ValueError("a coupling must link components of distinct models")

    @property
    def couplings(self) -> Mapping[str, Coupling]:
        """Return the declared couplings in creation order.

        Returns
        -------
        collections.abc.Mapping
            Read-only mapping from coupling names to their immutable
            :class:`Coupling` definitions.
        """
        return MappingProxyType(dict(self._couplings))

    def couple_weld(
        self,
        first: ComponentRef,
        second: ComponentRef,
        *,
        name: str | None = None,
    ) -> Coupling:
        """Weld two physical frames of distinct models in the composite.

        Parameters
        ----------
        first, second : tuple[str, str]
            ``(model_name, frame_path)`` references, for example
            ``("user", "/bodyset/hand_r")``. Use offset frames to weld at a
            specific pose.
        name : str or None, default=None
            Coupling name; generated when omitted.

        Returns
        -------
        Coupling
            The registered coupling. Member models are not modified.

        Raises
        ------
        KeyError
            If a model is unknown.
        ValueError
            If a path does not exist, the models are the same, or the name
            is already used.
        TypeError
            If a reference is malformed or not a physical frame.
        """
        left = self._reference(first, opensim.PhysicalFrame, "weld frame")
        right = self._reference(second, opensim.PhysicalFrame, "weld frame")
        self._require_distinct(left, right)
        return self._add_coupling(
            Coupling(self._coupling_name("weld", name), "weld", (left, right))
        )

    def couple_point(
        self,
        first: ComponentRef,
        second: ComponentRef,
        *,
        first_location: Any = (0.0, 0.0, 0.0),
        second_location: Any = (0.0, 0.0, 0.0),
        name: str | None = None,
    ) -> Coupling:
        """Make a point on one frame coincide with a point on another model's frame.

        Parameters
        ----------
        first, second : tuple[str, str]
            ``(model_name, frame_path)`` references.
        first_location, second_location : iterable of float, default=(0, 0, 0)
            Points in metres, expressed in each frame.
        name : str or None, default=None
            Coupling name; generated when omitted.

        Returns
        -------
        Coupling
            The registered coupling.

        Raises
        ------
        KeyError, ValueError, TypeError
            As for :meth:`couple_weld`; also if a location is not three
            finite numbers.
        """
        left = self._reference(first, opensim.PhysicalFrame, "point frame")
        right = self._reference(second, opensim.PhysicalFrame, "point frame")
        self._require_distinct(left, right)
        options = (
            ("first_location", self._location(first_location, "first_location")),
            ("second_location", self._location(second_location, "second_location")),
        )
        return self._add_coupling(
            Coupling(self._coupling_name("point", name), "point", (left, right), options)
        )

    def couple_coordinate(
        self,
        independent: ComponentRef | Iterable[ComponentRef],
        dependent: ComponentRef,
        *,
        function: Any = None,
        name: str | None = None,
    ) -> Coupling:
        """Drive a coordinate of one model from coordinates of other models.

        Parameters
        ----------
        independent : tuple[str, str] or iterable of tuple[str, str]
            ``(model_name, coordinate_path)`` reference(s) of the driving
            coordinate(s), for example ``("a", "/jointset/j/j_coord_0")``.
        dependent : tuple[str, str]
            Coordinate whose value follows the function.
        function : opensim.Function or None, default=None
            Function of the independent values; identity
            (``LinearFunction(1, 0)``) when omitted. It is cloned for every
            rebuild.
        name : str or None, default=None
            Coupling name; generated when omitted.

        Returns
        -------
        Coupling
            The registered coupling.

        Raises
        ------
        KeyError, ValueError, TypeError
            As for :meth:`couple_weld`; also if the dependent model drives
            itself or ``function`` is not an ``opensim.Function``.

        Notes
        -----
        OpenSim resolves coordinate couplers by coordinate name, so the names
        used must be unique in the composite; otherwise rebuilding raises
        ``ValueError``.
        """
        if (
            isinstance(independent, Sequence)
            and len(independent) == 2
            and all(isinstance(item, str) for item in independent)
        ):
            sources = [independent]
        else:
            sources = list(independent)
        if not sources:
            raise ValueError("at least one independent coordinate is required")
        references = [
            self._reference(item, opensim.Coordinate, "independent coordinate")
            for item in sources
        ]
        target = self._reference(dependent, opensim.Coordinate, "dependent coordinate")
        for reference in references:
            self._require_distinct(reference, target)
        if function is not None and not isinstance(function, opensim.Function):
            raise TypeError("function must be an opensim.Function or None")
        return self._add_coupling(
            Coupling(
                self._coupling_name("coordinate", name),
                "coordinate",
                (*references, target),
                (("function", function.clone() if function is not None else None),),
            )
        )

    def couple_joint(
        self,
        parent_frame: ComponentRef,
        child_joint: ComponentRef,
        *,
        name: str | None = None,
    ) -> Coupling:
        """Attach a model's ground-rooted joint to a frame of another model.

        The joint's parent side, which is attached to ground in its own
        model, is attached to ``parent_frame`` in the composite, so the child
        model moves relative to the parent model through that joint.

        Parameters
        ----------
        parent_frame : tuple[str, str]
            ``(model_name, frame_path)`` of the frame that becomes the parent.
        child_joint : tuple[str, str]
            ``(model_name, joint_path)`` of a joint attached to ground, for
            example ``("tool", "/jointset/tool_root")``.
        name : str or None, default=None
            Coupling name; generated when omitted.

        Returns
        -------
        Coupling
            The registered coupling.

        Raises
        ------
        KeyError, ValueError, TypeError
            As for :meth:`couple_weld`; also if the joint is not attached to
            ground or is already the child of another joint coupling.
        """
        parent = self._reference(parent_frame, opensim.PhysicalFrame, "parent frame")
        child = self._reference(child_joint, opensim.Joint, "child joint")
        self._require_distinct(parent, child)
        joint = opensim.Joint.safeDownCast(
            dict.__getitem__(self, child[0]).getComponent(child[1])
        )
        frame = joint.getParentFrame() if joint is not None else None
        attached = opensim.Ground.safeDownCast(frame)
        offset = opensim.PhysicalOffsetFrame.safeDownCast(frame)
        if attached is None and offset is not None:
            attached = opensim.Ground.safeDownCast(offset.getParentFrame())
        if attached is None:
            raise ValueError("child_joint must be attached to ground in its own model")
        if any(
            item.kind == "joint" and item.references[1] == child
            for item in self._couplings.values()
        ):
            raise ValueError("child_joint is already coupled to a parent frame")
        return self._add_coupling(
            Coupling(self._coupling_name("joint", name), "joint", (parent, child))
        )

    def _add_component(
        self,
        kind: str,
        expected: Any,
        component: Any,
        sockets: Mapping[str, Any],
        name: str | None,
    ) -> Coupling:
        if not isinstance(component, expected):
            raise TypeError(f"component must be an opensim.{expected.__name__}")
        if not isinstance(sockets, Mapping) or not sockets:
            raise ValueError("sockets must map socket names to member components")
        template = component.clone()
        references: list[ComponentRef] = []
        assignments: list[tuple[str, tuple[int, ...]]] = []
        for socket_name, value in sockets.items():
            if socket_name not in list(template.getSocketNames()):
                raise ValueError(
                    f"{type(component).__name__} has no socket named {socket_name!r}"
                )
            if (
                isinstance(value, Sequence)
                and len(value) == 2
                and all(isinstance(item, str) for item in value)
            ):
                items = [value]
            else:
                items = list(value)
            if not items:
                raise ValueError(f"socket {socket_name!r} needs at least one component")
            if len(items) > 1 and not template.updSocket(socket_name).isListSocket():
                raise ValueError(f"socket {socket_name!r} accepts a single component")
            indices = []
            for item in items:
                member_name, path = normalize_reference(item)
                if member_name not in self:
                    raise KeyError(f"unknown framework model {member_name!r}")
                try:
                    dict.__getitem__(self, member_name).getComponent(path)
                except RuntimeError as error:
                    raise ValueError(
                        f"{path!r} does not exist in model {member_name!r}"
                    ) from error
                indices.append(len(references))
                references.append((member_name, path))
            assignments.append((socket_name, tuple(indices)))
        if name is None:
            candidate = str(template.getName())
            name = candidate if candidate and candidate not in self._couplings else None
        return self._add_coupling(
            Coupling(
                self._coupling_name(kind, name),
                kind,  # type: ignore[arg-type]
                tuple(references),
                (("component", template), ("sockets", tuple(assignments))),
            )
        )

    def add_force(
        self,
        force: Any,
        sockets: Mapping[str, Any],
        *,
        name: str | None = None,
    ) -> Coupling:
        """Add a force to the composite, wiring its sockets to member components.

        Parameters
        ----------
        force : opensim.Force
            Template force; it is cloned, so later changes to it do not
            affect the framework.
        sockets : Mapping[str, tuple[str, str] or iterable of tuple[str, str]]
            Socket name to ``(model_name, component_path)`` reference (or a
            list of references for list sockets), for example
            ``{"frame1": ("a", "/bodyset/b"), "frame2": ("b", "/bodyset/c")}``.
        name : str or None, default=None
            Coupling name, also used for the force; defaults to the template
            name or a generated one.

        Returns
        -------
        Coupling
            The registered coupling.

        Raises
        ------
        TypeError
            If ``force`` is not an ``opensim.Force`` or a reference is malformed.
        KeyError
            If a model is unknown.
        ValueError
            If a socket or path does not exist, or the name is already used.

        Notes
        -----
        References and socket names are validated now; socket type
        compatibility is checked by OpenSim when the composite is built.
        """
        return self._add_component("force", opensim.Force, force, sockets, name)

    def add_constraint(
        self,
        constraint: Any,
        sockets: Mapping[str, Any],
        *,
        name: str | None = None,
    ) -> Coupling:
        """Add a constraint to the composite; see :meth:`add_force`.

        Parameters
        ----------
        constraint : opensim.Constraint
            Template constraint, cloned.
        sockets : Mapping[str, tuple[str, str] or iterable of tuple[str, str]]
            Socket name to member component reference(s).
        name : str or None, default=None
            Coupling name; defaults to the template name or a generated one.

        Returns
        -------
        Coupling
            The registered coupling.
        """
        return self._add_component(
            "constraint", opensim.Constraint, constraint, sockets, name
        )

    def add_controller(
        self,
        controller: Any,
        sockets: Mapping[str, Any],
        *,
        name: str | None = None,
    ) -> Coupling:
        """Add a controller to the composite; see :meth:`add_force`.

        Parameters
        ----------
        controller : opensim.Controller
            Template controller, cloned.
        sockets : Mapping[str, tuple[str, str] or iterable of tuple[str, str]]
            Socket name to member component reference(s), for example
            ``{"actuators": [("a", "/forceset/m1"), ("b", "/forceset/m2")]}``.
        name : str or None, default=None
            Coupling name; defaults to the template name or a generated one.

        Returns
        -------
        Coupling
            The registered coupling.
        """
        return self._add_component(
            "controller", opensim.Controller, controller, sockets, name
        )

    def uncouple(self, name: str | None = None) -> None:
        """Remove a coupling, or every coupling when ``name`` is ``None``.

        Parameters
        ----------
        name : str or None, default=None
            Coupling name. Member models are never modified.

        Raises
        ------
        KeyError
            If ``name`` is not a declared coupling.
        """
        if name is None:
            self._couplings.clear()
        else:
            del self._couplings[name]
        self.clear_states()

    def show(self, sampling_frequency_hz: float = 30.0) -> Any:
        """Open the viewer for a merged snapshot of this framework.

        Parameters
        ----------
        sampling_frequency_hz : float, default=30.0
            Frequency used to interpolate the framework's recorded trajectory.

        Returns
        -------
        PlayerWindow
            Handle used to inspect playback state or close the viewer.
        """
        from ..viewer import FrameworkViewer

        return FrameworkViewer(
            self, sampling_frequency_hz=sampling_frequency_hz
        ).show()


def state_to_row(
    framework: Framework,
    state: opensim.State | None = None,
) -> tuple[float, tuple[str, ...], opensim.RowVector]:
    """Convert a framework state to its time, column labels, and table row.

    The dependent values include every continuous state variable in the
    composite model, such as coordinate values, speeds, and auxiliary states.
    The state time is returned separately as the independent table value.

    Parameters
    ----------
    framework : Framework
        Framework retaining the model associated with the state.
    state : opensim.State or None, default=None
        State to convert. Defaults to ``framework.state``. A state returned
        by a framework retains its originating model even if the framework
        later rebuilds its composite snapshot.

    Returns
    -------
    tuple
        ``(time, column_labels, row)`` where ``row`` is an OpenSim
        ``RowVector`` in the order of ``column_labels``.

    Raises
    ------
    TypeError
        If ``framework`` is not a ``Framework`` or ``state`` is not an
        ``opensim.State``.
    ValueError
        If the state time or any continuous state value is non-finite.
    """
    if not isinstance(framework, Framework):
        raise TypeError("framework must be an opensim_frameworks.Framework")
    if state is None:
        state = framework.state
        model = framework.composite
    else:
        if not isinstance(state, opensim.State):
            raise TypeError("state must be an opensim.State")
        model = getattr(state, "model", None)
        if not isinstance(model, opensim.Model):
            model = framework.composite

    time = float(state.getTime())
    if not isfinite(time):
        raise ValueError("state time must be finite")

    state_names = model.getStateVariableNames()
    labels = tuple(state_names.get(index) for index in range(state_names.getSize()))
    values = model.getStateVariableValues(state)
    row_values = [float(values.get(index)) for index in range(values.size())]
    if len(labels) != len(row_values):
        raise RuntimeError("model state-variable names and values have different sizes")
    if any(not isfinite(value) for value in row_values):
        raise ValueError("state values must all be finite")
    return time, labels, opensim.RowVector(row_values)


def row_to_state(
    framework: Framework,
    row: Iterable[float] | _RowVectorLike,
    column_labels: Sequence[str],
    time: float,
) -> opensim.State:
    """Restore a table row into the active state of a framework.

    Column labels may be in a different order than the composite model's
    state-variable names; values are matched by name. The row must contain
    exactly one value for every continuous state variable. It does not encode
    discrete or modeling-option states.

    Parameters
    ----------
    framework : Framework
        Framework whose active composite state is restored in place.
    row : iterable of float or row-vector-like
        Dependent values from a table row.
    column_labels : sequence of str
        Labels corresponding to the values in ``row``.
    time : float
        Independent value to restore as the OpenSim state time, in seconds.

    Returns
    -------
    opensim.State
        The restored state, identical to ``framework.state`` and retaining its
        originating composite model.

    Raises
    ------
    TypeError
        If ``framework`` or ``row`` has an unsupported type.
    ValueError
        If labels do not match the model state variables, the row contains
        invalid values, or ``time`` is not finite.
    """
    if not isinstance(framework, Framework):
        raise TypeError("framework must be an opensim_frameworks.Framework")
    if isinstance(time, bool):
        raise ValueError("time must be a finite number")
    try:
        time_value = float(time)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("time must be a finite number") from error
    if not isfinite(time_value):
        raise ValueError("time must be a finite number")
    if isinstance(column_labels, (str, bytes)):
        raise TypeError("column_labels must be a sequence of state-variable names")
    labels = tuple(column_labels)
    if any(not isinstance(label, str) for label in labels):
        raise TypeError("column_labels must contain only strings")
    if len(set(labels)) != len(labels):
        raise ValueError("column_labels must be unique")

    if isinstance(row, _RowVectorLike):
        row_values = [float(row[index]) for index in range(row.size())]
    else:
        if isinstance(row, (str, bytes)):
            raise TypeError("row must contain numeric values")
        try:
            row_values = [float(value) for value in row]
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("row must contain numeric values") from error
    if len(row_values) != len(labels):
        raise ValueError("row length must match the number of column labels")
    if any(not isfinite(value) for value in row_values):
        raise ValueError("row values must all be finite")

    model = framework.composite
    state = framework.state
    state_names = model.getStateVariableNames()
    expected_labels = tuple(
        state_names.get(index) for index in range(state_names.getSize())
    )
    if len(labels) != len(expected_labels) or set(labels) != set(expected_labels):
        raise ValueError(
            "column_labels must match the composite model's continuous "
            "state-variable names"
        )

    values_by_name = dict(zip(labels, row_values))
    values = opensim.Vector(len(expected_labels), 0.0)
    for index, label in enumerate(expected_labels):
        values.set(index, values_by_name[label])
    model.setStateVariableValues(state, values)
    state.setTime(time_value)
    model.realizePosition(state)
    model.realizeVelocity(state)
    return state
