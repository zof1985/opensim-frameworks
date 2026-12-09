"""The ANSUR-based anthropometric :class:`User`, backed by an OpenSim model.

Construction, scaling orchestration, geometry/visualization IO and the
anatomical-body setup (torso/neck/skull split, hand articulation) live here.
Each other concern is a private mixin composed into :class:`User`:
explicit measurement setters (:mod:`.measurement_generated`), posture
setter/getter pairs for the bundled model's native coordinates
(:mod:`.posture_generated`) and for the custom neck/skull joints
(:mod:`.neck_posture`), per-joint properties
(joint objects and ``*_center`` tuples, :mod:`.joint_centers_generated`) and aggregated landmark/marker properties
(:mod:`.landmarks`), anthropometric scaling internals (:mod:`.scaling`),
derived body-segment measurements (:mod:`.segment_measurements`), finger
coordinates and hand intersection checks (:mod:`.fingers`), and the grasp of
a handle (:mod:`.grasp`).
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ...bodies.shapes import MESHES_DIR
from ..model import Model
from ...utils.opensim import (
    extend_coordinate_range,
    get_referenced_meshes,
    import_opensim,
    read_vtp_vertices,
    register_geometry_search_path,
)
from .data import AnthropometricReference, DEFAULT_DATASET, resolve_reference
from .finger_posture_generated import _FingerPostureMixin
from .fingers import _FingerMixin
from .grasp import _GraspMixin
from .hand import MOVING_HAND_SEGMENTS, add_articulated_hands
from .joint_center_table import JOINT_CENTER_NAMES as _JOINT_CENTER_NAMES
from .joint_centers_generated import _JointCenterMixin
from .landmarks import _LandmarkMixin
from .mapping import segment_scale_factors
from .measurement_generated import _MeasurementMixin
from .neck_posture import _NeckPostureMixin
from .pose import _PoseMixin
from .posture_generated import _PostureMixin
from .posture_table import POSTURE_COORDINATE_NAMES
from .scapulothoracic import _ScapulothoracicMixin
from .scapular_protraction import _ScapularProtractionMixin
from .scaling import _AnthropometricScalingMixin, _validate_mass_kg, limb_muscle_volume_cm3
from .girdle_meshes import attach_girdle_meshes, update_girdle_meshes
from .shoulder import CLAVICLE_TO_BIACROMIAL_RATIO, add_shoulder_girdle
from .segment_measurements import _SegmentMeasurementMixin

__all__ = ["User"]

opensim = import_opensim()

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_MODEL_PATH = _ASSETS_DIR / "rajagopalaiulrich2023.osim"
DEFAULT_MESHES_DIR = _ASSETS_DIR / "meshes"


def _remove_segment_mass(body: Any, mass: float, center: np.ndarray) -> None:
    """Split a rigid segment's mass while preserving its first moment.

    Parameters
    ----------
    body : opensim.Body
        Body whose mass and centre of mass are updated in place.
    mass : float
        Mass in kilograms to remove from the body.
    center : numpy.ndarray, shape (3,)
        Centre of mass of the removed mass in metres, in the body frame.

    Raises
    ------
    ValueError
        If removing ``mass`` would leave the original body with no positive
        mass.
    """
    original_mass = body.getMass()
    remaining_mass = original_mass - mass
    if remaining_mass <= 0:
        raise ValueError(f"cannot split {mass:g} kg from body {body.getName()!r}")
    original_center = np.array([body.getMassCenter().get(i) for i in range(3)])
    remaining_center = (
        original_mass * original_center - mass * center
    ) / remaining_mass
    body.scaleMass(remaining_mass / original_mass)
    body.setMassCenter(opensim.Vec3(*remaining_center))


def _named_model_objects(component_set: Any) -> dict[str, Any]:
    """Return a name-to-object mapping for an OpenSim component set.

    The returned dictionary is new, but each value is the object retrieved
    directly from the set, not a copied component.
    """
    objects = {}
    for index in range(component_set.getSize()):
        component = component_set.get(index)
        objects[component.getName()] = component
    return objects


class User(
    Model,
    _MeasurementMixin,
    _PostureMixin,
    _JointCenterMixin,
    _NeckPostureMixin,
    _AnthropometricScalingMixin,
    _LandmarkMixin,
    _SegmentMeasurementMixin,
    _FingerMixin,
    _FingerPostureMixin,
    _GraspMixin,
    _ScapulothoracicMixin,
    _ScapularProtractionMixin,
    _PoseMixin,
):
    """An ANSUR-based anthropometric user backed by an OpenSim model.

    Built from the Rajagopal-Lai-Uhlrich full-body OpenSim model
    (``rajagopalaiulrich2023.osim``, bundled under ``assets/``), scaled
    per-body to the requested anthropometry using ANSUR II reference data
    (see the README's "Anthropometric scaling" section), then calibrated
    so the model's total mass matches a real anthropometric mass reference
    (``mass_kg``, if given, otherwise the resolved ANSUR ``weight_kg`` --
    see :attr:`mass_kg`) rather than whatever the geometric scaling alone
    produces volumetrically; unlike every other anthropometric parameter
    here, total mass can also be recalibrated after construction, via
    :meth:`set_mass_kg`. The maximum isometric force of the muscles is scaled
    with the volume of the limb over the optimal fibre length
    (``F0 ~ V / L0``, ``V = 47 mass height + 1285`` cm3, see ``scaling.limb_muscle_volume_cm3``).
    Body posture angles are exposed through
    ``set_<joint>_<motion>``/``<joint>_<motion>`` setter/getter pairs.
    Each joint is exposed as ``<joint>`` (for example ``left_elbow``), which
    returns the live OpenSim joint downcast to its concrete class, and as
    ``<joint>_center`` (``left_elbow_center``), which returns the joint centre
    as an ``(x, y, z)`` tuple in metres in the ground frame.
    Finger coordinates are accessed with :meth:`finger_coordinate`,
    :meth:`set_finger_angle`, and :meth:`finger_angle`. They are initially
    locked at the corrected reference pose, which is not an anatomical zero.
    Finger joint geometry and inertial properties are approximations, and
    the model does not include finger muscles or skin-contact geometry.
    Anthropometric dimensions have explicit measurement setters and
    properties. Bilateral setters (for example ``set_left_arm_length`` and
    ``set_right_arm_length``) scale only their corresponding side; ANSUR's
    shared measurements provide equal initial values until one side is
    overridden. Each hand body is connected to its radius by a universal
    wrist joint with independent flexion/extension and radial/ulnar-deviation
    coordinates. ``RPALM`` and ``LPALM`` are hand-attached markers at the
    anthropometric palm centres, repositioned after body scaling.
    After scaling, the model is translated vertically so the lowest vertices
    of both foot meshes touch the ground plane (``y = 0``). This is a
    geometry-based approximation and does not model soft-tissue contact.

    Parameters
    ----------
    gender : str | Literal['M', 'F']
        Sex code used to select the ANSUR II reference population. Must be
        exactly ``"M"`` or ``"F"`` (case-sensitive, no other values
        accepted).
    height_cm : float or None, optional
        Requested stature, in centimetres. If provided, every anthropometric
        measurement (stature included) is resolved directly from this
        height via a per-measurement PCHIP regression against the ANSUR
        subjects of the requested ``gender``, and takes precedence over
        ``percentile`` (which is still computed afterwards, purely for
        information -- see :attr:`percentile`). A height outside the ANSUR
        range observed for that gender is not rejected: it is extrapolated
        (PCHIP with linear tails) and raises a :class:`UserWarning`, with
        extrapolation reliability dropping the further the requested height
        is from the observed range.
    percentile : float, optional
        Common ANSUR percentile applied to every numeric measurement when
        ``height_cm`` is not provided. Defaults to ``50.0``. Must lie in the
        inclusive interval ``[0.1, 99.9]``; this applies ``numpy.percentile``
        independently per measurement (no single reference subject is
        selected, and no interpolation is performed across different
        measurements).
    mass_kg : float or None, optional
        Requested total body mass, in kilograms. If provided, it is used
        as an *independent* scaling input, exactly like ``height_cm``: once
        every body has been scaled geometrically (see the README's
        "Anthropometric scaling" section), every body's mass *and* inertia
        tensor are uniformly rescaled (a single scalar factor, via
        ``opensim.Body.scaleMass``) so the whole model's total mass
        (``self.getTotalMass(self.state)``) matches ``mass_kg`` exactly --
        independent of whatever the height-driven geometric scaling alone
        would have produced volumetrically. The maximum isometric force of
        the muscles follows the size of the user (``F0 ~ V / L0`` with
        ``V = 47 * mass_kg * height_m + 1285`` cm3 per limb, see
        :func:`~opensim_frameworks.models.user.scaling.limb_muscle_volume_cm3`
        and the README), relative to the subject of the generic model. If not provided (the default),
        the same rescaling is still applied, but targeting the ANSUR
        ``weight_kg`` resolved for this user's height/percentile (see
        :attr:`anthropometry`) -- i.e. mass is always resolved "like the
        other measurements" (from height when given, via
        :func:`~opensim_frameworks.models.user.data.resolve_reference`),
        never left as a pure side effect of geometric scaling. See
        :attr:`mass_kg` to read back the resolved value either way.
    dataset : str or pathlib.Path, optional
        Path to the ANSUR II reference CSV to resolve measurements from.
        Defaults to the dataset bundled with this package.
    Raises
    ------
    ValueError
        If ``gender`` is not ``"M"``/``"F"``, if ``height_cm`` is given but is
        not a positive finite number, if ``percentile`` is not finite or
        falls outside ``[0.1, 99.9]``, if ``mass_kg`` is not a positive finite
        number, or if both feet cannot be grounded by vertical translation.
    """

    def __init__(
        self,
        gender: str | Literal["M", "F"],
        height_cm: float | None = None,
        percentile: float = 50.0,
        mass_kg: float | None = None,
        *,
        dataset: str | Path = DEFAULT_DATASET,
    ):
        """Resolve anthropometry, scale the base model, and calibrate its mass.

        The resolved reference determines segment scaling relative to the
        50th-percentile baseline for the same gender. The model's total mass
        is then calibrated to ``mass_kg`` or, when omitted, to the resolved
        ANSUR ``weight_kg``. The scaled foot meshes are placed on ground by
        translating the pelvis vertically without changing joint angles.

        Parameters
        ----------
        gender : {"M", "F"}
            ANSUR population used to resolve anthropometric measurements.
        height_cm : float or None, optional
            Requested stature in centimetres. When omitted, ``percentile``
            selects the reference.
        percentile : float, optional
            ANSUR percentile used when resolving the reference. Defaults to
            50.
        mass_kg : float or None, optional
            Target total model mass in kilograms. Defaults to the resolved
            ANSUR body mass.
        dataset : str or pathlib.Path, optional
            Path to an alternative ANSUR II reference CSV.

        Raises
        ------
        ValueError
            If the supplied gender, stature, percentile, or mass is invalid,
            or if both feet cannot be grounded by vertical translation.
        UserWarning
            If the requested stature lies outside the ANSUR range.
        """
        if mass_kg is not None:
            _validate_mass_kg(mass_kg)
        self._requested_gender = gender
        self._requested_height_cm = height_cm
        self._requested_percentile = percentile
        self._dataset = Path(dataset).expanduser().resolve()
        self._reference = resolve_reference(
            gender, height_cm, percentile, self._dataset
        )
        self.opensim = opensim
        self._geometry_dirs: list[Path] = []
        self._side_measurements: dict[str, float] = {}
        self._visualizer = None
        # Meshes are resolved while the native model file is loaded.
        register_geometry_search_path(opensim, DEFAULT_MESHES_DIR)
        opensim.Model.__init__(self, str(DEFAULT_MODEL_PATH))
        self._unlock_coordinates()
        self._baseline = resolve_reference(
            self.gender, percentile=50.0, dataset=self._dataset
        )
        self._add_anatomical_bodies()
        # Insert clavicle and scapula between torso and humerus.
        # Its length is a fraction of the biacromial breadth (estimate).
        add_shoulder_girdle(
            self,
            opensim,
            _remove_segment_mass,
            CLAVICLE_TO_BIACROMIAL_RATIO
            * self._baseline.values["biacromialbreadth"]
            / 1000.0,
        )
        # The bones of the girdle are drawn on the bodies that move them.
        attach_girdle_meshes(self, opensim)
        # Split the hand meshes into articulated bodies before initialization.
        add_articulated_hands(self, opensim, DEFAULT_MESHES_DIR)
        self.finalizeConnections()
        self.state = self.initSystem()
        self.add_geometry_directory(DEFAULT_MESHES_DIR)
        factors = segment_scale_factors(self._reference, self._baseline)
        generic_mass_kg = self.getTotalMass(self.state)  # mass of the subject of the generic model
        generic_height_m = 1.70  # height of the subject of the generic model (Rajagopal et al. 2016)
        generic_fibre_lengths = {
            self.getMuscles().get(i).getName(): self.getMuscles().get(i).getOptimalFiberLength()
            for i in range(self.getMuscles().getSize())
        }
        self.scale_bodies(self._expand_bilateral_bodies(factors))
        # Geometric scaling alone only moves mass as a volumetric side
        # effect (OpenSim's own preserveMassDist=True, driven purely by the
        # height-derived per-body scale factors above) -- not calibrated
        # against any real mass reference. This always (re)calibrates the
        # model's total mass against either the explicit mass_kg or, if not
        # given, the ANSUR weight_kg resolved for this user, exactly as
        # every other anthropometric measurement is already resolved "from
        # height when given, else from percentile".
        target_mass_kg = (
            mass_kg if mass_kg is not None else self._reference.values["weight_kg"]
        )
        # The strength of the muscles follows the volume of the limb over the optimal fibre length (see
        # ``_scale_muscle_strength``): the generic model has the forces of its own subject.
        muscles = self.getMuscles()
        self._scale_muscle_strength(
            limb_muscle_volume_cm3(target_mass_kg, self.height_cm / 100.0)
            / limb_muscle_volume_cm3(generic_mass_kg, generic_height_m),
            {
                muscles.get(i).getName(): muscles.get(i).getOptimalFiberLength()
                / generic_fibre_lengths[muscles.get(i).getName()]
                for i in range(muscles.getSize())
            },
        )
        self._rescale_total_mass(target_mass_kg)
        self._mass_kg = target_mass_kg
        self._place_feet_on_ground()

    @property
    def markers(self) -> dict[str, Any]:
        """Return this user's markers keyed by name.

        The dictionary is a snapshot of the marker set, but its values are
        the live OpenSim marker objects. Mutating a marker through this
        property therefore changes the marker on this model.
        """
        return _named_model_objects(self.getMarkerSet())

    @property
    def joints(self) -> dict[str, Any]:
        """Return this user's joints keyed by name.

        The dictionary is a snapshot of the joint set, but its values are
        the live OpenSim joint objects. Mutating a joint through this
        property therefore changes the joint on this model.
        """
        return _named_model_objects(self.getJointSet())

    @property
    def bodies(self) -> dict[str, Any]:
        """Return this user's bodies keyed by name.

        The dictionary is a snapshot of the body set, but its values are
        the live OpenSim body objects. Mutating a body through this
        property therefore changes the body on this model.
        """
        return _named_model_objects(self.getBodySet())

    def get_config(self) -> dict[str, Any]:
        """Return the Python-side anthropometric configuration.

        Returns
        -------
        dict[str, Any]
            Resolved references, side-specific overrides, and calibrated mass.
            Model geometry and state are serialized separately.
        """
        return {
            "reference": {
                "gender": self._reference.gender,
                "percentile": float(self._reference.percentile),
                "values": {
                    name: float(value) for name, value in self._reference.values.items()
                },
            },
            "baseline": {
                "gender": self._baseline.gender,
                "percentile": float(self._baseline.percentile),
                "values": {
                    name: float(value) for name, value in self._baseline.values.items()
                },
            },
            "side_measurements": {
                name: float(value) for name, value in self._side_measurements.items()
            },
            "mass_kg": float(self._mass_kg),
            "requested_gender": self._requested_gender,
            "requested_height_cm": self._requested_height_cm,
            "requested_percentile": float(self._requested_percentile),
            "dataset": str(self._dataset),
        }

    def set_config(self, config: Mapping[str, Any]) -> None:
        """Restore the Python-side anthropometric configuration.

        Parameters
        ----------
        config : collections.abc.Mapping
            Configuration returned by :meth:`get_config`.

        Raises
        ------
        TypeError
            If the configuration or its reference records have invalid types.
        ValueError
            If required fields are missing or contain non-finite values.
        """
        required = {"reference", "baseline", "side_measurements", "mass_kg"}
        optional = {
            "requested_gender",
            "requested_height_cm",
            "requested_percentile",
            "dataset",
        }
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping")
        if not required <= set(config) or set(config) - required - optional:
            raise ValueError("user config must contain the complete user schema")

        references: dict[str, AnthropometricReference] = {}
        for key in ("reference", "baseline"):
            record = config[key]
            if not isinstance(record, Mapping) or set(record) != {
                "gender",
                "percentile",
                "values",
            }:
                raise ValueError(f"{key} must contain gender, percentile, and values")
            values = record["values"]
            if not isinstance(values, Mapping):
                raise TypeError(f"{key}.values must be a mapping")
            normalized_values = {
                str(name): float(value) for name, value in values.items()
            }
            if any(not math.isfinite(value) for value in normalized_values.values()):
                raise ValueError(f"{key}.values must contain only finite numbers")
            percentile = float(record["percentile"])
            if not math.isfinite(percentile):
                raise ValueError(f"{key}.percentile must be finite")
            gender = record["gender"]
            if gender not in {"M", "F"}:
                raise ValueError(f"{key}.gender must be 'M' or 'F'")
            references[key] = AnthropometricReference(
                gender, percentile, normalized_values
            )

        side_measurements = config["side_measurements"]
        if not isinstance(side_measurements, Mapping):
            raise TypeError("side_measurements must be a mapping")
        normalized_side_measurements = {
            str(name): float(value) for name, value in side_measurements.items()
        }
        if any(
            not math.isfinite(value) for value in normalized_side_measurements.values()
        ):
            raise ValueError("side_measurements must contain only finite numbers")
        mass_kg = float(config["mass_kg"])
        _validate_mass_kg(mass_kg)

        self._reference = references["reference"]
        self._baseline = references["baseline"]
        self._side_measurements = normalized_side_measurements
        self._mass_kg = mass_kg
        self._requested_gender = config.get("requested_gender", self._reference.gender)
        if self._requested_gender not in {"M", "F"}:
            raise ValueError("requested_gender must be 'M' or 'F'")
        self._requested_height_cm = config.get("requested_height_cm")
        if self._requested_height_cm is not None:
            self._requested_height_cm = float(self._requested_height_cm)
            if (
                not math.isfinite(self._requested_height_cm)
                or self._requested_height_cm <= 0.0
            ):
                raise ValueError("requested_height_cm must be positive and finite")
        self._requested_percentile = float(
            config.get("requested_percentile", self._reference.percentile)
        )
        if not math.isfinite(self._requested_percentile):
            raise ValueError("requested_percentile must be finite")
        dataset = config.get("dataset", DEFAULT_DATASET)
        if not isinstance(dataset, (str, Path)):
            raise TypeError("dataset must be a string or pathlib.Path")
        self._dataset = Path(dataset).expanduser().resolve()
        self.opensim = opensim
        self._visualizer = None
        asset_directory = getattr(self, "_osf_assets_directory", None)
        self._geometry_dirs = (
            [
                Path(asset_directory).resolve(),
                (Path(asset_directory).resolve() / "Geometry"),
            ]
            if asset_directory is not None
            else []
        )

    def _place_feet_on_ground(self) -> None:
        """Translate the scaled model so both foot meshes touch ground."""
        self.realizePosition(self.state)
        foot_heights = []
        for side in ("r", "l"):
            mesh_heights = []
            for body_name in (f"calcn_{side}", f"toes_{side}"):
                body = self.getBodySet().get(body_name)
                for index in range(body.getPropertyByName("attached_geometry").size()):
                    mesh = opensim.Mesh.safeDownCast(body.get_attached_geometry(index))
                    if mesh is None:
                        continue
                    mesh_path = DEFAULT_MESHES_DIR / mesh.get_mesh_file()
                    vertices = read_vtp_vertices(mesh_path)
                    scale = np.array(
                        [mesh.get_scale_factors().get(axis) for axis in range(3)]
                    )
                    transform = mesh.getFrame().getTransformInGround(self.state)
                    vertical = np.array(
                        [transform.R().get(1, axis) for axis in range(3)]
                    )
                    heights = (vertices * scale) @ vertical + transform.p().get(1)
                    mesh_heights.append(float(np.min(heights)))
            if not mesh_heights:
                raise ValueError(f"No foot mesh is attached on side {side!r}")
            foot_heights.append(min(mesh_heights))

        if not all(math.isfinite(height) for height in foot_heights):
            raise ValueError("Foot mesh heights must be finite")
        if not math.isclose(foot_heights[0], foot_heights[1], abs_tol=1e-8):
            raise ValueError(
                "The scaled feet cannot both touch ground by vertical translation: "
                f"right height {foot_heights[0]:.9g} m, "
                f"left height {foot_heights[1]:.9g} m"
            )

        coordinate = self.getCoordinateSet().get("pelvis_ty")
        target = coordinate.getValue(self.state) - min(foot_heights)
        if not coordinate.getRangeMin() <= target <= coordinate.getRangeMax():
            raise ValueError(
                f"Grounding the feet requires pelvis_ty={target:.9g} m outside "
                f"[{coordinate.getRangeMin():.9g}, {coordinate.getRangeMax():.9g}] m"
            )
        coordinate.setDefaultValue(target)
        coordinate.setValue(self.state, target, False)
        self.realizePosition(self.state)

    def _add_anatomical_bodies(self) -> None:
        """Create articulated head segments and anatomical eye/palm markers.

        The skull and neck are separated from the torso, their mesh geometry
        is reassigned, and cervical joints are added. Eye markers are attached
        to the skull. Palm-centre markers are attached to the existing
        articulated hand bodies; their final local offsets are updated after
        anthropometric scaling.
        """
        torso = self.getBodySet().get("torso")
        head_meshes = []
        spine_mesh = None
        for index in range(torso.getPropertyByName("attached_geometry").size()):
            mesh = opensim.Mesh.safeDownCast(torso.get_attached_geometry(index))
            if mesh is None:
                continue
            if mesh.get_mesh_file() in {"hat_skull.vtp", "hat_jaw.vtp"}:
                mesh.upd_Appearance().set_visible(False)
                head_meshes.append(mesh)
            elif mesh.get_mesh_file() == "hat_spine.vtp":
                mesh.set_mesh_file("hat_spine_torso.vtp")
                spine_mesh = mesh

        neck_center = np.array([0.0, 0.445, 0.0])
        neck_mass = 1000.0 * math.pi * 0.045**2 * 0.09
        neck_radial_inertia = neck_mass * (3 * 0.045**2 + 0.09**2) / 12
        neck_axial_inertia = 0.5 * neck_mass * 0.045**2
        if spine_mesh is None:
            raise RuntimeError("The bundled model does not contain hat_spine.vtp")
        neck = opensim.Body(
            "neck",
            neck_mass,
            opensim.Vec3(*neck_center),
            opensim.Inertia(
                neck_radial_inertia,
                neck_axial_inertia,
                neck_radial_inertia,
            ),
        )
        neck_mesh = opensim.Mesh("hat_neck.vtp")
        neck_mesh.setName("neck_spine")
        neck_mesh.set_scale_factors(spine_mesh.get_scale_factors())
        neck_mesh.setColor(spine_mesh.getColor())

        skull_mass = 4.5
        skull_center = np.array([0.0, 0.57, 0.0])
        skull_inertia = opensim.Inertia(0.0103, 0.0104, 0.0124)
        skull = opensim.Body(
            "skull",
            skull_mass,
            opensim.Vec3(*skull_center),
            skull_inertia,
        )

        _remove_segment_mass(
            torso,
            skull_mass + neck_mass,
            (skull_mass * skull_center + neck_mass * neck_center)
            / (skull_mass + neck_mass),
        )
        self.addBody(neck)
        self.addBody(skull)
        neck.attachGeometry(neck_mesh)
        # Map the universal joint's X/Y axes to anatomical flexion/lateral flexion.
        neck_joint_orientation = opensim.Vec3(
            -math.pi / 2,
            0.0,
            -math.pi / 2,
        )
        base_neck_joint = opensim.UniversalJoint(
            "torso_neck",
            torso,
            opensim.Vec3(0.0, 0.445, 0.0),
            neck_joint_orientation,
            neck,
            opensim.Vec3(0.0, 0.445, 0.0),
            neck_joint_orientation,
        )
        base_neck_coordinates = (
            ("neck_base_flexion", -0.7, 0.85),
            ("neck_base_lateral_flexion", -0.5, 0.5),
        )
        for index, (name, low, high) in enumerate(base_neck_coordinates):
            coordinate = base_neck_joint.getCoordinate(index)
            coordinate.setName(name)
            coordinate.setRangeMin(low)
            coordinate.setRangeMax(high)
            coordinate.set_clamped(True)
            coordinate.set_locked(False)
        self.addJoint(base_neck_joint)
        head_joint = opensim.BallJoint(
            "neck_skull",
            neck,
            opensim.Vec3(0.0, 0.49, 0.0),
            opensim.Vec3(0),
            skull,
            opensim.Vec3(0.0, 0.49, 0.0),
            opensim.Vec3(0),
        )
        neck_coordinates = (
            ("neck_lateral_flexion", -0.5, 0.5),
            ("neck_rotation", -1.22, 1.22),
            ("neck_flexion", -0.7, 0.85),
        )
        for index, (name, low, high) in enumerate(neck_coordinates):
            coordinate = head_joint.getCoordinate(index)
            coordinate.setName(name)
            coordinate.setRangeMin(low)
            coordinate.setRangeMax(high)
            coordinate.set_clamped(True)
            coordinate.set_locked(False)
        self.addJoint(head_joint)

        for mesh in head_meshes:
            head_mesh = opensim.Mesh(mesh.get_mesh_file())
            head_mesh.setName(f"skull_{mesh.getName()}")
            head_mesh.set_scale_factors(mesh.get_scale_factors())
            head_mesh.setColor(mesh.getColor())
            skull.attachGeometry(head_mesh)

        for marker_name, location in (
            ("REYE", (0.075, 0.56, 0.03)),
            ("LEYE", (0.075, 0.56, -0.03)),
        ):
            self.addMarker(opensim.Marker(marker_name, skull, opensim.Vec3(*location)))

        baseline_palm_length = self._baseline.values["palmlength"] * 1e-3
        for side, marker_name in (("r", "RPALM"), ("l", "LPALM")):
            hand = self.getBodySet().get(f"hand_{side}")
            self.addMarker(
                opensim.Marker(
                    marker_name,
                    hand,
                    opensim.Vec3(0.0, -baseline_palm_length / 2, 0.0),
                )
            )

    def _unlock_coordinates(self) -> None:
        """Unlock the coordinates that the bundled model locks by default."""
        coordinates = self.getCoordinateSet()
        for index in range(coordinates.getSize()):
            coordinates.get(index).set_locked(False)

    def update_state(self) -> None:
        """Realize the model through position, velocity, and dynamics stages.

        The method first realizes position and velocity, equilibrates muscles
        when the model contains any, and then realizes dynamics.
        """
        self.realizePosition(self.state)
        self.realizeVelocity(self.state)
        if self.getMuscles().getSize():
            self.equilibrateMuscles(self.state)
        self.realizeDynamics(self.state)

    def _sync_coordinate_defaults(self) -> None:
        coordinates = self.getCoordinateSet()
        for index in range(coordinates.getSize()):
            coordinate = coordinates.get(index)
            coordinate.setDefaultValue(coordinate.getValue(self.state))
            coordinate.setDefaultSpeedValue(coordinate.getSpeedValue(self.state))

        constraints = self.getConstraintSet()
        for index in range(constraints.getSize()):
            coupler = self.opensim.CoordinateCouplerConstraint.safeDownCast(
                constraints.get(index)
            )
            if coupler is None:
                continue
            independent_names = coupler.getIndependentCoordinateNames()
            independent_values = self.opensim.Vector(independent_names.getSize(), 0.0)
            for coordinate_index in range(independent_names.getSize()):
                independent = coordinates.get(independent_names.get(coordinate_index))
                independent_values.set(coordinate_index, independent.getDefaultValue())
            dependent = coordinates.get(coupler.getDependentCoordinateName())
            dependent.setDefaultValue(
                coupler.getFunction().calcValue(independent_values)
            )

    def reinitialize(self) -> None:
        """Rebuild the OpenSim system while preserving current coordinates.

        Current coordinate values are copied to their defaults, dependent
        coordinate defaults are recalculated from their coupler functions,
        model connections are finalized, and a fresh system state is created.
        """
        self._sync_coordinate_defaults()
        self.finalizeConnections()
        self.state = self.initSystem()

    def scale_bodies(self, factors: dict[str, tuple[float, float, float]]) -> None:
        """Apply OpenSim's native body scaling and preserve the current state.

        A factor for a hand body is also applied to its finger bodies unless
        a factor for a finger body is supplied explicitly. After scaling,
        each palm marker is repositioned at half the resolved palm length
        from the wrist along the hand's local negative y axis.

        Parameters
        ----------
        factors : dict[str, tuple[float, float, float]]
            Body names mapped to positive, unitless ``(x, y, z)`` scale
            factors. Names not present in this model are ignored.

        Raises
        ------
        ValueError
            If a scale factor for an existing body is not positive and finite.
        """
        # Propagate each hand scale to its fingers unless explicitly overridden.
        factors = dict(factors)
        for side in ("r", "l"):
            hand_name = f"hand_{side}"
            if hand_name in factors:
                for segment in MOVING_HAND_SEGMENTS:
                    factors.setdefault(f"{segment}_{side}", factors[hand_name])

        body_set = self.getBodySet()
        scale_set = self.opensim.ScaleSet()
        for body_name, axes in factors.items():
            if not body_set.contains(body_name):
                continue
            if len(axes) != 3 or any(
                not math.isfinite(value) or value <= 0 for value in axes
            ):
                raise ValueError(f"Invalid scale factor for body {body_name!r}: {axes}")
            scale = self.opensim.Scale()
            scale.setSegmentName(body_name)
            scale.setScaleFactors(self.opensim.Vec3(*axes))
            scale.setApply(True)
            scale_set.adoptAndAppend(scale)
        self.scale(self.state, scale_set, True)
        # the meshes of clavicles and scapulae follow the new scale
        update_girdle_meshes(self, self.opensim)
        for side in ("left", "right"):
            marker = self.getMarkerSet().get("LPALM" if side == "left" else "RPALM")
            marker.set_location(
                self.opensim.Vec3(
                    0.0,
                    -float(getattr(self, f"{side}_palm_length")) / 2,
                    0.0,
                )
            )
        self._sync_coordinate_defaults()
        self.state = self.initSystem()

    @property
    def visualizer(self) -> Any | None:
        """Return the active VTK visualizer, if one is displaying this user.

        Returns
        -------
        VTKVisualizer or None
            Active visualizer, or ``None`` when the user is not shown.
        """
        return self._visualizer

    def show(
        self,
        motion: Any = None,
        *,
        loop: bool = False,
        fps: float = 30.0,
    ) -> Any:
        """Open the interactive viewer for this user.

        Parameters
        ----------
        motion : str, pathlib.Path, opensim.TimeSeriesTable, or None, default=None
            Optional motion table or path to a ``.mot``/``.sto`` file.
        loop : bool, default=False
            Whether playback repeats after the final sample.
        fps : float, default=30.0
            Playback refresh and animation-export frame rate.

        Returns
        -------
        PlayerWindow
            Handle used to inspect playback state or close the viewer.
        """
        from ...viewer import FrameworkViewer

        return FrameworkViewer(self, sampling_frequency_hz=fps).show(motion, loop=loop)

    def to_osim(
        self,
        file: str | Path,
        *,
        with_meshes: bool = True,
        mesh_dir: str = "Geometry",
        overwrite: bool = True,
    ) -> Path:
        """Export the scaled model in its current posture to an OpenSim file.

        OpenSim stores coordinate defaults in the model, but live coordinate
        values in its ``State``. This method synchronizes the current values
        before serialization, so the exported model opens in the current
        posture. When requested, referenced meshes are copied beside the
        model and their exported paths are made relative to ``mesh_dir``.

        Parameters
        ----------
        file : str or pathlib.Path
            Destination ``.osim`` file.
        with_meshes : bool, default=True
            Copy referenced mesh files beside the model.
        mesh_dir : str, default="Geometry"
            Relative folder name for copied mesh files.
        overwrite : bool, default=True
            Whether an existing destination file may be replaced.

        Returns
        -------
        pathlib.Path
            The destination path.

        Raises
        ------
        FileExistsError
            If the destination exists and ``overwrite`` is false.
        ValueError
            If ``mesh_dir`` is not a safe relative path or mesh filenames
            collide in the destination folder.
        FileNotFoundError
            If any referenced mesh cannot be located.
        RuntimeError
            If OpenSim cannot serialize the model.
        """
        destination = Path(file).expanduser()
        if destination.exists() and not overwrite:
            raise FileExistsError(destination)
        mesh_subdirectory = Path(mesh_dir)
        if with_meshes and (
            not mesh_dir
            or mesh_subdirectory.is_absolute()
            or ".." in mesh_subdirectory.parts
        ):
            raise ValueError("mesh_dir must be a safe relative directory path")

        self._sync_coordinate_defaults()
        mesh_files = get_referenced_meshes(self) if with_meshes else []
        if with_meshes:
            self._export_mesh_files(destination.parent / mesh_subdirectory, mesh_files)

        try:
            if with_meshes:
                for mesh, filename in mesh_files:
                    mesh.set_mesh_file(str(mesh_subdirectory / Path(filename).name))
            self.printToXML(str(destination))
        finally:
            for mesh, filename in mesh_files:
                mesh.set_mesh_file(filename)
        return destination

    def _export_mesh_files(
        self, destination_dir: Path, mesh_files: list[tuple[Any, str]]
    ) -> None:
        sources: dict[str, Path] = {}
        missing: list[str] = []
        search_directories = (
            *self._geometry_dirs,
            DEFAULT_MODEL_PATH.parent,
            MESHES_DIR,
        )
        for _, filename in mesh_files:
            source = next(
                (
                    directory / filename
                    for directory in search_directories
                    if (directory / filename).is_file()
                ),
                None,
            )
            if source is None:
                missing.append(filename)
                continue
            destination_name = Path(filename).name
            existing = sources.get(destination_name)
            if existing is not None and existing.resolve() != source.resolve():
                raise ValueError(
                    f"Mesh filename collision for {destination_name!r}: "
                    f"{existing} and {source}"
                )
            sources[destination_name] = source
        if missing:
            raise FileNotFoundError(
                "Could not locate referenced mesh file(s): "
                + ", ".join(sorted(missing))
            )
        if not sources:
            return
        destination_dir.mkdir(parents=True, exist_ok=True)
        for filename, source in sources.items():
            destination = destination_dir / filename
            if source.resolve() != destination.resolve():
                shutil.copy2(source, destination)

    def set_body_tilt(
        self,
        degrees: float,
        range_min: float | None = None,
        range_max: float | None = None,
    ) -> None:
        """Set the whole-body tilt through the pelvis root joint.

        Sets the absolute ``pelvis_tilt`` coordinate about the z axis, in
        degrees. Positive values tilt the trunk backward; negative values
        tilt it forward. The pelvis origin stays fixed and joint posture is
        unchanged. Call :meth:`update_state` before using derived quantities.

        Parameters
        ----------
        degrees : float
            Finite angle in degrees: positive tilts backward, negative
            forward.

        range_min, range_max : float or None, optional
            Exact coordinate limits in degrees. Supplied limits replace
            the current corresponding bounds; omitted limits remain
            unchanged. The requested angle must lie within the resulting
            range.

        Raises
        ------
        ValueError
            If ``degrees`` is not finite.
        """
        self._set_coordinate_degrees("pelvis_tilt", degrees, range_min, range_max)

    @property
    def body_tilt(self) -> float:
        """Return the raw pelvis tilt coordinate in degrees.

        Positive values tilt the trunk backward; negative values tilt it
        forward.
        """
        return self._coordinate_degrees("pelvis_tilt")

    def set_body_roll(
        self,
        degrees: float,
        range_min: float | None = None,
        range_max: float | None = None,
    ) -> None:
        """Set the whole-body roll through the pelvis root joint.

        Sets the absolute ``pelvis_list`` coordinate about the x axis, in
        degrees. Positive values roll the trunk toward the user's right;
        negative values roll it left. The pelvis origin stays fixed and joint
        posture is unchanged. Call :meth:`update_state` before using derived
        quantities.

        Parameters
        ----------
        degrees : float
            Finite angle in degrees: positive rolls right, negative left.

        range_min, range_max : float or None, optional
            Exact coordinate limits in degrees. Supplied limits replace
            the current corresponding bounds; omitted limits remain
            unchanged. The requested angle must lie within the resulting
            range.

        Raises
        ------
        ValueError
            If ``degrees`` is not finite.
        """
        self._set_coordinate_degrees("pelvis_list", degrees, range_min, range_max)

    @property
    def body_roll(self) -> float:
        """Return the raw pelvis list coordinate in degrees.

        Positive values roll the trunk right; negative values roll it left.
        """
        return self._coordinate_degrees("pelvis_list")

    def set_body_yaw(
        self,
        degrees: float,
        range_min: float | None = None,
        range_max: float | None = None,
    ) -> None:
        """Set the whole-body yaw through the pelvis root joint.

        Sets the absolute ``pelvis_rotation`` coordinate about the y axis, in
        degrees. Positive values turn the body toward the user's left;
        negative values turn it right. The pelvis origin stays fixed and joint
        posture is unchanged. Call :meth:`update_state` before using derived
        quantities.

        Parameters
        ----------
        degrees : float
            Finite angle in degrees: positive turns left, negative right.

        range_min, range_max : float or None, optional
            Exact coordinate limits in degrees. Supplied limits replace
            the current corresponding bounds; omitted limits remain
            unchanged. The requested angle must lie within the resulting
            range.

        Raises
        ------
        ValueError
            If ``degrees`` is not finite.
        """
        self._set_coordinate_degrees("pelvis_rotation", degrees, range_min, range_max)

    @property
    def body_yaw(self) -> float:
        """Return the raw pelvis rotation coordinate in degrees.

        Positive values turn the body left; negative values turn it right.
        """
        return self._coordinate_degrees("pelvis_rotation")

    def set_trunk_rotation(
        self,
        degrees: float,
        range_min: float | None = None,
        range_max: float | None = None,
    ) -> None:
        """Set axial trunk rotation relative to the pelvis, in degrees.

        This is an alias for the lumbar rotation coordinate. It rotates the
        trunk without changing the pelvis pose. Positive values turn right;
        negative values turn left. Call :meth:`update_state` before using
        derived quantities.

        Parameters
        ----------
        degrees : float
            Rotation angle in degrees, positive right and negative left.
        range_min, range_max : float or None, optional
            Exact coordinate limits in degrees. Supplied limits replace the
            current corresponding bounds; omitted limits remain unchanged.

        Raises
        ------
        ValueError
            If the angle or either limit is non-finite, or if the angle is
            outside the resulting range.
        """
        self._set_coordinate_degrees("lumbar_rotation", degrees, range_min, range_max)

    @property
    def trunk_rotation(self) -> float:
        """Return trunk rotation relative to the pelvis, in degrees.

        Positive values turn right; negative values turn left.
        """
        return self._coordinate_degrees("lumbar_rotation")

    def _set_coordinate_degrees(
        self,
        name: str,
        degrees: float,
        range_min: float | None = None,
        range_max: float | None = None,
    ) -> None:
        if not math.isfinite(degrees):
            raise ValueError("coordinate angle must be finite")
        coordinate = self.getCoordinateSet().get(name)
        current_min = math.degrees(coordinate.getRangeMin())
        current_max = math.degrees(coordinate.getRangeMax())
        target_min = current_min if range_min is None else range_min
        target_max = current_max if range_max is None else range_max
        if not math.isfinite(target_min) or not math.isfinite(target_max):
            raise ValueError("coordinate range limits must be finite")
        if target_min > target_max:
            raise ValueError("coordinate range_min must not exceed range_max")
        if (range_min is not None or range_max is not None) and not (
            target_min <= degrees <= target_max
        ):
            raise ValueError("coordinate angle must be within the requested range")
        if range_min is not None or range_max is not None:
            if target_min > current_max:
                coordinate.setRangeMax(math.radians(target_max))
                coordinate.setRangeMin(math.radians(target_min))
            elif target_max < current_min:
                coordinate.setRangeMin(math.radians(target_min))
                coordinate.setRangeMax(math.radians(target_max))
            else:
                coordinate.setRangeMin(math.radians(target_min))
                coordinate.setRangeMax(math.radians(target_max))
        coordinate.setValue(self.state, math.radians(degrees), False)

    def extend_coordinate_range(
        self, name: str, minimum: float | None = None, maximum: float | None = None
    ) -> bool:
        """Widen the range of a coordinate of the user, in degrees if rotational.

        Thin adapter of :func:`opensim_frameworks.extend_coordinate_range`
        (degrees for rotations, metres for translations); call
        :meth:`reinitialize` afterwards so that the defaults and the state
        follow.

        Parameters
        ----------
        name : str
            Name of the coordinate (for instance ``"pro_sup_r"``).
        minimum, maximum : float or None, optional
            Values that the range must contain.

        Returns
        -------
        bool
            True if the range was widened.

        Raises
        ------
        ValueError
            If a value is not finite.
        """
        return extend_coordinate_range(self, name, minimum, maximum, units="degrees")

    def _coordinate_degrees(self, name: str) -> float:
        value = self.getCoordinateSet().get(name).getValue(self.state)
        return math.degrees(value)

    def _coordinate_range_degrees(self, name: str) -> tuple[float, float]:
        coordinate = self.getCoordinateSet().get(name)
        return (
            math.degrees(coordinate.getRangeMin()),
            math.degrees(coordinate.getRangeMax()),
        )

    def _expand_bilateral_bodies(self, factors: dict[str, tuple[float, float, float]]):
        expanded: dict[str, tuple[float, float, float]] = {}
        body_set = self.getBodySet()
        for body, values in factors.items():
            for candidate in (body, f"{body}_r", f"{body}_l"):
                if body_set.contains(candidate):
                    expanded[candidate] = values
        return expanded

    @property
    def mesh_path(self) -> Path:
        """Return the path to the bundled OpenSim model file.

        Returns
        -------
        pathlib.Path
            Path to ``rajagopalaiulrich2023.osim`` in the package's assets.
        """
        return DEFAULT_MESHES_DIR

    @property
    def meshes(self) -> list[Path]:
        """List of all mesh files in the mesh directory."""
        mesh_path = self.mesh_path
        if mesh_path is None:
            return []
        return sorted(mesh_path.glob("*.vtp"))


def _degree_range_property(coordinate_name: str, property_name: str) -> property:
    def get_range(self: User) -> tuple[float, float]:
        return self._coordinate_range_degrees(coordinate_name)

    get_range.__name__ = property_name
    get_range.__doc__ = f"""Return the coordinate limits for {property_name.removesuffix('_range')}, in degrees.

        Returns
        -------
        tuple of float
            Current ``(minimum, maximum)`` coordinate limits.
        """
    return property(get_range)


def _finger_degree_range_property(
    side: str, finger: str, joint: str, motion: str, property_name: str
) -> property:
    def get_range(self: User) -> tuple[float, float]:
        coordinate = self.finger_coordinate(side, finger, joint, motion)
        return self._coordinate_range_degrees(coordinate.getName())

    get_range.__name__ = property_name
    get_range.__doc__ = (
        f"""Return the limits for {property_name.removesuffix('_range')}, in degrees.

        Returns
        -------
        tuple of float
            Current ``(minimum, maximum)`` coordinate limits relative to the
            corrected reference pose.
        """
    )
    return property(get_range)


_COORDINATE_RANGE_ALIASES = {
    "body_tilt": "pelvis_tilt",
    "body_roll": "pelvis_list",
    "body_yaw": "pelvis_rotation",
    "trunk_rotation": "lumbar_rotation",
    "neck_flexion": "neck_flexion",
    "neck_lateral_flexion": "neck_lateral_flexion",
    "neck_rotation": "neck_rotation",
    "neck_base_flexion": "neck_base_flexion",
    "neck_base_lateral_flexion": "neck_base_lateral_flexion",
    "left_shoulder_protraction": "sc_protraction_l",
    "right_shoulder_protraction": "sc_protraction_r",
    "left_shoulder_elevation": "sc_elevation_l",
    "right_shoulder_elevation": "sc_elevation_r",
}
for _property_name, _coordinate_name in (
    POSTURE_COORDINATE_NAMES | _COORDINATE_RANGE_ALIASES
).items():
    setattr(
        User,
        f"{_property_name}_range",
        _degree_range_property(_coordinate_name, f"{_property_name}_range"),
    )

for _property_name, _descriptor in vars(_FingerPostureMixin).items():
    if not isinstance(_descriptor, property):
        continue
    _parts = _property_name.split("_")
    if len(_parts) < 4 or _parts[0] not in {"left", "right"}:
        continue
    _side, _joint, _motion = _parts[0], _parts[-2], _parts[-1]
    _finger = "_".join(_parts[1:-2])
    setattr(
        User,
        f"{_property_name}_range",
        _finger_degree_range_property(
            _side,
            _finger,
            _joint,
            _motion,
            f"{_property_name}_range",
        ),
    )
