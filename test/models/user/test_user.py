import math

import numpy as np
import pytest

from opensim_frameworks import User

# Tests use the resolved dataset directly to exercise ANSUR interpolation.
from opensim_frameworks.models.user.data import (
    DEFAULT_DATASET,
    load_ansur,
    resolve_reference,
)
from opensim_frameworks.models.user.joint_center_table import JOINT_CENTER_ENTRIES
from opensim_frameworks.models.user.hand import MOVING_HAND_SEGMENTS
from opensim_frameworks.models.user.finger_posture_generated import (
    _FingerPostureMixin,
)
from opensim_frameworks.models.user.user import (
    DEFAULT_MESHES_DIR,
    _JOINT_CENTER_NAMES,
)
from opensim_frameworks.models.user.landmarks import _FOOT_MARKER_NAMES
from opensim_frameworks.utils.opensim import read_vtp_vertices
from opensim_frameworks.models.user.posture_table import (
    POSTURE_COORDINATE_NAMES as _POSTURE_COORDINATE_NAMES,
)

try:
    import opensim
except ImportError:
    opensim = None

requires_opensim = pytest.mark.skipif(
    opensim is None, reason="OpenSim bindings are not installed"
)

DATASET = DEFAULT_DATASET

POSTURE_SETTERS = [
    ("set_left_hip_flexionextension", "hip_flexion_l"),
    ("set_right_hip_flexionextension", "hip_flexion_r"),
    ("set_left_hip_adduction", "hip_adduction_l"),
    ("set_right_hip_adduction", "hip_adduction_r"),
    ("set_left_hip_rotation", "hip_rotation_l"),
    ("set_right_hip_rotation", "hip_rotation_r"),
    ("set_left_knee_flexionextension", "knee_angle_l"),
    ("set_right_knee_flexionextension", "knee_angle_r"),
    ("set_left_ankle_flexiondorsiflexion", "ankle_angle_l"),
    ("set_right_ankle_flexiondorsiflexion", "ankle_angle_r"),
    ("set_left_subtalar_inversion", "subtalar_angle_l"),
    ("set_right_subtalar_inversion", "subtalar_angle_r"),
    ("set_left_mtp_flexion", "mtp_angle_l"),
    ("set_right_mtp_flexion", "mtp_angle_r"),
    ("set_left_shoulder_flexion", "arm_flex_l"),
    ("set_right_shoulder_flexion", "arm_flex_r"),
    ("set_left_shoulder_adduction", "arm_add_l"),
    ("set_right_shoulder_adduction", "arm_add_r"),
    ("set_left_shoulder_rotation", "arm_rot_l"),
    ("set_right_shoulder_rotation", "arm_rot_r"),
    ("set_left_elbow_flexion", "elbow_flex_l"),
    ("set_right_elbow_flexion", "elbow_flex_r"),
    ("set_left_wrist_flexion", "wrist_flex_l"),
    ("set_right_wrist_flexion", "wrist_flex_r"),
    ("set_left_wrist_deviation", "wrist_dev_l"),
    ("set_right_wrist_deviation", "wrist_dev_r"),
    ("set_left_forearm_pronation", "pro_sup_l"),
    ("set_right_forearm_pronation", "pro_sup_r"),
    ("set_lumbar_extension", "lumbar_extension"),
    ("set_lumbar_bending", "lumbar_bending"),
    ("set_lumbar_rotation", "lumbar_rotation"),
]

# (property name, ANSUR column) -- every measurement read straight from
# anthropometry.values, with a simple unit conversion (mm -> m).
ANSUR_DIRECT_PROPERTIES = [
    ("left_foot_length", "footlength"),
    ("right_foot_length", "footlength"),
    ("left_palm_length", "palmlength"),
    ("right_palm_length", "palmlength"),
    ("biacromial_breadth", "biacromialbreadth"),
    ("left_arm_circumference", "bicepscircumferenceflexed"),
    ("right_arm_circumference", "bicepscircumferenceflexed"),
    ("left_forearm_circumference", "forearmcircumferenceflexed"),
    ("right_forearm_circumference", "forearmcircumferenceflexed"),
    ("neck_circumference", "neckcircumference"),
    ("chest_circumference", "chestcircumference"),
    ("chest_depth", "chestdepth"),
    ("chest_width", "chestbreadth"),
    ("waist_circumference", "waistcircumference"),
    ("waist_depth", "waistdepth"),
    ("waist_width", "waistbreadth"),
    ("hip_circumference", "buttockcircumference"),
    ("hip_depth", "buttockdepth"),
    ("hip_width", "hipbreadth"),
    ("left_thigh_circumference", "thighcircumference"),
    ("right_thigh_circumference", "thighcircumference"),
    ("left_calf_circumference", "calfcircumference"),
    ("right_calf_circumference", "calfcircumference"),
]

# (property name, ANSUR circumference column) -- thigh/calf depth and width
# have no ANSUR breadth to fit an ellipse against, so both are derived as a
# circular-section diameter (circumference / pi) from the same column.
CIRCULAR_SECTION_PROPERTIES = [
    ("left_thigh_depth", "thighcircumference"),
    ("right_thigh_depth", "thighcircumference"),
    ("left_thigh_width", "thighcircumference"),
    ("right_thigh_width", "thighcircumference"),
    ("left_calf_depth", "calfcircumference"),
    ("right_calf_depth", "calfcircumference"),
    ("left_calf_width", "calfcircumference"),
    ("right_calf_width", "calfcircumference"),
]


def make_user(**kwargs):
    return User(dataset=DATASET, **kwargs)


def foot_mesh_minimum_height(user, side):
    user.realizePosition(user.state)
    heights = []
    for body_name in (f"calcn_{side}", f"toes_{side}"):
        body = user.getBodySet().get(body_name)
        for index in range(body.getPropertyByName("attached_geometry").size()):
            mesh = opensim.Mesh.safeDownCast(body.get_attached_geometry(index))
            if mesh is None:
                continue
            vertices = read_vtp_vertices(DEFAULT_MESHES_DIR / mesh.get_mesh_file())
            scale = np.array([mesh.get_scale_factors().get(i) for i in range(3)])
            frame = mesh.getFrame()
            for vertex in vertices:
                position = frame.findStationLocationInGround(
                    user.state, opensim.Vec3(*map(float, vertex * scale))
                )
                heights.append(position.get(1))
    return min(heights)


@requires_opensim
@pytest.mark.filterwarnings("ignore:height=.*outside ANSUR range:UserWarning")
@pytest.mark.parametrize("gender", ["M", "F"])
@pytest.mark.parametrize("height", [150, 175, 205])
def test_scaled_user_starts_with_both_feet_on_ground(gender, height):
    user = make_user(gender=gender, height_cm=height)

    for side in ("r", "l"):
        assert foot_mesh_minimum_height(user, side) == pytest.approx(0.0, abs=1e-8)
    assert all(position[1] >= 0.0 for position in user.foot_markers.values())

    pelvis_ty = user.getCoordinateSet().get("pelvis_ty")
    assert pelvis_ty.getDefaultValue() == pytest.approx(pelvis_ty.getValue(user.state))
    user.reinitialize()
    for side in ("r", "l"):
        assert foot_mesh_minimum_height(user, side) == pytest.approx(0.0, abs=1e-8)


@requires_opensim
def test_grounding_only_translates_the_pelvis_vertically(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(User, "_place_feet_on_ground", lambda self: None)
        baseline = make_user(gender="M", height_cm=150)
    grounded = make_user(gender="M", height_cm=150)

    baseline_coordinates = baseline.getCoordinateSet()
    grounded_coordinates = grounded.getCoordinateSet()
    for index in range(baseline_coordinates.getSize()):
        coordinate = baseline_coordinates.get(index)
        if coordinate.getName() == "pelvis_ty":
            continue
        assert grounded_coordinates.get(coordinate.getName()).getValue(
            grounded.state
        ) == pytest.approx(coordinate.getValue(baseline.state))
    assert grounded.mass_kg == pytest.approx(baseline.mass_kg)
    assert grounded.getCoordinateSet().get("pelvis_ty").getValue(
        grounded.state
    ) != pytest.approx(baseline_coordinates.get("pelvis_ty").getValue(baseline.state))


@requires_opensim
def test_grounded_pose_is_preserved_in_a_new_opensim_system():
    user = make_user(gender="M", height_cm=150)
    expected = user.foot_markers

    copied_model = opensim.Model(user)
    copied_model.finalizeConnections()
    copied_state = copied_model.initSystem()
    copied_model.realizePosition(copied_state)
    for name, marker_name in _FOOT_MARKER_NAMES.items():
        position = copied_model.getMarkerSet().get(marker_name).getLocationInGround(
            copied_state
        )
        assert tuple(position.get(i) for i in range(3)) == pytest.approx(expected[name])


@requires_opensim
@pytest.mark.filterwarnings("ignore:height=.*outside ANSUR range:UserWarning")
def test_feet_reference_and_ground_feet_restore_the_reference_pose():
    user = make_user(gender="M", height_cm=175)
    reference = user.feet_reference()

    assert set(reference) == {"r", "l"}
    for side in ("r", "l"):
        assert reference[side]["height"] == pytest.approx(
            foot_mesh_minimum_height(user, side), abs=1e-8
        )
        for name in ("height", "pitch", "roll"):
            assert math.isfinite(reference[side][name])

        user.getCoordinateSet().get(f"hip_flexion_{side}").setValue(
            user.state, math.radians(5.0), False
        )
        user.getCoordinateSet().get(f"knee_angle_{side}").setValue(
            user.state, math.radians(10.0), False
        )

    report = user.ground_feet(reference)

    for side in ("r", "l"):
        assert report[side]["height_error_m"] == pytest.approx(0.0, abs=1e-6)
        assert report[side]["pitch_error"] == pytest.approx(0.0, abs=1e-6)
        assert report[side]["roll_error"] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# ANSUR data layer (no OpenSim binding required)
# ---------------------------------------------------------------------------


def test_loader_repairs_implicit_subject_id_and_gender():
    frame = load_ansur(DATASET)

    assert frame.columns[0] == "subject_id"
    assert len(frame) == 6068
    assert set(frame["Gender"]) == {"M", "F"}
    assert frame["stature_m"].dtype.kind == "f"


def test_default_percentile_is_used_for_gender_only():
    reference = resolve_reference("M", dataset=DATASET)

    assert reference.gender == "M"
    assert reference.percentile == 50.0
    assert reference.height_cm == pytest.approx(175.5, abs=0.1)


def test_explicit_percentile_applies_to_height_and_measurements():
    reference = resolve_reference("F", percentile=75.0, dataset=DATASET)
    female = load_ansur(DATASET).query("Gender == 'F'")

    assert reference.percentile == 75.0
    assert reference.height_m == pytest.approx(
        np.percentile(female["stature_m"], 75.0, method="linear")
    )
    assert reference.values["footlength"] == pytest.approx(
        np.percentile(female["footlength"], 75.0, method="linear")
    )


def test_height_resolves_a_common_target_percentile():
    reference = resolve_reference("M", height=175.0, dataset=DATASET)
    male = load_ansur(DATASET).query("Gender == 'M'")
    expected_percentile = (
        np.searchsorted(np.sort(male["stature_m"].to_numpy()), 1.75, side="right")
        * 100
        / len(male)
    )

    assert reference.percentile == pytest.approx(
        min(99.9, max(0.1, expected_percentile))
    )
    assert reference.height_cm == pytest.approx(175.0)


@pytest.mark.parametrize("gender", ["X", "male", ""])
def test_gender_is_validated(gender):
    with pytest.raises(ValueError, match="gender"):
        resolve_reference(gender, dataset=DATASET)


def test_height_outside_dataset_range_warns_and_extrapolates():
    male = load_ansur(DATASET).query("Gender == 'M'")
    assert 205.0 > male["stature_m"].max() * 100

    with pytest.warns(UserWarning, match="outside ANSUR range"):
        reference = resolve_reference("M", height=205.0, dataset=DATASET)

    baseline = resolve_reference("M", percentile=99.0, dataset=DATASET)

    assert reference.height_cm == pytest.approx(205.0)
    assert reference.percentile > 99.0
    # Measurements correlated with stature should extrapolate above the
    # tallest in-range percentile, not collapse to a percentile lookup.
    assert reference.values["acromialheight"] > baseline.values["acromialheight"]


# ---------------------------------------------------------------------------
# Constructing a User (requires the OpenSim bindings)
# ---------------------------------------------------------------------------


@requires_opensim
def test_default_percentile_is_used_when_only_gender_is_given():
    male = make_user(gender="M")
    female = make_user(gender="F")

    assert male.gender == "M"
    assert male.percentile == 50.0
    assert female.gender == "F"
    assert female.percentile == 50.0


@requires_opensim
def test_explicit_percentile_is_honored():
    user = make_user(gender="M", percentile=75.0)

    assert user.percentile == 75.0


@requires_opensim
def test_explicit_height_resolves_its_empirical_percentile():
    user = make_user(gender="M", height_cm=175.0)
    reference = resolve_reference("M", height=175.0, dataset=DATASET)

    assert user.percentile == pytest.approx(reference.percentile)
    assert user.height_cm == pytest.approx(reference.height_cm)


@requires_opensim
def test_anthropometry_property_matches_the_resolved_reference():
    user = make_user(gender="F", percentile=75.0)

    assert user.anthropometry.gender == "F"
    assert user.anthropometry.percentile == 75.0
    assert user.anthropometry.height_cm == pytest.approx(user.height_cm)


def test_user_has_no_generic_from_osim_constructor():
    assert not hasattr(User, "from_osim")


def test_user_does_not_accept_a_generic_model_path():
    with pytest.raises(TypeError, match="model_path"):
        User("M", model_path="not-used.osim")


@requires_opensim
def test_gender_only_accepts_m_or_f():
    with pytest.raises(ValueError, match="gender"):
        make_user(gender="X")


@requires_opensim
def test_instances_are_backed_by_independent_opensim_frameworks():
    user_50 = make_user(gender="M", percentile=50)
    user_75 = make_user(gender="M", percentile=75)

    assert user_50 is not user_75


# ---------------------------------------------------------------------------
# Total body mass (mass_kg)
# ---------------------------------------------------------------------------


@requires_opensim
def test_default_mass_matches_the_resolved_ansur_weight_kg():
    user = make_user(gender="M", height_cm=180.0)
    reference = resolve_reference("M", height=180.0, dataset=DATASET)

    assert user.mass_kg == pytest.approx(reference.values["weight_kg"])
    assert user.getTotalMass(user.state) == pytest.approx(user.mass_kg)


@requires_opensim
def test_explicit_mass_kg_overrides_the_ansur_default():
    default_user = make_user(gender="M", height_cm=180.0)
    heavy_user = make_user(gender="M", height_cm=180.0, mass_kg=120.0)

    # The requested mass must actually differ from what height alone would
    # have produced, otherwise this test would not exercise the override.
    assert default_user.mass_kg != pytest.approx(120.0)
    assert heavy_user.mass_kg == pytest.approx(120.0)
    assert heavy_user.getTotalMass(heavy_user.state) == pytest.approx(120.0)


@requires_opensim
def test_mass_kg_does_not_affect_geometric_scaling():
    # mass_kg must only rescale mass/inertia (opensim.Body.scaleMass), never
    # the geometric, height-driven per-body scale factors.
    default_user = make_user(gender="M", height_cm=180.0)
    heavy_user = make_user(gender="M", height_cm=180.0, mass_kg=200.0)
    light_user = make_user(gender="M", height_cm=180.0, mass_kg=50.0)

    assert heavy_user.right_thigh_length == pytest.approx(
        default_user.right_thigh_length
    )
    assert light_user.right_thigh_length == pytest.approx(
        default_user.right_thigh_length
    )
    assert heavy_user.left_hip_center == pytest.approx(default_user.left_hip_center)
    assert light_user.left_hip_center == pytest.approx(default_user.left_hip_center)


@requires_opensim
def test_mass_kg_rescales_every_body_mass_by_the_same_factor():
    default_user = make_user(gender="M", height_cm=180.0)
    heavy_user = make_user(gender="M", height_cm=180.0, mass_kg=200.0)
    expected_factor = 200.0 / default_user.mass_kg

    bodies = default_user.getBodySet()
    for index in range(bodies.getSize()):
        name = bodies.get(index).getName()
        ratio = (
            heavy_user.getBodySet().get(name).getMass()
            / default_user.getBodySet().get(name).getMass()
        )
        assert ratio == pytest.approx(expected_factor)


@pytest.mark.parametrize("mass_kg", [0.0, -10.0, float("inf"), float("nan")])
@requires_opensim
def test_mass_kg_rejects_non_positive_or_non_finite_values(mass_kg):
    with pytest.raises(ValueError, match="mass_kg"):
        make_user(gender="M", mass_kg=mass_kg)


@requires_opensim
def test_set_mass_kg_recalibrates_an_already_built_user():
    user = make_user(gender="M", height_cm=180.0)

    user.set_mass_kg(130.0)

    assert user.mass_kg == pytest.approx(130.0)
    assert user.getTotalMass(user.state) == pytest.approx(130.0)


@requires_opensim
def test_set_mass_kg_is_idempotent_and_works_from_either_starting_point():
    default_user = make_user(gender="M", height_cm=180.0)
    explicit_user = make_user(gender="M", height_cm=180.0, mass_kg=200.0)

    default_user.set_mass_kg(75.0)
    explicit_user.set_mass_kg(75.0)

    assert default_user.mass_kg == pytest.approx(75.0)
    assert explicit_user.mass_kg == pytest.approx(75.0)
    assert default_user.getTotalMass(default_user.state) == pytest.approx(75.0)
    assert explicit_user.getTotalMass(explicit_user.state) == pytest.approx(75.0)


@requires_opensim
def test_set_mass_kg_preserves_posture():
    user = make_user(gender="M", height_cm=180.0)
    user.set_left_knee_flexionextension(33.0)
    user.update_state()

    user.set_mass_kg(80.0)

    assert user.left_knee_flexionextension == pytest.approx(33.0)
    assert user.mass_kg == pytest.approx(80.0)


@pytest.mark.parametrize("mass_kg", [0.0, -10.0, float("inf"), float("nan")])
@requires_opensim
def test_set_mass_kg_rejects_non_positive_or_non_finite_values(mass_kg):
    user = make_user(gender="M", height_cm=180.0)

    with pytest.raises(ValueError, match="mass_kg"):
        user.set_mass_kg(mass_kg)


# ---------------------------------------------------------------------------
# Anthropometric scaling of the bundled OpenSim model
# ---------------------------------------------------------------------------


@requires_opensim
def test_model_components_include_articulated_shoulders_and_hands():
    user = make_user(gender="M", percentile=75.0)

    assert user.getBodySet().getSize() == 28 + 2 * len(MOVING_HAND_SEGMENTS)
    assert user.getJointSet().getSize() == 28 + 2 * len(MOVING_HAND_SEGMENTS)
    assert user.getMuscles().getSize() == 80
    assert user.getMarkerSet().getSize() == 70
    assert user.getCoordinateSet().getSize() == 54 + 2 * 20


@requires_opensim
def test_user_has_articulated_skull_eye_palm_markers_and_wrist_joints():
    user = make_user(gender="M", height_cm=178.0)
    bodies = user.getBodySet()
    joints = user.getJointSet()
    markers = user.getMarkerSet()
    coordinates = user.getCoordinateSet()

    assert bodies.contains("neck")
    assert bodies.contains("skull")
    assert not bodies.contains("palm_r")
    assert not bodies.contains("palm_l")
    assert joints.contains("torso_neck")
    assert joints.contains("neck_skull")
    assert joints.get("torso_neck").getConcreteClassName() == "UniversalJoint"
    for name in (
        "neck_base_flexion",
        "neck_base_lateral_flexion",
        "neck_flexion",
        "neck_lateral_flexion",
        "neck_rotation",
    ):
        assert coordinates.contains(name)
    neck_meshes = [
        opensim.Mesh.safeDownCast(
            bodies.get("neck").get_attached_geometry(i)
        ).get_mesh_file()
        for i in range(bodies.get("neck").getPropertyByName("attached_geometry").size())
    ]
    assert neck_meshes == ["hat_neck.vtp"]
    torso_meshes = [
        opensim.Mesh.safeDownCast(
            bodies.get("torso").get_attached_geometry(i)
        ).get_mesh_file()
        for i in range(
            bodies.get("torso").getPropertyByName("attached_geometry").size()
        )
        if opensim.Mesh.safeDownCast(bodies.get("torso").get_attached_geometry(i))
        is not None
    ]
    assert "hat_spine_torso.vtp" in torso_meshes
    assert {
        opensim.Mesh.safeDownCast(
            bodies.get("skull").get_attached_geometry(i)
        ).get_mesh_file()
        for i in range(
            bodies.get("skull").getPropertyByName("attached_geometry").size()
        )
    } == {"hat_skull.vtp", "hat_jaw.vtp"}

    for marker_name, parent in (
        ("REYE", "skull"),
        ("LEYE", "skull"),
        ("RPALM", "hand_r"),
        ("LPALM", "hand_l"),
    ):
        assert markers.get(marker_name).getParentFrameName() == f"/bodyset/{parent}"
    for marker_name, palm_length in (
        ("RPALM", user.right_palm_length),
        ("LPALM", user.left_palm_length),
    ):
        assert markers.get(marker_name).get_location().get(1) == pytest.approx(
            -palm_length / 2
        )
    for side in ("r", "l"):
        wrist_joint = joints.get(f"radius_hand_{side}")
        assert wrist_joint.getConcreteClassName() == "UniversalJoint"
        for motion in ("wrist_flex", "wrist_dev"):
            coordinate = coordinates.get(f"{motion}_{side}")
            assert coordinate.getRangeMin() < 0 < coordinate.getRangeMax()
    assert user.eye_markers["right"][2] > user.eye_markers["left"][2]
    assert user.palm_markers["right"] != user.palm_markers["left"]

    before = user.eye_markers["right"]
    user.set_neck_flexion(15.0)
    assert user.neck_flexion == pytest.approx(15.0)
    assert user.eye_markers["right"] != pytest.approx(before)

    before = user.eye_markers["right"]
    user.set_neck_base_flexion(10.0)
    assert user.neck_base_flexion == pytest.approx(10.0)
    assert user.eye_markers["right"] != pytest.approx(before)

    before = user.eye_markers["right"]
    user.set_neck_base_lateral_flexion(-8.0)
    assert user.neck_base_lateral_flexion == pytest.approx(-8.0)
    assert user.eye_markers["right"] != pytest.approx(before)


@requires_opensim
def test_scaling_moves_markers_away_from_the_unscaled_baseline():
    baseline_user = make_user(gender="M", percentile=50.0)
    scaled_user = make_user(gender="M", percentile=95.0)

    baseline_marker = baseline_user.getMarkerSet().get("RTOE")
    scaled_marker = scaled_user.getMarkerSet().get("RTOE")
    baseline = baseline_marker.getLocationInGround(baseline_user.state)
    scaled = scaled_marker.getLocationInGround(scaled_user.state)

    assert tuple(scaled.get(index) for index in range(3)) != pytest.approx(
        tuple(baseline.get(index) for index in range(3))
    )


@requires_opensim
def test_originally_locked_coordinates_are_unlocked_for_full_configurability():
    user = make_user(gender="F")

    coordinates = user.getCoordinateSet()
    assert coordinates.get("subtalar_angle_l").get_locked() is False
    assert coordinates.get("mtp_angle_r").get_locked() is False
    assert coordinates.get("wrist_flex_r").get_locked() is False


# ---------------------------------------------------------------------------
# Posture setters (exhaustive: every left/right/lumbar coordinate alias)
# ---------------------------------------------------------------------------


@requires_opensim
@pytest.mark.parametrize("setter_name, coordinate_name", POSTURE_SETTERS)
def test_every_posture_setter_writes_its_target_coordinate(
    setter_name, coordinate_name
):
    user = make_user(gender="F")

    getattr(user, setter_name)(12.0)

    coordinate = user.getCoordinateSet().get(coordinate_name)
    assert np.rad2deg(coordinate.getValue(user.state)) == pytest.approx(12.0)


@requires_opensim
def test_all_posture_setters_accept_exact_degree_ranges():
    user = make_user(gender="F")

    for setter_name, coordinate_name in POSTURE_SETTERS:
        getattr(user, setter_name)(12.0, range_min=-10.0, range_max=35.0)
        coordinate = user.getCoordinateSet().get(coordinate_name)
        assert coordinate.getRangeMin() == pytest.approx(np.deg2rad(-10.0))
        assert coordinate.getRangeMax() == pytest.approx(np.deg2rad(35.0))
        assert coordinate.getValue(user.state) == pytest.approx(np.deg2rad(12.0))


@requires_opensim
def test_posture_range_updates_are_validated_without_changing_the_coordinate():
    user = make_user(gender="M")
    coordinate = user.getCoordinateSet().get("hip_flexion_l")
    before = (
        coordinate.getValue(user.state),
        coordinate.getRangeMin(),
        coordinate.getRangeMax(),
    )

    with pytest.raises(ValueError, match="within the requested range"):
        user.set_left_hip_flexionextension(12.0, range_min=-5.0, range_max=10.0)
    with pytest.raises(ValueError, match="range_min must not exceed range_max"):
        user.set_left_hip_flexionextension(12.0, range_min=10.0, range_max=-5.0)

    assert coordinate.getValue(user.state) == pytest.approx(before[0])
    assert coordinate.getRangeMin() == pytest.approx(before[1])
    assert coordinate.getRangeMax() == pytest.approx(before[2])

    user.set_left_hip_flexionextension(12.0, range_min=-5.0)
    assert coordinate.getRangeMin() == pytest.approx(np.deg2rad(-5.0))
    assert coordinate.getRangeMax() == pytest.approx(before[2])


@requires_opensim
def test_posture_setters_do_not_cross_talk_between_sides():
    user = make_user(gender="M")

    user.set_left_knee_flexionextension(10.0)
    user.set_right_hip_flexionextension(25.0)

    coordinates = user.getCoordinateSet()
    assert np.rad2deg(
        coordinates.get("knee_angle_l").getValue(user.state)
    ) == pytest.approx(10.0)
    assert np.rad2deg(
        coordinates.get("knee_angle_r").getValue(user.state)
    ) == pytest.approx(0.0)
    assert np.rad2deg(
        coordinates.get("hip_flexion_r").getValue(user.state)
    ) == pytest.approx(25.0)
    assert np.rad2deg(
        coordinates.get("hip_flexion_l").getValue(user.state)
    ) == pytest.approx(0.0)


@requires_opensim
@pytest.mark.parametrize(
    "name, coordinate_name, axis",
    [
        ("tilt", "pelvis_tilt", 2),
        ("roll", "pelvis_list", 0),
        ("yaw", "pelvis_rotation", 1),
    ],
)
def test_body_rotation_moves_the_model_about_the_pelvis(name, coordinate_name, axis):
    user = make_user(gender="M")
    user.set_left_hip_flexionextension(30.0)
    user.realizePosition(user.state)
    pelvis = user.getBodySet().get("pelvis")
    bodies = [user.getBodySet().get(body) for body in ("torso", "femur_l", "calcn_r")]

    def position(body):
        point = body.getPositionInGround(user.state)
        return np.array([point.get(i) for i in range(3)])

    origin = position(pelvis)
    before = [position(body) - origin for body in bodies]
    angle = 40.0
    getattr(user, f"set_body_{name}")(angle)
    user.realizePosition(user.state)

    rotation = np.eye(3)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    rotation[i, i] = rotation[j, j] = math.cos(math.radians(angle))
    rotation[i, j] = -math.sin(math.radians(angle))
    rotation[j, i] = math.sin(math.radians(angle))
    assert position(pelvis) == pytest.approx(origin)
    for body, vector in zip(bodies, before):
        assert position(body) - origin == pytest.approx(rotation @ vector, abs=1e-8)
    assert getattr(user, f"body_{name}") == pytest.approx(angle)
    assert user.getCoordinateSet().get(coordinate_name).getValue(user.state) == pytest.approx(
        math.radians(angle)
    )
    assert user.left_hip_flexionextension == pytest.approx(30.0)


@requires_opensim
def test_body_rotations_are_absolute_independent_and_reject_nonfinite_values():
    user = make_user(gender="F")
    user.set_body_tilt(15.0)
    user.set_body_roll(-20.0)
    user.set_body_yaw(180.0)
    user.set_body_tilt(10.0)

    assert (user.body_tilt, user.body_roll, user.body_yaw) == pytest.approx(
        (10.0, -20.0, 180.0)
    )
    for name in ("tilt", "roll", "yaw"):
        for value in (float("nan"), float("inf"), -float("inf")):
            with pytest.raises(ValueError, match="finite"):
                getattr(user, f"set_body_{name}")(value)
    assert (user.body_tilt, user.body_roll, user.body_yaw) == pytest.approx(
        (10.0, -20.0, 180.0)
    )


@requires_opensim
def test_trunk_rotation_alias_changes_lumbar_rotation_without_moving_pelvis():
    user = make_user(gender="M")
    coordinates = user.getCoordinateSet()
    pelvis_values = tuple(
        coordinates.get(name).getValue(user.state)
        for name in ("pelvis_tx", "pelvis_ty", "pelvis_tz", "pelvis_tilt", "pelvis_list", "pelvis_rotation")
    )

    user.set_trunk_rotation(25.0, range_min=-45.0, range_max=45.0)

    assert user.trunk_rotation == pytest.approx(25.0)
    assert user.lumbar_rotation == pytest.approx(25.0)
    assert coordinates.get("lumbar_rotation").getRangeMin() == pytest.approx(
        np.deg2rad(-45.0)
    )
    assert coordinates.get("lumbar_rotation").getRangeMax() == pytest.approx(
        np.deg2rad(45.0)
    )
    assert tuple(
        coordinates.get(name).getValue(user.state)
        for name in ("pelvis_tx", "pelvis_ty", "pelvis_tz", "pelvis_tilt", "pelvis_list", "pelvis_rotation")
    ) == pytest.approx(pelvis_values)


def test_posture_properties_mirror_every_posture_setter():
    expected = {
        setter_name[len("set_") :]: coordinate_name
        for setter_name, coordinate_name in POSTURE_SETTERS
    }

    assert _POSTURE_COORDINATE_NAMES == expected


@requires_opensim
@pytest.mark.parametrize(
    "property_name, coordinate_name", list(_POSTURE_COORDINATE_NAMES.items())
)
def test_posture_angle_property_reads_back_the_coordinate(
    property_name, coordinate_name
):
    user = make_user(gender="F")

    user.getCoordinateSet().get(coordinate_name).setValue(
        user.state, np.deg2rad(12.0), False
    )

    assert getattr(user, property_name) == pytest.approx(12.0)


# ---------------------------------------------------------------------------
# Joint centres and derived measurements
# ---------------------------------------------------------------------------


@requires_opensim
def test_coordinate_range_properties_cover_exposed_posture_getters():
    user = make_user(gender="F")
    coordinates = user.getCoordinateSet()

    aliases = {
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
    coordinate_properties = {
        **_POSTURE_COORDINATE_NAMES,
        **aliases,
    }
    for property_name, coordinate_name in coordinate_properties.items():
        range_name = f"{property_name}_range"
        assert isinstance(getattr(type(user), range_name), property)
        coordinate = coordinates.get(coordinate_name)
        assert getattr(user, range_name) == pytest.approx(
            (
                math.degrees(coordinate.getRangeMin()),
                math.degrees(coordinate.getRangeMax()),
            )
        )

    for property_name, descriptor in vars(_FingerPostureMixin).items():
        if not isinstance(descriptor, property):
            continue
        parts = property_name.split("_")
        if len(parts) < 4 or parts[0] not in {"left", "right"}:
            continue
        side, joint, motion = parts[0], parts[-2], parts[-1]
        finger = "_".join(parts[1:-2])
        coordinate = user.finger_coordinate(side, finger, joint, motion)
        range_name = f"{property_name}_range"
        assert isinstance(getattr(type(user), range_name), property)
        assert getattr(user, range_name) == pytest.approx(
            (
                math.degrees(coordinate.getRangeMin()),
                math.degrees(coordinate.getRangeMax()),
            )
        )


@requires_opensim
@pytest.mark.parametrize("property_name, joint_name", list(_JOINT_CENTER_NAMES.items()))
def test_joint_center_property_matches_the_opensim_joint_position(
    property_name, joint_name
):
    user = make_user(gender="M")

    frame = user.getJointSet().get(joint_name).getChildFrame()
    expected = frame.getPositionInGround(user.state)

    assert getattr(user, f"{property_name}_center") == pytest.approx(
        (expected.get(0), expected.get(1), expected.get(2))
    )
    assert user.joint_center(joint_name) == pytest.approx(
        (expected.get(0), expected.get(1), expected.get(2))
    )


@requires_opensim
@pytest.mark.parametrize("entry", JOINT_CENTER_ENTRIES, ids=lambda e: e.attr_name)
def test_joint_property_returns_the_live_concrete_opensim_joint(entry):
    user = make_user(gender="M")

    joint = getattr(user, entry.attr_name)

    assert isinstance(joint, opensim.Joint)
    assert isinstance(joint, getattr(opensim, entry.joint_class))
    assert joint.getName() == entry.joint_name
    assert joint.getConcreteClassName() == entry.joint_class
    # Same underlying component as the model's joint set, not a copy.
    assert joint.getAbsolutePathString() == (
        user.getJointSet().get(entry.joint_name).getAbsolutePathString()
    )
    assert user.joints[entry.joint_name].getName() == entry.joint_name


@requires_opensim
def test_joint_property_exposes_the_class_specific_api():
    user = make_user(gender="M")

    assert isinstance(user.left_elbow, opensim.PinJoint)
    assert user.left_elbow.get_coordinates(0).getName() == "elbow_flex_l"
    assert isinstance(user.right_wrist, opensim.UniversalJoint)
    assert isinstance(user.right_shoulder, opensim.CustomJoint)
    assert isinstance(user.right_shoulder_center, tuple)


def test_joint_property_and_center_names_do_not_collide():
    names = [entry.attr_name for entry in JOINT_CENTER_ENTRIES]
    attributes = names + [f"{name}_center" for name in names]

    assert len(set(attributes)) == len(attributes)
    for name in attributes:
        assert isinstance(getattr(User, name, None), property)


@requires_opensim
def test_joint_centers_dict_matches_every_named_property():
    user = make_user(gender="M")

    centers = user.joint_centers

    assert set(centers) == set(_JOINT_CENTER_NAMES)
    for name in _JOINT_CENTER_NAMES:
        assert centers[name] == pytest.approx(getattr(user, f"{name}_center"))


@requires_opensim
def test_joint_center_reflects_posture_without_calling_update_state():
    user = make_user(gender="M")
    before = user.right_knee_center

    user.set_right_knee_flexionextension(45.0)

    assert user.right_knee_center != pytest.approx(before)


@requires_opensim
@pytest.mark.parametrize("property_name, marker_name", list(_FOOT_MARKER_NAMES.items()))
def test_foot_marker_property_matches_the_opensim_marker_location(
    property_name, marker_name
):
    user = make_user(gender="M")

    expected = user.getMarkerSet().get(marker_name).getLocationInGround(user.state)

    assert getattr(user, property_name) == pytest.approx(
        (expected.get(0), expected.get(1), expected.get(2))
    )


@requires_opensim
def test_foot_markers_dict_matches_every_named_property():
    user = make_user(gender="M")

    markers = user.foot_markers

    assert set(markers) == set(_FOOT_MARKER_NAMES)
    for name in _FOOT_MARKER_NAMES:
        assert markers[name] == pytest.approx(getattr(user, name))


@requires_opensim
def test_thigh_and_shank_length_match_joint_center_distances():
    user = make_user(gender="M")

    assert user.right_thigh_length == pytest.approx(
        math.dist(user.right_hip_center, user.right_knee_center)
    )
    assert user.right_shank_length == pytest.approx(
        math.dist(user.right_knee_center, user.right_ankle_center)
    )


@requires_opensim
def test_arm_and_forearm_length_match_joint_center_distances():
    user = make_user(gender="M")

    assert user.right_arm_length == pytest.approx(
        math.dist(user.right_shoulder_center, user.right_elbow_center)
    )
    assert user.right_forearm_length == pytest.approx(
        math.dist(user.right_elbow_center, user.right_wrist_center)
    )


@requires_opensim
def test_torso_height_and_shoulder_width_match_joint_center_geometry():
    user = make_user(gender="M")
    hip_center = tuple((a + b) / 2 for a, b in zip(user.left_hip_center, user.right_hip_center))
    shoulder_center = tuple(
        (a + b) / 2 for a, b in zip(user.left_shoulder_center, user.right_shoulder_center)
    )

    assert user.torso_height == pytest.approx(math.dist(hip_center, shoulder_center))
    assert user.shoulder_width == pytest.approx(
        math.dist(user.left_shoulder_center, user.right_shoulder_center)
    )


@requires_opensim
def test_shoulder_width_and_biacromial_breadth_are_independent_measures():
    user = make_user(gender="M")

    assert user.shoulder_width != pytest.approx(user.biacromial_breadth)
    assert user.shoulder_width > 0
    assert user.biacromial_breadth > 0


@requires_opensim
def test_left_foot_height_is_the_ankle_joint_height():
    user = make_user(gender="M")

    assert user.left_foot_height == pytest.approx(user.left_ankle_center[1])
    assert user.right_foot_height == pytest.approx(user.right_ankle_center[1])


@requires_opensim
@pytest.mark.parametrize("property_name, ansur_column", ANSUR_DIRECT_PROPERTIES)
def test_ansur_direct_property_matches_resolved_measurement(
    property_name, ansur_column
):
    user = make_user(gender="M")

    assert getattr(user, property_name) == pytest.approx(
        user.anthropometry.values[ansur_column] / 1000.0
    )


@requires_opensim
@pytest.mark.parametrize(
    "property_name, circumference_column", CIRCULAR_SECTION_PROPERTIES
)
def test_circular_section_property_derives_diameter_from_circumference(
    property_name, circumference_column
):
    user = make_user(gender="M")

    expected = user.anthropometry.values[circumference_column] / 1000.0 / math.pi

    assert getattr(user, property_name) == pytest.approx(expected)


@requires_opensim
def test_thigh_and_calf_width_equal_depth_under_the_circular_assumption():
    user = make_user(gender="M")

    assert user.left_thigh_width == pytest.approx(user.left_thigh_depth)
    assert user.right_thigh_width == pytest.approx(user.right_thigh_depth)
    assert user.left_calf_width == pytest.approx(user.left_calf_depth)
    assert user.right_calf_width == pytest.approx(user.right_calf_depth)


@requires_opensim
def test_com_is_finite_and_above_the_ground():
    user = make_user(gender="M")

    x, y, z = user.com

    assert all(math.isfinite(value) for value in (x, y, z))
    assert y > 0


@requires_opensim
def test_cop_is_the_vertical_projection_of_com_onto_the_ground():
    user = make_user(gender="M")

    com = user.com

    assert user.cop == pytest.approx((com[0], 0.0, com[2]))


@requires_opensim
def test_out_of_range_height_user_builds_with_positive_derived_measurements():
    with pytest.warns(UserWarning, match="outside ANSUR range"):
        user = make_user(gender="F", height_cm=210.0)

    for name in (
        "left_thigh_circumference",
        "chest_depth",
        "chest_width",
        "left_arm_length",
        "right_shank_length",
        "torso_height",
    ):
        assert getattr(user, name) > 0


@requires_opensim
def test_user_registers_its_own_mesh_directory_for_viewer():
    user = make_user(gender="M")

    assert DEFAULT_MESHES_DIR in user.geometry_directories
    assert user.visualizer is None


@requires_opensim
def test_ankle_thickness_is_the_minor_axis_of_the_ankle_ellipse():
    user = make_user(gender="M")
    values = user.anthropometry.values
    half_width = values["bimalleolarbreadth"] / 2000.0
    half_depth = user.ankle_thickness / 2.0
    perimeter = math.pi * (
        3 * (half_width + half_depth)
        - math.sqrt((3 * half_width + half_depth) * (half_width + 3 * half_depth))
    )

    assert perimeter == pytest.approx(values["anklecircumference"] / 1000.0, rel=1e-6)
    assert 0 < user.ankle_thickness < 2 * half_width * 2
